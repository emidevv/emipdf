// SPDX-License-Identifier: AGPL-3.0-or-later
#include "lock.h"
#include <mupdf/fitz.h>
#include <string.h>
#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__ARM_FEATURE_AES)
#include <arm_neon.h>
#endif

static void sum_md5(Byte out[16], Bytes a, Bytes b, Bytes c)
{
    fz_md5 state;
    fz_md5_init(&state);
    const Bytes part[] = {a, b, c};
    for (int i = 0; i < 3; ++i)
        if (part[i].len) fz_md5_update(&state, part[i].data, part[i].len);
    fz_md5_final(&state, out);
}

// RC4. Words are quicker than bytes, and eight bytes are changed at once.
static void arc4(const Byte *key, int size, const Byte *in, Byte *out, size_t n)
{
    uint32_t s[256];
    for (uint32_t i = 0; i < 256; ++i) s[i] = i;
    for (int i = 0, j = 0, k = 0; i < 256; ++i, ++k) {
        uint32_t a = s[i];
        if (k == size) k = 0;
        j = (j + (int)a + key[k]) & 255;
        s[i] = s[j];
        s[j] = a;
    }
    uint32_t x = 0, y = 0;
    while (n) {
        uint64_t mask = 0, v = 0;
        for (int k = 0; k < 64; k += 8) {
            x = (x + 1) & 255;
            uint32_t a = s[x];
            y = (y + a) & 255;
            uint32_t b = s[y];
            s[x] = b;
            s[y] = a;
            mask |= (uint64_t)s[(a + b) & 255] << k;
        }
        size_t m = n < 8 ? n : 8;
        if (m == 8) memcpy(&v, in, 8);
        else memcpy(&v, in, m);
        v ^= mask;
        if (m == 8) memcpy(out, &v, 8);
        else memcpy(out, &v, m);
        in += m;
        out += m;
        n -= m;
    }
}

// ---- AES ----------------------------------------------------------------
//
// FIPS 197 with the instructions that processors have for its rounds, eight
// blocks side by side where one does not need the one before. Without them the
// library does it, with tables.

#if defined(__x86_64__)
#define ROUNDS __attribute__((target("aes")))
typedef __m128i Lane;
static bool has_rounds(void) { return __builtin_cpu_supports("aes"); }
static inline ROUNDS Lane load(const Byte *p) { return _mm_loadu_si128((const __m128i *)p); }
static inline ROUNDS void store(Byte *p, Lane v) { _mm_storeu_si128((__m128i *)p, v); }
static inline ROUNDS Lane mixed(Lane a, Lane b) { return _mm_xor_si128(a, b); }
static inline ROUNDS Lane columns_back(Lane v) { return _mm_aesimc_si128(v); }
// The bytes of a word through the table of the standard. With four equal columns no byte moves.
static inline ROUNDS uint32_t replaced(uint32_t v)
{ return (uint32_t)_mm_cvtsi128_si32(_mm_aesenclast_si128(_mm_set1_epi32((int)v), _mm_setzero_si128())); }
static inline ROUNDS Lane first_key(Lane v, const Lane *k) { return _mm_xor_si128(v, k[0]); }
static inline ROUNDS Lane round_on(Lane v, const Lane *k, int i) { return _mm_aesenc_si128(v, k[i + 1]); }
static inline ROUNDS Lane round_back(Lane v, const Lane *k, int i) { return _mm_aesdec_si128(v, k[i + 1]); }
static inline ROUNDS Lane last_on(Lane v, const Lane *k, int n) { return _mm_aesenclast_si128(v, k[n]); }
static inline ROUNDS Lane last_back(Lane v, const Lane *k, int n) { return _mm_aesdeclast_si128(v, k[n]); }
#elif defined(__ARM_FEATURE_AES)
// Here the key is added at the start of a round, not at its end.
#define ROUNDS
typedef uint8x16_t Lane;
static bool has_rounds(void) { return true; }
static inline Lane load(const Byte *p) { return vld1q_u8(p); }
static inline void store(Byte *p, Lane v) { vst1q_u8(p, v); }
static inline Lane mixed(Lane a, Lane b) { return veorq_u8(a, b); }
static inline Lane columns_back(Lane v) { return vaesimcq_u8(v); }
static inline uint32_t replaced(uint32_t v)
{ return vgetq_lane_u32(vreinterpretq_u32_u8(vaeseq_u8(vreinterpretq_u8_u32(vdupq_n_u32(v)), vdupq_n_u8(0))), 0); }
static inline Lane first_key(Lane v, const Lane *k)
{
    (void)k;
    return v;
}
static inline Lane round_on(Lane v, const Lane *k, int i) { return vaesmcq_u8(vaeseq_u8(v, k[i])); }
static inline Lane round_back(Lane v, const Lane *k, int i) { return vaesimcq_u8(vaesdq_u8(v, k[i])); }
static inline Lane last_on(Lane v, const Lane *k, int n) { return veorq_u8(vaeseq_u8(v, k[n - 1]), k[n]); }
static inline Lane last_back(Lane v, const Lane *k, int n) { return veorq_u8(vaesdq_u8(v, k[n - 1]), k[n]); }
#endif

#ifdef ROUNDS
enum { MOST_ROUNDS = 14, ABREAST = 8 };
// The keys of all rounds, for a key of 16 or 32 bytes. Return the number of rounds.
static ROUNDS int round_keys(const Byte *key, int size, Lane *k)
{
    uint32_t w[4 * (MOST_ROUNDS + 1)];
    int words = size / 4, rounds = words + 6;
    memcpy(w, key, (size_t)size);
    uint32_t step = 1;
    for (int i = words; i < 4 * (rounds + 1); ++i) {
        uint32_t v = w[i - 1];
        if (i % words == 0) {
            v = replaced(v >> 8 | v << 24) ^ step;
            step = step << 1 ^ (step & 128 ? 0x11b : 0);
        } else if (words == 8 && i % words == 4) v = replaced(v);
        w[i] = w[i - words] ^ v;
    }
    for (int i = 0; i <= rounds; ++i) k[i] = load((const Byte *)(w + 4 * i));
    return rounds;
}

static ROUNDS void chain_on(const Byte *key, int size, Byte before[16], const Byte *in, Byte *out, size_t n)
{
    Lane k[MOST_ROUNDS + 1], v = load(before);
    int rounds = round_keys(key, size, k);
    for (; n >= 16; n -= 16, in += 16, out += 16) {
        v = first_key(mixed(v, load(in)), k);
        for (int i = 0; i < rounds - 1; ++i) v = round_on(v, k, i);
        v = last_on(v, k, rounds);
        store(out, v);
    }
    store(before, v);
}

static inline ROUNDS Lane blocks_back(const Lane *k, int rounds, Lane before, const Byte *in, Byte *out, int count)
{
    Lane sealed[ABREAST], v[ABREAST];
    for (int j = 0; j < count; ++j) v[j] = first_key(sealed[j] = load(in + 16 * j), k);
    for (int i = 0; i < rounds - 1; ++i)
        for (int j = 0; j < count; ++j) v[j] = round_back(v[j], k, i);
    for (int j = 0; j < count; ++j) {
        store(out + 16 * j, mixed(last_back(v[j], k, rounds), before));
        before = sealed[j];
    }
    return before;
}

static ROUNDS void chain_back(const Byte *key, int size, Byte before[16], const Byte *in, Byte *out, size_t n)
{
    Lane on[MOST_ROUNDS + 1], k[MOST_ROUNDS + 1], v = load(before);
    int rounds = round_keys(key, size, on);
    for (int i = 0; i <= rounds; ++i) k[i] = i && i < rounds ? columns_back(on[rounds - i]) : on[rounds - i];
    for (; n >= 16 * ABREAST; n -= 16 * ABREAST, in += 16 * ABREAST, out += 16 * ABREAST)
        v = blocks_back(k, rounds, v, in, out, ABREAST);
    for (; n >= 16; n -= 16, in += 16, out += 16) v = blocks_back(k, rounds, v, in, out, 1);
    store(before, v);
}
#endif

// Whole blocks, each chained to the one before it.
static bool aes(bool back, const Byte *key, int size, Byte before[16], const Byte *in, Byte *out, size_t n)
{
#ifdef ROUNDS
    if ((size == 16 || size == 32) && has_rounds()) {
        (back ? chain_back : chain_on)(key, size, before, in, out, n);
        return true;
    }
#endif
    fz_aes state;
    if (back ? fz_aes_setkey_dec(&state, key, 8 * size) : fz_aes_setkey_enc(&state, key, 8 * size)) return false;
    fz_aes_crypt_cbc(&state, back ? FZ_AES_DECRYPT : FZ_AES_ENCRYPT, n, before, in, out);
    return true;
}

// ---- The key --------------------------------------------------------------

// ISO 32000-2, algorithm 2.B, for the empty password. more: /U, if it is the owner's, else nothing. The version
// before it is a plain SHA-256.
static bool hash_salt(const Byte salt[8], Bytes more, bool hard, Byte out[32])
{
    Byte k[64], block[64 * (64 + 48)], e[sizeof block];
    fz_sha256 first;
    fz_sha256_init(&first);
    fz_sha256_update(&first, salt, 8);
    fz_sha256_update(&first, more.data, more.len);
    fz_sha256_final(&first, k);
    size_t size = 32, used = 64;
    for (int i = 0; hard && (i < 64 || e[used - 1] > i - 32); ++i) {
        if (i > 1024) return false;
        used = 0;
        for (int j = 0; j < 64; ++j, used += size + more.len) {
            memcpy(block + used, k, size);
            memcpy(block + used + size, more.data, more.len);
        }
        Byte iv[16];
        memcpy(iv, k + 16, 16);
        if (!aes(false, k, 16, iv, block, e, used)) return false;
        int sum = 0;
        for (int j = 0; j < 16; ++j) sum += e[j];
        if (sum % 3 == 0) {
            fz_sha256 a;
            fz_sha256_init(&a);
            fz_sha256_update(&a, e, used);
            fz_sha256_final(&a, k);
            size = 32;
        } else if (sum % 3 == 1) {
            fz_sha384 a;
            fz_sha384_init(&a);
            fz_sha384_update(&a, e, used);
            fz_sha384_final(&a, k);
            size = 48;
        } else {
            fz_sha512 a;
            fz_sha512_init(&a);
            fz_sha512_update(&a, e, used);
            fz_sha512_final(&a, k);
            size = 64;
        }
    }
    memcpy(out, k, 32);
    return true;
}

typedef struct {
    Obj (*see)(void *, Obj);
    void *from;
    Obj dict;
} Key;
static Obj entry(const Key *k, const char *name) { return k->see(k->from, field(k->dict, name)); }

static bool secret(const Key *k, const char *name, Byte *out, size_t size)
{
    Buffer b = {0};
    bool ok = unquote(entry(k, name), &b, 1024) && b.len >= size;
    if (ok) memcpy(out, b.data, size);
    discard(&b);
    return ok;
}

static bool cipher(const Key *k, const char *which, int version, Cipher *out)
{
    Obj key = entry(k, which);
    *out = OPEN_DATA;
    if (!key.kind || name(key, "Identity")) return true;
    Obj filter = k->see(k->from, named_field(entry(k, "CF"), key)), method = k->see(k->from, field(filter, "CFM"));
    if (name(method, "V2") && version == 4) *out = ARC4_DATA;
    else if (name(method, "AESV2") && version == 4) *out = AES_DATA;
    else if (name(method, "AESV3") && version == 5) *out = AES_LONG_DATA;
    else return name(method, "None") || (filter.kind == DICT && !method.kind);
    return true;
}

// Algorithm 2.A for the password of the user or of the owner. The rights are sealed with the key, so three letters
// in them tell a right one. That saves the hash for the password, unless they are missing.
static bool long_key(const Key *k, int revision, bool owner, Lock *lock)
{
    Byte user[48], own[48], sealed[32], rights[16], test[32], hash[32], zero[16] = {0};
    const Bytes more = {user, owner ? sizeof user : 0};
    const bool hard = revision == 6;
    lock->size = 32;
    if ((revision != 5 && revision != 6) || !secret(k, "U", user, 48) || !secret(k, owner ? "O" : "U", own, 48) ||
        !secret(k, owner ? "OE" : "UE", sealed, 32) || !hash_salt(own + 40, more, hard, hash) ||
        !aes(true, hash, 32, zero, sealed, lock->key, 32))
        return false;
    memset(zero, 0, 16);
    if (secret(k, "Perms", rights, 16) && aes(true, lock->key, 32, zero, rights, test, 16) &&
        !memcmp(test + 9, "adb", 3))
        return true;
    return hash_salt(own + 32, more, hard, test) && !memcmp(test, own, 32);
}

// It stands for the empty password.
static const Byte padding[32] = {0x28, 0xBF, 0x4E, 0x5E, 0x4E, 0x75, 0x8A, 0x41, 0x64, 0x00, 0x4E, 0x56, 0xFF, 0xFA, 0x01, 0x08,
                                 0x2E, 0x2E, 0x00, 0xB6, 0xD0, 0x68, 0x3E, 0x80, 0x2F, 0x0C, 0xA9, 0xFE, 0x64, 0x53, 0x69, 0x7A};

// Algorithms 2 and 6 for a key of so many bytes. Whether it is the right one.
static bool short_key(Lock *lock, int size, int revision, Bytes text, Bytes id, const Byte user[32])
{
    const Bytes none = {0};
    Byte sum[16], test[32], used[16];
    sum_md5(sum, text, none, none);
    for (int i = 0; i < 50 && revision >= 3; ++i) sum_md5(sum, (Bytes){sum, (size_t)size}, none, none);
    memcpy(lock->key, sum, (size_t)size);
    lock->size = size;
    if (revision == 2) {
        arc4(lock->key, size, padding, test, 32);
        return !memcmp(test, user, 32);
    }
    sum_md5(sum, (Bytes){padding, 32}, id, none);
    for (int i = 0; i < 20; ++i) {
        for (int j = 0; j < size; ++j) used[j] = (Byte)(lock->key[j] ^ i);
        arc4(used, size, sum, test, 16);
        memcpy(sum, test, 16);
    }
    return !memcmp(sum, user, 16);
}

// Algorithm 7 for an empty password of the owner: it opens that of the user, as this goes into the key.
static void users_word(int size, int revision, const Byte owner[32], Byte out[32])
{
    const Bytes none = {0};
    Byte key[16], used[16];
    sum_md5(key, (Bytes){padding, 32}, none, none);
    for (int i = 0; i < 50 && revision >= 3; ++i) sum_md5(key, (Bytes){key, 16}, none, none);
    memcpy(out, owner, 32);
    for (int i = revision >= 3 ? 19 : 0; i >= 0; --i) {
        for (int j = 0; j < size; ++j) used[j] = (Byte)(key[j] ^ i);
        arc4(used, size, out, out, 32);
    }
}

// The length of a key in bytes, also if the file has that where it should have the bits. 0 if there is none.
static int key_size(Obj v)
{
    const double size = v.num < 40 ? v.num : v.num / 8;
    return size >= 5 && size <= 16 ? (int)size : 0;
}

bool lock_open(Lock *lock, Obj dict, Obj trailer, Obj (*see)(void *, Obj), void *from)
{
    const Key k = {see, from, see(from, dict)};
    if (k.dict.kind != DICT || !name(entry(&k, "Filter"), "Standard")) return false;
    int version = (int)fmax(0, fmin(99, entry(&k, "V").num)), revision = (int)fmax(0, fmin(99, entry(&k, "R").num));
    const double rights = entry(&k, "P").num;
    bool metadata = !word(entry(&k, "EncryptMetadata"), "false");
    if (version == 1 || version == 2) lock->strings = lock->streams = ARC4_DATA;
    else if ((version != 4 && version != 5) || !cipher(&k, "StrF", version, &lock->strings) ||
             !cipher(&k, "StmF", version, &lock->streams))
        return false;
    // Then only attachments are encrypted, and their password is their own.
    if (lock->strings == OPEN_DATA && lock->streams == OPEN_DATA) return true;
    // Some programs leave the password of the owner empty if only the user has one. So it is tried, too.
    if (version == 5) return long_key(&k, revision, false, lock) || long_key(&k, revision, true, lock);
    Byte user[32], owner[32];
    if (revision < 2 || revision > 4 || !secret(&k, "O", owner, 32) || !secret(&k, "U", user, 32) ||
        !(fabs(rights) <= 4294967296.))
        return false;
    Buffer id = {0}, text = {0};
    const Obj ids = see(from, field(trailer, "ID"));
    uint32_t p = (uint32_t)(int64_t)rights;
    Byte tail[8] = {(Byte)p, (Byte)(p >> 8), (Byte)(p >> 16), (Byte)(p >> 24), 255, 255, 255, 255};
    bool ok = (ids.kind != ARRAY || unquote(see(from, item(ids, 0)), &id, 1024)) && append(&text, padding, 32, 4096) &&
              append(&text, owner, 32, 4096) && append(&text, tail, 4, 4096) && append(&text, id.data, id.len, 4096) &&
              (metadata || revision < 4 || append(&text, tail + 4, 4, 4096));
    // The password tells which length is right.
    const Obj filter = named_field(entry(&k, "CF"), entry(&k, lock->streams ? "StmF" : "StrF"));
    const int told = key_size(see(from, field(see(from, filter), "Length"))), said = key_size(entry(&k, "Length"));
    const int size[] = {version == 4 ? told : 0, version > 1 ? said : 0, version == 4 ? 16 : 5, version == 4 ? 5 : 16};
    bool found = false;
    for (int i = 0; ok && !found && i < 8; ++i) {
        if (!size[i % 4]) continue;
        if (i >= 4) users_word(size[i % 4], revision, owner, text.data);
        found = short_key(lock, size[i % 4], revision, bytes(&text), bytes(&id), user);
    }
    discard(&text);
    discard(&id);
    return found;
}

// ---- What it hides ---------------------------------------------------------

// A stream may have a cipher of its own, mostly none for the metadata. It
// keeps its filter, and who reads it has to see that this is none.
Cipher lock_stream(const Lock *lock, Obj filter)
{
    const Byte *p = filter.raw.data, *end = p ? p + filter.raw.len : NULL;
    for (; p && (p = memchr(p, '/', (size_t)(end - p))); ++p)
        if (end - p >= 6 && !memcmp(p, "/Crypt", 6)) return OPEN_DATA;
    return lock->streams;
}

bool lock_undo(const Lock *lock, Cipher how, int id, int generation, Bytes in, Buffer *out, size_t limit)
{
    if (how == OPEN_DATA) return append(out, in.data, in.len, limit);
    const Byte number[9] = {
        (Byte)id, (Byte)(id >> 8), (Byte)(id >> 16), (Byte)generation, (Byte)(generation >> 8), 's', 'A', 'l', 'T'};
    Byte own[32];
    const Byte *key = lock->key;
    int size = lock->size;
    if (how != AES_LONG_DATA) {
        sum_md5(own, (Bytes){lock->key, (size_t)size}, (Bytes){number, how == AES_DATA ? 9 : 5}, (Bytes){0});
        key = own;
        size = size + 5 < 16 ? size + 5 : 16;
    }
    size_t base = out->len;
    if (!in.len) return true;
    if (in.len > limit || base > limit - in.len || !reserve(out, base + in.len, limit)) return false;
    if (how == ARC4_DATA) {
        arc4(key, size, in.data, out->data + base, in.len);
        out->len = base + in.len;
        return true;
    }
    // A vector, whole blocks, and in the last one the number of bytes to drop.
    if (in.len < 32) return true;
    size_t n = (in.len - 16) / 16 * 16;
    Byte before[16];
    memcpy(before, in.data, 16);
    if (!aes(true, key, size, before, in.data + 16, out->data + base, n)) return false;
    Byte drop = out->data[base + n - 1];
    if (drop >= 1 && drop <= 16) n -= drop;
    out->len = base + n;
    return true;
}

bool lock_strings(Obj v)
{
    if (v.kind == STRING) return true;
    if (v.kind != DICT && v.kind != ARRAY) return false;
    const Byte *end = v.raw.data + v.raw.len;
    for (const Byte *p = v.raw.data; p < end; ++p) {
        if (*p == '(') return true;
        if (*p != '<') continue;
        if (end - p < 2 || p[1] != '<') return true;
        ++p;
    }
    return false;
}

bool lock_value(const Lock *lock, int id, int generation, Obj v, Buffer *out, size_t limit)
{
    const Byte *from = v.raw.data, *end = from + v.raw.len;
    if (lock->strings == OPEN_DATA) return append(out, from, v.raw.len, limit);
    static const char hex[] = "0123456789abcdef";
    Buffer sealed = {0}, clear = {0};
    bool ok = true;
    Lexer t = lexer(v.raw);
    for (Obj part; ok && (part = token(&t)).kind != END;) {
        ok = part.kind != INVALID;
        if (part.kind != STRING) continue;
        sealed.len = clear.len = 0;
        ok = append(out, from, (size_t)(part.raw.data - from), limit) && unquote(part, &sealed, 16u << 20) &&
             lock_undo(lock, lock->strings, id, generation, bytes(&sealed), &clear, 16u << 20) &&
             2 * clear.len + 2 <= limit - out->len && reserve(out, out->len + 2 * clear.len + 2, limit);
        if (!ok) break;
        Byte *to = out->data + out->len;
        *to++ = '<';
        for (size_t i = 0; i < clear.len; ++i) {
            *to++ = (Byte)hex[clear.data[i] >> 4];
            *to++ = (Byte)hex[clear.data[i] & 15];
        }
        *to++ = '>';
        out->len = (size_t)(to - out->data);
        from = part.raw.data + part.raw.len;
    }
    discard(&sealed);
    discard(&clear);
    return ok && append(out, from, (size_t)(end - from), limit);
}
