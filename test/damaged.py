#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Damaged files, and files encrypted with an empty password, must give the
picture of the intact file. What cannot be trusted must be refused."""

from pdfwriter import document, render, stream
import hashlib
import re
import sys
import tempfile
import zlib

PAD = bytes.fromhex("28BF4E5E4E758A4164004E56FFFA01082E2E00B6D0683E802F0CA9FE6453697A")
RIGHTS = -44
LOCKS = (1, 2, 40, ""), (2, 3, 128, ""), (4, 4, 128, "AESV2"), (5, 5, 256, "AESV3"), (5, 6, 256, "AESV3")


def arc4(key, data):
    s, j, out = list(range(256)), 0, bytearray()
    for i in range(256):
        j = (j + s[i] + key[i % len(key)]) & 255
        s[i], s[j] = s[j], s[i]
    i = j = 0
    for c in data:
        i = (i + 1) & 255
        j = (j + s[i]) & 255
        s[i], s[j] = s[j], s[i]
        out.append(c ^ s[(s[i] + s[j]) & 255])
    return bytes(out)


def double(v):
    return (v << 1 ^ 0x11B) & 255 if v & 128 else v << 1


def product(a, b):
    """The product of two bytes in GF(2^8), modulo the polynomial 0x11b."""
    out = 0
    for i in range(8):
        if b >> i & 1:
            out ^= a
        a = double(a)
    return out


def make_box():
    """The table of AES, straight from its definition in FIPS 197, section 5.1.1."""
    box = []
    for value in range(256):
        # The inverse is the byte that gives the product 1. Zero has none and stays.
        inverse = next((v for v in range(256) if product(value, v) == 1), 0)
        out = 0
        for i in range(8):
            bit = 0x63 >> i
            for k in (0, 4, 5, 6, 7):
                bit ^= inverse >> (i + k) % 8
            out |= (bit & 1) << i
        box.append(out)
    return box


BOX = make_box()


def aes(key, vector, data):
    """Encrypt whole blocks, each chained to the one before."""
    words, n, factor = [list(key[i : i + 4]) for i in range(0, len(key), 4)], len(key) // 4, 1
    for i in range(n, 4 * (n + 7)):
        w = words[-1]
        if i % n == 0:
            w = [BOX[c] for c in w[1:] + w[:1]]
            w[0] ^= factor
            factor = double(factor)
        elif n > 6 and i % n == 4:
            w = [BOX[c] for c in w]
        words.append([a ^ b for a, b in zip(words[i - n], w)])
    keys = [sum(words[i : i + 4], []) for i in range(0, len(words), 4)]
    out, last = bytearray(), vector
    for at in range(0, len(data), 16):
        b = [x ^ y ^ k for x, y, k in zip(data[at : at + 16], last, keys[0])]
        for i, k in enumerate(keys[1:], 1):
            b = [BOX[b[5 * j & 15]] for j in range(16)]
            if i < len(keys) - 1:
                for c in range(0, 16, 4):
                    v = b[c : c + 4]
                    b[c : c + 4] = [double(v[j]) ^ double(v[j - 3]) ^ v[j - 3] ^ v[j - 2] ^ v[j - 1] for j in range(4)]
            b = [x ^ y for x, y in zip(b, k)]
        last = bytes(b)
        out += last
    return bytes(out)


def seal(key, data):
    n, vector = 16 - len(data) % 16, hashlib.md5(data).digest()
    return vector + aes(key, vector, data + bytes([n]) * n)


def hard_hash(password, salt, revision, user=b""):
    k, i = hashlib.sha256(password + salt + user).digest(), 0
    if revision == 5:
        return k
    while True:
        e = aes(k[:16], k[16:32], (password + k + user) * 64)
        k = (hashlib.sha256, hashlib.sha384, hashlib.sha512)[sum(e[:16]) % 3](e).digest()
        i += 1
        if i >= 64 and e[-1] <= i - 32:
            return k[:32]


def locked(records, fields):
    """With a password that nobody knows, and which nothing needs."""
    lock = f"<</Filter/Standard/V 4/R 4/Length 128/P {RIGHTS}/O<{'00' * 32}>/U<{'00' * 32}>{fields}>>"
    n = len(records) + 1
    return write(records + [(n, lock.encode())], b"/Encrypt %d 0 R/ID[<00><00>]" % n)


def encrypt(pdf, version, revision, bits=40, method="", password=b"", of_owner=None):
    """The same file with every string and stream encrypted."""
    owner, name = hashlib.sha256(b"owner").digest(), b"0123456789abcdef"
    more = ""
    if version == 5:
        key = hashlib.sha256(b"the key of the file").digest()
        user = hard_hash(password, b"checksum", revision) + b"checksum" + b"key salt"
        sealed = aes(hard_hash(password, b"key salt", revision), bytes(16), key)
        owner, twice = owner + bytes(16), bytes(32)
        if of_owner is not None:
            owner = hard_hash(of_owner, b"Checksum", revision, user) + b"Checksum" + b"Key salt"
            twice = aes(hard_hash(of_owner, b"Key salt", revision, user), bytes(16), key)
        more = f"/OE<{twice.hex()}>/UE<{sealed.hex()}>/Perms<{bytes(16).hex()}>"
    else:
        if of_owner is not None:
            key, owner = hashlib.md5((of_owner + PAD)[:32]).digest(), (password + PAD)[:32]
            for _ in range(50 if revision > 2 else 0):
                key = hashlib.md5(key).digest()
            for i in range(20 if revision > 2 else 1):
                owner = arc4(bytes(c ^ i for c in key[: bits // 8]), owner)
        text = (password + PAD)[:32] + owner + (RIGHTS & 0xFFFFFFFF).to_bytes(4, "little") + name
        key = hashlib.md5(text).digest()
        for _ in range(50 if revision > 2 else 0):
            key = hashlib.md5(key[: bits // 8]).digest()
        key = key[: bits // 8]
        if revision == 2:
            user = arc4(key, PAD)
        else:
            user = hashlib.md5(PAD + name).digest()
            for i in range(20):
                user = arc4(bytes(c ^ i for c in key), user)
            user += bytes(16)
    if version > 3:
        more += f"/CF<</StdCF<</CFM/{method}/AuthEvent/DocOpen/Length {bits // 8}>>>>/StmF/StdCF/StrF/StdCF"

    def close(number, data):
        if version == 5:
            return seal(key, data)
        own = key + number.to_bytes(3, "little") + bytes(2) + (b"sAlT" if method == "AESV2" else b"")
        own = hashlib.md5(own).digest()[: min(16, len(key) + 5)]
        return seal(own, data) if method == "AESV2" else arc4(own, data)

    records = []
    for number, record in objects(pdf):
        head, mid, tail = record.partition(b"stream\n")
        if b"/Crypt" in head:  # It has a cipher of its own, which is none.
            records.append((number, record))
            continue
        head = re.sub(
            rb"<([0-9a-f]+)>(?!>)",
            lambda m: b"<" + close(number, bytes.fromhex(m[1].decode())).hex().encode() + b">",
            head,
        )
        if mid:
            data = close(number, tail[: -len(b"\nendstream")])
            head = re.sub(rb"/Length \d+", b"/Length %d" % len(data), head)
            tail = data + b"\nendstream"
        records.append((number, head + mid + tail))
    lock = (
        f"<</Filter/Standard/V {version}/R {revision}/Length {bits}/P {RIGHTS}/O<{owner.hex()}>/U<{user.hex()}>{more}>>"
    ).encode()
    records.append((len(records) + 1, lock))
    return write(records, f"/Encrypt {len(records)} 0 R/ID[<{name.hex()}><{name.hex()}>]".encode())


def objects(pdf):
    """Numbers and texts of the objects of a file from document()."""
    out, at = [], 0
    for m in re.finditer(rb"(?m)^(\d+) 0 obj\n", pdf):
        if m.start() >= at:
            at = pdf.index(b"\nendobj\n", m.end())
            out.append((int(m[1]), bytes(pdf[m.end() : at])))
    return out


def write(records, trailer=b""):
    pdf, places = bytearray(b"%PDF-1.7\n"), {}
    for number, record in records:
        places[number] = len(pdf)
        pdf += b"%d 0 obj\n%s\nendobj\n" % (number, record)
    start, count = len(pdf), max(places) + 1
    pdf += b"xref\n0 %d\n0000000000 65535 f \n" % count
    for number in range(1, count):
        pdf += b"%010d 00000 n \n" % places[number]
    return pdf + b"trailer\n<</Size %d/Root 1 0 R%s>>\nstartxref\n%d\n%%%%EOF\n" % (count, trailer, start)


def packed(records, inside):
    """Some of the objects in an object stream, without any table."""
    head, body = b"", b""
    for number, record in records:
        if number in inside:
            head += b"%d %d " % (number, len(body))
            body += record + b" "
    box = stream(head + body, f"/Type /ObjStm /N {len(inside)} /First {len(head)}")
    return (
        b"%PDF-1.7\n"
        + b"".join(b"%d 0 obj\n%s\nendobj\n" % r for r in records if r[0] not in inside)
        + b"%d 0 obj\n%s\nendobj\n" % (len(records) + 1, box)
    )


def cut_off(data):
    """All of the data, and then a block of a kind that does not exist."""
    flate = zlib.compressobj()
    return flate.compress(data) + flate.flush(zlib.Z_FULL_FLUSH) + b"\7"


if __name__ == "__main__":
    folder = tempfile.TemporaryDirectory(prefix="damaged-")
    draw = lambda pdf, **more: render(folder.name, sys.argv[1], bytes(pdf), 96, **more)
    # The colours of the picture are in a string, so strings count as well.
    palette = bytes((i * 37 & 255) ^ i for i in range(48))
    picture = stream(
        bytes(range(16)) * 12,
        "/Type /XObject /Subtype /Image /Width 16 /Height 12 /BitsPerComponent 8 "
        f"/ColorSpace [/Indexed /DeviceRGB 15 <{palette.hex()}>]",
    )
    code = "q 60 0 0 50 20 15 cm /I Do Q .2 .7 .3 rg 5 5 12 60 re f 0 0 1 RG 3 w 10 70 m 80 72 l S"
    good = document(code, [picture], "/XObject << /I 4 0 R >>")
    want, records = draw(good), objects(good)
    assert want and len(set(want[2])) > 20
    assert draw(write(records)) == want

    table = good.index(b"xref\n0 ")
    bare = bytes(good[:table])
    drawing = records[-1][1]
    short = re.sub(rb"/Length (\d+)", lambda m: b"/Length %d" % (int(m[1]) - 9), bare)
    lengthy = re.sub(rb"/Length (\d+)", lambda m: b"/Length %d" % (int(m[1]) + 5000), bare)
    referred = re.sub(rb"/Length (\d+) >>\nstream", rb"/Length 77 0 R >>\nstream", bare)
    other = drawing.replace(b"/Length", b"/Length ")
    older = [(5, stream("1 0 0 rg 0 0 96 80 re f"))] + [r for r in records if r[0] != 5] + [(5, other)]
    same = {
        "nothing after the objects": bare,
        "no trailer": bare + good[table : good.index(b"trailer")],
        "table elsewhere": re.sub(rb"startxref\n\d+", b"startxref\n7", good),
        "table shifted": good[:9] + b"% a line that was not there before\n" + good[9:],
        "table of zeros": re.sub(rb"(?m)^\d{10} 00000 n", b"0000000000 00000 n", good),
        "lengths too short": short,
        "lengths too long": lengthy,
        "length behind it": referred.replace(b"/Length 77 0 R", b"/Length 78 0 R", 1)
        + b"77 0 obj\n%d\nendobj\n78 0 obj\n%d\nendobj\n"
        % tuple(int(re.search(rb"/Length (\d+)", r)[1]) for _, r in records[-1:] + records[3:4]),
        "older object first": b"%PDF-1.7\n" + b"".join(b"%d 0 obj\n%s\nendobj\n" % r for r in older),
        "lines of two bytes": bare.replace(b" obj\n", b" obj\r\n").replace(b"\nendobj\n", b"\r\nendobj\r\n"),
        "garbage around": b"\0\1garbage 12 0 ob 99999999999 0 obj 3 0 objects\n" + bare + b"12 0 obj << /Kids [ (",
        "trailers that never end": bare + b"trailer (\n" * 200000 + b"trailer <<(\n" * 100000,
        "object stream": packed(records, {1, 2, 3}),
        "ARC4, 40 bits": encrypt(good, 1, 2),
        "ARC4, 128 bits": encrypt(good, 2, 3, 128),
        "ARC4 as crypt filter": encrypt(good, 4, 4, 128, "V2"),
        "ARC4 as crypt filter, 40 bits": encrypt(good, 4, 4, 40, "V2"),
        "ARC4 of revision 2, 128 bits": encrypt(good, 2, 2, 128),
        "a length in bytes": bytes(encrypt(good, 2, 3, 128)).replace(b"/Length 128/P ", b"/Length  16/P "),
        "a wrong length": bytes(encrypt(good, 2, 3, 128)).replace(b"/Length 128/P ", b"/Length  40/P "),
        "no length": bytes(encrypt(good, 2, 3, 128)).replace(b"/Length 128/P ", b"           /P "),
        "AES, 128 bits": encrypt(good, 4, 4, 128, "AESV2"),
        "AES, 256 bits, old hash": encrypt(good, 5, 5, 256, "AESV3"),
        "AES, 256 bits": encrypt(good, 5, 6, 256, "AESV3"),
        "a last trailer without ID": (
            lambda sealed: (
                sealed
                + b"trailer\n<</Size 9/Root 1 0 R%s>>\nstartxref\n0\n%%%%EOF\n"
                % (re.search(rb"/Encrypt \d+ 0 R", sealed)[0])
            )
        )(encrypt(good, 4, 4, 128, "AESV2")),
        "contents that are not encrypted": encrypt(
            document(
                code,
                [picture],
                "/XObject << /I 4 0 R >>",
                pack=lambda data: stream(data).replace(b"/Filter /FlateDecode", b"/Filter [/Crypt /FlateDecode]"),
            ),
            4,
            4,
            128,
            "AESV2",
        ),
        "an end that is damaged": document(
            code,
            [picture],
            "/XObject << /I 4 0 R >>",
            pack=lambda data: stream(cut_off(data.encode()), "/Filter /FlateDecode", compress=False),
        ),
        "only attachments encrypted": locked(
            records, "/StmF/Identity/StrF/Identity/EFF/StdCF/CF<</StdCF<</CFM/AESV2/AuthEvent/EFOpen/Length 16>>>>"
        ),
        "ciphers without a method": locked(
            objects(
                document(
                    code,
                    [picture],
                    "/XObject << /I 4 0 R >>",
                    pack=lambda data: stream(data).replace(
                        b"/Filter /FlateDecode",
                        b"/Filter [/Crypt /FlateDecode] /DecodeParms [<< /Name /Own >> null]",
                    ),
                )
            ),
            "/StmF/StdCF/StrF/StdCF/CF<</StdCF<</AuthEvent/DocOpen>>/Own<<>>>>",
        ),
    }
    for v, r, bits, method in LOCKS:
        same[f"no password of the owner, revision {r}"] = encrypt(good, v, r, bits, method, b"secret", b"")
    same["a count too high"] = bare.replace(b"/Count 1", b"/Count 2")
    same["another type of catalog"] = good.replace(b"/Type /Catalog", b"/Type /Catalox")
    for title, pdf in same.items():
        got = draw(pdf)
        assert got == want, (title, "refused" if got is None else "drawn differently")
    # A part of a file that never arrived.
    for place, size in ((9, 3), (bare.index(b"4 0 obj"), 260), (len(bare), 3)):
        assert draw(bare, hole=(place, size << 20)) == want, (place, size, "MB are missing")
    refused = {
        "tree in a circle": bare.replace(b"/Kids [3 0 R]", b"/Kids [2 0 R]"),
        "no pages": bare.replace(b"/Pages 2 0 R", b"/Pages 9 0 R"),
        "a damaged object stream": re.sub(
            rb"(?s)(/ObjStm.*?stream\n..)....", rb"\1\0\0\0\0", packed(records, {1, 2, 3})
        ),
        "a filter named Crypt": encrypt(
            document(
                code,
                [picture.replace(b"/Filter /FlateDecode", b"/Filter [/Crypt /FlateDecode]")],
                "/XObject << /I 4 0 R >>",
            ),
            4,
            4,
            128,
            "AESV2",
        ),
        **{f"a password for version {v}": encrypt(good, v, r, bits, method, b"secret") for v, r, bits, method in LOCKS},
    }
    for title, pdf in refused.items():
        assert draw(pdf) is None, (title, "should be refused")
    print(len(same), "damaged or encrypted files drawn like the intact one,", len(refused), "refused")
