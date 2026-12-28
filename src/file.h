// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "lex.h"
#include "lock.h"
#include "geom.h"
#include "pool.h"

// The source is a mapping of a file that nobody writes to: pages of it that
// were read for good go back to the system, which can read them again.
// The mapping, pool and all returned Obj spans live at least until file_close.
// Resolution and object stream cache population occur only on the owner thread,
// unless it shares the file for a while.
typedef struct File File;
typedef struct {
    Obj dict, resources, contents;
    Box box;
    Matrix ctm;
    int width, height;
} Page;

// Opening is the same work whatever page is drawn then.
File *file_open(Bytes source, Pool *pool, int *pages);
void file_close(File *file);
// A file put together from the objects of a damaged one. The data of its streams
// stay where they are, in the damaged file or in memory of their own. After
// the word "stream" the text only has the number of an Extent, in four bytes.
// The lock is the one of the damaged file, for all streams that are not clear.
typedef struct {
    Bytes data;
    bool clear;
} Extent;
typedef struct {
    Buffer text, *own;
    size_t owned, room;
    Extent *extent;
    size_t extents, places;
    Lock lock;
} Anew;
File *file_open_anew(const Anew *copy, Pool *pool, int *pages);
// Whether an object or the end of a stream was not where the file says.
bool file_damaged(const File *file);
bool file_packed(const File *file, Obj v);  // is in an object stream, and so has no data of its own
bool file_page(File *file, int number, int side, Page *page, Frame *im);
// On the default page grid, go from pixels to user space by dividing
// the linear part of the result by the returned pixel count before translating.
// Return zero for any other transform.
int file_grid(const File *file, Matrix ctm, Matrix *user);
// While a file is shared, other threads can look up values and decode streams, too.
void file_share(File *file, bool shared);
// The lock of a shared file, for what others keep with it. Whoever holds it can enter once more.
bool file_enter(File *file);
void file_leave(File *file, bool entered);
Obj resolve(File *file, Obj value);
// The same, and count down the bytes that were read on the way.
Obj resolve_within(File *file, Obj value, size_t *left);
Obj get(File *file, Obj dict, const char *key);
Obj resource(File *file, Obj resources, const char *kind, Obj key);
Obj catalog(File *file);
// NULL for a thread that cannot call others, or is one of those that were called.
Pool *file_pool(File *file);
// Obtain the exact declared bytes without interpreting the filters.
// Fail if the end marker does not follow the declared extent.
bool stream_payload(File *file, Obj stream, Bytes *raw);
// Apply the leading Flate filter of an image filter chain. An invalid
// zero length can be recovered inside an independently bounded object.
bool inflate_payload(File *file, Obj stream, Buffer *out, size_t limit);
// Append the contents of one Flate stream, verified by its checksum.
bool inflate_append(File *file, Bytes raw, Buffer *out, size_t limit);
// The same in pieces. Each call first drops the *used bytes at the front that nobody
// needs any more, then adds up to size bytes. *used is what had to stay for the
// decoder. False for damaged data, and the checksum is only known at the end.
typedef struct Pieces Pieces;
Pieces *pieces_open(Bytes raw);
bool pieces_next(Pieces *p, Buffer *text, size_t *used, size_t size, bool *more);
void pieces_close(Pieces *p);
// The data of a stream and the filters around them, in the order in which they come off. Each
// has a dictionary of parameters or none.
typedef enum { BY_FLATE, BY_LZW, BY_ASCII85, BY_HEX, BY_RUNS, BY_DCT, BY_FAX, BY_JPX, BY_JBIG2 } Packing;
typedef struct {
    Packing kind;
    Obj params;
} Wrap;
enum { FILTERS = 8 };
typedef struct {
    Bytes data;
    int count;
    Wrap filter[FILTERS];
    Buffer own;  // of the data, once they are not those in the file
} Payload;
// Decodes nothing yet. False if the data cannot be found or nobody knows one of the filters.
bool stream_open(File *file, Obj stream, Payload *s);
void stream_close(Payload *s);
// Take off filters until so many are left. After a failure the stream can only be closed.
bool stream_strip(File *file, Payload *s, int left, size_t limit);
// The same for what is in front of a last Flate filter or codec, which have quick ways of
// their own, and for all filters if there is none of these.
bool stream_front(File *file, Payload *s);
// Up to cap bytes from the beginning of what it says, to choose a way of reading it. They are
// not verified, and there can be none at all.
size_t stream_peek(const Payload *s, Byte *text, size_t cap);
static inline bool stream_plain(const Payload *s) { return !s->count; }
static inline bool stream_flate(const Payload *s)
{ return s->count == 1 && s->filter[0].kind == BY_FLATE && !s->filter[0].params.kind; }
bool decode_stream(File *file, Obj stream, Buffer *output, size_t limit);
// What somebody made of a stream, to find it on the next page as well. It has to live as long as the
// file. A new note takes the place of none, and NULL asks for it.
void *file_note(File *file, Obj stream, void *note);
// The same for press.c, which looks into its notes. An object can be a profile and something else at once.
void *file_profile(File *file, Obj stream, void *note);
// A place for what DeviceCMYK means in this file, for press.c.
void **file_inks(File *file);
// A place for the colour spaces of its pictures, for codec.c. They are dropped with the file.
typedef struct {
    void *at;
    void (*drop)(void *at);
} Kept;
Kept *file_spaces(File *file);
// One lossless filter with its parameters, by its long or its short name.
bool apply_filter(File *file, Obj filter, Obj params, Bytes raw, Buffer *out, size_t limit);
bool read_box(Obj v, Box *box);
bool read_matrix(Obj v, Matrix *matrix);
