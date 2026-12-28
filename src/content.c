// SPDX-License-Identifier: AGPL-3.0-or-later
#include "content.h"
#include "repeat.h"
#include "text.h"
#include "mark.h"
#include "color.h"
#include "samples.h"
#include "image.h"
#include "codec.h"
#include "flate.h"
#include "points.h"
#include "dash.h"
#include "batch.h"
#include "fast.h"
#include "native_fitz.h"
#include <string.h>

#define MAX_PROGRAM (1536u << 20)   // in one piece
#define MAX_READ ((size_t)8 << 30)  // piece by piece
#define MAX_KEPT (16u << 20)        // text of a form of which the marks are kept
#define MIN_LONG (512u << 10)       // text that is called long
#define MAX_DRAWS (1u << 23)
#define MAX_SAVES 128       // in a sheet
#define MAX_NESTED 1024     // marked content in marked content
#define MAX_STATES 65536    // saved with q
#define MAX_PATTERNED 4096  // letters that are filled with a pattern one by one
#define MAX_OPERANDS 64

typedef enum { GRAY, RGB, CMYK, PATTERN, PAT_GRAY, PAT_RGB, PAT_CMYK, PAT_MODEL, MODEL } Space;
typedef struct {
    Matrix ctm;
    Ink fill, stroke;
    Space fill_space, stroke_space;
    ColorModel *fill_model, *stroke_model;
    Pen pen;
    Clip *clip;
    Face *font;
    double font_size, leading, char_space, word_space, hscale, rise;
    uint8_t text_mode;
    uint8_t lent;  // the form is drawn with an opacity: 1 the same for outlines, 2 another one
    double unit;   // how many pixels a unit of the program is long at most
} State;

typedef struct Memo {
    struct Memo *next, *outer;
    uint64_t hash;
    State initial;
    Program program;
} Memo;

// A form whose text was read as a part of the page, and how long it was.
typedef struct Opened {
    struct Opened *next;
    int id, before;  // how many others there were
    size_t text;
} Opened;

// A pattern as it is seen in a form that is drawn at a certain place.
typedef struct {
    const Program *of;
    Matrix place;
    Program *is;
} Moved;

enum { ODD_GRAY = 1, ODD_RGB = 2, ODD_CMYK = 4 };
// The slanted boxes and other convex polygons in a chain of clips, by their
// sides, and the chain without them. Inside, a*x+b*y+c is positive.
typedef struct {
    const Clip *of;
    Clip *rest;
    int n;
    double side[32][3];
} Fence;
typedef struct Parser {
    Scene *scene;
    Program *program;      // that gets the marks
    struct Parser *outer;  // who reads the text around a form that is read in its place
    Obj resources;
    Matrix base;           // of that form: its patterns lie in the same space
    bool isolated, knockout;  // it is such a group,
    const Draw *below;        // drawn on this mark and those before it, as far as they are not painted yet,
    Box seen;                 // and seen here at most
    State g, *stack;
    int depth, room, pending_clip;  // of the saved states, and how many the stack can hold
    bool text, hidden, hidden_stack[MAX_NESTED];
    int marks, compatibility;
    bool measured, uncolored;  // d0 or d1 was there, and it was d1
    Matrix text_m, line_m;
    Builder path, glyphs;
    bool clipping_text;
    bool shown;  // and it is painted, too
    Draw *first_letter, *last_letter;
    unsigned short_run, letter_batches;
    Draw *line;  // the last mark of letters, how many are in it, and the end of the list
    int letters;
    Letters *tail;
    const Hand *hand;
    const Clip *seen_clip;  // is it a box?
    Fence fence;
    Clip *held;  // the clip in force, while a mark is made that does not touch it
    bool boxed;
    bool layered;  // clips in clips with marks in between, since the last mark without one
    unsigned patterned;
    Moved moved[2];  // for fills and for lines
    InkPalette *palette;
    Builder joined;  // glyphs that show one pattern together
    bool reversed;   // they wind the other way round
    Buffer string;
    bool partial;          // there is more text behind this
    uint8_t odd;           // the spaces of the device that do not mean what they say,
    ColorModel *stand[3];  // and what stands in for these
    Batch *resume;
    Chunk *chunk;
    PointsAhead *ahead;
    int wait;                             // operations until the next try to read marks together
    int tiny;                             // marks of a few pixels so far
    enum { WHOLE, PARTS, STAYS } parted;  // whether the first marks of the path have been painted
    int way;                              // and which way round they go
    const Clip *box_of;                   // the clip that is this box: 2, or that is none: 1
    Box box;
    int windowed;
    unsigned vain, pause;  // places without a run of like marks, and how many to pass over
    Bytes rest;            // the program behind the operation at hand
    size_t unseen;         // and how much of its end text_ahead has not seen
    bool ending;           // nothing comes behind that
    Byte *names;           // what stands there, once or more often
    const Draw *loose;     // the last of such a run that became paths, and how many marks
    int loosened;
} Parser;

static State defaults(void)
{
    State g = {.ctm = IDENTITY, .pen = {.width = 1, .miter = 10}, .hscale = 1};
    g.fill.alpha = g.stroke.alpha = 1;
    return g;
}

// The marks of a plain form or a glyph inherit the opacity and the blend mode it is
// drawn with, and are then marks like any other. This is left to the painters where
// there is a soft mask, whose place is not known in the coordinates of the form, and
// in a knockout group, where a mark counts without any opacity. Deep in other forms,
// too: a form that is there very many times should stay one and the same.
static bool inherited(const Parser *p)
{ return !p->g.fill.mask && !p->g.stroke.mask && !p->program->knockout && p->scene->depth <= 3; }

// It can still make a group of a fill with its outline.
static uint8_t lend(const Parser *p, bool glyph)
{
    const State *g = &p->g;
    if (inherited(p)) return 0;
    const Ink *a = &g->fill, *b = glyph ? a : &g->stroke;
    bool own = b->alpha != 1 || b->mode != NORMAL || b->mask;
    if (g->lent) return own || a->alpha != 1 ? 2 : g->lent;
    return own ? 1 + (a->alpha != b->alpha) : 0;
}

// Whether a fill and its outline are a group: 1 if so, -1 if its opacity is
// that of the form around in one part and its own in the other.
static int paired(Program *p, const State *g)
{
    bool own = g->stroke.alpha != 1 || g->stroke.mode != NORMAL || g->stroke.mask;
    p->lending = true;
    if (!g->lent) return own;
    return own || g->fill.alpha != 1 || g->lent > 1 ? -1 : 1;
}

static Parser *parser(Scene *s, Program *program, Obj resources, State initial)
{
    Parser *p = mem_zero(1, sizeof *p);
    if (!p) return NULL;
    p->scene = s;
    p->program = program;
    p->resources = resources;
    s->open[s->depth] = &p->resources;
    p->g = initial;
    p->text_m = p->line_m = p->base = IDENTITY;
    return p;
}

static void parser_drop(Parser *p)
{
    discard(&p->string);
    clear_path(&p->path);
    clear_path(&p->glyphs);
    clear_path(&p->joined);
    mem_free(p->stack);
    mem_free(p->names);
    mem_free(p);
}

// Whether this is the text of the page itself, or of a form that is read as a part of it.
static inline bool page_text(const Parser *p) { return p->program == &p->scene->page; }

static bool parse(Scene *s, Program *p, State initial, Obj streams);
static bool read_text(Parser *p, Obj streams);
static bool optional(Scene *s, Obj d, bool *visible);
static bool promised(File *f, Obj resources, bool paper, int depth, int *left);
static bool settle(Parser *p);

struct FormCache {
    State initial;
    Program program;
    Arena arena;
};

void forms_drop(FormCache *forms)
{
    if (!forms) return;
    reset(&forms->arena);
    mem_free(forms);
}

// Whether a program that was read from state a comes out the same from b.
static bool alike(const Program *p, const State *a, const State *b)
{
    State c = *b;
    if (!p->lending) c.lent = a->lent;
    // Its lines are drawn as wide as they are in both places.
    if (!p->thinnest || p->thinnest * fmin(a->unit, b->unit) >= THINNEST) c.unit = a->unit;
    return !memcmp(a, &c, sizeof c);
}

// Retain one leaf per document. The display list and path coordinates
// are copied, and the resources themselves belong to File. Neither the
// key nor the cached draws may refer to another page's arena.
static Program *remember_form(Scene *s, State initial, Program *p)
{
    if (!s->forms || *s->forms || s->depth || p->pattern || p->group || !p->complete || initial.pen.dash ||
        initial.font || initial.fill_model || initial.stroke_model || !plain(initial.fill) || !plain(initial.stroke))
        return p;
    int count = 0, vertices = 0;
    for (Draw *d = p->first; d; d = d->next) {
        if (d->kind != FILL || d->clip || d->pen.dash || !plain(d->ink) || ++count > 4096 ||
            (vertices += d->path.n) > 100000)
            return p;
    }
    if (vertices < 256) return p;
    FormCache *entry = mem_zero(1, sizeof *entry);
    if (!entry) return p;
    entry->initial = initial;
    entry->program = *p;
    entry->program.first = NULL;
    entry->program.last = NULL;
    for (Draw *d = p->first; d; d = d->next) {
        Draw *op = take(&entry->arena, 1, sizeof *op);
        Vertex *v = take(&entry->arena, d->path.n, sizeof *v);
        if (!op || !v) {
            forms_drop(entry);
            return p;
        }
        memcpy(v, d->path.v, (size_t)d->path.n * sizeof *v);
        *op = *d;
        op->path.v = v;
        op->next = NULL;
        if (entry->program.last) entry->program.last->next = op;
        else entry->program.first = op;
        entry->program.last = op;
    }
    *s->forms = entry;
    return &entry->program;
}

static bool missing(Obj v) { return !v.kind || word(v, "null"); }

// Layers can switch a form, an image or an annotation off.
static bool shown(Scene *s, Obj d, bool *visible)
{
    Obj layer = get(s->file, d, "OC");
    *visible = true;
    return missing(layer) || optional(s, layer, visible);
}

// How many draws may be read again only because a form with fine lines comes at
// another scale, and how deep in other forms such lines are looked after.
enum { RESCALED = 1 << 14, FINE_DEPTH = 3 };

// The innermost program that is still being read, and others around it.
static Memo *unfinished(Scene *s)
{
    while (s->running && s->running->program.complete) s->running = s->running->outer;
    return s->running;
}

// Find the program of an object that was run with the same resources from the
// same state, or make room for a new one. A program that is still being read is
// in the middle of itself. A page can draw one form in very many states.
static Program *recall(Scene *s, Obj dict, Obj res, State *initial, bool pattern, bool *cycle)
{
    for (const Memo *m = unfinished(s); m; m = m->outer)
        if (m->program.object.id == dict.id) {
            *cycle = true;
            return NULL;
        }
    uint64_t hash = (uint64_t)(unsigned)dict.id * 2 + pattern, part[sizeof *initial / 8];
    State key = *initial;
    key.lent = 0;  // that is for alike() to compare
    key.unit = 0;
    memcpy(part, &key, sizeof part);
    hash = hash * UINT64_C(0x9e3779b97f4a7c15) ^ (uintptr_t)res.raw.data;
    for (size_t i = 0; i < sizeof part / sizeof *part; ++i) {
        hash = (hash ^ part[i]) * UINT64_C(0x9e3779b97f4a7c15);
        hash ^= hash >> 32;
    }
#ifndef EMIPDF_NO_FORM_INDEX
    if (s->memo_count >= s->memo_size) {
        unsigned size = s->memo_size ? 4 * s->memo_size : 256;
        Memo **memo = take(&s->arena, size, sizeof *memo);
        if (!memo) return NULL;
        memset(memo, 0, size * sizeof *memo);
        for (unsigned i = 0; i < s->memo_size; ++i)
            for (Memo *m = s->memo[i], *next; m; m = next) {
                next = m->next;
                m->next = memo[m->hash % size];
                memo[m->hash % size] = m;
            }
        s->memo = memo;
        s->memo_size = size;
    }
#else
    if (!s->memo && !(s->memo = take(&s->arena, 1, sizeof *s->memo))) return NULL;
    if (!s->memo_size) {
        *s->memo = NULL;
        s->memo_size = 1;
    }
#endif
    Memo **chain = s->memo + hash % s->memo_size;
    for (;;) {
        const Program *other = NULL;
        for (Memo *m = *chain; m; m = m->next) {
            if (m->hash != hash || m->program.object.id != dict.id || m->program.pattern != pattern ||
                m->program.resources.raw.data != res.raw.data)
                continue;
            if (s->depth + m->program.nested >= MAX_CALLS) continue;  // here not all that is in it can be there
            if (alike(&m->program, &m->initial, initial)) return &m->program;
            other = &m->program;
        }
        if (!other || !initial->unit) break;
        s->rescaled += 64 + other->draws;
        if (s->rescaled <= RESCALED) break;
        initial->unit = 0;  // from now on they are all the same
    }
    if (++s->nodes > MAX_DRAWS) return NULL;
    Memo *m = take(&s->arena, 1, sizeof *m);
    if (!m) return NULL;
    *m = (Memo){.next = *chain, .outer = s->running, .hash = hash, .initial = *initial};
    *chain = s->running = m;
    ++s->memo_count;
    m->program.object = dict;
    m->program.resources = res;
    m->program.pattern = pattern;
    return &m->program;
}

// What is seen of a program that is switched off, that lies in itself or too deep in
// others: every viewer stops somewhere.
static Program *nothing(Scene *s, bool pattern)
{
    Program **p = s->empty + pattern;
    if (!*p && (*p = take(&s->arena, 1, sizeof **p)))
        **p = (Program){.box = {0, 0, 1, 1},
                        .matrix = IDENTITY,
                        .complete = true,
                        .pattern = pattern,
                        .group = !pattern,
                        .dx = 1,
                        .dy = 1};
    return *p;
}

// A program is used in another one, with this matrix.
static Program *nest(Program *outer, Program *p, Matrix m)
{
    if (!p || !p->first) return p;
    if (outer->nested <= p->nested) outer->nested = p->nested + 1;
    double width = p->thinnest * longest(m);
    if (p->thinnest && (!outer->thinnest || width < outer->thinnest)) outer->thinnest = fmax(width, 1e-300);
    return p;
}

// A Type 3 glyph that is more than one filled outline is a small program. It
// starts from the default state with the colors of the text, and d1 at its
// start leaves it with the color for fills alone.
static Program *glyph_program(Parser *parent, Obj dict, Matrix placed)
{
    Scene *s = parent->scene;
    const State *g = &parent->g;
    Obj res = font_resources(g->font);
    if (missing(res)) res = parent->resources;
    if ((res.kind && res.kind != DICT) || g->fill.pattern || g->stroke.pattern) return NULL;
    if (s->depth + 1 >= MAX_CALLS) return nothing(s, false);
    State initial = defaults();
    initial.fill.color = g->fill.color;
    initial.stroke.color = g->stroke.color;
    initial.fill_space = initial.stroke_space = RGB;
    initial.lent = lend(parent, true);
    if (inherited(parent)) {
        initial.fill.alpha = initial.stroke.alpha = g->fill.alpha;
        initial.fill.mode = initial.stroke.mode = g->fill.mode;
    }
    initial.unit = s->depth < FINE_DEPTH ? g->unit * longest(placed) : 0;
    bool cycle = false;
    Program *p = recall(s, dict, res, &initial, false, &cycle);
    if (!p || p->complete) return nest(parent->program, p, placed);
    // The box in the font and in d1 does not clip. A hundred em is plenty.
    Matrix m = p->matrix = font_space(g->font);
    double far = 100 / fmax(fmax(fabs(m.a), fabs(m.b)), fmax(fabs(m.c), fabs(m.d)));
    p->box = (Box){-far, -far, far, far};
    p->glyph = true;
    initial.unit *= longest(m);
    ++s->depth;
    bool valid = matrix_ok(m) && parse(s, p, initial, dict);
    --s->depth;
    return valid ? nest(parent->program, p, placed) : NULL;
}

// How far a pen reaches from the line, in half widths: beyond one at square
// caps and at miters. A flattened curve turns between two of its pieces by no
// more than the legs of its control polygon do together.
static double pen_reach(Path path, Pen pen)
{
    double reach = pen.cap == 2 ? 1.4143 : 1, turn = 0;
    if (pen.join) return reach;
    Point last = {0}, first = {0};
    for (int i = 0; i <= path.n; ++i) {
        bool end = i == path.n || path.v[i].verb == MOVE;
        Point d = first;  // a closed path goes on with its first leg
        if (!end) {
            const Vertex *v = path.v + i;
            d = (Point){v->p.x - v[-1].p.x, v->p.y - v[-1].p.y};
            if (v->verb == CONTROL && v[-1].verb != CONTROL) turn = 0;
        }
        double length = hypot(d.x, d.y), size = hypot(last.x, last.y);
        if (length > 0 && size > 0) {
            double angle = atan2(fabs(last.x * d.y - last.y * d.x), last.x * d.x + last.y * d.y);
            bool inner = !end && path.v[i - 1].verb == CONTROL;
            turn = inner ? turn + angle : angle;
            double miter = turn < 3.14159 ? 1 / cos(.5 * turn) : INFINITY;
            // What is beyond the limit is cut off, but a curve can turn less than that.
            if (miter > pen.miter) miter = inner ? pen.miter : 1;
            reach = fmax(reach, miter);
            if (!inner) turn = 0;
        }
        if (end) {
            last = first = (Point){0};
            turn = 0;
            continue;
        }
        if (!(length > 0)) continue;
        if (!size) first = d;
        last = d;
    }
    return reach;
}

// The box of a mark in the space of its program, everything if it ends nowhere by itself.
static Box mark_box(const Draw *d)
{
    if (d->kind == FORM && d->child) return mapped_box(concat(d->ctm, d->child->matrix), d->child->box);
    if (d->kind == IMAGE) return mapped_box(d->ctm, (Box){0, 0, 1, 1});
    if (d->kind != FILL && (d->kind != STROKE || !(d->pen.width > 0)))
        return (Box){-INFINITY, -INFINITY, INFINITY, INFINITY};
    Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int i = 0; i < d->path.n; ++i) {
        Point q = map(d->ctm, d->path.v[i].p.x, d->path.v[i].p.y);
        b = (Box){fmin(b.x0, q.x), fmin(b.y0, q.y), fmax(b.x1, q.x), fmax(b.y1, q.y)};
    }
    if (d->kind == STROKE && d->path.n) {
        double r = .5 * (1 + 1e-9) * d->pen.width * pen_reach(d->path, d->pen);
        double x = r * hypot(d->ctm.a, d->ctm.c), y = r * hypot(d->ctm.b, d->ctm.d);
        b = (Box){b.x0 - x, b.y0 - y, b.x1 + x, b.y1 + y};
    }
    return b;
}

// Do all marks of a program lie within its box? Then the box clips nothing.
static bool inside_box(const Program *p)
{
    for (const Draw *d = p->first; d; d = d->next)
        if (!contains(p->box, mark_box(d))) return false;
    return true;
}

// The part of the box of a program that its marks can reach.
static Box extent(const Program *p, int *left)
{
    enum { CLIPS = 16 };
    Box all = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (const Draw *d = p->first; d; d = d->next) {
        if (--*left < 0) return p->box;
        Box b = d->kind == FORM && d->child ? mapped_box(concat(d->ctm, d->child->matrix), extent(d->child, left))
                                            : mark_box(d);
        b = intersect(b, p->box);
        const Clip *c = d->clip;
        for (int n = 0; c && n < CLIPS; ++n, c = c->parent) {
            Box cut = {INFINITY, INFINITY, -INFINITY, -INFINITY};
            for (int i = 0; i < c->path.n; ++i) {
                Point q = map(c->ctm, c->path.v[i].p.x, c->path.v[i].p.y);
                cut = hull(cut, (Box){q.x, q.y, q.x, q.y});
            }
            b = intersect(b, cut);
        }
        if (nonempty(b)) all = hull(all, b);
    }
    return all;
}

// The box of a cell can be many steps wide although there is little in it. All
// copies that reach a place are painted there, so it is made as small as possible.
static void tighten(Program *p)
{
    int left = 65536;
    if (p->box.x1 - p->box.x0 <= p->dx * (1 + 1e-6) && p->box.y1 - p->box.y0 <= p->dy * (1 + 1e-6)) return;
    Box b = extent(p, &left);
    if (nonempty(b)) p->box = b;
}

// Whether the copies of a cell, each cut to its box, leave no place of the plane in
// another colour than that of the last mark. Maps and charts fill areas of one
// colour like this, as the last in a row of hatches.
static bool solid_cell(const Program *p)
{
    double x = 1e-5 * p->dx, y = 1e-5 * p->dy;
    Box b = p->box;
    if (p->group || b.x1 - b.x0 < p->dx - x || b.y1 - b.y0 < p->dy - y) return false;
    bool solid = false;
    for (const Draw *d = p->first; d; d = d->next) {
        Color c = d->ink.color, last = p->last->ink.color;
        Box a;
        if ((d->kind != FILL && d->kind != STROKE) || d->clip || !plain(d->ink)) return false;
        if (d->kind == FILL && axial(d->ctm) && path_box(d->path, &a)) {
            a = mapped_box(d->ctm, a);
            solid |= contains((Box){a.x0 - x, a.y0 - y, a.x1 + x, a.y1 + y}, b);
        }
        solid &= c.r == last.r && c.g == last.g && c.b == last.b;
    }
    return solid;
}

// Whether a picture brings its own soft mask.
static bool masked(File *file, Obj image)
{ return !missing(get(file, image, "SMask")) || get(file, image, "SMaskInData").num > 0; }

static bool vast(File *file, Obj image)
{
    enum { VAST = 8192 };
    return get(file, image, "Width").num >= VAST && get(file, image, "Height").num >= VAST;
}

// Marks that hide all there is beneath them look the same in a knockout group as in
// any other. Those that let something through may only cover what the group is drawn on.
static bool hiding(File *file, const Program *p, int depth, int *left)
{
    if (!p || depth > 8) return false;
    for (const Draw *d = p->first; d; d = d->next) {
        Ink ink = d->ink;
        if (--*left < 0 || ink.alpha != 1 || ink.mode != NORMAL || ink.mask ||
            (d->kind == FORM && d->stroke_alpha != 1) ||
            (d->kind == IMAGE && !d->samples && masked(file, d->resource)) ||
            (d->child && !hiding(file, d->child, depth + 1, left)) ||
            (ink.pattern && !ink.pattern->shading.kind && !hiding(file, ink.pattern, depth + 1, left)))
            return false;
    }
    return true;
}

// The numbers of a matrix or box can be objects of their own. Most viewers take
// one that is missing, or none at all, for zero.
static bool figures(File *f, Obj v, double *out, int n)
{
    if (v.kind != ARRAY) return false;
    Lexer s = elements(v);
    for (int i = 0; i < n; ++i) {
        v = resolve(f, object(&s));
        out[i] = v.kind == NUMBER ? v.num : 0;
    }
    return true;
}

// The matrix and the box of a form or pattern. False if it has no box.
static bool frame(File *file, Obj dict, Matrix *m, Box *box)
{
    enum { WIDE = 1000000 };
    double v[6];
    *m = figures(file, get(file, dict, "Matrix"), v, 6) ? (Matrix){v[0], v[1], v[2], v[3], v[4], v[5]} : IDENTITY;
    bool given = figures(file, get(file, dict, "BBox"), v, 4);
    *box = given ? (Box){fmin(v[0], v[2]), fmin(v[1], v[3]), fmax(v[0], v[2]), fmax(v[1], v[3])}
                 : (Box){-WIDE, -WIDE, WIDE, WIDE};
    return given;
}

// A pattern lies in the space of the text that chose it (ISO 32000-1, 8.7.3.1), also where a form paints with it.
static bool stay(Parser *p, Ink *ink, Moved *last, Matrix place)
{
    const Matrix none = IDENTITY;
    Matrix back;
    if (!ink->pattern) return true;
    if (p->scene->depth + 1 + ink->pattern->nested >= MAX_CALLS) {
        ink->pattern = nothing(p->scene, true);
        return ink->pattern != NULL;
    }
    if (!memcmp(&place, &none, sizeof none) || !invert(place, &back)) return true;
    if (last->of != ink->pattern || memcmp(&last->place, &place, sizeof place)) {
        Program *own = take(&p->scene->arena, 1, sizeof *own);
        if (!own) return false;
        *own = *ink->pattern;
        own->matrix = concat(back, own->matrix);
        own->thinnest *= longest(back);
        *last = (Moved){ink->pattern, place, own};
    }
    ink->pattern = last->is;
    return true;
}

static Program *read_subprogram(Parser *parent, Obj dict, const Ink *color, bool mask);

// The program of a form, of a pattern in this ink, or of a soft mask.
static Program *subprogram(Parser *parent, Obj dict, const Ink *color, bool mask)
{
    Program *p = read_subprogram(parent, dict, color, mask);
    return nest(parent->program, p, color ? IDENTITY : parent->g.ctm);
}

static Program *read_subprogram(Parser *parent, Obj dict, const Ink *color, bool mask)
{
    bool pattern = color != NULL, visible = false;
    Scene *s = parent->scene;
    File *file = s->file;
    if (dict.kind != DICT || !dict.id || !shown(s, dict, &visible)) return NULL;
    if (s->depth + 1 >= MAX_CALLS) return nothing(s, pattern);
    if (!visible) return pattern || mask ? NULL : nothing(s, false);
    Obj group = get(file, dict, "Group");
    if (!name(get(file, group, "S"), "Transparency")) group = (Obj){0};
    State initial = (pattern || mask) ? defaults() : parent->g;
    if (pattern && get(file, dict, "PaintType").num == 2) {
        if (color->color.r >= 0) {
            Program *stencil = subprogram(parent, dict, &(Ink){.color = {-1, -1, -1}}, false);
            Program *dyed = repeat_ink(s, &parent->palette, stencil, color->color, MAX_DRAWS);
            if (dyed) return dyed;
        }
        initial.fill.color = initial.stroke.color = color->color;
        initial.fill_space = initial.stroke_space = RGB;
    }
    if (initial.fill.pattern || initial.stroke.pattern) {
        Matrix m;
        Box box;
        frame(file, dict, &m, &box);
        m = concat(initial.ctm, m);
        if (!stay(parent, &initial.fill, parent->moved, m) || !stay(parent, &initial.stroke, parent->moved + 1, m))
            return NULL;
    }
    initial.ctm = pattern ? parent->base : IDENTITY;
    initial.clip = NULL;
    initial.lent = pattern || mask || !missing(group) ? 0 : lend(parent, false);
    // What a group is drawn with applies to it as a whole.
    if (!missing(group) || !inherited(parent)) {
        initial.fill.mode = initial.stroke.mode = NORMAL;
        initial.fill.alpha = initial.stroke.alpha = 1;
    }
    initial.fill.mask = initial.stroke.mask = NULL;
    initial.fill.mask_options = initial.stroke.mask_options = NULL;
    initial.fill.mask_ctm = initial.stroke.mask_ctm = (Matrix){0};
    if (s->depth >= FINE_DEPTH) initial.unit = 0;
    else initial.unit = pattern ? parent->g.unit : parent->g.unit * longest(parent->g.ctm);
    Obj res = get(file, dict, "Resources");
    if (res.kind != DICT) res = parent->resources;
    FormCache *entry = s->forms ? *s->forms : NULL;
    if (entry && !s->depth && !mask && !pattern && entry->program.object.id == dict.id &&
        entry->program.resources.raw.data == res.raw.data && alike(&entry->program, &entry->initial, &initial)) {
        return &entry->program;
    }
    bool cycle = false;
    Program *p = recall(s, dict, res, &initial, pattern, &cycle);
    // A form that draws itself stops there. The others do the same.
    if (!p && cycle && !pattern && !mask) return nothing(s, false);
    if (!p || p->complete) return p;
    if (!frame(file, dict, &p->matrix, &p->box) && pattern) return NULL;
    if (pattern) p->matrix = concat(parent->base, p->matrix);
    initial.ctm = IDENTITY;
    if (!nonempty(p->box) || !matrix_ok(p->matrix)) {
        // An empty box clips everything. Nothing of such a form is seen, and
        // whatever it leaves unfinished ends with it.
        p->complete = !pattern && !mask;
        return p->complete ? p : NULL;
    }
    if (pattern) {
        Obj dx = get(file, dict, "XStep"), dy = get(file, dict, "YStep");
        double paint = get(file, dict, "PaintType").num;
        if (get(file, dict, "PatternType").num != 1 || (paint != 1 && paint != 2) || dx.kind != NUMBER ||
            dy.kind != NUMBER || !dx.num || !dy.num)
            return NULL;
        p->dx = fabs(dx.num);
        p->dy = fabs(dy.num);
    }
    bool valid = true;
    if (!missing(group)) {
        // Colours blend in RGB, the space of the picture, also in a page or a
        // group that names another one, as in most viewers.
        p->group = true;
        p->isolated = word(get(file, group, "I"), "true");
        p->knockout = word(get(file, group, "K"), "true");
        if (p->knockout && (mask || pattern)) valid = false;
    }
    initial.unit *= longest(p->matrix);
    // Cells of less than two pixels are seen as a tint, which wider lines would
    // make darker. Here all lines count as too fine to be seen.
    if (pattern && fmin(p->dx, p->dy) * initial.unit < 2) initial.unit *= 1e-9;
    ++s->depth;
    valid = valid && parse(s, p, initial, dict);
    --s->depth;
    int left = 65536;
    if (!valid) return NULL;
    p->knockout = p->knockout && !hiding(file, p, 0, &left);
    p->inside = !pattern && !mask && inside_box(p);
    if (pattern) tighten(p);
    p->solid = pattern && solid_cell(p);
    return mask ? p : remember_form(s, initial, p);
}

// The marks of the page can be painted before the end is read. Those of a form or
// of a pattern stay, since it can be used again.
static inline Arena *marks(const Parser *p) { return page_text(p) ? &p->scene->marks : &p->scene->arena; }

static bool boxed(Parser *p, const Clip *clip)
{
    if (!clip) return true;
    if (clip == p->seen_clip) return p->boxed;
    Box b;
    int left = 128;
    p->boxed = true;
    for (const Clip *c = clip; c && p->boxed; c = c->parent)
        p->boxed = --left > 0 && axial(c->ctm) && path_box(c->path, &b);
    p->seen_clip = clip;
    return p->boxed;
}

static bool fence_polygon(Fence *f, const Clip *c)
{
    enum { MOST = 16 };
    Point v[MOST];
    int n = 0;
    if (c->path.n < 3 || c->path.n > MOST || c->path.v[0].verb != MOVE) return false;
    for (int i = 0; i < c->path.n; ++i) {
        if (i && c->path.v[i].verb != LINE && c->path.v[i].verb != CLOSE) return false;
        Point q = map(c->ctm, c->path.v[i].p.x, c->path.v[i].p.y);
        if (!n || ((q.x != v[n - 1].x || q.y != v[n - 1].y) && (q.x != v[0].x || q.y != v[0].y))) v[n++] = q;
    }
    // With more corners it can go around its inside twice, and then that is outside.
    if (c->even && n > 4) return false;
    for (int i = 0; i < n; ++i) {
        Point a = v[i], b = v[(i + 1) % n];
        double dx = b.x - a.x, dy = b.y - a.y, size = hypot(dx, dy), low = 0, high = 0;
        if (f->n == 32 || !(size > 0) || !isfinite(size)) return false;
        for (int j = 0; j < n; ++j) {
            double off = ((v[j].y - a.y) * dx - (v[j].x - a.x) * dy) / size;
            low = fmin(low, off);
            high = fmax(high, off);
        }
        // All corners on one side of each side: then it is convex.
        double slack = 1e-6 * (high - low), sign = low < -slack ? -1 : 1;
        if (!(high - low > 0) || (low < -slack && high > slack)) return false;
        double *side = f->side[f->n++];
        side[0] = -sign * dy / size;
        side[1] = sign * dx / size;
        side[2] = sign * (a.x * dy - a.y * dx) / size + slack;
    }
    return n > 2;
}

// Where something can be seen at all: in the pixels of a page, or within the box of
// another program, whose place is not known yet.
static bool on_page(const Parser *p) { return p->program == &p->scene->page || p->program == &p->scene->notes; }

static Box visible(const Parser *p, const Clip *clip)
{
    if (clip) return clip->seen;
    return on_page(p) ? (Box){0, 0, p->scene->width, p->scene->height} : p->program->box;
}

// The box around a clip and what is seen through it, which are whole pixels if it is upright.
static bool clip_boxes(const Parser *p, Path path, Matrix ctm, Box *tight, Box *seen)
{
    const Matrix m = on_page(p) ? concat(p->scene->page.matrix, ctm) : ctm;
    Box b;
    const bool upright = matrix_ok(m) && axial(m) && path_box(path, &b);
    *tight = upright ? mapped_box(m, b) : outline_box(path, m);
    *seen = upright && on_page(p) ? touched(*tight) : *tight;
    return upright;
}

static Clip *new_clip(Parser *p, const Clip *around, Path path, Matrix ctm, bool even, bool shown)
{
    Clip *clip = take(marks(p), 1, sizeof *clip);
    if (!clip) return NULL;
    Box tight, seen;
    (void)clip_boxes(p, path, ctm, &tight, &seen);
    *clip = clip_within(around, path, ctm, even);
    clip->shown = shown;
    clip->seen = intersect(visible(p, around), seen);
    clip->tight = intersect(around ? around->tight : visible(p, NULL), tight);
    return clip;
}

// A side so close to the border of a pixel does not change its colour.
static Box shrunk(const Parser *p, Box b)
{
    const double w = b.x1 - b.x0, h = b.y1 - b.y0;
    const double x = on_page(p) ? fmin(1e-4, .1 * w) : 1e-12 * w, y = on_page(p) ? fmin(1e-4, .1 * h) : 1e-12 * h;
    return (Box){b.x0 + x, b.y0 + y, b.x1 - x, b.y1 - y};
}

// Whether a clip takes nothing from what can be seen. Where the pixels lie in a form is not known
// yet: there a slanted side could shade one that the box of the form shows whole, so that only an
// upright clip counts. A long stack has upright clips cut as exactly as others.
static bool cuts_nothing(const Parser *p, Path path, Matrix ctm, bool even)
{
    const Clip *c = p->g.clip;
    const Box all = visible(p, c), exact = c ? c->tight : all, inside = shrunk(p, all);
    Box tight, seen;
    const bool upright = clip_boxes(p, path, ctm, &tight, &seen);
    if (!nonempty(all) || !contains(seen, inside)) return false;
    if (upright) return contains(tight, shrunk(p, exact));
    return on_page(p) && surrounds(path, concat(p->scene->page.matrix, ctm), even, inside);
}

// Cut what follows. A clip that takes nothing is left out: without it more marks can be painted
// together. All points of an outline are looked at only here, once for each that is read.
static bool add_clip(Parser *p, Path path, Matrix ctm, bool even, bool shown)
{
    path = without_points(path);
    if (cuts_nothing(p, path, ctm, even)) return true;
    Clip *clip = new_clip(p, p->g.clip, path, ctm, even, shown || (p->g.clip && p->g.clip->shown));
    if (clip) p->g.clip = clip;
    return clip != NULL;
}

static bool outline(Arena *a, Box b, Path *path)
{
    Vertex *v = take(a, 5, sizeof *v);
    if (!v) return false;
    v[0] = (Vertex){{b.x0, b.y0}, MOVE};
    v[1] = (Vertex){{b.x1, b.y0}, LINE};
    v[2] = (Vertex){{b.x1, b.y1}, LINE};
    v[3] = (Vertex){{b.x0, b.y1}, LINE};
    v[4] = (Vertex){{b.x0, b.y0}, CLOSE};
    *path = (Path){v, 5};
    return true;
}

// Whether the text of a form is long, or that of one among its resources. One that every page of a
// document shows is short, see remember_form().
static bool extensive(File *file, Obj form, Obj around, int depth)
{
    enum { DEEP = 8, MANY = 256 };
    static char yes, no;
    if (get(file, form, "Length").num >= MIN_LONG) return true;
    const char *before = file_note(file, form, NULL);
    if (before || depth == DEEP) return before == &yes;
    file_note(file, form, &no);  // for one that contains itself
    Obj res = get(file, form, "Resources");
    if (res.kind != DICT) res = around;
    Lexer list = elements(get(file, res, "XObject"));
    for (int i = 0; i < MANY && token(&list).kind == NAME; ++i) {
        Obj v = resolve(file, object(&list));
        if (!name(get(file, v, "Subtype"), "Form") || !extensive(file, v, res, depth + 1)) continue;
        file_note(file, form, &yes);
        return true;
    }
    return false;
}

// Whether the text can name this object more than once: names that share a place in the table are
// taken for one. If the end is not at hand yet, or is far away, the answer is yes, too.
static bool comes_again(Parser *p, Obj key)
{
    enum { PLACES = 1 << 12, MOST = 4 << 20 };
    const size_t place = name_hash(key, 0) % PLACES;
    if (!p->names) {
        if (!p->ending || p->rest.len > MOST || !(p->names = mem_zero(PLACES, 1))) return true;
        p->names[place] = 1;
        Lexer s = lexer(p->rest);
        while (s.p < s.end && (s.p = memchr(s.p, '/', (size_t)(s.end - s.p)))) {
            const Byte *from = s.p++;
            while (s.p < s.end && !delim(*s.p)) ++s.p;
            const Obj next = {.raw = {from, (size_t)(s.p - from)}, .kind = NAME};
            Byte *times = p->names + name_hash(next, 0) % PLACES;
            if (*times < 2) ++*times;
        }
    }
    return p->names[place] > 1;
}

// Whether the marks of a group look the same without it. Those of a knockout group do if each hides
// what lies below it. Those of an isolated one if none is blended with that, or if an opaque rectangle
// covers all that is seen of it.
static bool changes_nothing(const Parser *p)
{
    const Matrix page = p->scene->page.matrix;
    const Clip *around = p->outer->g.clip;
    const Program own = {.first = p->below ? p->below->next : p->program->first};
    int left = INT_MAX;
    if (p->knockout && !hiding(p->scene->file, &own, 0, &left)) return false;
    for (const Draw *d = own.first; d && p->isolated; d = d->next) {
        const Program *child = d->child, *pattern = d->ink.pattern;
        if (d->ink.mode != NORMAL || (pattern && pattern->mingles) || (child && child->mingles && !child->isolated))
            return false;
        Box b;
        bool whole = d->kind == FILL && plain(d->ink) && axial(concat(page, d->ctm)) && path_box(d->path, &b) &&
                     contains(clip_area(concat(page, d->ctm), b), p->seen);
        const Clip *c = d->clip;
        for (; whole && c && c != around; c = c->parent)
            whole = axial(concat(page, c->ctm)) && path_box(c->path, &b) &&
                    contains(clip_area(concat(page, c->ctm), b), p->seen);
        if (whole && c == around) break;
    }
    return true;
}

// Reads the text of a form as a part of the one around it: 1 if that is done, -1 if it cannot be read,
// and 0 if it is a group for which it is not the same. Then its marks are gone again.
static int read_within(Parser *p, Obj form, bool lengthy)
{
    Scene *s = p->scene;
    Parser *outer = p->outer;
    const Painter painter = s->painter;
    const Program before = s->page;
    const int parts = s->parts;
    const bool special = p->isolated || p->knockout;
    int left = 256;
    if (special && !promised(s->file, p->resources, false, 0, &left)) s->painter.paint = NULL;
    Memo memo = {.outer = unfinished(s), .program = {.object = form}};
    s->running = &memo;
    p->palette = outer->palette;
    p->layered = outer->layered;
    p->letter_batches = outer->letter_batches;
    // The threads that prepare what comes next around it are needed here.
    bool reading = lengthy && pause_brief(file_pool(s->file));
    bool ok = read_text(p, form);
    if (reading) begin_brief(file_pool(s->file));
    outer->palette = p->palette;
    outer->layered = p->layered;
    outer->letter_batches = p->letter_batches;
    s->running = memo.outer;
    if (special) s->painter = painter;
    if (!ok || !special || changes_nothing(p)) return ok ? 1 : -1;
    if (s->parts != parts) {
        s->misled = true;
        return -1;
    }
    s->page = before;
    if (before.last) before.last->next = NULL;
    return 0;
}

// Reads a form as if its text stood here: 1 if that is done, 0 if the form has to be a mark of its
// own, -1 if it cannot be read. The marks of a plain form are marks like any other. Those of a group
// are painted one after the other as well (ISO 32000-1, 11.4), if it is drawn as it is, or on nothing,
// and changes_nothing(). So the page is painted like one without the form: with the others under the same
// clip, and if the text is long several marks at a time, and while the next ones are read. A form that
// is drawn many times is read once. An annotation has no name for its form.
static int read_here(Parser *outer, Obj form, const Obj *key)
{
    enum { MOST = 1024 };
    Scene *s = outer->scene;
    File *file = s->file;
    const State *g = &outer->g;
    if (s->closed || !page_text(outer) || !form.id || s->depth + 1 >= MAX_CALLS) return 0;
    if (s->opened && s->opened->before >= MOST && get(file, form, "Length").num < MIN_LONG) return 0;
    const bool lengthy = extensive(file, form, outer->resources, 0);
    if (!lengthy && key && comes_again(outer, *key)) return 0;
    const Obj own = get(file, form, "Group"), res = get(file, form, "Resources");
    const bool group = name(get(file, own, "S"), "Transparency"), isolated = group && word(get(file, own, "I"), "true"),
               knockout = group && word(get(file, own, "K"), "true"), first = !s->page.first && !s->parts && !s->dusty;
    if (g->fill.mask || (group && (g->fill.alpha != 1 || (g->fill.mode != NORMAL && !first)))) return 0;
    Matrix m;
    Box box;
    frame(file, form, &m, &box);
    State inner = *g;
    inner.ctm = concat(g->ctm, m);
    if (!nonempty(box) || !matrix_ok(m) || !matrix_ok(inner.ctm)) return 0;
    Path edge;
    if (!outline(marks(outer), box, &edge)) return -1;
    Box tight, seen;
    (void)clip_boxes(outer, edge, inner.ctm, &tight, &seen);
    seen = intersect(visible(outer, g->clip), seen);
    if (!nonempty(seen)) return 1;
    for (const Memo *memo = unfinished(s); memo; memo = memo->outer)
        if (memo->program.object.id == form.id) return 1;  // it stops there
    Opened *opened = s->opened;
    while (opened && opened->id != form.id) opened = opened->next;
    // One that is used again is kept, unless it is too long for that.
    if (opened && opened->text < MAX_KEPT) return 0;
    if (!opened) {
        if (!(opened = take(&s->arena, 1, sizeof *opened))) return -1;
        *opened = (Opened){s->opened, form.id, s->opened ? s->opened->before + 1 : 0, 0};
        s->opened = opened;
    }
    if (group) {
        inner.fill.alpha = inner.stroke.alpha = 1;
        inner.fill.mode = inner.stroke.mode = NORMAL;
    }
    // What an annotation blends is blended with the paper, too.
    const bool special = isolated || knockout || !key;
    if (special && s->dusty && !settle(outer)) return -1;
    const size_t decoded = s->decoded;
    ++s->depth;
    Parser *p = parser(s, outer->program, res.kind == DICT ? res : outer->resources, inner);
    int done = -1;
    if (p) {
        p->outer = outer;
        p->isolated = isolated || !key;
        p->knockout = knockout;
        p->below = s->page.last;
        p->seen = seen;
        p->base = inner.ctm;
        if (add_clip(p, edge, inner.ctm, false, false)) done = read_within(p, form, lengthy);
        parser_drop(p);
    }
    --s->depth;
    opened->text = s->decoded - decoded;
    return done;
}

// Programs often frame a mark, like a turned line of text, with a slanted box
// that it does not touch. Without this clip it can be painted with its
// neighbours. A mark reaches beyond its outline by `reach` in its own space.
static Clip *needed(Parser *p, Path path, Matrix m, double reach)
{
    enum { DEEP = 8 };
    Fence *f = &p->fence;
    Clip *clip = p->g.clip;
    if (clip != f->of) {
        if (boxed(p, clip)) return clip;
        const Clip *chain[DEEP];
        bool slanted[DEEP], ok = true;
        int n = 0, last = 0;
        *f = (Fence){.of = clip};
        for (const Clip *c = clip; c && ok; c = c->parent) {
            Box b;
            if (n == DEEP) {
                ok = false;
                break;
            }
            chain[n] = c;
            slanted[n] = !axial(c->ctm) || !path_box(c->path, &b);
            if (slanted[n]) {
                ok = fence_polygon(f, c);
                last = n;
            }
            ++n;
        }
        f->rest = ok ? (Clip *)(uintptr_t)chain[last]->parent : NULL;
        for (int i = last; ok && i--;)
            if (!slanted[i]) {
                const Clip *c = chain[i];
                Clip *own = new_clip(p, f->rest, c->path, c->ctm, c->even, c->shown);
                ok = own != NULL;
                if (ok) f->rest = own;
            }
        if (!ok) f->n = 0;
    }
    if (!f->n || !path.n) return clip;
    for (int i = 0; i < f->n; ++i) {
        const double *side = f->side[i];
        double a = side[0] * m.a + side[1] * m.b, b = side[0] * m.c + side[1] * m.d,
               c = side[0] * m.e + side[1] * m.f + side[2];
        double nearest = INFINITY;
        for (int j = 0; j < path.n; ++j) {
            double off = a * path.v[j].p.x + b * path.v[j].p.y;
            nearest = off < nearest ? off : nearest;
        }
        if (!(nearest + c >= reach * hypot(a, b))) return clip;
    }
    return f->rest;
}

static void hold(Parser *p, Path path, Matrix m, double reach)
{
    p->held = p->g.clip;
    if (p->g.clip) p->g.clip = needed(p, path, m, reach);
}

static void let_go(Parser *p)
{
    p->g.clip = p->held;
    p->held = NULL;
}

// The tiny marks that were painted while they were read go onto the picture.
static bool settle(Parser *p)
{
    Scene *s = p->scene;
    s->dusty = false;
    p->tiny = 0;
    return s->painter.settle(s->painter.page, s);
}

static Draw *emit_into(Parser *p, Program *program, DrawKind kind)
{
    Scene *s = p->scene;
    // Text that is painted and is a clip then has the same edges twice, and its
    // colour shines through what lies in the clip. fallback.c draws that finer.
    if (++s->nodes > MAX_DRAWS || (p->g.clip && p->g.clip->shown)) return NULL;
    if (s->dusty && page_text(p) && !settle(p)) return NULL;
    Draw *op = take(marks(p), 1, sizeof *op);
    if (!op) return NULL;
    if (!p->g.clip) p->layered = false;
    *op = (Draw){.kind = kind,
                 .ctm = p->g.ctm,
                 .clip = p->g.clip,
                 .stroke_alpha = p->g.stroke.alpha,
                 .ink = kind == STROKE ? p->g.stroke : p->g.fill,
                 .pen = p->g.pen};
    if (kind == STROKE && op->pen.width > 0 && p->g.unit > 0) {
        double width = op->pen.width * longest(op->ctm);
        Program *own = p->program;
        if (!own->thinnest || width < own->thinnest) own->thinnest = fmax(width, 1e-300);
    }
    if (kind == FORM || kind == SHADING) op->ink.pattern = NULL;
    const Program *pattern = nest(program, op->ink.pattern, IDENTITY);  // it may come from outside
    if (kind == SHADING || kind == IMAGE || op->ink.mask || (pattern && (pattern->shading.kind || pattern->rich)))
        program->rich = true;
    if (op->ink.mode != NORMAL) program->blends = p->program->blends = true;
    if (op->ink.mode != NORMAL || (pattern && pattern->mingles)) program->mingles = p->program->mingles = true;
    if (program->last) program->last->next = op;
    else program->first = op;
    program->last = op;
    return op;
}

static Draw *emit(Parser *p, DrawKind kind) { return emit_into(p, p->program, kind); }

// Give a fine stroke a pen that leaves a trace. How wide that is depends on the
// length of each part of the path. Unlike ones go into strokes of their own.
static bool show_line(Parser *p, Program *target, Draw *op)
{
    enum { STEPS = 16 };
    const double scale = longest(op->ctm) * p->g.unit, width = op->pen.width;
    if (!fine_lines(op->path, width, scale)) return true;
    for (Path all = op->path;;) {
        Vertex *some = NULL;
        int like = 0, step = 0;
        for (bool sort = false;; sort = true) {
            int rest = like, n = 0;
            for (int i = 0, next; i < all.n; i = next) {
                for (next = i + 1; next < all.n && all.v[next].verb != MOVE; ++next) {}
                const double length = scale * path_extent((Path){all.v + i, next - i});
                const int here = (int)(fmin(1, length / THINNEST) * STEPS);
                if (!i) step = here;
                if (sort) memcpy(some + (here == step ? n : rest), all.v + i, (size_t)(next - i) * sizeof *some);
                *(here == step ? &n : &rest) += next - i;
            }
            like = n;
            if (sort || like == all.n) break;
            if (!(some = take(marks(p), all.n, sizeof *some))) return false;
        }
        op->pen.width = visible_width(width, scale, step * THINNEST / STEPS);
        if (!some) return true;
        op->path = (Path){some, like};
        Draw *more = emit_into(p, target, STROKE);
        if (!more) return false;
        *more = *op;
        more->next = NULL;
        all = more->path = (Path){some + like, all.n - like};
        op = more;
    }
}

static bool emit_points(Parser *p, PointRun *run, bool stroke)
{
    enum { FEW = 1 << 16 };  // that follow each other
    Scene *s = p->scene;
    const Draw *last = p->program->last;
    if (last != p->loose) p->loosened = 0;
    const int n = points_joined(run, p->g.pen.width) ? 0 : points_count(run, FEW - p->loosened);
    const bool fits = points_fit(run, concat(p->program->matrix, p->g.ctm), p->g.pen);
    if (!n && !fits && page_text(p) && !p->partial && !p->chunk) {
        s->oversized = true;
        return false;
    }
    if (!n || (fits && last && last->kind == POINTS)) {
        Draw *d = emit(p, stroke ? STROKE : FILL);
        if (!d) return false;
        d->kind = POINTS;
        p->program->rich = true;
        d->points = run;
        return true;
    }
    while (run) {
        Draw *d = emit(p, stroke ? STROKE : FILL);
        if (!d || !points_next(marks(p), &run, &d->path, &d->pen, &d->ink.color) ||
            (stroke && !show_line(p, p->program, d)))
            return false;
        p->loose = p->program->last;
    }
    p->loosened += n;
    return true;
}

// The marks of this form have taken over what it is drawn with.
static void as_it_is(Draw *form)
{
    form->ink.mode = NORMAL;
    form->ink.alpha = form->stroke_alpha = 1;
}

// What matters of the marks in a form for the program that draws it.
static void take_in(Program *p, const Draw *form)
{
    const Program *child = form->child;
    if (child->rich || form->ink.alpha != 1 || form->stroke_alpha != 1) p->rich = true;
    // What an isolated group blends stays within it.
    if (child->blends && !child->isolated) p->blends = true;
    if (child->mingles && !child->isolated) p->mingles = true;
    if (child->lending && !child->group) p->lending = true;
}

// A page asks for the same few resources again and again, and each time their
// dictionary would have to be read from its beginning.
enum { FOUND = 64 };
typedef struct Found {
    const Byte *place;
    const char *kind;
    size_t len;
    Byte key[64];
    Obj value;
} Found;
static Obj named(Scene *s, Obj res, const char *kind, Obj key)
{
    if (!s->found) {
        s->found = take(&s->arena, FOUND, sizeof *s->found);
        if (s->found) memset(s->found, 0, FOUND * sizeof *s->found);
    }
    if (!s->found || res.kind != DICT || key.kind != NAME || key.raw.len > sizeof s->found->key)
        return resource(s->file, res, kind, key);
    unsigned h = (unsigned char)*kind;
    for (size_t i = 0; i < key.raw.len; ++i) h = 31 * h + key.raw.data[i];
    Found *f = s->found + (h ^ h >> 6) % FOUND;
    if (f->place != res.raw.data || f->kind != kind || f->len != key.raw.len || memcmp(f->key, key.raw.data, f->len)) {
        *f = (Found){
            .place = res.raw.data, .kind = kind, .len = key.raw.len, .value = resource(s->file, res, kind, key)};
        memcpy(f->key, key.raw.data, f->len);
    }
    return f->value;
}

// Every viewer goes on behind a name that means nothing. Some of them look for
// it in the page and in the forms around as well, and a form there that draws
// nothing is the only thing on which they cannot differ.
static bool absent(Parser *p, const char *kind, Obj key)
{
    Scene *s = p->scene;
    if (key.kind != NAME) return false;
    s->forms = NULL;  // another page can have the name
    for (int i = 0; i <= s->depth; ++i) {
        Obj v = named(s, *s->open[i], kind, key);
        if (missing(v)) continue;
        if (strcmp(kind, "XObject") || name(field(v, "Subtype"), "Image")) return false;
        Program *form = subprogram(p, v, NULL, false);
        if (!form || form->first) return false;
    }
    return true;
}

// A stencil of a few samples in the cell of a pattern, as the hatches of maps
// are, covers an area like any other: rectangles in the unit square. A pattern
// of such areas needs no copy of the picture for each cell.
static bool stencil_area(Scene *s, Obj picture, Path *area)
{
    enum { SIDE = 64 };
    size_t w, h;
    if (!natural(get(s->file, picture, "Width"), SIDE, &w) || !natural(get(s->file, picture, "Height"), SIDE, &h))
        return false;
    DecodedImage img = {0};
    DecodedMask none = {0};
    Builder b = {0};
    bool ok = load_decoded_image(s->file, picture, &img, &none) && img.stencil && img.bits;
    Byte on[SIDE + 1][SIDE + 2] = {{0}};
    for (size_t y = 0; ok && y < h; ++y)
        for (size_t x = 0; x < w; ++x)
            on[y][x + 1] = img.two[img.bits[y * img.stride + x / 8] >> (7 - x % 8) & 1][3] != 0;
    for (size_t y = 0; ok && y < h; ++y)
        for (size_t x = 1, end; ok && x <= w; x = end) {
            // A run of samples and the same run in the rows below it.
            size_t rows = 1;
            for (end = x + 1; on[y][x] && on[y][end]; ++end) {}
            if (!on[y][x]) continue;
            if (y && !memcmp(on[y - 1] + x - 1, on[y] + x - 1, end - x + 2)) continue;
            while (!memcmp(on[y + rows] + x - 1, on[y] + x - 1, end - x + 2)) ++rows;
            ok = rectangle(&b, (double)(x - 1) / (double)w, 1 - (double)(y + rows) / (double)h,
                           (double)(end - x) / (double)w, (double)rows / (double)h);
        }
    ok = ok && b.n && freeze(&b, &s->arena, area);
    clear_path(&b);
    decoded_image_free(&img);
    decoded_mask_free(&none);
    return ok;
}

// The two parts of one path-painting operator form a knockout group.
// Each mark keeps its own ink, clip and transform. The group invocation
// is neutral so neither the soft mask nor the opacity is applied twice.
static Program *paired_group(Parser *p)
{
    if (p->g.fill.pattern || p->g.stroke.pattern) return NULL;
    Program *group = take(marks(p), 1, sizeof *group);
    Draw *call = emit(p, FORM);
    if (!call || !group) return NULL;
    // Normal source-over can be isolated without changing the result.
    // Other blend modes must see the actual backdrop under the pair.
    bool isolate = p->g.fill.mode == NORMAL && p->g.stroke.mode == NORMAL;
    *group = (Program){.box = p->program->box,
                       .matrix = IDENTITY,
                       .complete = true,
                       .group = true,
                       .knockout = true,
                       .isolated = isolate};
    if (!p->program->nested) p->program->nested = 1;
    *call = (Draw){.kind = FORM, .ctm = IDENTITY, .child = group, .ink = {.alpha = 1}, .stroke_alpha = 1};
    return group;
}

// A miter computed from flattened chords is poorly conditioned at an
// acute reversal. When its tip reaches beyond a cubic's control handle,
// a small tangent error can move a visible translucent spike many pixels.
// Leave such joins to the fallback until strokes use endpoint tangents.
static bool long_curve_miter(Path path, Pen pen)
{
    if (pen.join || pen.dash || !pen.width || pen.miter <= 4) return false;
    for (int i = 1; i + 1 < path.n; ++i) {
        const Vertex *p = path.v + i;
        if (p->verb != CURVE || p[1].verb != CONTROL) continue;
        double x = p->p.x - p[-1].p.x, y = p->p.y - p[-1].p.y;
        double u = p[1].p.x - p->p.x, v = p[1].p.y - p->p.y;
        double a = x * x + y * y, b = u * u + v * v, dot = x * u + y * v;
        if (dot >= 0 || !a || !b) continue;
        double d = 1 + dot / (sqrt(a) * sqrt(b));
        if (d * pen.miter * pen.miter >= 2 && d * 16 < 2 && pen.width * pen.width > 2 * d * fmin(a, b)) return true;
    }
    return false;
}

static int paint_now(Parser *p);

// Whether marks can be painted before all of the page is read.
static bool in_parts(const Scene *s) { return s->painter.paint && (!s->waits || s->decoded > LONG_TEXT); }

static bool in_window(Parser *p)
{
    const Scene *s = p->scene;
    if (p->g.clip != p->box_of || !p->windowed) {
        Draw none = {.clip = p->g.clip};
        Placed at = {.draw = &none, .base = s->page.matrix, .bounds = {0, 0, s->width, s->height}};
        p->box_of = p->g.clip;
        p->windowed = 1 + rectangular_clip(&at, &p->box);
    }
    return p->windowed > 1;
}

// A page with very many tiny marks in a row has the next ones painted while it
// is read. They leave nothing behind, neither here nor in a list. Since this way
// knows no less than an eighth of a pixel, there have to be far more in a form,
// which is mostly a figure with fine lines. First the question whether these marks
// may go that way: 1 if so, -1 after an error.
static int tiny_run(Parser *p, const Ink *ink, int count)
{
    enum { ENOUGH = 512, VERY_MANY = 1 << 17 };
    Scene *s = p->scene;
    if (ink->mode != NORMAL || ink->mask || ink->pattern || !(ink->alpha > 0)) return 0;
    for (const Parser *q = p; q && ink->alpha != 1; q = q->outer)
        if (q->knockout) return 0;
    if (!in_window(p)) return 0;
    if (s->dusty) return 1;
    if (!count) {
        p->tiny = 0;
        return 0;
    }
    s->tiny += count;
    if ((p->tiny += count) < ENOUGH || (p->outer && s->tiny < VERY_MANY)) return 0;
    if (!s->dust && !(s->dust = dust_new(s->width, s->height))) {
        s->painter.paint = NULL;
        return 0;
    }
    return paint_now(p);
}

static bool tiny_page(const Parser *p, Path path)
{
    const Scene *s = p->scene;
    return in_parts(s) && page_text(p) && !s->flowing && !p->hidden && path.n;
}

// A compound of small overlapping boxes can contain slivers or
// cutouts thinner than the sampling grid. Keep the contours together
// so the ordinary painter resolves their winding before averaging.
static bool crossed_boxes(Path path)
{
    Box boxes[16];
    int count = 0;
    bool overlap = false;
    for (int i = 0, end; i < path.n; i = end) {
        for (end = i + 1; end < path.n && path.v[end].verb != MOVE; ++end) {}
        Box b;
        if (count == 16 || !path_box((Path){path.v + i, end - i}, &b)) return false;
        for (int j = 0; j < count && !overlap; ++j) overlap = nonempty(intersect(boxes[j], b));
        boxes[count++] = b;
    }
    return overlap;
}

static int tiny(Parser *p, Path path, bool even, int *way)
{
    enum { FEW = 64 };
    Scene *s = p->scene;
    if (!tiny_page(p, path)) return 0;
    Matrix m = concat(s->page.matrix, p->g.ctm);
    int count = 1;
    if (!s->dusty) {
        // Long paths of tiny marks count for as many.
        const Vertex *v = path.v;
        int n = path.n < FEW ? path.n : FEW;
        for (int i = 1, from = 0; i <= n && count; ++i)
            if (i == n || v[i].verb == MOVE) {
                if (i == n && n < path.n) break;
                if (!dust_tiny((Path){v + from, i - from}, m)) count = 0;
                else if (i < n) ++count;
                from = i;
            }
        if (n < path.n) count = count < 2 ? 0 : (int)((double)count / n * path.n);
    }
    if (!way && count && (path.n > FEW ? dust_dense(path, m) : path.n >= 8 && axial(m) && crossed_boxes(path))) {
        p->tiny = 0;
        return 0;
    }
    int done = tiny_run(p, &p->g.fill, count);
    if (done <= 0) return done;
    done = dust_fill(s->dust, path, m, p->box, p->g.fill.color, p->g.fill.alpha, even, way);
    if (done > 0) s->dusty = true;
    else p->tiny = 0;
    return done;
}

// The same for the pieces of a thin line.
static int tiny_stroke(Parser *p, Path path)
{
    Scene *s = p->scene;
    if (!tiny_page(p, path) || p->g.stroke.alpha != 1) return 0;
    Matrix m = concat(s->page.matrix, p->g.ctm);
    int count = dust_ribbon(path, m, &p->g.pen), done = count ? tiny_run(p, &p->g.stroke, count) : 0;
    if (!count) p->tiny = 0;
    if (done <= 0) return done;
    done = dust_stroke(s->dust, path, m, p->box, &p->g.pen, p->g.stroke.color);
    s->dusty = true;
    s->misled |= done < 0;
    return done;
}

// Whether the path under construction will be filled, by what follows in the
// text: 1 if so, 0 if not, and -1 if its end is not there yet.
static int filled(Lexer s)
{
    typedef Byte Row __attribute__((vector_size(32)));
    const Byte *p = s.p;
    for (; s.end - p >= 32; p += 32) {
        Row v;
        memcpy(&v, p, 32);
        Row other = (Row)(v > '9') & (Row)(v != 'l') & (Row)(v != 'm') & (Row)(v != 'h') & (Row)(v != 'r') &
                    (Row)(v != 'e') & (Row)(v != 'c') & (Row)(v != 'v') & (Row)(v != 'y');
        uint64_t any[4];
        memcpy(any, &other, 32);
        if (any[0] | any[1] | any[2] | any[3]) break;
    }
    for (; p < s.end; ++p)
        if (*p > '9' && !strchr("lmhrecvy", *p)) return (*p == 'f' || *p == 'F') && (p + 1 == s.end || white(p[1]));
    return -1;
}

// The first marks of a very long path need not wait for the last. If there is
// more text to come, take it that this will be a fill like most such paths. In
// the rare other case the page is read again with all paths whole.
static int spill(Parser *p, Lexer text)
{
    enum { SHORT = 1 << 25 };
    Scene *s = p->scene;
    Builder *b = &p->path;
    if (p->parted == STAYS || s->painter.whole || s->flowing) return 0;
    int n = b->v[b->n - 1].verb == CLOSE ? b->n : b->first;
    // Once its first marks are painted that is settled.
    int fill = p->parted == PARTS ? 1 : p->pending_clip || p->text ? 0 : filled(text);
    if (fill < 0) fill = p->partial;
    // What the other painters can hold and should have.
    if (fill && !p->parted && !p->partial && text.end - text.p < SHORT &&
        dust_dense((Path){b->v, n}, concat(p->program->matrix, p->g.ctm)))
        fill = 0;
    if (!p->parted) p->way = 0;
    int done = fill && n ? tiny(p, (Path){b->v, n}, false, &p->way) : 0;
    if (done > 0) {
        p->parted = PARTS;
        b->n -= n;
        memmove(b->v, b->v + n, (size_t)b->n * sizeof *b->v);
        b->first = 0;
        return 1;
    }
    // What has been painted cannot be taken back.
    s->misled |= p->parted == PARTS;
    if (done < 0 || p->parted == PARTS) return -1;
    p->parted = STAYS;
    return 0;
}

static bool finish_path(Parser *p, bool fill, bool even, bool stroke)
{
    Path path;
    bool begun = p->parted == PARTS;
    p->parted = WHOLE;
    if (begun) {
        // Its first marks are on the picture.
        bool ok = fill && !even && !stroke && !p->pending_clip &&
                  (!p->path.n || tiny(p, view_path(&p->path), false, &p->way) > 0);
        p->path.n = 0;
        p->scene->misled |= !ok;
        return ok;
    }
    if (fill && !stroke && !p->pending_clip) {
        int done = tiny(p, view_path(&p->path), even, NULL);
        if (done) {
            p->path.n = 0;
            return done > 0;
        }
    }
    if (stroke && !fill && !p->pending_clip) {
        int done = tiny_stroke(p, view_path(&p->path));
        if (done) {
            p->path.n = 0;
            return done > 0;
        }
    }
    if (!freeze(&p->path, marks(p), &path)) return false;
    p->path.n = 0;
    // Without opacity there is nothing to see, but for a knockout group.
    if (!p->program->knockout && !p->g.fill.alpha) fill = false;
    if (!p->program->knockout && !p->g.stroke.alpha) stroke = false;
    if (!p->hidden && path.n) {
        bool dim = p->g.stroke.alpha != 1 || p->g.lent;
        // Pattern strokes use stroke_outline, which now preserves the
        // endpoint tangents of undashed cubics through flatten_pen.
        if (stroke && !p->g.stroke.pattern && (dim || !page_text(p)) && long_curve_miter(path, p->g.pen)) {
            if (dim) return false;
            p->program->lending = true;
        }
        Program *target = p->program;
        int pair = fill && stroke ? paired(target, &p->g) : 0;
        if (pair || (fill && stroke && target->knockout)) {
            target = pair < 0 ? NULL : paired_group(p);
            if (!target) return false;
        }
        if (fill) {
            Draw *op = emit_into(p, target, FILL);
            if (!op) return false;
            op->path = path;
            op->even = even;
        }
        if (stroke) {
            Draw *op = emit_into(p, target, STROKE);
            if (!op) return false;
            op->path = path;
            if (!show_line(p, target, op)) return false;
        }
    }
    if (p->pending_clip) {
        const Draw *last = p->program->last;
        if (last && last->clip == p->g.clip && !boxed(p, p->g.clip)) p->layered = true;
        if (!path.n || !add_clip(p, path, p->g.ctm, p->pending_clip == 2, false)) return false;
        p->pending_clip = 0;
    }
    return true;
}

static bool finish(Parser *p, bool fill, bool even, bool stroke)
{
    double reach = 0;
    if (stroke) {
        Matrix m = p->scene->page.matrix;
        double pixel = 1 / fmax(1e-30, fmin(hypot(m.a, m.b), hypot(m.c, m.d)));
        reach = .5 *
                fmax(p->g.pen.width * (p->path.n > 2 && !p->g.pen.join ? fmax(1.5, p->g.pen.miter) : 1.5), 2 * pixel);
    }
    hold(p, view_path(&p->path), p->g.ctm, reach);
    bool clips = p->pending_clip, ok = finish_path(p, fill, even, stroke);
    if (clips) p->held = p->g.clip;
    let_go(p);
    return ok;
}

// The font size, horizontal scale and text matrix place the outline.
// The current user-space pen is independent of all three. Transform
// the glyph into user space first, leaving the graphics CTM on the draw.
static bool stroke_glyph(Parser *p, Program *target, Path path, Matrix text)
{
    if (!matrix_ok(text) || !determinant(text)) return false;
    Vertex *v = take(marks(p), path.n, sizeof *v);
    if (!v) return false;
    for (int i = 0; i < path.n; ++i) {
        Point q = path.v[i].p;
        q = map(text, q.x, q.y);
        if (!(fabs(q.x) < 1e40 && fabs(q.y) < 1e40)) return false;
        v[i] = (Vertex){q, path.v[i].verb};
    }
    Draw *op = emit_into(p, target, STROKE);
    if (!op) return false;
    op->path = (Path){v, path.n};
    return show_line(p, target, op);
}

// Glyphs in one pattern are a single shape. Where they overlap, the nonzero rule
// covers what one after the other would cover if all of them wind the same way.
static bool show_joined(Parser *p)
{
    if (!p->joined.n) return true;
    bool stroke = (p->g.text_mode & 3) == 1;
    Draw *op = ++p->patterned <= MAX_PATTERNED ? emit(p, stroke ? STROKE : FILL) : NULL;
    if (!op || !freeze(&p->joined, marks(p), &op->path)) return false;
    p->joined.n = 0;
    if (stroke) return show_line(p, p->program, op);
    op->ctm = IDENTITY;
    return true;
}

static bool join_glyph(Parser *p, Path path, Matrix m)
{
    double area = 0;
    for (int i = 0, first = 0; i < path.n; ++i) {
        if (path.v[i].verb == MOVE) first = i;
        Point a = path.v[i].p, b = path.v[i + 1 < path.n && path.v[i + 1].verb != MOVE ? i + 1 : first].p;
        area += a.x * b.y - a.y * b.x;
    }
    bool reversed = area * (m.a * m.d - m.b * m.c) < 0;
    if (reversed != p->reversed && !show_joined(p)) return false;
    p->reversed = reversed;
    for (int i = 0; i < path.n; ++i) {
        Point q = map(m, path.v[i].p.x, path.v[i].p.y);
        if (!vertex(&p->joined, path.v[i].verb, q.x, q.y)) return false;
    }
    return p->joined.n < (1 << 20);
}

// Go on with the letters before, if nothing else was drawn in between.
static bool write_letter(Parser *p, const Stamp *stamp, Matrix m)
{
    enum { TOGETHER = 64 };
    Draw *op = p->program->last;
    const Ink *ink = &p->g.fill;
    const Hand *h = p->hand;
    if (!h || h->m.a != m.a || h->m.b != m.b || h->m.c != m.c || h->m.d != m.d || h->alpha != ink->alpha ||
        memcmp(&h->color, &ink->color, sizeof h->color)) {
        Hand *own = take(marks(p), 1, sizeof *own);
        if (!own) return false;
        *own = (Hand){{m.a, m.b, m.c, m.d, 0, 0}, ink->color, ink->alpha};
        p->hand = own;
    }
    if (!op || op != p->line || op->clip != p->g.clip || p->letters == TOGETHER) {
        op = p->line = emit_into(p, p->program, LETTERS);
        if (!op) return false;
        op->ctm = IDENTITY;
        op->ink.alpha = 1;
        op->pen = (Pen){0};
        p->letters = 0;
        p->tail = NULL;
    }
    if (!p->tail || p->tail->n == (int)(sizeof p->tail->v / sizeof *p->tail->v)) {
        Letters *more = take(marks(p), 1, sizeof *more);
        if (!more) return false;
        more->next = NULL;
        more->n = 0;
        if (p->tail) p->tail->next = more;
        else op->letters = more;
        p->tail = more;
    }
    p->tail->v[p->tail->n++] = (Written){stamp, p->hand, {m.e, m.f}};
    ++p->letters;
    return true;
}

// A small glyph can occur in Tj, TJ or a simple or composite font.
// Pack its decoded outline after ordinary positioning and text state
// changes. Only adjacent opaque fills can share an ordered layer.
static bool letter(Parser *p, Program *target, Path path, const Stamp *stamp, Matrix m, bool simple)
{
    Scene *s = p->scene;
    Matrix device = concat(target->matrix, m);
    Draw *prev = target->last;
    bool small = simple && target == &s->page && plain(p->g.fill) && !s->plain_paths && !s->flowing &&
                 fabs(device.a) + fabs(device.c) <= 1 && fabs(device.b) + fabs(device.d) <= 1;
    if (!small || !prev || prev != p->last_letter || prev->clip != p->g.clip) p->short_run = 0;
    if (small && p->short_run >= 64) {
        if (++s->nodes > MAX_DRAWS) return false;
        return batch_letter(s, prev->batch, path, device, p->g.fill.color);
    }
    const Ink *ink = &p->g.fill;
    bool packed = stamp && !small && !s->plain_paths && target == p->program && !target->pattern && !target->glyph &&
                  !target->knockout && ink->mode == NORMAL && !ink->mask && !ink->pattern;
    if (packed && boxed(p, p->g.clip)) return write_letter(p, stamp, m);
    Draw *op = emit_into(p, target, FILL);
    if (!op) return false;
    if (packed && target == &s->page) op->stamp = stamp;
    op->path = path;
    op->ctm = m;
    if (!small) return true;
    if (!p->short_run) p->first_letter = op;
    p->last_letter = op;
    // Keep a short run in the display list. Bound all sparse maps
    // and the number of tables, including runs under different clips.
    if (++p->short_run < 64) return true;
    Box bounds = {0, 0, s->width, s->height};
    Placed candidate = {.draw = op, .base = target->matrix, .bounds = bounds};
    if (!rectangular_clip(&candidate, &bounds) || p->letter_batches >= 32 ||
        (size_t)s->width * s->height * (1 + p->letter_batches) > (1u << 22)) {
        p->short_run = 0;
        return true;
    }
    ++p->letter_batches;
    s->packed = true;
    Batch *run = take(&s->arena, 1, sizeof *run);
    if (!run) return false;
    *run = (Batch){0};
    for (Draw *v = p->first_letter; v; v = v->next)
        if (!batch_letter(s, run, v->path, concat(target->matrix, v->ctm), v->ink.color)) return false;
    // Keep the entire run under its original clip, applied once.
    Draw *first = p->first_letter;
    first->ctm = IDENTITY;
    first->kind = BATCH;
    first->batch = run;
    first->next = NULL;
    first->path = (Path){0};
    p->last_letter = target->last = first;
    return true;
}

static bool show(Parser *p, Obj str)
{
    if (!p->g.font || !unquote(str, &p->string, 1u << 20)) return false;
    unsigned mode = p->g.text_mode & 3;
    bool clip = p->g.text_mode >= 4;
    if (font_procedural(p->g.font)) {
        // The procedure chooses how it paints (ISO 32000-1, 9.3.6). It is never
        // part of a clip.
        mode = p->g.text_mode == 3 ? 3 : 0;
        clip = false;
    }
    if (clip && !p->text) return false;
    bool fill = mode == 0 || mode == 2, stroke = mode == 1 || mode == 2;
    double size = p->g.font_size;
    bool vertical = font_vertical(p->g.font);
    for (size_t i = 0; i < p->string.len;) {
        Glyph glyph;
        size_t first = i;
        if (!font_glyph(p->g.font, bytes(&p->string), &i, &glyph)) return false;
        if (!p->hidden && (clip || mode != 3)) {
            Matrix text = concat(p->text_m, (Matrix){size * p->g.hscale, 0, 0, size, 0, p->g.rise});
            if (vertical) text = concat(text, (Matrix){1, 0, 0, 1, -glyph.origin.x, -glyph.origin.y});
            Matrix m = concat(p->g.ctm, text);
            if (!matrix_ok(m)) return false;
            if (glyph.procedure.kind) {
                Program *child = glyph_program(p, glyph.procedure, m);
                Draw *op = child && child->first ? emit(p, FORM) : NULL;
                if (!child || (child->first && !op)) return false;
                if (op) {
                    op->resource = glyph.procedure;
                    op->child = child;
                    op->ctm = m;
                    op->stroke_alpha = p->g.fill.alpha;
                    if (inherited(p)) as_it_is(op);
                    take_in(p->program, op);
                }
            }
            if (glyph.path.n && !p->g.text_mode && !p->g.clip && mark_pattern_glyph(p->scene, p->program, p->g.fill)) {
                if (!letter(p, p->program, glyph.path, NULL, m, false)) return false;
                p->program->last->pattern_glyph = p->scene->packed = true;
            } else if (glyph.path.n && fill && !stroke && p->g.fill.pattern && p->g.fill.alpha == 1) {
                if (!join_glyph(p, glyph.path, m)) return false;
            } else if (glyph.path.n && mode == 1 && p->g.stroke.pattern && p->g.stroke.alpha == 1 &&
                       p->g.stroke.mode == NORMAL && !p->g.stroke.mask && determinant(text) > 0 && matrix_ok(text) &&
                       p->g.pen.width > 0) {
                // Stroke the run in user space, leaving the pen under the current CTM.
                if (!join_glyph(p, glyph.path, text)) return false;
            } else if (glyph.path.n && mode != 3) {
                if (((fill && p->g.fill.pattern) || (stroke && p->g.stroke.pattern)) && ++p->patterned > MAX_PATTERNED)
                    return false;
                Program *target = p->program;
                int pair = fill && stroke ? paired(target, &p->g) : 0;
                if (pair || (fill && stroke && target->knockout)) {
                    target = pair < 0 ? NULL : paired_group(p);
                    if (!target) return false;
                }
                if (!stroke) hold(p, glyph.path, m, 0);
                bool ok = (!fill || letter(p, target, glyph.path, stroke ? NULL : glyph.stamp, m,
                                           !stroke && !clip && !glyph.procedure.kind)) &&
                          (!stroke || stroke_glyph(p, target, glyph.path, text));
                if (!stroke) let_go(p);
                if (!ok) return false;
            }
            if (clip) {
                p->clipping_text = true;
                // MuPDF gives up a page on which the mask or a pattern of such a text changes the matrix.
                p->shown |= mode != 3 && !p->g.fill.mask && !p->g.fill.pattern && !p->g.stroke.pattern;
                for (int j = 0; j < glyph.path.n; ++j) {
                    Vertex v = glyph.path.v[j];
                    Point q = map(m, v.p.x, v.p.y);
                    if (!vertex(&p->glyphs, v.verb, q.x, q.y)) return false;
                }
            }
        }
        double way = glyph.absent ? 0 : size * (vertical ? glyph.down : glyph.advance) + p->g.char_space;
        if (i == first + 1 && p->string.data[first] == ' ') way += p->g.word_space;
        p->text_m =
            concat(p->text_m, vertical ? (Matrix){1, 0, 0, 1, 0, way} : (Matrix){1, 0, 0, 1, way * p->g.hscale, 0});
    }
    return true;
}

// Both graphics-state dictionaries and operators set the same pen.
// Check the value before converting a cap or join to an integer.
static bool pen_number(Pen *pen, int op, double value)
{
    switch (op) {
    case 'w':
        if (!(value >= 0 && value < 1e30)) return false;
        pen->width = value;
        break;
    case 'M':
        if (!(value >= 1 && value < 1e6)) return false;
        pen->miter = value;
        break;
    case 'J':
    case 'j':
        if (!(value >= 0 && value <= 2 && value == floor(value))) return false;
        if (op == 'J') pen->cap = (int)value;
        else pen->join = (int)value;
        break;
    default: return false;
    }
    return true;
}

static bool set_dash(Parser *p, Obj a, double phase, bool indirect)
{
    if (a.kind != ARRAY || !(fabs(phase) < 1e30)) return false;
    double lens[256], period = 0, on = 0;
    int n = 0;
    Lexer q = elements(a);
    for (;;) {
        Obj v = indirect ? resolve(p->scene->file, object(&q)) : token(&q);
        if (v.kind == END) break;
        if (v.kind != NUMBER || n == 256 || v.num < 0 || v.num > 1e30) return false;
        lens[n] = v.num;
        if (!(n & 1)) on += v.num;
        period += v.num;
        ++n;
    }
    if (!n) {
        p->g.pen.dash = NULL;
        return true;
    }
    if (period < 1e-30) return false;
    Dash *d = take(&p->scene->arena, 1, sizeof *d + (size_t)n * sizeof(double));
    if (!d) return false;
    d->n = n;
    d->duty = n % 2 ? 0.5 : on / period;
    d->period = n % 2 ? 2 * period : period;
    d->phase = fmod(phase, d->period);
    if (d->phase < 0 && (d->phase += d->period) >= d->period) d->phase = 0;
    memcpy(d->lengths, lens, (size_t)n * sizeof(double));
    p->g.pen.dash = d;
    return true;
}

// Convert process ink at color selection, once per operator.
static bool cmyk_color(Parser *p, const Obj *a, int n, Color *color)
{
    static const Obj black[4] = {{.kind = NUMBER}, {.kind = NUMBER}, {.kind = NUMBER}, {.kind = NUMBER, .num = 1}};
    double v[4], rgb[3];
    if (!a) a = black;
    else if (n != 4) return false;
    for (int i = 0; i < 4; ++i) {
        if (a[i].kind != NUMBER) return false;
        v[i] = fmin(1, fmax(0, a[i].num));
    }
    if (p->odd & ODD_CMYK) return color_convert(p->stand[2], a, 4, color);
    press_color(press_open(p->scene->file, (Obj){0}), v, rgb);
    *color = (Color){rgb[0], rgb[1], rgb[2]};
    return true;
}

// Whether the resources give a space of the device, or the one below a space,
// a meaning that is not the usual one. Pictures and shadings do not know the
// resources of their page.
static bool replaced(Parser *p, Obj space)
{
    File *f = p->scene->file;
    if (name(space, "DeviceCMYK")) return p->odd & ODD_CMYK;
    for (int i = 0; i < 6; ++i) {
        if (name(space, "DeviceGray")) return p->odd & ODD_GRAY;
        if (name(space, "DeviceRGB")) return p->odd & ODD_RGB;
        if (name(space, "DeviceCMYK")) return false;
        if (space.kind != ARRAY) return !space.kind && p->odd;
        Obj type = resolve(f, item(space, 0));
        int base = name(type, "Indexed") || name(type, "Pattern")      ? 1
                   : name(type, "Separation") || name(type, "DeviceN") ? 2
                                                                       : 0;
        if (!base && item(space, 1).kind) return false;
        space = resolve(f, item(space, base));
    }
    return true;
}

static bool set_space(Parser *p, Obj space, bool stroke)
{
    if (space.kind != NAME) return false;
    Space kind;
    ColorModel *model = NULL;
    if (!name(space, "DeviceGray") && !name(space, "DeviceRGB") && !name(space, "DeviceCMYK") &&
        !name(space, "Pattern"))
        space = named(p->scene, p->resources, "ColorSpace", space);
    // An array with nothing but a name, or but another array, stands for it.
    for (int i = 0; i < 4 && space.kind == ARRAY && !item(space, 1).kind; ++i)
        space = resolve(p->scene->file, item(space, 0));
    if (space.kind == ARRAY && replaced(p, space)) return false;
    if (name(space, "DeviceGray")) kind = GRAY;
    else if (name(space, "DeviceRGB")) kind = RGB;
    else if (name(space, "DeviceCMYK")) kind = CMYK;
    else if (name(space, "Pattern")) kind = PATTERN;
    else if (space.kind == ARRAY && name(item(space, 0), "Pattern")) {
        Obj base = resolve(p->scene->file, item(space, 1));
        if (name(base, "DeviceRGB")) kind = PAT_RGB;
        else if (name(base, "DeviceGray")) kind = PAT_GRAY;
        else if (name(base, "DeviceCMYK")) kind = PAT_CMYK;
        else {
            kind = PAT_MODEL;
            model = color_model(p->scene, base);
            if (!model) return false;
        }
    } else {
        kind = MODEL;
        model = color_model(p->scene, space);
        if (!model) return false;
    }
    if (stroke) {
        p->g.stroke_space = kind;
        p->g.stroke_model = model;
    } else {
        p->g.fill_space = kind;
        p->g.fill_model = model;
    }
    Ink *ink = stroke ? &p->g.stroke : &p->g.fill;
    ink->pattern = NULL;
    ink->color = (Color){0};
    if (kind == CMYK) return cmyk_color(p, NULL, 0, &ink->color);
    if (kind == GRAY && p->odd & ODD_GRAY) model = p->stand[0];
    if (kind == RGB && p->odd & ODD_RGB) model = p->stand[1];
    if (model) return color_convert(model, NULL, 0, &ink->color);
    return true;
}

static bool graphics(Parser *p, Obj d);

// A shading as a pattern can bring its own graphics state. Mostly it repeats
// what holds in any case.
static bool usual_state(Parser *p, Obj d)
{
    State kept = p->g;
    bool sets_state = p->program->sets_state;
    p->g = defaults();
    bool ok = graphics(p, d) && p->g.fill.alpha == 1 && p->g.fill.mode == NORMAL && !p->g.fill.mask;
    p->g = kept;
    p->program->sets_state = sets_state;
    return ok;
}

static bool set_color(Parser *p, Obj *a, int n, bool stroke)
{
    Space space = stroke ? p->g.stroke_space : p->g.fill_space;
    Ink *ink = stroke ? &p->g.stroke : &p->g.fill;
    if (space == MODEL) {
        ink->pattern = NULL;
        return color_convert(stroke ? p->g.stroke_model : p->g.fill_model, a, n, &ink->color);
    }
    ColorModel *model = stroke ? p->g.stroke_model : p->g.fill_model;
    if (space != PAT_MODEL) {
        if (stroke) p->g.stroke_model = NULL;
        else p->g.fill_model = NULL;
    }
    if (space == CMYK) {
        ink->pattern = NULL;
        return cmyk_color(p, a, n, &ink->color);
    }
    if (space >= PATTERN && space < MODEL) {
        if (n < 1 || a[n - 1].kind != NAME) return false;
        int components = n - 1;
        Obj pat = named(p->scene, p->resources, "Pattern", a[components]);
        File *file = p->scene->file;
        bool colorless = get(file, pat, "PatternType").num == 1 && get(file, pat, "PaintType").num == 2;
        // The color in front of a pattern is for one that has none itself.
        if (colorless && space == PATTERN) return false;
        if (colorless && space == PAT_MODEL && !color_convert(model, a, components, &ink->color)) return false;
        if (colorless && space == PAT_CMYK && !cmyk_color(p, a, components, &ink->color)) return false;
        if (colorless && (space == PAT_RGB || space == PAT_GRAY)) {
            double c[3];
            if (components != (space == PAT_RGB ? 3 : 1)) return false;
            for (int i = 0; i < components; ++i) {
                if (a[i].kind != NUMBER) return false;
                c[i] = fmin(1, fmax(0, a[i].num));
            }
            ink->color = components == 1 ? (Color){c[0], c[0], c[0]} : (Color){c[0], c[1], c[2]};
        }
        if (get(file, pat, "PatternType").num == 2) {
            Obj state = get(file, pat, "ExtGState");
            if ((!missing(state) && !usual_state(p, state)) || field(pat, "OC").kind || ++p->scene->nodes > MAX_DRAWS)
                return false;
            Program *g = take(&p->scene->arena, 1, sizeof *g);
            if (!g) return false;
            *g = (Program){.object = pat, .pattern = true, .complete = true, .shading = get(file, pat, "Shading")};
            if (g->shading.kind != DICT || !read_matrix(get(file, pat, "Matrix"), &g->matrix) ||
                replaced(p, get(file, g->shading, "ColorSpace")))
                return false;
            g->matrix = concat(p->base, g->matrix);
            ink->pattern = g;
            return true;
        }
        ink->pattern = subprogram(p, pat, ink, false);
        if (!ink->pattern) return false;
        if (ink->pattern->solid) {
            ink->color = ink->pattern->last->ink.color;
            ink->pattern = NULL;
        }
        return true;
    }
    if ((space == GRAY && p->odd & ODD_GRAY) || (space == RGB && p->odd & ODD_RGB)) {
        int parts = space == RGB ? 3 : 1;
        ink->pattern = NULL;
        return n >= parts && color_convert(p->stand[parts / 2], a, parts, &ink->color);
    }
    // Without numbers some keep the color and some take zeros for them.
    if (!n) return !ink->pattern && !ink->color.r && !ink->color.g && !ink->color.b;
    // The library and others take the first numbers if there are too many.
    if (n < (space == GRAY ? 1 : 3)) return false;
    n = space == GRAY ? 1 : 3;
    double c[3];
    for (int i = 0; i < n; ++i) {
        if (a[i].kind != NUMBER) return false;
        c[i] = fmin(1, fmax(0, a[i].num));
    }
    ink->color = n == 1 ? (Color){c[0], c[0], c[0]} : (Color){c[0], c[1], c[2]};
    ink->pattern = NULL;
    return true;
}

static bool known_mode(Obj v, Blend *mode)
{
    if (name(v, "Normal") || name(v, "Compatible")) *mode = NORMAL;
    else if (name(v, "Multiply")) *mode = MULTIPLY;
    else if (name(v, "Screen")) *mode = SCREEN;
    else if (name(v, "Difference")) *mode = DIFFERENCE;
    else if (name(v, "Luminosity")) *mode = LUMINOSITY;
    else if (name(v, "Hue")) *mode = HUE;
    else if (name(v, "Saturation")) *mode = SATURATION;
    else if (name(v, "Color")) *mode = COLOR;
    else if (name(v, "Darken")) *mode = DARKEN;
    else if (name(v, "Lighten")) *mode = LIGHTEN;
    else if (name(v, "Overlay")) *mode = OVERLAY;
    else if (name(v, "HardLight")) *mode = HARD_LIGHT;
    else if (name(v, "SoftLight")) *mode = SOFT_LIGHT;
    else if (name(v, "Exclusion")) *mode = EXCLUSION;
    else if (name(v, "ColorDodge")) *mode = DODGE;
    else if (name(v, "ColorBurn")) *mode = BURN;
    else return false;
    return true;
}

// Legacy BM arrays list alternatives in preference order. The first
// recognized name wins. A broken reference cannot be skipped safely.
static bool blend_mode(File *f, Obj value, Blend *mode)
{
    if (value.kind == NAME) return known_mode(value, mode);
    if (value.kind != ARRAY) return false;
    Lexer s = elements(value);
    for (int i = 0; i < MAX_OPERANDS; ++i) {
        Obj v = resolve(f, object(&s));
        if (v.kind != NAME) return false;
        if (known_mode(v, mode)) return true;
    }
    return false;
}

// Keys that begin with four characters and a colon or an underscore belong to
// a vendor (ISO 32000-1, annex E). Everybody else passes over them.
static bool vendor(Obj key)
{
    const Byte *c = key.raw.data;
    if (key.raw.len < 7) return false;
    for (int i = 1; i <= 4; ++i)
        if (!((c[i] >= 'A' && c[i] <= 'Z') || (c[i] >= '0' && c[i] <= '9'))) return false;
    return c[5] == ':' || c[5] == '_' ||
           (key.raw.len > 8 && c[5] == '#' && c[6] == '3' && (c[7] == 'A' || c[7] == 'a'));
}

// A transfer function, or one for each ink, that leaves the colours alone.
static bool usual_transfer(File *f, Obj v)
{
    if (v.kind != ARRAY) return name(v, "Identity") || name(v, "Default");
    Lexer s = elements(v);
    int n = 0;
    for (Obj part; (part = object(&s)).kind; ++n) {
        part = resolve(f, part);
        if (n == 4 || !(name(part, "Identity") || name(part, "Default"))) return false;
    }
    return n > 0;
}

static bool graphics(Parser *p, Obj d)
{
    p->program->sets_state = true;
    if (d.kind != DICT) return false;
    File *f = p->scene->file;
    Lexer s = elements(d);
    for (;;) {
        Obj k = token(&s);
        if (k.kind == END) return true;
        Obj v = resolve(f, object(&s));
        if (k.kind != NAME || v.kind <= INVALID) return false;
        if (name(k, "Type") || name(k, "OPM") || name(k, "RI") || word(v, "null") || vendor(k)) continue;
        // Overprint concerns printing inks and has no effect on RGB. Stroke
        // adjustment moves a line by less than a pixel, which our coverage
        // does not need. Whether glyphs that overlap count as one (TK) is left to
        // their order. Shape and opacity (AIS) only differ under a knockout group.
        if (word(v, "true") || word(v, "false")) {
            if (name(k, "OP") || name(k, "op") || name(k, "SA")) continue;
            if (name(k, "AIS") && (!p->program->knockout || word(v, "false"))) continue;
            if (name(k, "TK")) continue;
        }
        // The screen renderer uses its own curve and shading accuracy.
        // Accept valid quality hints and explicit device defaults only.
        if ((name(k, "FL") || name(k, "SM")) && v.kind == NUMBER && v.num >= 0 && v.num <= (name(k, "FL") ? 100 : 1))
            continue;
        if (name(k, "Name") && v.kind == NAME) continue;
        // Halftones and black generation belong to a printer too.
        if (name(k, "HT") || name(k, "HT2") || name(k, "HTP") || name(k, "BG") || name(k, "BG2") || name(k, "UCR") ||
            name(k, "UCR2"))
            continue;
        if ((name(k, "TR") || name(k, "TR2")) && usual_transfer(f, v)) continue;
        if (name(k, "Font")) {
            Obj size = resolve(f, item(v, 1));
            if (v.kind != ARRAY || size.kind != NUMBER || fabs(size.num) > 1e30) return false;
            p->g.font_size = size.num;
            p->g.font = font_find(p->scene->fonts, f, resolve(f, item(v, 0)));
            continue;
        }
        if (name(k, "ca") || name(k, "CA")) {
            if (v.kind != NUMBER || v.num < 0 || v.num > 1) return false;
            if (name(k, "ca")) p->g.fill.alpha = v.num;
            else p->g.stroke.alpha = v.num;
        } else if (name(k, "BM")) {
            Blend mode;
            if (!blend_mode(f, v, &mode)) return false;
            p->g.fill.mode = p->g.stroke.mode = mode;
        } else if (name(k, "SMask")) {
            Program *mask = NULL;
            Obj *options = NULL;
            if (!name(v, "None")) {
                Obj method = get(f, v, "S");
                bool alpha = name(method, "Alpha");
                if (!alpha && !name(method, "Luminosity")) return false;
                if (alpha || field(v, "TR").kind || field(v, "BC").kind) {
                    options = take(&p->scene->arena, 1, sizeof *options);
                    if (!options) return false;
                    *options = v;
                }
                mask = subprogram(p, get(f, v, "G"), NULL, true);
                if (!mask || !mask->group || mask->knockout) return false;
            }
            p->g.fill.mask = p->g.stroke.mask = mask;
            p->g.fill.mask_options = p->g.stroke.mask_options = options;
            p->g.fill.mask_ctm = p->g.stroke.mask_ctm = p->g.ctm;
        } else if (name(k, "D")) {
            if (v.kind != ARRAY) return false;
            Lexer pair = elements(v);
            Obj dash = resolve(f, object(&pair));
            Obj phase = resolve(f, object(&pair));
            if (phase.kind != NUMBER || token(&pair).kind != END || !set_dash(p, dash, phase.num, true)) return false;
        } else {
            int op = name(k, "LW") ? 'w' : name(k, "LC") ? 'J' : name(k, "LJ") ? 'j' : name(k, "ML") ? 'M' : 0;
            if (v.kind != NUMBER || !pen_number(&p->g.pen, op, v.num)) return false;
        }
    }
}

// Optional content (ISO 32000-1, 8.11): all groups and those that the default
// configuration switches on and off, in order.
typedef struct Layers {
    int *id[3], count[3];
    bool off;  // are those that it does not name
} Layers;

static int by_id(const void *a, const void *b)
{
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

static Layers *layers(Scene *s, Obj all, Obj conf)
{
    if (s->layers) return s->layers;
    Layers *l = take(&s->arena, 1, sizeof *l);
    if (!l) return NULL;
    *l = (Layers){.off = name(get(s->file, conf, "BaseState"), "OFF")};
    for (int k = 0; k < 3; ++k) {
        Obj list = k ? get(s->file, conf, k == 1 ? "ON" : "OFF") : get(s->file, all, "OCGs");
        if (list.kind != ARRAY) continue;
        // A reference takes five bytes and a space.
        l->id[k] = take(&s->arena, list.raw.len / 6 + 1, sizeof **l->id);
        if (!l->id[k]) return NULL;
        Lexer it = elements(list);
        for (Obj v; (v = object(&it)).kind;)
            if (v.kind == REF) l->id[k][l->count[k]++] = v.id;
        qsort(l->id[k], (size_t)l->count[k], sizeof **l->id, by_id);
    }
    return s->layers = l;
}

static bool listed(const Layers *l, int list, int id)
{ return l->count[list] && bsearch(&id, l->id[list], (size_t)l->count[list], sizeof id, by_id); }

// A group that is not in the list of all groups hides nothing. Most viewers
// need the consent of both the configuration and the group's own state for
// viewing, and none takes notice of an /Intent.
static bool layer_on(const Layers *l, File *f, Obj group)
{
    if (!group.id || !listed(l, 0, group.id)) return true;
    if (listed(l, 2, group.id) || (l->off && !listed(l, 1, group.id))) return false;
    return !name(get(f, get(f, get(f, group, "Usage"), "View"), "ViewState"), "OFF");
}

// A visibility expression: 0 if it hides, 1 if it does not, and -1 if it is none.
static int expression(const Layers *l, File *f, Obj v, int depth, size_t *left)
{
    if (depth > 32 || v.raw.len >= *left) return *left = 0, -1;
    *left -= v.raw.len + 1;
    if (v.kind == DICT) return layer_on(l, f, v);
    if (v.kind != ARRAY) return -1;
    Lexer it = elements(v);
    Obj op = token(&it);
    bool every = name(op, "And"), negate = name(op, "Not");
    if (!every && !negate && !name(op, "Or")) return -1;
    int result = every, count = 0;
    for (Obj part; (part = object(&it)).kind;) {
        part = resolve_within(f, part, left);
        if (missing(part)) continue;
        int value = expression(l, f, part, depth + 1, left);
        if (value < 0) return -1;
        result = every ? result && value : result || value;
        ++count;
    }
    return !negate ? result : count == 1 ? !result : -1;
}

// Whether a group, or a rule about several of them, lets its marks be seen.
// What is wrong in it hides nothing, as in most viewers.
static bool optional(Scene *s, Obj d, bool *visible)
{
    // It is the same on every page, and a page can ask a million times.
    static char seen, hidden;
    File *f = s->file;
    const char *before = file_note(f, d, NULL);
    *visible = before != &hidden;
    if (before) return true;
    Obj all = get(f, catalog(f), "OCProperties"), conf = get(f, all, "D"), type = get(f, d, "Type");
    if (all.kind != DICT || conf.kind != DICT || d.kind != DICT) return true;
    Layers *l = layers(s, all, conf);
    if (!l) return false;
    if (name(type, "OCG")) *visible = layer_on(l, f, d);
    else if (name(type, "OCMD")) {
        Obj rule = get(f, d, "VE"), policy = get(f, d, "P"), list = get(f, d, "OCGs");
        bool every = name(policy, "AllOn") || name(policy, "AllOff"), result = every;
        bool off = name(policy, "AnyOff") || name(policy, "AllOff");
        if (rule.kind == ARRAY) {
            size_t left = 1u << 20;
            *visible = expression(l, f, rule, 0, &left);
            if (!left) return false;
        } else if (list.kind == DICT) *visible = layer_on(l, f, list);
        else if (list.kind == ARRAY) {
            Lexer it = elements(list);
            int count = 0;
            for (Obj group; (group = object(&it)).kind;) {
                group = resolve(f, group);
                if (missing(group)) continue;
                if (++count > 1024) return false;
                bool fits = layer_on(l, f, group) != off;
                result = every ? result && fits : result || fits;
            }
            *visible = !count || result;
        }
    }
    file_note(f, d, *visible ? &seen : &hidden);
    return true;
}

// Office programs multiply matrices in a printer's units and leave a skew of a
// few billionths. If it moves nothing in the box by more than a millionth of
// the box, it goes, so that rectangles stay rectangles.
static Matrix unslanted(Matrix m, Matrix outer, Box box)
{
    if ((!m.b && !m.c) || (!m.a && !m.d)) return m;
    bool turned = fabs(m.b) > fabs(m.a);
    double k = turned ? fabs(m.a / m.b) + fabs(m.d / m.c) : fabs(m.b / m.a) + fabs(m.c / m.d);
    if (!(k < 1e-6) || !matrix_ok(m) || !invert(outer, &outer)) return m;
    Box b = mapped_box(outer, box);
    double reach = fmax(fmax(fabs(b.x0 - m.e), fabs(b.x1 - m.e)), fmax(fabs(b.y0 - m.f), fabs(b.y1 - m.f)));
    if (!(k * reach < 1e-6 * fmax(b.x1 - b.x0, b.y1 - b.y0))) return m;
    if (turned) m.a = m.d = 0;
    else m.b = m.c = 0;
    return m;
}

#define OP2(a, b) (((a) << 8) | (b))
#define OP3(a, b, c) (((a) << 16) | ((b) << 8) | (c))
#define REQUIRE(n_)                      \
    do {                                 \
        if (count != (n_)) return false; \
    } while (0)
#define NUM(n_)                                     \
    do {                                            \
        REQUIRE(n_);                                \
        for (int j_ = 0; j_ < count; ++j_)          \
            if (a[j_].kind != NUMBER) return false; \
    } while (0)
#define V(i) (a[i].num)

static const Byte *next_tf(const Byte *p, const Byte *end)
{
    typedef Byte Row __attribute__((vector_size(32)));
    typedef uint64_t Test __attribute__((vector_size(32)));
    for (; end - p >= 33; p += 32) {
        Row a, b;
        memcpy(&a, p, sizeof a);
        memcpy(&b, p + 1, sizeof b);
        const Test hit = (Test)((a == 'T') & (b == 'f'));
        if (hit[0] | hit[1] | hit[2] | hit[3]) break;
    }
    for (; end - p >= 2; ++p)
        if (p[0] == 'T' && p[1] == 'f') return p;
    return NULL;
}

// Where a program selects a font for the first time, others mostly follow. Have them all opened now.
static void text_ahead(Parser *p, Obj name, Obj font)
{
    enum { LOOK = 1 << 16 };
    Selected v[MOST_SELECTED] = {{name.raw, font}};
    int n = 1;
    const Byte *from = p->rest.data, *end = from + (p->rest.len < LOOK ? p->rest.len : LOOK);
    if (name.kind != NAME || p->rest.len > p->unseen) return;
    p->unseen = p->rest.len - (size_t)(end - from);
    for (const Byte *at = from; n < MOST_SELECTED && (at = next_tf(at, end)); at += 2) {
        // The name is in front of the size: /F1 12 Tf
        const Byte *q = at;
        while (q > from && white(q[-1])) --q;
        while (q > from && !delim(q[-1])) --q;
        while (q > from && white(q[-1])) --q;
        const Byte *to = q;
        while (q > from && !delim(q[-1])) --q;
        if (q == from || *--q != '/') continue;
        const Obj key = {.raw = {q, (size_t)(to - q)}, .kind = NAME};
        int i = 0;
        while (i < n && (v[i].name.len != key.raw.len || memcmp(v[i].name.data, q, key.raw.len))) ++i;
        if (i == n) v[n++] = (Selected){key.raw, named(p->scene, p->resources, "Font", key)};
    }
    fonts_ahead(p->scene->fonts, p->scene->file, v, n, (Bytes){from, (size_t)(end - from)});
}

static bool operate(Parser *p, Obj *a, int count, unsigned op)
{
    State *g = &p->g;
    File *file = p->scene->file;
    Obj res = p->resources;
    Builder *b = &p->path;
    if (p->uncolored) switch (op) {
        // The glyph has the color of the text, and an image in it is a stencil.
        case OP2('r', 'g'):
        case OP2('R', 'G'):
        case 'g':
        case 'G':
        case 'k':
        case 'K':
        case OP2('c', 's'):
        case OP2('C', 'S'):
        case OP2('s', 'c'):
        case OP2('S', 'C'):
        case OP3('s', 'c', 'n'):
        case OP3('S', 'C', 'N'): return true;
        case OP2('s', 'h'): return false;
        }
    if (p->parted == PARTS) switch (op) {
        // No other operation may stand within a path. Its colour is in use.
        case 'm':
        case 'l':
        case 'c':
        case 'v':
        case 'y':
        case 'h':
        case OP2('r', 'e'):
        case 'W':
        case OP2('W', '*'):
        case 'f':
        case 'F':
        case OP2('f', '*'):
        case 'S':
        case 's':
        case 'B':
        case 'b':
        case OP2('B', '*'):
        case OP2('b', '*'):
        case 'n': break;
        default: p->scene->misled = true; return false;
        }
    switch (op) {
    case OP2('d', '0'):
    case OP2('d', '1'):
        // The font has the widths, so numbers that a strange word took away do no harm.
        if (!p->scene->strays) NUM(op == OP2('d', '0') ? 2 : 6);
        if (!p->program->glyph || p->measured) return false;
        p->measured = true;
        p->uncolored = op == OP2('d', '1');
        if (p->uncolored) g->stroke = g->fill;
        return true;
    case OP2('B', 'X'):
        REQUIRE(0);
        if (p->compatibility >= MAX_NESTED) return false;
        ++p->compatibility;
        return true;
    case OP2('E', 'X'):
        REQUIRE(0);
        if (!p->compatibility) return false;
        --p->compatibility;
        return true;
    case OP2('M', 'P'): REQUIRE(1); return a[0].kind == NAME;
    case OP2('D', 'P'): REQUIRE(2); return a[0].kind == NAME && (a[1].kind == NAME || a[1].kind == DICT);
    case 'i': NUM(1); return V(0) >= 0 && V(0) <= 100;
    case 'q':
        REQUIRE(0);
        // Most small programs never save. Each used slot is written in full.
        if (p->depth == p->room) {
            int more = p->room ? 4 * p->room : 128;
            State *stack = p->depth < MAX_STATES ? mem_resize(p->stack, (size_t)more, sizeof *stack) : NULL;
            if (!stack) return false;
            p->stack = stack;
            p->room = more;
        }
        p->stack[p->depth++] = *g;
        return true;
    case 'Q':
        REQUIRE(0);
        if (b->n) return false;
        if (p->depth) *g = p->stack[--p->depth];  // one too many has no effect
        return true;
    case OP2('c', 'm'):
        NUM(6);
        if (b->n) return false;
        g->ctm = concat(g->ctm, unslanted((Matrix){V(0), V(1), V(2), V(3), V(4), V(5)}, g->ctm, p->program->box));
        return matrix_ok(g->ctm);
    case 'w':
    case 'M':
    case 'j':
    case 'J': NUM(1); return pen_number(&g->pen, op, V(0));
    case 'd': REQUIRE(2); return a[1].kind == NUMBER && set_dash(p, a[0], V(1), false);
    case 'm': NUM(2); return vertex(b, MOVE, V(0), V(1));
    case 'l': NUM(2); return line_on(b, V(0), V(1));
    case 'h': REQUIRE(0); return !b->n || close_path(b);
    case OP2('r', 'e'): NUM(4); return rectangle(b, V(0), V(1), V(2), V(3));
    case 'c': NUM(6); return cubic(b, (Point){V(0), V(1)}, (Point){V(2), V(3)}, (Point){V(4), V(5)});
    case 'v':
    case 'y': {
        NUM(4);
        Point u = {V(0), V(1)}, v = {V(2), V(3)};
        return b->n && (op == 'v' ? cubic(b, b->v[b->n - 1].p, u, v) : cubic(b, u, v, v));
    }
    case 'W':
    case OP2('W', '*'):
        REQUIRE(0);
        if (p->pending_clip) return false;
        p->pending_clip = op == 'W' ? 1 : 2;
        return true;
    case 'n': REQUIRE(0); return finish(p, false, false, false);
    case 'F':
    case 'f':
    case OP2('f', '*'): REQUIRE(0); return finish(p, true, op == OP2('f', '*'), false);
    case 's':
    case 'S':
    case 'B':
    case 'b':
    case OP2('B', '*'):
    case OP2('b', '*'):
        REQUIRE(0);
        if ((op == 's' || op == 'b' || op == OP2('b', '*')) && b->n && !close_path(b)) return false;
        return finish(p, op != 's' && op != 'S', op > 255, true);
    case OP2('r', 'g'):
    case 'g':
    case 'k': g->fill_space = op == 'g' ? GRAY : op == 'k' ? CMYK : RGB; return set_color(p, a, count, false);
    case OP2('R', 'G'):
    case 'G':
    case 'K': g->stroke_space = op == 'G' ? GRAY : op == 'K' ? CMYK : RGB; return set_color(p, a, count, true);
    case OP2('c', 's'):
    case OP2('C', 'S'): REQUIRE(1); return set_space(p, a[0], op == OP2('C', 'S'));
    case OP2('s', 'c'):
    case OP3('s', 'c', 'n'): return set_color(p, a, count, false);
    case OP2('S', 'C'):
    case OP3('S', 'C', 'N'): return set_color(p, a, count, true);
    case OP2('g', 's'): {
        REQUIRE(1);
        Obj v = named(p->scene, res, "ExtGState", a[0]);
        return missing(v) ? absent(p, "ExtGState", a[0]) : graphics(p, v);
    }
    case OP2('s', 'h'):
    case OP2('D', 'o'): {
        REQUIRE(1);
        if (p->hidden) return true;
        bool shade = op == OP2('s', 'h');
        Obj v = named(p->scene, res, shade ? "Shading" : "XObject", a[0]);
        bool visible = true;
        if (missing(v)) return absent(p, shade ? "Shading" : "XObject", a[0]);
        if (!shade && v.kind != DICT && v.kind != INVALID) return true;
        if (v.kind != DICT || (!shade && !shown(p->scene, v, &visible))) return false;
        if (!visible) return true;
        Obj kind = shade ? (Obj){0} : get(file, v, "Subtype");
        bool image = name(kind, "Image");
        if (!shade && !image && !name(kind, "Form")) return true;
        bool stencil = image && word(get(file, v, "ImageMask"), "true");
        if (image && !stencil && p->uncolored) return false;
        // A picture does not know the resources of its page.
        Obj inks = (image && !stencil) || shade ? get(file, v, "ColorSpace") : (Obj){0};
        if (((image && !stencil) || shade) && replaced(p, inks)) return false;
        // A form without data draws nothing.
        if (!shade && !image && file_packed(file, v)) return true;
        const int here = shade || image ? 0 : read_here(p, v, a);
        if (here) return here > 0;
        Program *child = shade || image ? NULL : subprogram(p, v, NULL, false);
        if (!shade && !image && !child) return false;
        if (child && !child->first) return true;
        Path area;
        bool hatch = stencil && p->program->pattern && stencil_area(p->scene, v, &area);
        Box all = child ? child->box : (Box){0, 0, 1, 1};
        Vertex corner[4] = {
            {{all.x0, all.y0}, MOVE}, {{all.x1, all.y0}, LINE}, {{all.x1, all.y1}, LINE}, {{all.x0, all.y1}, LINE}};
        hold(p, (Path){corner, shade ? 0 : 4}, child ? concat(g->ctm, child->matrix) : g->ctm, 0);
        Draw *d = emit(p, hatch ? FILL : shade ? SHADING : image ? IMAGE : FORM);
        let_go(p);
        if (!d) return false;
        if (hatch) {
            d->path = area;
            return true;
        }
        if (!stencil) d->ink.pattern = NULL;
        d->resource = v;
        d->child = child;
        d->letter = image && p->program->glyph;
        d->vast = image && vast(file, v);
        // The soft mask of a picture replaces that of the state.
        if (image && masked(file, v)) d->ink.mask = NULL;
        if (child && !child->group && inherited(p)) as_it_is(d);
        if (child) take_in(p->program, d);
        return true;
    }
    case OP2('B', 'T'):
        REQUIRE(0);
        // In a knockout group it makes no difference whether a text is one mark or
        // its glyphs are: the later ones replace the earlier ones in any case.
        if (p->clipping_text) return false;
        p->text = true;
        p->line_m = p->text_m = IDENTITY;
        return true;
    case OP2('E', 'T'):
        REQUIRE(0);
        if (p->clipping_text) {
            // A text object contributes one compound clip at ET. Taking
            // the intersection after each glyph would erase adjacent text.
            Path path;
            if (!p->glyphs.n || !freeze(&p->glyphs, marks(p), &path) || !add_clip(p, path, IDENTITY, false, p->shown))
                return false;
            p->clipping_text = p->shown = false;
            p->glyphs.n = 0;
        }
        p->text = false;
        return true;
    case OP2('T', 'f'): {
        if (count < 2) {
            // It selects nothing, or what a viewer likes, until the next one.
            g->font = NULL;
            return true;
        }
        REQUIRE(2);
        if (a[1].kind != NUMBER || fabs(V(1)) > 1e30) return false;
        g->font_size = V(1);
        // A font that we cannot read matters as soon as it shows text.
        Obj font = named(p->scene, res, "Font", a[0]);
        if (font.kind == DICT && font.id && !font_known(*p->scene->fonts, font)) text_ahead(p, a[0], font);
        g->font = font_find(p->scene->fonts, file, font);
        // A form can also refer to the font of an outer resource dictionary.
        if (!font.kind && !p->scene->depth && a[0].kind == NAME && !named_field(get(file, res, "Font"), a[0]).kind)
            g->font = font_default(p->scene->fonts, file);
        return true;
    }
    case OP2('T', 'm'):
        NUM(6);
        p->line_m = p->text_m = (Matrix){V(0), V(1), V(2), V(3), V(4), V(5)};
        return matrix_ok(p->text_m);
    case OP2('T', 'c'):
        NUM(1);
        g->char_space = V(0);
        return fabs(V(0)) < 1e30;
    case OP2('T', 'w'):
        NUM(1);
        g->word_space = V(0);
        return fabs(V(0)) < 1e30;
    case OP2('T', 'z'):
        NUM(1);
        g->hscale = V(0) / 100;
        return fabs(V(0)) < 1e30;
    case OP2('T', 's'):
        NUM(1);
        g->rise = V(0);
        return fabs(V(0)) < 1e30;
    case OP2('T', 'r'):
        NUM(1);
        if (!(V(0) >= 0 && V(0) <= 7 && V(0) == floor(V(0)))) return false;
        if (p->clipping_text && V(0) < 4) return false;
        g->text_mode = (uint8_t)V(0);
        return true;
    case OP2('T', 'L'):
        NUM(1);
        g->leading = V(0);
        return fabs(V(0)) < 1e30;
    case OP2('T', '*'):
    case '\'':
    case '"':
        REQUIRE(op == '"' ? 3 : op == '\'' ? 1 : 0);
        if (op == '"') {
            if (a[0].kind != NUMBER || a[1].kind != NUMBER || fabs(V(0)) >= 1e30 || fabs(V(1)) >= 1e30) return false;
            g->word_space = V(0);
            g->char_space = V(1);
        }
        p->line_m = p->text_m = concat(p->line_m, (Matrix){1, 0, 0, 1, 0, -g->leading});
        return matrix_ok(p->text_m) && (!count || (show(p, a[count - 1]) && show_joined(p)));
    case OP2('T', 'D'):
    case OP2('T', 'd'):
        NUM(2);
        if (op == OP2('T', 'D')) g->leading = -V(1);
        p->line_m = p->text_m = concat(p->line_m, (Matrix){1, 0, 0, 1, V(0), V(1)});
        return matrix_ok(p->text_m);
    case OP2('T', 'j'): REQUIRE(1); return show(p, a[0]) && show_joined(p);
    case OP2('T', 'J'): {
        REQUIRE(1);
        if (a[0].kind != ARRAY) return false;
        Lexer q = elements(a[0]);
        double before = 1;
        for (;;) {
            Obj v = token(&q);
            if (v.kind == END) return show_joined(p);
            // Some take a spacing between the strings for the operator, and
            // some for a number. A zero means the same if there was none.
            if ((word(v, "Tc") && !before && !g->char_space) || (word(v, "Tw") && !before && !g->word_space)) continue;
            before = v.kind == NUMBER ? v.num : 1;
            if (v.kind == NUMBER) {
                double way = -v.num * g->font_size / 1000;
                bool vertical = g->font && font_vertical(g->font);
                Matrix move = {1, 0, 0, 1, vertical ? 0 : way * g->hscale, vertical ? way : 0};
                p->text_m = concat(p->text_m, move);
                if (!matrix_ok(p->text_m)) return false;
            } else if (!show(p, v)) return false;
        }
    }
    case OP2('r', 'i'): REQUIRE(1); return a[0].kind == NAME;
    case OP3('B', 'M', 'C'):
    case OP3('B', 'D', 'C'): {
        REQUIRE(op == OP3('B', 'D', 'C') ? 2 : 1);
        if (p->marks >= MAX_NESTED) return false;
        p->hidden_stack[p->marks++] = p->hidden;
        if (name(a[0], "OC")) {
            // Without the name of a layer it belongs to none.
            bool visible = true;
            if (count == 2 && !optional(p->scene, named(p->scene, res, "Properties", a[1]), &visible)) return false;
            p->hidden |= !visible;
        }
        return true;
    }
    case OP3('E', 'M', 'C'):
        REQUIRE(0);
        if (p->marks) p->hidden = p->hidden_stack[--p->marks];
        return true;
    // BX permits unknown extension operators. Recognized PDF
    // operators which we cannot execute still require a fallback.
    case OP2('I', 'D'):
    case OP2('E', 'I'): return false;
    // Outside BX as well, viewers pass over a word that they do not know and
    // drop what stood before it. Many of them are a sign of damaged data.
    case 'R':
    case OP3('o', 'b', 'j'): return p->compatibility > 0;
    default: return p->compatibility || ++p->scene->strays <= 16;
    }
}

// Digits with letters behind them, as in 1e-05 or -inf, are no number. Some
// viewers read one word there and some a number and a word, which comes to the
// same if the letters are not an operator.
static Obj misread(Lexer *s)
{
    static const char operators[] =
        " b B b* B* BDC BI BMC BT BX c cm CS cs d d0 d1 Do DP EI EMC ET EX f F f* G g gs h i ID "
        "j J K k l m M MP n q Q R re RG rg ri s S SC sc SCN scn sh T* Tc Td TD Tf Tj TJ TL Tm Tr Ts Tw Tz v w W W* y ";
    Obj bad = {.kind = INVALID};
    spaces(s);
    const Byte *start = s->p, *tail;
    while (s->p < s->end && (digit(*s->p) || *s->p == '-' || *s->p == '+' || *s->p == '.')) ++s->p;
    tail = s->p;
    while (s->p < s->end && !delim(*s->p)) ++s->p;
    char word[24];
    size_t n = (size_t)(s->p - tail);
    if (tail == start || !n || n > 16 || s->p == s->end || !((*tail | 32) >= 'a' && (*tail | 32) <= 'z')) return bad;
    word[0] = ' ';
    memcpy(word + 1, tail, n);
    memcpy(word + 1 + n, " ", 2);
    if (memchr(word + 1, ' ', n) || memchr(word + 1, 0, n) || strstr(operators, word)) return bad;
    return (Obj){.raw = {start, (size_t)(s->p - start)}, .kind = KEYWORD};
}

// Whether the resources promise that marks depend on nothing below them but its colours. If they do
// not say so or are wrong, the page is drawn once more from the start, unless an opaque mark covers
// it. On paper to multiply is the same as to paint, and a mask lets no more through than an opacity.
static bool promised(File *f, Obj resources, bool paper, int depth, int *left)
{
    for (int i = 0; i < 2; ++i) {
        Obj d = get(f, resources, i ? "XObject" : "ExtGState");
        if (d.kind != DICT) continue;
        Lexer e = elements(d);
        while (token(&e).kind == NAME) {
            Obj v = resolve(f, object(&e)), group = get(f, v, "Group"), mode = get(f, v, "BM"),
                mask = get(f, v, "SMask");
            if (--*left < 0 || (!i && !missing(mode) && !name(mode, "Normal") && !name(mode, "Compatible") &&
                                !(paper && name(mode, "Multiply"))) ||
                (!i && !paper && !missing(mask) && !name(mask, "None")))
                return false;
            // The marks of an open group are blended with what lies below it.
            if (i && !missing(group) && !word(get(f, group, "I"), "true") &&
                (depth == 8 || !promised(f, get(f, v, "Resources"), paper, depth + 1, left)))
                return false;
        }
    }
    return true;
}

static bool independent(const Parser *p)
{
    for (; p; p = p->outer) {
        int left = 256;
        if (!promised(p->scene->file, p->resources, true, 0, &left)) return false;
    }
    return true;
}

// Move the clips that are still in force, from the outside in. An old one with -1 points
// has moved, and so have those around it.
static bool keep_clips(Arena *to, Clip **place)
{
    Clip *inner = NULL, *kept = NULL;
    for (Clip *c = *place, *next; c; c = next) {
        next = (Clip *)(uintptr_t)c->parent;
        if (c->path.n < 0) {
            kept = next;
            break;
        }
        c->parent = inner;
        inner = c;
    }
    while (inner) {
        Clip *old = inner, *c = take(to, 1, sizeof *c);
        Vertex *v = take(to, old->path.n, sizeof *v);
        if (!c || !v) return false;
        inner = (Clip *)(uintptr_t)old->parent;
        memcpy(v, old->path.v, (size_t)old->path.n * sizeof *v);
        *c = clip_within(kept, (Path){v, old->path.n}, old->ctm, old->even);
        c->shown = old->shown;
        c->seen = old->seen;
        c->tight = old->tight;
        *old = (Clip){.parent = c, .path = {NULL, -1}};
        kept = c;
    }
    *place = kept;
    return true;
}

// Dots, and dashes far finer than a pixel, are painted as one layer with those that follow.
static bool layer_goes_on(const Scene *s)
{
    const Draw *d = s->page.last;
    Placed op = {.draw = d, .ctm = concat(s->page.matrix, d->ctm)};
    return d->kind == STROKE && (fine_dash(&op) || dotted_stroke(&op));
}

// How far memory may grow until the next part is painted. Only what will be free then
// counts. All memory in use would depend on the other threads, and where the parts end
// should not.
static void allow(Scene *s, size_t more)
{
    if (more < s->part) more = s->part;
    s->full = s->marks.held + more;
    s->most = s->marks.held + s->batched + 4 * more;
}

// Take along what a parser still needs of the marks on the page, and forget the rest.
static bool let_marks_go(Parser *p, Arena *kept)
{
    p->below = p->line = p->first_letter = p->last_letter = NULL;
    p->tail = NULL;
    p->hand = NULL;
    p->seen_clip = NULL;
    p->fence.of = NULL;
    p->windowed = 0;
    p->resume = NULL;
    p->short_run = p->letter_batches = 0;
    p->loose = NULL;
    bool ok = keep_clips(kept, &p->g.clip) && keep_clips(kept, &p->held);
    for (int i = p->depth; ok && i--;) ok = keep_clips(kept, &p->stack[i].clip);
    return ok;
}

// Let the marks so far be painted, and forget them: 1 if that is done, 0 if the page
// has to be known as a whole, -1 if it cannot be drawn.
static int paint_now(Parser *p)
{
    Scene *s = p->scene;
    for (const Parser *q = p; q; q = q->outer)
        if ((q->isolated || q->knockout) && !changes_nothing(q)) {
            s->painter.paint = NULL;
            return 0;
        }
    bool reading = pause_brief(file_pool(s->file));
    s->promised = s->parts || independent(p);
    int done = s->painter.paint(s->painter.page, s);
    if (reading) begin_brief(file_pool(s->file));
    if (done < 0) return -1;
    if (!done) {
        s->painter.paint = NULL;
        return s->parts ? -1 : 0;
    }
    s->waits = done == 2;
    if (s->waits) return 0;
    ++s->parts;
    Arena kept = {0};
    bool ok = true;
    for (Parser *q = p; ok && q; q = q->outer) ok = let_marks_go(q, &kept);
    batch_drop(s);
    reset(&s->marks);
    s->marks = kept;
    s->page.first = s->page.last = NULL;
    s->page.apart = false;
    allow(s, kept.held);
    return ok ? 1 : -1;
}

// Paint the marks so far if there are enough of them.
static bool paint_marks(Parser *p)
{
    enum { FEW = 64 };
    Scene *s = p->scene;
    const Draw *last = s->page.last;
    int n = 0;
    for (const Draw *d = s->page.first; d && n < FEW; d = d->next) ++n;
    allow(s, 0);
    // Marks that share a surface or a clip with the next one are painted with it,
    // and stacks of clips with all others that can cover them.
    if (n < FEW || p->path.n || p->pending_clip || p->clipping_text || p->joined.n || (p->resume && p->resume->open) ||
        (s->flowing && batch_busy(s)) || last->kind == SHADING || last->kind == POINTS || last->ink.pattern ||
        ((p->layered || last->clip == p->g.clip) && !boxed(p, last->clip)) || layer_goes_on(s))
        return true;
    return paint_now(p) >= 0;
}

// Is it time to paint what is there?
static bool room_used(const Parser *p)
{
    const Scene *s = p->scene;
    return in_parts(s) && p->program == &s->page &&
           (s->waits || s->marks.held > s->full || s->marks.held + s->batched > s->most);
}

// Most of a long drawing are numbers and operators of one or two letters. They
// are taken from the text without making objects of them. Anything else is left
// to the reader of all operations, from the beginning of the operation. Stops
// also where a path gets longer than most, and between marks if others than
// tiny ones may be read together.
static bool plain_operations(Parser *p, Lexer *s, int most, bool pack)
{
    if (s->end - s->p < 32) return true;
    const Byte *q = s->p, *end = s->end - 24;
    Builder *b = &p->path;
    // Used only within a path, where it cannot change.
    Matrix m = concat(p->program->matrix, p->g.ctm);
    double v[6];
    int n = 0;
    while (q < end) {
        Byte c = *q;
        if (white(c)) {
            ++q;
            continue;
        }
        if (c < 'A') {
            if (n == 6) break;
            if (!brief_number(&q, v + n)) {
                Lexer t = {q, s->end};
                if (!quick_number(&t, v + n) || t.p >= end) break;
                q = t.p;
            }
            ++n;
            continue;
        }
        // Neither the bracket of an array nor other marks are a word.
        unsigned op = c, letter_two = q[1] | 32u;
        if ((c | 32) < 'a' || (c | 32) > 'z') break;
        if (white(q[1])) q += 1;
        else if (white(q[2]) && ((letter_two >= 'a' && letter_two <= 'z') || digit(q[1]) || q[1] == '*')) {
            op = OP2(op, q[1]);
            q += 2;
        } else break;
        bool ok;
        switch (op) {
        case 'l':
        case 'm':
            if (n != 2) return true;
            ok = op == 'm' ? vertex(b, MOVE, v[0], v[1]) : line_on(b, v[0], v[1]);
            break;
        case OP2('r', 'e'):
            if (n != 4) return true;
            ok = (p->parted == PARTS && !b->n && dust_rect(p->scene->dust, v, m, p->box, p->way)) ||
                 rectangle(b, v[0], v[1], v[2], v[3]);
            break;
        case 'c':
            if (n != 6) return true;
            ok = cubic(b, (Point){v[0], v[1]}, (Point){v[2], v[3]}, (Point){v[4], v[5]});
            break;
        case 'h':
            if (n) return true;
            ok = close_path(b);
            break;
        case 'f':
        case 'F':
            if (n) return true;
            ok = finish(p, true, false, false);
            break;
        case OP2('B', 'I'): return true;
        default: {
            Obj a[6];
            for (int i = 0; i < n; ++i) a[i] = (Obj){.kind = NUMBER, .num = v[i]};
            ok = operate(p, a, n, op);
        }
        }
        if (!ok) return false;
        s->p = q;
        n = 0;
        if (b->n >= most) return true;
        if (!b->n && ((pack && !p->scene->dusty && --p->wait <= 0) || room_used(p))) return true;
    }
    return true;
}

// Damaged data can stop within a string or an array, and nothing follows then.
// What else cannot be read is an error, although the lexer goes to the end.
static bool open_end(Lexer s)
{
    for (;;) {
        while (s.p < s.end && white(*s.p)) ++s.p;
        const Byte *from = s.p;
        Obj v = token(&s);
        if (v.kind == END) return true;
        if (v.kind == INVALID) return *from == '(' || (*from == '<' && !memchr(from, '>', (size_t)(s.end - from)));
    }
}

// Runs of like marks are looked for wherever a mark can begin. That reads the marks
// ahead of the ordinary reader. After many places without a run, look only at some.
static bool worth_a_look(Parser *p)
{
    if (p->resume && p->resume->open) return true;
    if (p->pause) {
        --p->pause;
        return false;
    }
    if (++p->vain > 32) p->pause = 5 + p->vain % 11;
    return true;
}

// Take the marks of a batch, which end at the lexer. 1 if they are painted, now or later, 0 if
// they have to be read one by one, and -1 after a failure.
static int batch_marks(Parser *p, Lexer *end, Batch batch, Matrix m, bool continuing)
{
    Scene *s = p->scene;
    if (batch.kind == LABELS) {
        batch.char_space = p->g.char_space;
        batch.word_space = p->g.word_space;
        batch.hscale = p->g.hscale;
        batch.rise = p->g.rise;
        batch.face = font_find(s->fonts, s->file, resource(s->file, p->resources, "Font", batch.font));
        if (!batch.face || font_procedural(batch.face)) return 0;
    }
    batch.resources = p->resources;
    Batch *part = take(marks(p), 1, sizeof *part), *before = p->resume;
    if (!part) return -1;
    *part = batch;
    bool joined = continuing ||
                  (before && before->kind == batch.kind && batch.kind != OUTLINES && before->face == batch.face);
    if (joined) before->next = part;
    if (!batch_stage(s, part, m, p->g.pen, p->chunk)) {
        if (joined) before->next = NULL;
        return continuing ? -1 : 0;
    }
    if (part->code.len != batch.code.len) {
        if (!part->code.len || part->code.len > batch.code.len || continuing) return -1;
        end->p = part->code.data + part->code.len;
    }
    if (batch.kind == LABELS) {
        p->g.font = part->face;
        p->g.font_size = part->final_size;
    }
    if (batch.kind == POLYGONS) {
        p->g.fill.color = part->final_color;
        p->g.fill_space = RGB;
    }
    if (!joined) {
        Draw *d = emit(p, batch.kind == OUTLINES ? STROKE : FILL);
        if (!d) return -1;
        d->kind = BATCH;
        d->batch = part;
    }
    p->resume = part;
    p->vain = 0;
    s->packed = true;
    return 1;
}

static bool commands(Parser *p, Bytes data, bool final, bool pack)
{
    p->unseen = data.len;
    p->ending = final;
    Obj a[MAX_OPERANDS];
    Lexer s = lexer(data);
    int count = 0, ahead = LONG_PATH;
    const Byte *refused = s.p;  // the end of the last run whose marks are read one by one
    for (;;) {
        if (!count && room_used(p) && !paint_marks(p)) return false;
        if (!count && !p->resume && (!pack || p->path.n || p->scene->dusty || (p->wait > 0 && !p->chunk)) &&
            !plain_operations(p, &s, ahead, pack))
            return false;
        if (p->path.n < LONG_PATH) ahead = LONG_PATH;
        else if (pack && !count && p->path.n >= ahead) {
            int done = spill(p, s);
            if (done < 0) return false;
            if (done > 0) continue;
            path_ahead(file_pool(p->scene->file), &s, &p->path);
            ahead = 2 * p->path.n;
        }
        if (pack && !count) {
            if (!spaces(&s) && !final) return false;
            if (s.p == s.end) {
                // The marks of a very long path are painted as they are read, but not from such pieces.
                if (!final)
                    return !p->text && !p->pending_clip &&
                           (p->path.n < LONG_PATH || filled(lexer(p->ahead[1].text)) <= 0);
                if (p->resume && p->resume->open) return false;
            }
        }
        bool probe = pack && !p->odd && !count && !p->path.n && !p->pending_clip && !p->text && !p->scene->dusty;
        if (probe && p->wait > 0 && !p->resume && !p->chunk) {
            --p->wait;
            probe = false;
        }
        bool look = probe && !p->hidden && plain(p->g.stroke) && worth_a_look(p);
        if (look && s.p >= refused && page_text(p) && plain(p->g.fill)) {
            Batch batch;
            Matrix m = concat(p->program->matrix, p->g.ctm);
            bool continuing = p->resume && p->resume->open;
            bool skip_text = s.p < s.end && *s.p == 'B' && p->g.text_mode;
            // Keep a saved paint under a path clip with the clip renderer.
            // A pre-rasterized batch loses the joint edge coverage.
            Box box;
            bool clipped = !continuing && p->g.clip && s.p < s.end && *s.p == 'q' && !path_box(p->g.clip->path, &box);
            Lexer from = s;
            bool found = !skip_text && !clipped &&
                         batch_probe(&batch, &s, m, p->g.pen, p->g.fill_space == RGB, final, continuing,
                                     p->scene->contiguous);
            // Tiny shapes on a page of moderate length are better off as such:
            // where they touch, their cells tell that nothing shows through.
            if (found && batch.kind == POLYGONS && !p->chunk && in_parts(p->scene) && in_window(p)) {
                refused = s.p;
                s = from;
                found = false;
                p->wait = 64;
            }
            if (found && !batch.code.len && continuing) {
                p->resume->open = false;
                p->resume = NULL;
                continue;
            }
            int done = found ? batch_marks(p, &s, batch, m, continuing) : 0;
            if (done > 0) continue;
            if (done < 0 || continuing) return false;
            if (found) {
                refused = s.p;
                s = from;
                p->wait = 64;
            }
        }
        p->resume = NULL;
        if (look && page_text(p) && p->g.pen.cap == 1 && !p->g.pen.dash) {
            int space;
            PointRun *dots = points_dots(marks(p), &s, &p->g.pen.width, &p->g.stroke.color, &space);
            if (dots) {
                p->scene->packed = true;
                p->vain = 0;
                if (space) p->g.stroke_space = space == 1 ? GRAY : RGB;
                if (!emit_points(p, dots, true)) return false;
                continue;
            }
        }
        if (look && !p->g.pen.dash && plain(p->g.fill)) {
            bool stroke = false;
            Matrix m = concat(p->program->matrix, p->g.ctm);
            bool more = p->program->last && p->program->last->kind == POINTS;
            PointRun *run = points_scan(marks(p), &s, &stroke, m, p->g.pen, more, p->ahead);
            if (run) {
                p->scene->packed = true;
                p->vain = 0;
                if (!emit_points(p, run, stroke)) return false;
                continue;
            }
        }
        if (pack && !count && !p->text) {
            const Byte *from = s.p;
            path_read(&s, &p->path, ahead);
            if (s.p != from) continue;
        }
        Lexer again = s, before = s;
        Obj v = token(&s);
        if (v.kind == INVALID && (v = misread(&again)).kind == KEYWORD) s = again;
        // What is still open or has no operator at the end has no effect.
        if (p->partial && (v.kind == INVALID || (v.kind == END && count))) p->scene->miscut = true;
        if (v.kind == END || (v.kind == INVALID && p->scene->cut && open_end(before)))
            return !p->scene->miscut && (!p->program->glyph || p->measured);
        if (v.kind == KEYWORD) {
            if (p->compatibility && (word(v, "true") || word(v, "false") || word(v, "null"))) {
                if (count == MAX_OPERANDS) return false;
                a[count++] = v;
                continue;
            }
            if (v.raw.len > 3) {
                // The words of the file around the data can mean their end.
                static const char *const syntax[] = {"true",      "false", "null",    "endobj",   "stream",
                                                     "endstream", "xref",  "trailer", "startxref"};
                for (size_t i = 0; !p->compatibility && i < sizeof syntax / sizeof *syntax; ++i)
                    if (word(v, syntax[i])) return false;
                if (!p->compatibility && ++p->scene->strays > 16) return false;
                count = 0;
                continue;
            }
            unsigned op = 0;
            for (size_t i = 0; i < v.raw.len; ++i) op = op * 256 + v.raw.data[i];
            if (op == OP2('B', 'I')) {
                if (count || p->text || p->path.n || p->pending_clip || p->parted == PARTS) return false;
                Lexer start = s;
                Samples *image = inline_samples(marks(p), &s);
                if (!image) {
                    s = start;
                    image = inline_picture(p->scene->file, marks(p), &s, p->resources);
                }
                if (!image && p->partial) p->scene->miscut = true;
                if (!image || (!image->stencil && (p->uncolored || p->odd))) return false;
                if (!p->hidden) {
                    Draw *d = emit(p, IMAGE);
                    if (!d) return false;
                    if (!image->stencil) d->ink.pattern = NULL;
                    d->samples = image;
                    d->letter = p->program->glyph;
                }
                continue;
            }
            p->rest = (Bytes){s.p, (size_t)(s.end - s.p)};
            if (!operate(p, a, count, op)) { return false; }
            count = 0;
            continue;
        }
        if (v.kind == ARRAY || v.kind == DICT) {
            s.p = v.raw.data;
            before = s;
            v = object(&s);
            if (v.kind == INVALID && p->partial) p->scene->miscut = true;
            else if (v.kind == INVALID && p->scene->cut && open_end(before)) continue;
        }
        if (count == MAX_OPERANDS || v.kind < NUMBER || v.kind > DICT) return false;
        a[count++] = v;
    }
}

typedef struct Fragments {
    struct Fragments *next;
    FlateFlow *flow;
    int count;
    Chunk part[FLATE_FRAGMENTS + 1];
    PointsAhead ahead[FLATE_FRAGMENTS + 1];
    Ticket scan[FLATE_FRAGMENTS + 1];
} Fragments;

// Split only after a complete paint, subpath or text object. The first
// token of a chunk can be a continuation, so skip it when looking for
// a boundary. Parsing checks every chosen boundary a second time.
static size_t boundary(Bytes data)
{
    size_t n = data.len < 4096 ? data.len : 4096;
    for (size_t i = 1; i + 2 < n; ++i) {
        const Byte *p = data.data + i;
        if (!white(p[-1])) continue;
        if ((p[0] == 'f' || p[0] == 'S') && white(p[1])) return i + 1;
        if (p[0] == 'E' && p[1] == 'T' && white(p[2])) return i + 2;
        if ((p[0] == 'h' && white(p[1])) || (p[0] == 'r' && p[1] == 'e' && white(p[2]))) {
            size_t k = i + (p[0] == 'h' ? 1 : 2);
            Lexer after = {data.data + k, data.data + data.len};
            spaces(&after);
            if (after.p < after.end && (digit(*after.p) || *after.p == '-' || *after.p == '+' || *after.p == '.'))
                return k;
        }
    }
    return 0;
}

// Inline a page made of opaque convex fills. A form is compiled in
// its own coordinate system only once. Each paint either keeps a
// local color or takes the color saved at the call. All other state
// is proved irrelevant before a template is installed.
enum { ZOOM = 2, SIDES = 24, SPAN = 64, FORM_SLOTS = 128, ENOUGH = 512 };
typedef struct Stamp {
    struct Stamp *next;
    Color ink;
    int n;
    bool inherited;
    Point v[];
} Stamp;
typedef struct Model {
    struct Model *next;
    Obj key, resources;
    const Byte *owner;
    bool complete;
    int components;  // required by an sc in the caller's color space
    Matrix m;
    Box box;
    Stamp *first, *last;
} Model;
typedef struct {
    Matrix m;
    Box clip;
    Color ink;
    bool inherited;
    int space;
} Solid;
typedef struct {
    Scene *scene;
    Frame im;
    Byte paper[3];
    Arena templates;
    Model *forms[FORM_SLOTS];
    unsigned count, objects, paths, nesting, lookups;
    size_t work, decoded;
    bool counting;  // only see whether there are enough marks
} Sheet;

static inline void cover_ink(Byte *d, Color c, double a)
{
    if (!(a > 0)) return;
    if (a > 1) a = 1;
    double b = 1 - a;
    d[0] = (Byte)(d[0] * b + c.r * a + .5);
    d[1] = (Byte)(d[1] * b + c.g * a + .5);
    d[2] = (Byte)(d[2] * b + c.b * a + .5);
}

static bool square_edges(const Point *v, int n)
{
    return n == 4 && ((v[0].x == v[1].x && v[1].y == v[2].y && v[2].x == v[3].x && v[3].y == v[0].y) ||
                      (v[0].y == v[1].y && v[1].x == v[2].x && v[2].y == v[3].y && v[3].x == v[0].x));
}

// Test every vertex against each supporting line. A local turn test
// alone would admit a star. Reject repeated vertices as well.
static bool convex_fill(const Point *v, int n)
{
    int sign = 0;
    for (int i = 0; i < n; ++i) {
        Point a = v[i], b = v[i ? i - 1 : n - 1];
        for (int j = 0; j < n; ++j)
            if (j != i) {
                double x = v[j].x - a.x, y = v[j].y - a.y;
                if (x == 0 && y == 0) return false;
                double cross = (b.x - a.x) * y - (b.y - a.y) * x;
                if (!cross) continue;
                int side = cross > 0 ? 1 : -1;
                if (sign && side != sign) return false;
                sign = side;
            }
    }
    return sign != 0;
}

// Integrate each directed side in unit-height strips. Distribute
// each piece between neighboring column deltas at its mean x. One
// prefix sum per row gives the signed areas inside the polygon.
static inline void strip_delta(double *line, double a, double b, double dy, int width)
{
    if (a > b) {
        double t = a;
        a = b;
        b = t;
    }
    if (a >= width) return;
    if (b <= 0) {
        line[0] += dy;
        return;
    }
    if (a >= 0 && b <= (int)a + 1) {
        int k = (int)a;
        double part = (.5 * (a + b) - k) * dy;
        line[k] += dy - part;
        line[k + 1] += part;
        return;
    }
    if (a < 0 && b - a < 0x1p-52) {
        line[0] += dy;
        return;
    }
    double slope = dy / (b - a);
    if (a < 0) {
        line[0] -= a * slope;
        a = 0;
    }
    if (b > width) b = width;
    for (int k = (int)a; a < b; ++k) {
        double end = b < k + 1 ? b : k + 1;
        double piece = slope * (end - a), part = piece * (.5 * (end + a) - k);
        line[k] += piece - part;
        line[k + 1] += part;
        a = end;
    }
}

static bool sheet_fill(Sheet *s, const Point *v, int n, Color color, Box clip)
{
    if (++s->count > MAX_DRAWS || (s->counting && s->count == ENOUGH)) return false;
    if (s->counting) return true;
    double l = v[0].x, r = l, t = v[0].y, b = t;
    for (int i = 0; i < n; ++i) {
        double x = v[i].x, y = v[i].y;
        if (!(fabs(x) < 1e8 && fabs(y) < 1e8)) return false;
        if (x < l) l = x;
        if (x > r) r = x;
        if (y < t) t = y;
        if (y > b) b = y;
    }
    Box box = intersect(clip, (Box){l, t, r, b});
    if (!nonempty(box)) return true;
    int x0 = (int)box.x0, x1 = (int)ceil(box.x1);
    int y0 = (int)box.y0, y1 = (int)ceil(box.y1);
    int w = x1 - x0, h = y1 - y0;
    // A solid backdrop may precede the small marks. Leave long
    // overlapping rectangles to the ordinary interval renderer.
    if (s->count > 1 && (w > SPAN || h > SPAN)) return false;
    if ((s->work += (size_t)w * h) > (1u << 27)) return false;
    // A stroke, text or image can reject the command stream before
    // its first fill. Allocate subcells only on the first visible mark.
    if (!s->im.data) {
        // A uniform background often precedes the first pattern or
        // stroke, at which point this speculative painter declines.
        if (square_edges(v, n) && contains(box, (Box){0, 0, s->im.w, s->im.h})) {
            cover_ink(s->paper, color, 1);
            return true;
        }
        size_t pixels = (size_t)s->im.w * s->im.h;
        s->im.data = mem_new(pixels, 3);
        if (!s->im.data) return false;
        if (s->paper[0] == s->paper[1] && s->paper[1] == s->paper[2]) memset(s->im.data, s->paper[0], 3 * pixels);
        else
            for (size_t i = 0; i < pixels; ++i) memcpy(s->im.data + 3 * i, s->paper, 3);
    }
    Frame im = s->im;
    if (square_edges(v, n)) {
        for (int y = y0; y < y1; ++y) {
            double dy = (y == y1 - 1 ? box.y1 : y + 1) - (y == y0 ? box.y0 : y);
            Byte *d = im.data + 3 * ((size_t)y * im.w + x0);
            for (int x = x0; x < x1; ++x) {
                double dx = (x == x1 - 1 ? box.x1 : x + 1) - (x == x0 ? box.x0 : x);
                cover_ink(d, color, dx * dy);
                d += 3;
            }
        }
        return true;
    }
    if (w > SPAN || h > SPAN ||
        (!contains(clip, (Box){l, t, r, b}) && (clip.x0 != floor(clip.x0) || clip.y0 != floor(clip.y0) ||
                                                clip.x1 != floor(clip.x1) || clip.y1 != floor(clip.y1))))
        return false;
    double delta[SPAN * (SPAN + 1)];
    memset(delta, 0, (size_t)h * (w + 1) * sizeof(double));
    Point prev = v[n - 1];
    for (int i = 0; i < n; ++i) {
        Point a = prev, z = prev = v[i];
        if (a.y == z.y) continue;
        double sign = 1;
        if (a.y > z.y) {
            Point q = a;
            a = z;
            z = q;
            sign = -1;
        }
        if (z.y <= y0 || a.y >= y1) continue;
        int y = a.y < y0 ? y0 : (int)a.y;
        double start = a.y < y0 ? y0 : a.y;
        double k = (z.x - a.x) / (z.y - a.y);
        if (!isfinite(k)) return false;
        double x = a.x - x0 + (start - a.y) * k;
        for (; y < y1 && y < z.y; ++y) {
            double end = z.y < y + 1 ? z.y : y + 1;
            double u = end == z.y ? z.x - x0 : x + (end - start) * k;
            strip_delta(delta + (y - y0) * (w + 1), x, u, sign * (end - start), w);
            start = end;
            x = u;
        }
    }
    for (int y = 0; y < h; ++y) {
        double sum = 0;
        Byte *d = im.data + 3 * ((size_t)(y + y0) * im.w + x0);
        for (int x = 0; x < w; ++x) {
            sum += delta[y * (w + 1) + x];
            cover_ink(d + 3 * x, color, fabs(sum));
        }
    }
    return true;
}

// The state between two pieces of the same text.
typedef struct {
    Solid g, stack[MAX_SAVES];
    int depth, tags;
} Course;
static void sheet_start(const Sheet *s, const Model *form, Course *c);
static bool sheet_commands(Sheet *s, Model *form, Course *c, Bytes code);

static Model *sheet_form(Sheet *s, Model *outer, Obj key)
{
    Obj owner = outer ? outer->resources : s->scene->page.resources;
    if (key.raw.len > 512 || s->nesting == 16 || ++s->lookups > MAX_DRAWS) return NULL;
    Model **slot = s->forms + name_hash(key, 0) % FORM_SLOTS;
    for (Model *k = *slot; k; k = k->next)
        if (k->owner == owner.raw.data && same_name(k->key, key)) return k->complete ? k : NULL;
    if (++s->objects > 512) return NULL;
    File *file = s->scene->file;
    Obj dict = resource(file, owner, "XObject", key);
    if (!dict.id || !name(get(file, dict, "Subtype"), "Form") || field(dict, "Ref").kind || field(dict, "OC").kind ||
        field(dict, "Group").kind)
        return NULL;
    Obj res = get(file, dict, "Resources");
    if (!res.kind) res = owner;
    if (res.kind && res.kind != DICT) return NULL;
    Obj cs = get(file, res, "ColorSpace");
    if (field(cs, "DefaultRGB").kind || field(cs, "DefaultGray").kind) return NULL;
    Model *m = take(&s->templates, 1, sizeof *m);
    if (!m) return NULL;
    // A name can belong to a nested stream released after compilation.
    Byte *saved = take(&s->templates, key.raw.len, 1);
    if (!saved) return NULL;
    memcpy(saved, key.raw.data, key.raw.len);
    key.raw.data = saved;
    *m = (Model){.key = key, .next = *slot, .owner = owner.raw.data, .resources = res};
    *slot = m;
    if (!read_matrix(get(file, dict, "Matrix"), &m->m) || !read_box(get(file, dict, "BBox"), &m->box) ||
        !nonempty(m->box))
        return NULL;
    Buffer data = {0};
    Course c;
    sheet_start(s, m, &c);
    ++s->nesting;
    bool ok = decode_stream(file, dict, &data, 1u << 16) && (s->decoded += data.len) <= (1u << 22) &&
              sheet_commands(s, m, &c, bytes(&data)) && !c.depth && !c.tags;
    --s->nesting;
    discard(&data);
    if (!ok) return NULL;
    m->complete = true;
    return m;
}

static bool sheet_shape(Sheet *s, Model *form, Solid g, Point *v, int n, bool convex);

// A form may set components without setting a color space. Such a
// stamp is valid only for callers providing that space. Forward this
// requirement through nested calls until a space is actually set.
static bool sheet_space(Model *form, int space, int components)
{
    if (!components) return true;
    if (space >= 0) return components == (space == RGB ? 3 : 1);
    if (!form || (form->components && form->components != components)) return false;
    form->components = components;
    return true;
}

static bool sheet_call(Sheet *s, Model *form, Solid g, Obj key)
{
    Model *m = sheet_form(s, form, key);
    if (!m || !sheet_space(form, g.space, m->components)) return false;
    Matrix ctm = concat(g.m, m->m);
    if (!matrix_ok(ctm)) return false;
    for (const Stamp *p = m->first; p; p = p->next) {
        Point v[SIDES];
        for (int i = 0; i < p->n; ++i) v[i] = map(ctm, p->v[i].x, p->v[i].y);
        Solid paint = g;
        if (!p->inherited) {
            paint.ink = p->ink;
            paint.inherited = false;
        }
        if (!sheet_shape(s, form, paint, v, p->n, true)) return false;
    }
    return true;
}

static bool sheet_state(Sheet *s, Model *form, Obj key, Obj *neutral)
{
    if (neutral->kind && same_name(key, *neutral)) return true;
    if (++s->lookups > MAX_DRAWS) return false;
    File *f = s->scene->file;
    Obj owner = form ? form->resources : s->scene->page.resources;
    Obj obj = resource(f, owner, "ExtGState", key);
    if (obj.kind != DICT) return false;
    Lexer src = elements(obj);
    for (int n = 0; n < 64; ++n) {
        Obj k = token(&src);
        if (!k.kind) {
            *neutral = key;
            return true;
        }
        if (k.kind != NAME) return false;
        Obj a = resolve(f, object(&src));
        if (name(k, "Type") || name(k, "SA") || name(k, "RI")) continue;
        if ((name(k, "OP") || name(k, "op")) && word(a, "false")) continue;
        if ((name(k, "CA") || name(k, "ca")) && a.kind == NUMBER && a.num == 1) continue;
        if (name(k, "BM") && name(a, "Normal")) continue;
        if (name(k, "SMask") && name(a, "None")) continue;
        return false;
    }
    return false;
}

// Clip in model coordinates, before any instance transform. Every
// edge and every clipping boundary is straight. Repeated placement
// then costs exactly as much as for an already trimmed form.
static int trim_model(Point *v, int n, Box clip)
{
    Point temp[SIDES];
    double side[4] = {clip.x0, clip.x1, clip.y0, clip.y1};
    for (int k = 0; k < 4 && n >= 3; ++k) {
        double edge = side[k];
        int used = 0;
        Point a = v[n - 1];
        double u = k < 2 ? a.x : a.y;
        for (int j = 0; j < n; ++j) {
            Point b = v[j];
            double t = k < 2 ? b.x : b.y;
            if ((u < edge && t > edge) || (u > edge && t < edge)) {
                if (used == SIDES) return -1;
                double ratio = (edge - u) / (t - u);
                temp[used++] = k < 2 ? (Point){edge, a.y + ratio * (b.y - a.y)}
                                     : (Point){a.x + ratio * (b.x - a.x), edge};
            }
            if ((k & 1) ? t <= edge : t >= edge) {
                if (used == SIDES) return -1;
                temp[used++] = b;
            }
            a = b;
            u = t;
        }
        n = used;
        memcpy(v, temp, (size_t)n * sizeof *v);
    }
    return n;
}

static bool sheet_shape(Sheet *s, Model *form, Solid g, Point *v, int n, bool convex)
{
    if (n > 1 && v[0].x == v[n - 1].x && v[0].y == v[n - 1].y) --n;
    if (n < 3) return true;
    if (!convex && !square_edges(v, n) && !convex_fill(v, n)) return false;
    if (!form) return sheet_fill(s, v, n, g.ink, g.clip);
    if (!nonempty(g.clip)) return true;
    if (++s->paths > 32768) return false;
    for (int i = 0; i < n; ++i)
        if (!(fabs(v[i].x) < 1e8 && fabs(v[i].y) < 1e8)) return false;
    n = trim_model(v, n, g.clip);
    if (n < 3) return n >= 0;
    Stamp *p = take(&s->templates, 1, sizeof *p + n * sizeof *v);
    if (!p) return false;
    *p = (Stamp){.n = n, .ink = g.ink, .inherited = g.inherited};
    memcpy(p->v, v, n * sizeof *v);
    if (form->last) form->last->next = p;
    else form->first = p;
    form->last = p;
    return true;
}

static void sheet_start(const Sheet *s, const Model *form, Course *c)
{
    c->g = (Solid){.m = form ? IDENTITY : s->scene->page.matrix,
                   .clip = form ? form->box : (Box){0, 0, s->im.w, s->im.h},
                   .inherited = form != NULL,
                   .space = form ? -1 : GRAY};
    if (!form) c->g.m = concat((Matrix){ZOOM, 0, 0, ZOOM, 0, 0}, c->g.m);
    c->depth = c->tags = 0;
}

// Read paths once, in painting order. Arithmetic and resource errors
// reject the whole transaction, including fills already rasterized.
static bool sheet_commands(Sheet *s, Model *form, Course *c, Bytes code)
{
    Solid *stack = c->stack, g = c->g;
    Point path[SIDES];
    Lexer src = lexer(code);
    int top = 0, depth = c->depth, tags = c->tags, n = 0;
    bool closed = false, clip = false, rectangle_path = false;
    double v[6];
    Obj key = {0}, more = {0}, neutral = {0};
    for (;;) {
        spaces(&src);
        if (src.p == src.end) {
            c->g = g;
            c->depth = depth;
            c->tags = tags;
            return !top && !n && !key.kind && !clip;
        }
        Byte ch = *src.p;
        if (digit(ch) || ch == '-' || ch == '.' || ch == '+') {
            if (top == 6 || (key.kind && key.kind != ARRAY) || !quick_number(&src, v + top)) return false;
            ++top;
            continue;
        }
        if (ch == '/' || ch == '<' || ch == '[') {
            if (top || more.kind) return false;
            Obj a = ch == '/' ? token(&src) : object(&src);
            if (a.kind != NAME && a.kind != ARRAY && a.kind != DICT) return false;
            if (key.kind) more = a;
            else key = a;
            continue;
        }
        unsigned op = 0;
        while (src.p < src.end && !delim(*src.p)) {
            if (op > 65535) return false;
            op = op * 256 + *src.p++;
        }
        if ((clip && op != 'n') || (more.kind && op != OP3('B', 'D', 'C'))) return false;
        if (key.kind && op != OP2('D', 'o') && op != OP2('g', 's') && op != OP2('c', 's') && op != OP2('r', 'i') &&
            op != 'd' && op != OP3('B', 'M', 'C') && op != OP3('B', 'D', 'C'))
            return false;
        switch (op) {
        case 'q':
            if (n || top || depth == MAX_SAVES) return false;
            stack[depth++] = g;
            break;
        case 'Q':
            if (n || top || !depth) return false;
            g = stack[--depth];
            break;
        case OP2('c', 'm'):
            if (n || top != 6) return false;
            g.m = concat(g.m, (Matrix){v[0], v[1], v[2], v[3], v[4], v[5]});
            if (!matrix_ok(g.m)) return false;
            break;
        case OP2('r', 'e'):
            if (n || top != 4) return false;
            path[0] = map(g.m, v[0], v[1]);
            path[1] = map(g.m, v[0] + v[2], v[1]);
            path[2] = map(g.m, v[0] + v[2], v[1] + v[3]);
            path[3] = map(g.m, v[0], v[1] + v[3]);
            n = 4;
            rectangle_path = closed = true;
            break;
        case 'm':
        case 'l':
            if (top != 2 || closed || (op == 'm') != (n == 0) || n == SIDES) return false;
            path[n++] = map(g.m, v[0], v[1]);
            break;
        case 'h':
            if (!n || top) return false;
            closed = true;
            break;
        case 'W':
        case OP2('W', '*'):
            if (top || !square_edges(path, n)) return false;
            clip = true;
            break;
        case 'f':
        case 'F':
        case OP2('f', '*'):
            if (top || !sheet_shape(s, form, g, path, n, rectangle_path)) return false;
            n = 0;
            rectangle_path = closed = false;
            break;
        case 'n':
            if (top) return false;
            if (clip) {
                Point a = path[0], b = path[2];
                g.clip = intersect(g.clip, (Box){fmin(a.x, b.x), fmin(a.y, b.y), fmax(a.x, b.x), fmax(a.y, b.y)});
            }
            n = 0;
            clip = closed = rectangle_path = false;
            break;
        case OP2('c', 's'):
            if (top || n || key.kind != NAME) return false;
            if (name(key, "DeviceRGB")) g.space = RGB;
            else if (name(key, "DeviceGray")) g.space = GRAY;
            else return false;
            g.ink = (Color){0};
            g.inherited = false;
            break;
        case OP2('r', 'g'):
        case 'g':
        case OP2('s', 'c'):
        case OP3('s', 'c', 'n'):
            if (op == OP2('r', 'g')) g.space = RGB;
            if (op == 'g') g.space = GRAY;
            if (n || (top != 1 && top != 3) || !sheet_space(form, g.space, top)) return false;
            g.space = top == 3 ? RGB : GRAY;
            for (int i = 0; i < top; ++i)
                if (v[i] < 0 || v[i] > 1) return false;
            if (top == 1) v[1] = v[2] = v[0];
            g.ink = (Color){255 * v[0], 255 * v[1], 255 * v[2]};
            g.inherited = false;
            break;
        case OP2('g', 's'):
            if (n || top || key.kind != NAME || !sheet_state(s, form, key, &neutral)) return false;
            break;
        case OP2('D', 'o'):
            if (n || top || key.kind != NAME || !sheet_call(s, form, g, key)) return false;
            break;
        case OP3('B', 'M', 'C'):
        case OP3('B', 'D', 'C'):
            if (top || key.kind != NAME || name(key, "OC") || tags == MAX_SAVES) return false;
            if (op == OP3('B', 'D', 'C') && more.kind != NAME && more.kind != DICT) return false;
            ++tags;
            break;
        case OP3('E', 'M', 'C'):
            if (top || !tags) return false;
            --tags;
            break;
        // These control strokes, curves or color conversions. None
        // occurs in this subset of the graphics language.
        case 'i':
        case 'J':
        case 'j':
        case 'w':
        case 'M':
            if (top != 1) return false;
            break;
        case 'd':
            if (key.kind != ARRAY || top != 1) return false;
            break;
        case OP2('r', 'i'):
            if (key.kind != NAME || top) return false;
            break;
        default: return false;
        }
        key.kind = more.kind = END;
        top = 0;
    }
}

// Most pages begin with some fills and go on with something else, often with text.
// Do not paint for them.
static bool sheet_begin(Parser *p, Sheet *sheet, Course *c, Bytes code)
{
    Scene *s = p->scene;
    size_t cells = (size_t)s->width * s->height;
    if (s->depth || s->plain_paths || p->program != &s->page || p->program->first || cells > (1u << 22) ||
        code.len < (1u << 16) || code.len > (32u << 20) || !name(field(p->program->object, "Type"), "Page") ||
        (!memchr(code.data, 'q', code.len) && !memchr(code.data, '/', code.len)))
        return false;
    *sheet = (Sheet){
        .scene = s, .im = {.w = ZOOM * s->width, .h = ZOOM * s->height}, .paper = {255, 255, 255}, .counting = true};
    sheet_start(sheet, NULL, c);
    bool enough = !sheet_commands(sheet, NULL, c, code) && sheet->count == ENOUGH;
    sheet->counting = false;
    sheet->count = sheet->lookups = 0;
    sheet_start(sheet, NULL, c);
    if (!enough) reset(&sheet->templates);
    return enough;
}

static void sheet_drop(Sheet *sheet)
{
    reset(&sheet->templates);
    mem_free(sheet->im.data);
    sheet->im.data = NULL;
}

// 1 if the page is painted, 0 if it has to be done in another way, -1 if it cannot be.
static int sheet_end(Parser *p, Sheet *sheet, const Course *c)
{
    Scene *s = p->scene;
    size_t cells = (size_t)s->width * s->height;
    bool ok = !c->depth && !c->tags && sheet->im.data;
    if (ok) {
        // Keep four independent subcells for overlapping edges. Each
        // subcell is integrated analytically before source-over.
        Byte *dst = sheet->im.data;
        for (int y = 0; y < s->height; ++y) {
            const Byte *row = sheet->im.data + 3 * (size_t)ZOOM * y * sheet->im.w;
            for (int x = 0; x < s->width; ++x) {
                unsigned r = 0, g = 0, blue = 0;
                for (int j = 0; j < ZOOM; ++j)
                    for (int i = 0; i < ZOOM; ++i) {
                        const Byte *a = row + 3 * (j * sheet->im.w + ZOOM * x + i);
                        r += a[0];
                        g += a[1];
                        blue += a[2];
                    }
                *dst++ = (Byte)((r + ZOOM * ZOOM / 2) / (ZOOM * ZOOM));
                *dst++ = (Byte)((g + ZOOM * ZOOM / 2) / (ZOOM * ZOOM));
                *dst++ = (Byte)((blue + ZOOM * ZOOM / 2) / (ZOOM * ZOOM));
            }
        }
        sheet->im.w = s->width;
        sheet->im.h = s->height;
        Byte *small = mem_resize(sheet->im.data, cells, 3);
        if (small) sheet->im.data = small;
    }
    Batch *b = ok ? take(&s->arena, 1, sizeof *b) : NULL;
    if (!b || !batch_bitmap(s, b, sheet->im)) {
        sheet_drop(sheet);
        return 0;
    }
    sheet->im.data = NULL;
    sheet_drop(sheet);
    Draw *op = emit(p, BATCH);
    if (!op) return -1;
    op->batch = b;
    s->packed = true;
    return 1;
}

static int sheet_page(Parser *p, Bytes code)
{
    Sheet sheet;
    Course c;
    if (!sheet_begin(p, &sheet, &c, code)) return 0;
    if (sheet_commands(&sheet, NULL, &c, code)) return sheet_end(p, &sheet, &c);
    sheet_drop(&sheet);
    return 0;
}

static bool end_flow(Scene *s, Fragments *frags)
{
    bool ok = flate_end(frags->flow);
    frags->flow = NULL;
    s->flowing = false;
    return ok;
}

static bool interrupted(const Fragments *frags, int count)
{
    for (int i = 0; i < count; ++i)
        if (atomic_load_explicit(&frags->part[i].interrupted, memory_order_acquire)) return true;
    return false;
}

static bool execute(Parser *p, Buffer *data, Fragments *frags)
{
    Scene *s = p->scene;
    if (!frags) {
        int ready = sheet_page(p, bytes(data));
        if (ready) return ready > 0;
        return commands(p, bytes(data), true, !s->plain_paths);
    }
    frags->part[0].bytes = *data;
    *data = (Buffer){0};
    Pool *pool = file_pool(s->file);
    size_t skip = 0;
    int got = 0;
    bool joined[FLATE_FRAGMENTS + 1] = {false}, marks = false;
    for (int i = 0; i <= frags->count; ++i) {
        Chunk *part = frags->part + i;
        Buffer *current = &part->bytes;
        size_t used = 0;
        // Pages of tiny marks have them collected ahead by other threads.
        int need = i + 1 + (marks ? 1 + pool_threads(pool) / 2 : 0);
        for (; got < need && got < frags->count; ++got) {
            Buffer *next = &frags->part[got + 1].bytes;
            bool first;
            if (!flate_next(frags->flow, next, &first)) return false;
            if (!next->len) {
                frags->count = got;
                break;
            }
            if (s->decoded > MAX_READ - next->len) return false;
            s->decoded += next->len;
            joined[got + 1] = !first;
            size_t from = boundary(bytes(next));
            frags->ahead[got + 1] = (PointsAhead){.text = bytes(next), .from = from};
            if (marks && from) submit(pool, frags->scan + got + 1, points_ahead, frags->ahead, got + 1, true);
            else frags->scan[got + 1] = (Ticket){.done = true, .valid = true};
        }
        const bool final = i == frags->count;
        if ((i && !receive_ticket(pool, frags->scan + i)) || interrupted(frags, i)) return false;
        if (!final && current->len) {
            Buffer *next = &part[1].bytes;
            if (!joined[i + 1] && !append(current, "\n", 1, MAX_PROGRAM)) return false;
            used = frags->ahead[i + 1].from;
            if (!append(current, next->data, used ? used : next->len, MAX_PROGRAM)) return false;
            if (!used) {
                // No mark ends where the next one begins. Read them as one.
                const Buffer both = *current;
                *current = *next;
                *next = both;
                current->len = 0;
                used = skip;
            }
        }
        atomic_init(&part->readers, 1);
        atomic_init(&part->interrupted, false);
        part->flow = frags->flow;
        p->chunk = part;
        p->ahead = frags->ahead + i;
        p->ahead->text = bytes(current);
        const Draw *before = p->program->last;
        bool valid = !current->len || commands(p, (Bytes){current->data + skip, current->len - skip}, final, true);
        p->ahead = NULL;
        // Only batches still read the text, and count as its readers.
        chunk_release(part);
        if (!valid) { return false; }
        marks = p->program->last && p->program->last != before && p->program->last->kind == POINTS;
        skip = used;
    }
    return end_flow(s, frags) && !interrupted(frags, frags->count + 1);
}

// A very compressible content stream can consist mostly of separators.
// Sample only to choose the storage strategy. Decode every byte and
// verify the checksum before any compacted program is interpreted.
static bool padded(Bytes raw)
{
    if (raw.len < 512) return false;
    Byte prefix[4096];
    size_t n = flate_peek(raw, prefix, sizeof prefix), spaces_seen = 0;
    for (size_t j = 0; j < n; ++j) spaces_seen += white(prefix[j]);
    return spaces_seen >= sizeof prefix * 3 / 4;
}

// ---- Text in pieces ------------------------------------------------------
static bool ends_mark(const Byte *p, size_t n)
{
    switch (*p) {
    case 'Q':
    case 'S':
    case 's':
    case 'n':
    case 'F': return n == 1;
    case 'f':
    case 'B':
    case 'b': return n == 1 || p[1] == '*';
    case 'E': return n == 2 && p[1] == 'T';
    case 'D': return n == 2 && p[1] == 'o';
    default: return false;
    }
}

// The end of the last operator that finishes a mark, if what follows reads like a
// program: not the inside of a string, of a comment or of the data of a picture.
// The parser finds out if it was one all the same.
static size_t last_mark(Bytes text)
{
    enum { TOKENS = 32, TRIES = 64, NEAR = 4096 };
    const Byte *d = text.data;
    int tries = 0;
    // The line that was looked at last, and its first comment. A text can be one line.
    size_t line = SIZE_MAX, note = 0;
    for (size_t to = text.len, from; to > 2 && tries < TRIES; to = from) {
        // The word before to, between two white characters.
        while (to && !white(d[to - 1])) --to;
        while (to && white(d[to - 1])) --to;
        for (from = to; from && !white(d[from - 1]); --from) {}
        if (to == text.len || !from || to - from > 2) continue;
        if (!ends_mark(d + from, to - from)) continue;
        ++tries;
        if (line >= from) {
            for (line = from; line && d[line - 1] != '\n' && d[line - 1] != '\r';) --line;
            const Byte *sign = memchr(d + line, '%', from - line);
            note = sign ? (size_t)(sign - d) : from;
        }
        if (note < from) continue;
        Lexer after = {d + to, d + (text.len - to < NEAR ? text.len : to + NEAR)};
        bool good = true;
        for (int i = 0; good && i < TOKENS; ++i) {
            Obj v = token(&after);
            if (v.kind == END) break;
            good = after.p == after.end || (v.kind > INVALID && (v.kind != KEYWORD || v.raw.len < 4));
        }
        if (good) return to;
    }
    return 0;
}

// The streams of a program are read as one text. Each is plain here or packed by Flate:
// other filters in front of that are taken off.
typedef struct {
    Bytes data;
    Buffer own;  // of the data, if they are not in the file
    bool packed;
} Piece;
typedef struct {
    Piece *v;
    int n, room;
    size_t size, own;  // of all data, and of those that are not in the file
} Contents;

static void contents_close(Contents *c)
{
    while (c->n) discard(&c->v[--c->n].own);
    mem_free(c->v);
    *c = (Contents){0};
}

static bool contents_put(Contents *c, Piece piece)
{
    if (c->n == c->room) {
        const int room = c->room ? 2 * c->room : 4;
        Piece *v = mem_resize(c->v, (size_t)room, sizeof *v);
        if (!v) return false;
        c->v = v;
        c->room = room;
    }
    c->v[c->n++] = piece;
    c->size += piece.data.len;
    c->own += piece.own.cap;
    return true;
}

static bool contents_add(Contents *c, File *file, Obj stream)
{
    Payload s;
    if (!stream_open(file, stream, &s)) return false;
    // Some producers leave null pieces in a split Contents array,
    // including a Filter entry but no bytes to pass to the filter.
    if (!s.data.len) return true;
    bool ok = stream_front(file, &s);
    if (ok && s.count && !stream_flate(&s)) ok = stream_strip(file, &s, 0, MAX_PROGRAM);
    ok = ok && s.own.cap <= MAX_PROGRAM - c->own && contents_put(c, (Piece){s.data, s.own, s.count});
    if (!ok) stream_close(&s);
    return ok;
}

static bool contents_list(Contents *c, File *file, Obj streams)
{
    // A page can name the same stream many times.
    enum { SEEN = 256 };
    struct {
        int id, generation, at;
    } seen[SEEN] = {{0}}, *old;
    Lexer s = elements(streams);
    for (Obj v = object(&s); v.kind; v = object(&s)) {
        if (v.kind != REF || c->n == MAX_DRAWS) return false;
        old = seen + (unsigned)v.id % SEEN;
        if (old->id && old->id == v.id && old->generation == v.generation) {
            Piece again = c->v[old->at];
            again.own = (Buffer){0};
            if (!contents_put(c, again)) return false;
            continue;
        }
        const int at = c->n;
        if (!contents_add(c, file, v)) return false;
        if (c->n == at) continue;
        old->id = v.id;
        old->generation = v.generation;
        old->at = at;
    }
    return true;
}

static bool contents_open(Contents *c, File *file, Obj streams)
{
    *c = (Contents){0};
    return streams.kind == ARRAY ? contents_list(c, file, streams)
                                 : streams.kind == DICT && contents_add(c, file, streams);
}

// The pieces of one stream. If there is another thread, it decodes the next one meanwhile.
enum { PIECE = 1 << 18 };
typedef struct {
    Pool *pool;  // or NULL
    Pieces *flow;
    Buffer text;
    size_t used;
    bool more, ok;
    Ticket ticket;
} Feed;

static bool decode_ahead(void *ctx, int index, int slot)
{
    (void)index;
    (void)slot;
    Feed *f = ctx;
    f->used = f->text.len;
    f->ok = pieces_next(f->flow, &f->text, &f->used, PIECE, &f->more);
    return true;
}

static bool feed_begin(Feed *f, Bytes raw)
{
    f->flow = pieces_open(raw);
    f->text.len = 0;
    if (f->flow && f->pool) submit(f->pool, &f->ticket, decode_ahead, f, 0, true);
    return f->flow;
}

// Put the next bytes behind what is left of the text.
static bool feed_next(Feed *f, Buffer *text, size_t *used, size_t size, bool *more)
{
    if (!f->pool) return pieces_next(f->flow, text, used, size, more);
    if (*used) {
        text->len -= *used;
        memmove(text->data, text->data + *used, text->len);
        *used = 0;
    }
    size_t want = text->len + size;
    do {
        if (!receive_ticket(f->pool, &f->ticket) || !f->ok ||
            (f->text.len > f->used && !append(text, f->text.data + f->used, f->text.len - f->used, MAX_PROGRAM)))
            return false;
        *more = f->more;
        if (*more) submit(f->pool, &f->ticket, decode_ahead, f, 0, true);
    } while (*more && text->len < want);
    return true;
}

// Streams which follow each other are one text. Read it as it is decoded, a piece at a
// time, and forget what is read. Try to paint a sheet first.
static bool read_pieces(Parser *p, const Contents *c, bool try)
{
    Scene *s = p->scene;
    Buffer text = {0};
    size_t used = 0, size = PIECE;
    Sheet sheet;
    Course course;
    Pool *pool = file_pool(s->file);
    Feed feed = {.pool = begin_brief(pool) ? pool : NULL};
    bool ok = true, sheeted = false;
    const size_t decoded = s->decoded;
    for (int i = 0; ok && i < c->n; ++i) {
        ok = (!i || append(&text, "\n", 1, MAX_PROGRAM)) && feed_begin(&feed, c->v[i].data);
        s->miscut |= !ok;
        for (bool more = true; ok && more;) {
            size_t before = text.len - used;
            ok = feed_next(&feed, &text, &used, size, &more) && (s->decoded += text.len - used - before) <= MAX_READ;
            s->miscut |= !ok;
            p->partial = more || i + 1 < c->n;
            Bytes part = {text.data + used, text.len - used};
            if (ok && p->partial) part.len = last_mark(part);
            if (!ok || (p->partial && !part.len)) {
                size *= 2;
                continue;
            }
            if (try) sheeted = sheet_begin(p, &sheet, &course, part);
            try = false;
            ok = sheeted ? sheet_commands(&sheet, NULL, &course, part) : commands(p, part, true, !s->plain_paths);
            used += part.len;
            size = PIECE;
        }
        if (!ok) pause_brief(feed.pool);  // before what it reads and writes goes
        pieces_close(feed.flow);
    }
    pause_brief(feed.pool);
    p->partial = false;
    discard(&feed.text);
    discard(&text);
    if (!sheeted) return ok;
    int done = ok ? sheet_end(p, &sheet, &course) : 0;
    if (!ok) sheet_drop(&sheet);
    if (done || s->miscut) return done > 0;
    s->decoded = decoded;
    return read_pieces(p, c, false);
}

enum { LARGE_TEXT = 32 << 20 };  // in the file
// A long text of Flate streams, unless it is so long that several threads decode it
// or its marks are so long that it cannot be divided.
static bool long_text(const Parser *p, const Contents *c)
{
    enum { SAMPLE = 1 << 16, SHORT = 512 };
    const Scene *s = p->scene;
    const bool flows = c->n <= FLATE_FRAGMENTS && !s->flowing && pool_threads(file_pool(s->file)) > 1;
    if (!page_text(p) || s->contiguous || c->size < (128u << 10) || c->size / (size_t)c->n < SHORT ||
        (c->size >= LARGE_TEXT && flows) || (c->v[0].packed && padded(c->v[0].data)))
        return false;
    int most = 0;
    for (int i = 0; i < c->n; ++i) {
        if (!c->v[i].packed) return false;
        if (c->v[i].data.len > c->v[most].data.len) most = i;
    }
    Byte *text = mem_new(SAMPLE, 1);
    if (!text) return false;
    bool short_marks = last_mark((Bytes){text, flate_peek(c->v[most].data, text, SAMPLE)}) > 0;
    mem_free(text);
    return short_marks;
}

static Fragments *split_large(Scene *s, const Bytes *input, int streams, size_t limit)
{
    size_t size = 0;
    int most = 0;
    for (int i = 0; i < streams; ++i) {
        size += input[i].len;
        if (input[i].len > input[most].len) most = i;
    }
    // Streaming overlaps inflate with parsing. For small inputs the
    // extra copies at token boundaries cost more than a single buffer.
    if (s->contiguous || s->flowing || size < LARGE_TEXT) return NULL;
    Fragments *frags = take(&s->arena, 1, sizeof *frags);
    if (!frags) return NULL;
    *frags = (Fragments){.next = s->fragments};
    // Tiny marks let go of their text at once. Sample the beginning only to
    // choose the size of the fragments.
    enum { SAMPLE = 1 << 16 };
    Byte *text = mem_new(SAMPLE, 1);
    if (!text) return NULL;
    bool marks = points_sample((Bytes){text, flate_peek(input[most], text, SAMPLE)});
    mem_free(text);
    frags->flow = (marks ? flate_fine : flate_start)(input, streams, limit, file_pool(s->file), &frags->count);
    if (!frags->flow) return NULL;
    s->flowing = true;
    return s->fragments = frags;
}

static Fragments *split_array(Scene *s, const Contents *c)
{
    Bytes raw[FLATE_FRAGMENTS];
    if (c->n < 2 || c->n > FLATE_FRAGMENTS) return NULL;
    for (int i = 0; i < c->n; ++i) {
        if (!c->v[i].packed) return NULL;
        raw[i] = c->v[i].data;
    }
    return split_large(s, raw, c->n, MAX_READ);
}

static bool unpack_padded(Bytes raw, Buffer *out)
{
    Compact c = {.out = out, .limit = MAX_PROGRAM};
    return flate_send(raw, compact_code, &c, (size_t)8 << 30);
}

// Damaged data count up to the damage. A string that is open there has no end and no operator.
// The library's reader does not hand out the last few of these bytes, but it knows where it
// stopped, and data which end there are read in full.
static bool salvage(Scene *s, Bytes raw, Buffer *out)
{
    fz_alloc_context allocator;
    fz_context *ctx = native_fitz(&allocator);
    fz_stream *source = NULL, *data = NULL;
    const size_t before = out->len;
    bool ok = false;
    if (!ctx) return false;
    fz_var(source);
    fz_var(data);
    fz_try(ctx)
    {
        Byte part[4096];
        bool again = true;
        for (int i = 0; i < 2 && again; ++i) {
            out->len = before;
            source = fz_open_memory(ctx, raw.data, raw.len);
            data = fz_open_flated(ctx, source, 15);
            ok = true;
            for (size_t n; ok && (n = fz_read(ctx, data, part, sizeof part));) ok = append(out, part, n, MAX_PROGRAM);
            again = ok && data->error;
            raw.len = (size_t)(source->rp - raw.data);
            fz_drop_stream(ctx, data);
            fz_drop_stream(ctx, source);
            data = source = NULL;
        }
    }
    fz_always(ctx)
    {
        fz_drop_stream(ctx, data);
        fz_drop_stream(ctx, source);
    }
    fz_catch(ctx) ok = false;
    fz_drop_context(ctx);
    return s->cut = ok;
}

// Whether what follows this text starts between two of its tokens for sure, and
// not in a string, a comment or a picture.
static bool between_tokens(const Buffer *b, size_t *looked)
{
    for (; *looked < b->len; ++*looked) {
        Byte v = b->data[*looked];
        if (v == '(' || v == '<' || v == '%' || v == 'B') return false;
    }
    return true;
}

// The whole text, or the fragments in which it will come if it is very long.
static bool program_bytes(Parser *p, Contents *c, Buffer *out, Fragments **frags)
{
    Scene *s = p->scene;
    const bool page = page_text(p);
    // What came out of other filters is not there twice.
    if (c->n == 1 && !c->v->packed && c->v->own.data && c->v->own.data == c->v->data.data) {
        *out = c->v->own;
        out->len = c->v->data.len;
        c->v->own = (Buffer){0};
        return true;
    }
    if (page && (*frags = split_array(s, c))) return true;
    // Pieces that lost their blanks, which a page can name many times.
    enum { SEEN = 256 };
    struct {
        const Byte *data;
        size_t at, len;
    } seen[SEEN] = {{0}}, *old;
    size_t looked = 0;
    for (int i = 0; i < c->n; ++i) {
        const Bytes raw = c->v[i].data;
        const size_t before = out->len;
        if (before && !append(out, "\n", 1, MAX_PROGRAM)) return false;
        // An array may have very many tiny unfiltered members. Copy
        // their already bounded slices directly from the file mapping.
        if (!c->v[i].packed) {
            if (!append(out, raw.data, raw.len, MAX_PROGRAM)) return false;
            continue;
        }
        const size_t at = out->len;
        if (page && padded(raw) && between_tokens(out, &looked)) {
            old = seen + ((uintptr_t)raw.data >> 4) % SEEN;
            if (old->len && old->data == raw.data) {
                if (!reserve(out, at + old->len, MAX_PROGRAM)) return false;
                memcpy(out->data + at, out->data + old->at, old->len);
                out->len += old->len;
                continue;
            }
            if (!unpack_padded(raw, out)) return false;
            old->data = raw.data;
            old->at = at;
            old->len = out->len - at;
            continue;
        }
        if (page && i + 1 == c->n && (*frags = split_large(s, &raw, 1, MAX_READ - out->len))) return true;
        // A cell is consumed in full. Avoid the resumable decoder's
        // table setup for each short stream in a pattern hierarchy.
        if (!at && p->program->pattern) {
            if (flate(raw, out, MAX_PROGRAM, file_pool(s->file))) continue;
            out->len = 0;
        }
        if (inflate_append(s->file, raw, out, MAX_PROGRAM)) continue;
        out->len = at;
        if (!salvage(s, raw, out)) return false;
    }
    return true;
}

typedef struct Note Note;
struct Note {
    Note *next;
    Obj normal, coordinates;
    Box rect;
    bool upright;
    enum {
        SUPPLIED,
        NOTHING,
        COMMENT_ICON,
        NOTE_ICON,
        HIGHLIGHT,
        UNDERLINE,
        STRIKEOUT,
        SQUIGGLY,
        SEGMENT,
        WRITING,
        SQUARE,
        OVAL,
        POLYGON,
        POLYLINE
    } style;
    Color tint, inside;
    bool filled;
    double alpha, leader[3];
    Pen pen;             // without a width there is no outline
    signed char end[2];  // in line_ends, or -1
};

// What can be at the ends of a line (ISO 32000-1, table 176), for a pen of
// width one and a line that comes from the right. The last one is a circle.
enum { LINE_ENDS = 9 };
static const struct {
    const char *name;
    bool closed;
    int n;
    Point p[4];
} line_ends[LINE_ENDS] = {
    {"OpenArrow", false, 3, {{7.8, 4.5}, {0, 0}, {7.8, -4.5}}},
    {"ClosedArrow", true, 3, {{7.8, 4.5}, {0, 0}, {7.8, -4.5}}},
    {"ROpenArrow", false, 3, {{-7.8, 4.5}, {0, 0}, {-7.8, -4.5}}},
    {"RClosedArrow", true, 3, {{-7.8, 4.5}, {0, 0}, {-7.8, -4.5}}},
    {"Square", true, 4, {{3, 3}, {-3, 3}, {-3, -3}, {3, -3}}},
    {"Diamond", true, 4, {{3, 0}, {0, 3}, {-3, 0}, {0, -3}}},
    {"Butt", false, 2, {{0, 3}, {0, -3}}},
    {"Slash", false, 2, {{2.5, 4.3}, {-2.5, -4.3}}},
    {"Circle", true, 0, {{0, 0}}},
};

// One, three or four parts. A colour without any is none.
static bool note_color(Parser *p, Obj c, Color *color)
{
    double v[4];
    if (numbers(c, v, 4)) return cmyk_color(p, (Obj[4]){item(c, 0), item(c, 1), item(c, 2), item(c, 3)}, 4, color);
    if (numbers(c, v, 1)) v[1] = v[2] = v[0];
    else if (!numbers(c, v, 3)) return false;
    for (int i = 0; i < 3; ++i) v[i] = fmin(1, fmax(0, v[i]));
    *color = (Color){v[0], v[1], v[2]};
    return true;
}

// Bevelled, inset and cloudy borders look like solid ones here, and rounded
// corners like sharp ones, as in most viewers.
static void note_border(Parser *p, Note *n, Obj a, size_t *left)
{
    File *f = p->scene->file;
    Obj style = resolve_within(f, field(a, "BS"), left), border = resolve_within(f, field(a, "Border"), left);
    Obj width = {0}, dash = {0};
    if (style.kind == DICT) {
        width = resolve_within(f, field(style, "W"), left);
        if (name(resolve_within(f, field(style, "S"), left), "D")) dash = resolve_within(f, field(style, "D"), left);
    } else if (border.kind == ARRAY) {
        width = resolve_within(f, item(border, 2), left);
        dash = resolve_within(f, item(border, 3), left);
    }
    if (dash.kind == ARRAY) set_dash(p, dash, 0, true);
    n->pen = p->g.pen;
    n->pen.width = width.kind == NUMBER ? fmin(1000, fmax(0, width.num)) : 1;
    p->g.pen.dash = NULL;
}

// A line can stand beside the points that it measures, with leaders from them.
static void note_ends(File *f, Note *n, Obj a, size_t *left)
{
    static const char *const key[3] = {"LL", "LLE", "LLO"};
    Obj ends = resolve_within(f, field(a, "LE"), left);
    for (int i = 0; i < 2; ++i) {
        Obj end = ends.kind == ARRAY ? resolve_within(f, item(ends, i), left) : (Obj){0};
        n->end[i] = -1;
        for (int k = 0; k < LINE_ENDS; ++k)
            if (name(end, line_ends[k].name)) n->end[i] = (signed char)k;
    }
    for (int i = 0; i < 3 && n->style == SEGMENT; ++i) {
        Obj v = resolve_within(f, field(a, key[i]), left);
        if (v.kind == NUMBER) n->leader[i] = fmin(1e4, fmax(i ? 0 : -1e4, v.num));
    }
}

// What a viewer shows if an annotation has no picture (ISO 32000-1, 12.5.6).
// Other types than these most of them do not show at all.
static bool note_style(Parser *p, Note *n, Obj a, Obj type, size_t *left)
{
    static const struct {
        const char *type, *points;
        int style;
    } kinds[] = {
        {"Text", NULL, NOTE_ICON},
        {"Highlight", "QuadPoints", HIGHLIGHT},
        {"Underline", "QuadPoints", UNDERLINE},
        {"StrikeOut", "QuadPoints", STRIKEOUT},
        {"Squiggly", "QuadPoints", SQUIGGLY},
        {"Line", "L", SEGMENT},
        {"Ink", "InkList", WRITING},
        {"Square", NULL, SQUARE},
        {"Circle", NULL, OVAL},
        {"Polygon", "Vertices", POLYGON},
        {"PolyLine", "Vertices", POLYLINE},
    };
    File *f = p->scene->file;
    const char *points = NULL;
    n->style = NOTHING;
    for (size_t i = 0; i < sizeof kinds / sizeof *kinds; ++i)
        if (name(type, kinds[i].type)) {
            n->style = kinds[i].style;
            points = kinds[i].points;
        }
    if (n->style == NOTHING) return !name(type, "FreeText") && !name(type, "Stamp");
    if (points) {
        n->coordinates = resolve_within(f, field(a, points), left);
        if (n->coordinates.kind != ARRAY) {
            n->style = NOTHING;
            return true;
        }
        if (n->coordinates.raw.len >= *left) return false;
        *left -= n->coordinates.raw.len;
    }
    if (n->style == NOTE_ICON && name(resolve_within(f, field(a, "Name"), left), "Comment")) n->style = COMMENT_ICON;
    if (n->style >= SEGMENT) note_border(p, n, a, left);
    if (n->style == SEGMENT || n->style == POLYLINE) note_ends(f, n, a, left);
    // A caption would interrupt the line.
    if (n->style == SEGMENT && word(resolve_within(f, field(a, "Cap"), left), "true")) return false;
    Obj alpha = resolve_within(f, field(a, "CA"), left);
    n->alpha = alpha.kind == NUMBER ? fmin(1, fmax(0, alpha.num)) : 1;
    n->filled = n->style >= SEGMENT && note_color(p, resolve_within(f, field(a, "IC"), left), &n->inside);
    if (!note_color(p, resolve_within(f, field(a, "C"), left), &n->tint)) {
        if (n->style <= NOTE_ICON) n->tint = (Color){1, 1, 1};
        // Without a colour most viewers draw no such lines, but the others in black.
        if (n->style == SEGMENT || n->style >= POLYGON) n->pen.width = 0;
    }
    return true;
}

// Paint and outline the path, and begin another.
static bool note_mark(Parser *p, Program *form, Builder *b, const Color *inside, const Color *line, const Pen *pen)
{
    double pad = line ? 6 * pen->width : 0;
    Box *box = &form->box;
    for (int i = 0; i < b->n; ++i) {
        Point v = b->v[i].p;
        *box = (Box){fmin(box->x0, v.x - pad), fmin(box->y0, v.y - pad), fmax(box->x1, v.x + pad),
                     fmax(box->y1, v.y + pad)};
    }
    Path path;
    bool some = b->n > 0;
    if (!freeze(b, &p->scene->arena, &path)) return false;
    b->n = 0;
    for (int i = 0; some && i < 2; ++i) {
        const Color *c = i ? line : inside;
        Draw *op = c ? emit_into(p, form, i ? STROKE : FILL) : NULL;
        if (c && !op) return false;
        if (!op) continue;
        op->ink.color = *c;
        op->path = path;
        if (i) op->pen = *pen;
    }
    return true;
}

static bool icon(Parser *p, Program *form, const Note *n, Builder *b)
{
    static const Color black = {0, 0, 0};
    bool ok = rectangle(b, 1, 1, 14, 14) && note_mark(p, form, b, &n->tint, NULL, NULL) && rectangle(b, 0, 0, 16, 16) &&
              rectangle(b, 1, 15, 14, -14);
    if (n->style == COMMENT_ICON) {
        ok = ok && vertex(b, MOVE, 4, 12) && vertex(b, LINE, 12, 12) && vertex(b, LINE, 12, 4) &&
             vertex(b, LINE, 10, 6) && vertex(b, LINE, 4, 6) && close_path(b);
    } else {
        for (int i = 0; ok && i < 4; ++i) ok = rectangle(b, 4, 5 + 2 * i, 8, 1);
    }
    return ok && note_mark(p, form, b, &black, NULL, NULL);
}

// All programs give the upper edge and then the lower one, both from left to
// right, but the standard goes around from the lower left (12.5.6.10).
static bool quad(Lexer *s, Point q[4])
{
    for (int i = 0; i < 4; ++i) {
        Obj x = token(s), y = token(s);
        if (x.kind != NUMBER || y.kind != NUMBER || !(fabs(x.num) <= 1e8 && fabs(y.num) <= 1e8)) return false;
        q[i] = (Point){x.num, y.num};
    }
    double x = q[1].x - q[0].x, y = q[1].y - q[0].y;
    if (x * (q[3].x - q[2].x) + y * (q[3].y - q[2].y) >= 0) return true;
    bool rising = x * (q[2].y - q[1].y) - y * (q[2].x - q[1].x) > 0;
    Point a = q[2], b = q[3];
    q[2] = rising ? q[0] : b;
    q[3] = rising ? q[1] : a;
    if (rising) {
        q[0] = b;
        q[1] = a;
    }
    return true;
}

static Point beside(Point p, Point along, double x, Point up, double y)
{ return (Point){p.x + x * along.x + y * up.x, p.y + x * along.y + y * up.y}; }

static bool polygon(Builder *b, const Point *v, int n, bool closed)
{
    for (int i = 0; i < n; ++i)
        if (!vertex(b, i ? LINE : MOVE, v[i].x, v[i].y)) return false;
    return !closed || close_path(b);
}

static bool markup(Parser *p, Program *form, const Note *n, Builder *b, size_t *left)
{
    Lexer s = elements(n->coordinates);
    Point q[4];
    while (quad(&s, q)) {
        double w = hypot(q[3].x - q[2].x, q[3].y - q[2].y), h = hypot(q[0].x - q[2].x, q[0].y - q[2].y);
        double steps = n->style == SQUIGGLY ? ceil(7 * w / h) : 10;
        if (!(w > 1e-4 && h > 1e-4)) continue;
        if (!(steps * sizeof(Vertex) < (double)*left)) return false;
        *left -= (size_t)steps * sizeof(Vertex);
        Point along = {(q[3].x - q[2].x) / w, (q[3].y - q[2].y) / w},
              up = {(q[0].x - q[2].x) / h, (q[0].y - q[2].y) / h};
        if (n->style == HIGHLIGHT) {
            // Its ends are round.
            double k = h * sqrt(2) / 6;
            if (!vertex(b, MOVE, q[2].x, q[2].y) || !vertex(b, LINE, q[3].x, q[3].y) ||
                !cubic(b, beside(q[3], along, k, up, k), beside(q[1], along, k, up, -k), q[1]) ||
                !vertex(b, LINE, q[0].x, q[0].y) ||
                !cubic(b, beside(q[0], along, -k, up, -k), beside(q[2], along, -k, up, k), q[2]) || !close_path(b))
                return false;
        } else if (n->style == SQUIGGLY) {
            for (int i = 0; i <= (int)steps; ++i) {
                Point v = beside(q[2], along, i * h / 7, up, (i & 1) * h / 7);
                if (!vertex(b, i ? LINE : MOVE, v.x, v.y)) return false;
            }
            if (!note_mark(p, form, b, NULL, &n->tint, &(Pen){.width = h / 16, .miter = 10})) return false;
        } else {
            double y = n->style == UNDERLINE ? 1 : h / 2;
            Point band[4] = {beside(q[2], along, 0, up, y - 0.5), beside(q[3], along, 0, up, y - 0.5),
                             beside(q[3], along, 0, up, y + 0.5), beside(q[2], along, 0, up, y + 0.5)};
            if (!polygon(b, band, 4, true)) return false;
        }
    }
    return note_mark(p, form, b, &n->tint, NULL, NULL);
}

static bool strokes(Builder *b, Obj a, size_t *left)
{
    if (a.kind != ARRAY) return true;
    int first = b->n;
    Lexer s = elements(a);
    for (;;) {
        Obj x = token(&s), y = token(&s);
        if (x.kind != NUMBER || y.kind != NUMBER) break;
        if (!(fabs(x.num) <= 1e8 && fabs(y.num) <= 1e8) || *left < sizeof(Vertex) ||
            !vertex(b, b->n == first ? MOVE : LINE, x.num, y.num))
            return false;
        *left -= sizeof(Vertex);
    }
    if (b->n == first + 1) b->n = first;
    return true;
}

static bool oval(Builder *b, Point m, double w, double h)
{
    double k = 4 * (sqrt(2) - 1) / 3, u = w * k, v = h * k, x = m.x, y = m.y;
    return vertex(b, MOVE, x + w, y) && cubic(b, (Point){x + w, y + v}, (Point){x + u, y + h}, (Point){x, y + h}) &&
           cubic(b, (Point){x - u, y + h}, (Point){x - w, y + v}, (Point){x - w, y}) &&
           cubic(b, (Point){x - w, y - v}, (Point){x - u, y - h}, (Point){x, y - h}) &&
           cubic(b, (Point){x + u, y - h}, (Point){x + w, y - v}, (Point){x + w, y}) && close_path(b);
}

static bool line_end(Parser *p, Program *form, const Note *n, Builder *b, int kind, Point at, Point from)
{
    double x = from.x - at.x, y = from.y - at.y, l = hypot(x, y), w = n->pen.width;
    if (kind < 0 || !(l > 1e-4)) return true;
    Point along = {x / l * w, y / l * w}, up = {-y / l * w, x / l * w}, v[4];
    int count = line_ends[kind].n;
    bool closed = line_ends[kind].closed;
    for (int i = 0; i < count; ++i) v[i] = beside(at, along, line_ends[kind].p[i].x, up, line_ends[kind].p[i].y);
    if (!(count ? polygon(b, v, count, closed) : oval(b, at, 3 * w, 3 * w))) return false;
    Pen pen = n->pen;
    pen.dash = NULL;
    return note_mark(p, form, b, closed && n->filled ? &n->inside : NULL, &n->tint, &pen);
}

static bool figure(Parser *p, Program *form, const Note *n, Builder *b, size_t *left)
{
    Box r = n->rect;
    double w = (r.x1 - r.x0 - n->pen.width) / 2, h = (r.y1 - r.y0 - n->pen.width) / 2;
    if (n->style == SQUARE || n->style == OVAL) {
        if (!(w > 0 && h > 0)) return true;
        Point m = {(r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2};
        if (!(n->style == OVAL ? oval(b, m, w, h) : rectangle(b, m.x - w, m.y - h, 2 * w, 2 * h))) return false;
    } else if (n->style == WRITING) {
        Lexer list = elements(n->coordinates);
        for (Obj v; (v = object(&list)).kind;)
            if (!strokes(b, resolve_within(p->scene->file, v, left), left)) return false;
    } else if (!strokes(b, n->coordinates, left)) return false;
    if (!b->n) return true;
    Point a = b->v[0].p, a2 = b->v[1].p, z2 = b->v[b->n - 2].p, z = b->v[b->n - 1].p;
    double x = z.x - a.x, y = z.y - a.y, l = hypot(x, y);
    if (n->style == SEGMENT && (n->leader[0] || n->leader[1]) && l > 1e-4) {
        // The two are on the same side of the points, and the third is the gap before them.
        double sign = n->leader[0] < 0 ? -1 : 1, off = n->leader[0], gap = sign * n->leader[2];
        Point up = {-y / l, x / l}, from[2] = {a, z};
        a = beside(a, up, off, up, 0);
        z = beside(z, up, off, up, 0);
        a2 = z;
        z2 = a;
        b->n = 0;
        if (!vertex(b, MOVE, a.x, a.y) || !vertex(b, LINE, z.x, z.y)) return false;
        for (int i = 0; i < 2; ++i) {
            Point u = beside(from[i], up, gap, up, 0), v = beside(from[i], up, off + sign * n->leader[1], up, 0);
            if (!vertex(b, MOVE, u.x, u.y) || !vertex(b, LINE, v.x, v.y)) return false;
        }
    }
    if (n->style == POLYGON && !close_path(b)) return false;
    bool filled = n->filled && n->style >= SQUARE && n->style != POLYLINE, line = n->pen.width > 0;
    if (!note_mark(p, form, b, filled ? &n->inside : NULL, line ? &n->tint : NULL, &n->pen)) return false;
    return !line || (n->style != SEGMENT && n->style != POLYLINE) ||
           (line_end(p, form, n, b, n->end[0], a, a2) && line_end(p, form, n, b, n->end[1], z, z2));
}

// If it does not rotate an annotation stays upright on a page that is turned,
// with its upper left corner in its place. `m` has that corner at the origin.
static Matrix in_place(Matrix page, const Note *n, Matrix m)
{
    if (n->upright) {
        double k = hypot(page.a, page.b);
        m = concat((Matrix){page.a / k, page.c / k, -page.b / k, -page.d / k, 0, 0}, m);
    }
    m.e += n->rect.x0;
    m.f += n->rect.y1;
    return m;
}

// Fit a form into the rectangle of an annotation. An icon of ours keeps its size.
// Not to zoom (12.5.3) concerns the magnification, which is none for a picture of
// the page: most viewers fit such an annotation like the others.
static bool fitted(const Note *n, Matrix page, Matrix own, Box box, Matrix *fit)
{
    // Fit the axis-aligned envelope *after* applying the form's Matrix.
    // Normal form placement supplies that matrix and the page CTM later.
    const Box b = mapped_box(own, box);
    if (!nonempty(b)) return false;
    double x = n->style ? 1 : (n->rect.x1 - n->rect.x0) / (b.x1 - b.x0);
    double y = n->style ? 1 : (n->rect.y1 - n->rect.y0) / (b.y1 - b.y0);
    *fit = in_place(page, n, (Matrix){x, 0, 0, y, -x * b.x0, -y * b.y1});
    return x > 0 && y > 0;
}

// Reads annotations as parts of the page, up to the last one that has a long text. Returns the first
// one that has to be a mark of its own.
static bool read_notes(Parser *p, Note **notes)
{
    Scene *s = p->scene;
    const Note *last = NULL;
    for (const Note *n = *notes; n; n = n->next)
        if (!n->style && extensive(s->file, n->normal, p->resources, 0)) last = n;
    int done = 1;
    while (last && done > 0) {
        const Note *n = *notes;
        Matrix own;
        Box box;
        if (n->style) return true;
        frame(s->file, n->normal, &own, &box);
        if (fitted(n, s->page.matrix, own, box, &p->g.ctm)) done = read_here(p, n->normal, NULL);
        if (done > 0) *notes = n->next;
        if (n == last) last = NULL;
    }
    return done >= 0;
}

static bool appearance(Parser *p, const Note *n, size_t *left)
{
    Program *form;
    if (n->style) {
        form = take(&p->scene->arena, 1, sizeof *form);
        if (!form) return false;
        *form = (Program){.box = {INFINITY, INFINITY, -INFINITY, -INFINITY},
                          .matrix = IDENTITY,
                          .complete = true,
                          .inside = true,
                          .group = true,
                          .isolated = true};
        Builder b = {0};
        bool ok = n->style <= NOTE_ICON ? icon(p, form, n, &b)
                  : n->style < SEGMENT  ? markup(p, form, n, &b, left)
                                        : figure(p, form, n, &b, left);
        clear_path(&b);
        if (!ok) return false;
    } else form = subprogram(p, n->normal, NULL, false);
    if (!form) return false;
    if (!form->first) return true;
    Matrix fit;
    if (n->style > NOTE_ICON) fit = in_place(p->program->matrix, n, (Matrix){1, 0, 0, 1, -n->rect.x0, -n->rect.y1});
    else if (!fitted(n, p->program->matrix, form->matrix, form->box, &fit)) return true;
    if (!matrix_ok(fit)) return false;
    Draw *op = emit(p, FORM);
    if (!op) return false;
    op->resource = n->normal;
    op->child = form;
    op->ctm = fit;
    if (n->style) op->ink.alpha = n->alpha;
    if (n->style == HIGHLIGHT) {
        op->ink.mode = MULTIPLY;
        p->program->blends = true;
    }
    return true;
}

// A field has what it does not say itself from the one above it.
static Obj of_field(File *f, Obj a, const char *key)
{
    Obj v = get(f, a, key);
    for (int i = 0; i < 32 && missing(v) && (a = get(f, a, "Parent")).kind == DICT; ++i) v = get(f, a, key);
    return v;
}

// A string without a character, but for the mark of its encoding.
static bool blank_text(Obj v)
{
    Buffer text = {0};
    bool blank = v.kind == STRING && v.raw.len <= 16 && unquote(v, &text, 16) &&
                 (!text.len || (text.len == 2 && !memcmp(text.data, "\xfe\xff", 2)));
    discard(&text);
    return blank;
}

// A form field without a picture would get one from the viewer. It shows
// nothing if it has no value, no caption, no background and no border.
static bool blank_field(File *f, Obj a)
{
    Obj look = get(f, a, "MK");
    if (!missing(get(f, look, "BG")) || !missing(get(f, look, "BC")) || !missing(get(f, look, "CA"))) return false;
    for (int i = 0; i < 32; ++i) {
        Obj v = get(f, a, "V");
        if (!missing(v) && !blank_text(v) && !name(v, "Off")) return false;
        a = get(f, a, "Parent");
        if (a.kind != DICT) return missing(a);
    }
    return false;
}

// The numbers of a rectangle can be objects of their own.
static bool corners(File *f, Obj v, size_t *left, Box *b)
{
    double c[4];
    if (v.kind != ARRAY) return false;
    Lexer s = elements(v);
    for (int i = 0; i < 4; ++i) {
        v = object(&s);
        if (!v.kind) return false;
        v = resolve_within(f, v, left);
        c[i] = v.kind == NUMBER ? fmin(1e30, fmax(-1e30, v.num)) : 0;
    }
    *b = (Box){fmin(c[0], c[2]), fmin(c[1], c[3]), fmax(c[0], c[2]), fmax(c[1], c[3])};
    return token(&s).kind == END;
}

// Decide which pictures the viewer needs before reading the page. Keep
// their order, but run the forms last, above all marks in the contents.
static bool annotations(Parser *p, Obj list, Note **tail)
{
    File *f = p->scene->file;
    // Objects are parsed again at every look, and a short value can lie
    // behind megabytes of padding, so limit how much is read.
    size_t left = 64u << 20;
    list = resolve_within(f, list, &left);
    if (list.kind != ARRAY) return list.kind != INVALID;
    // The form can ask the viewer to draw all of its fields anew.
    Obj redraw = get(f, get(f, catalog(f), "AcroForm"), "NeedAppearances");
    Lexer s = elements(list);
    for (int n = 0; left && n < 65536; ++n) {
        Obj a = object(&s);
        if (!a.kind) return true;
        a = resolve_within(f, a, &left);
        if (a.kind == INVALID || a.raw.len > left) return false;
        if (a.kind != DICT) continue;
        left -= a.raw.len;
        Obj type = resolve_within(f, field(a, "Subtype"), &left), v = resolve_within(f, field(a, "F"), &left);
        long long flags = v.kind == NUMBER && fabs(v.num) < 1e15 ? (long long)v.num : 0;
        enum { HIDDEN = 2, NO_ROTATE = 16, NO_VIEW = 32 };
        bool visible, note = name(type, "Text"), field_ = name(type, "Widget");
        if (flags & (HIDDEN | NO_VIEW) || name(type, "Popup")) continue;
        if (!shown(p->scene, a, &visible)) return false;
        if (!visible) continue;
        // Buttons keep their pictures then, and an empty text needs none.
        if (field_ && !missing(redraw) && !word(redraw, "false") && !name(of_field(f, a, "FT"), "Btn")) {
            if (!blank_field(f, a)) return false;
            continue;
        }
        Obj normal = resolve_within(f, field(resolve_within(f, field(a, "AP"), &left), "N"), &left);
        if (normal.kind == INVALID || normal.raw.len > left) return false;
        left -= normal.raw.len;
        Lexer inside = elements(normal);
        bool make = normal.kind != DICT || !token(&inside).kind;
        if (!make && !field(normal, "BBox").kind) {
            // A button has a picture for each of its states, or none for some.
            Obj state = resolve_within(f, field(a, "AS"), &left);
            normal = state.kind == NAME ? resolve_within(f, named_field(normal, state), &left) : (Obj){0};
            if (normal.kind == INVALID) return false;
        }
        if (make ? field_ && blank_field(f, a) : normal.kind != DICT || !normal.id) continue;
        if (make && field_) return false;
        Note *item = take(&p->scene->arena, 1, sizeof *item);
        if (!item) return false;
        *item = (Note){.normal = normal, .upright = note || (flags & NO_ROTATE)};
        bool placed = corners(f, resolve_within(f, field(a, "Rect"), &left), &left, &item->rect);
        if (make && !note_style(p, item, a, type, &left)) return false;
        if (item->style == NOTHING || (!item->coordinates.kind && (!placed || (!make && !nonempty(item->rect)))))
            continue;
        *tail = item;
        tail = &item->next;
    }
    return false;
}

// Files often say that their RGB is sRGB. It is drawn as that in any case. The
// other replacements only matter where a colour of the device is used. Black,
// with which every page begins, has to stay black.
static bool odd_defaults(Parser *p, Obj spaces_dict)
{
    static const char *const key[3] = {"DefaultGray", "DefaultRGB", "DefaultCMYK"};
    Scene *s = p->scene;
    for (int i = 0; i < 3; ++i) {
        Obj d = resolve(s->file, field(spaces_dict, key[i]));
        if (missing(d) || (i < 2 && color_plain(s, d, 2 * i + 1)) || (i == 2 && name(d, "DeviceCMYK"))) continue;
        p->odd |= (uint8_t)(1 << i);
        p->stand[i] = color_model(s, d);
        static const Obj ink[4] = {{.kind = NUMBER}, {.kind = NUMBER}, {.kind = NUMBER}, {.kind = NUMBER, .num = 1}};
        Color c;
        if (!p->stand[i] || !color_convert(p->stand[i], ink, i + 1 + (i > 0), &c) ||
            (!i && fmax(c.r, fmax(c.g, c.b)) >= 3. / 255))
            return false;
    }
    return true;
}

// Read the contents of a page, a form, a pattern or a glyph from the start to the end.
static bool read_text(Parser *p, Obj streams)
{
    Scene *s = p->scene;
    if (!odd_defaults(p, get(s->file, p->resources, "ColorSpace"))) return false;
    Contents contents;
    Buffer data = {0};
    Fragments *frags = NULL;
    bool ok = contents_open(&contents, s->file, streams) &&
              (long_text(p, &contents) ? read_pieces(p, &contents, true)
                                       : program_bytes(p, &contents, &data, &frags) &&
                                             (s->decoded += data.len) <= MAX_READ && execute(p, &data, frags));
    if (frags && frags->flow) ok = end_flow(s, frags) && ok;
    contents_close(&contents);
    discard(&data);
    return ok;
}

static bool parse(Scene *s, Program *program, State initial, Obj streams)
{
    // A page without Contents can still have visible annotations.
    bool empty = !s->depth && streams.kind == END;
    Parser *p = parser(s, program, program->resources, initial);
    if (!p) return false;
    Note *notes = NULL;
    if (!s->depth && !annotations(p, field(program->object, "Annots"), &notes)) {
        mem_free(p);
        return false;
    }
    program->draws = s->nodes;
    bool valid = empty || read_text(p, streams);
    if (!s->depth) {
        p->g = defaults();
        p->g.unit = initial.unit;
        p->hidden = false;
        p->odd = 0;
        valid = valid && read_notes(p, &notes) && (!s->dusty || settle(p));
    }
    program->draws = s->nodes - program->draws;
    if (program->thinnest) program->thinnest = fmax(program->thinnest * longest(program->matrix), 1e-300);
    if (valid && !s->depth) {
        p->g.ctm = IDENTITY;
        p->program = &s->notes;
        size_t left = 16u << 20;
        for (Note *n = notes; valid && n; n = n->next) valid = appearance(p, n, &left);
        s->notes.complete = valid;
    }
    parser_drop(p);
    program->complete = valid;
    return valid;
}

bool interpret(Scene *s, File *file, FontCache **fonts, const Page *page, FormCache **forms, bool contiguous,
               bool plain_paths, bool closed, Painter painter)
{
    // More threads need more to do at a time.
    int threads = pool_threads(file_pool(file));
    size_t part = (size_t)(threads < 16 ? threads : 16) << 20;
    *s = (Scene){.file = file,
                 .fonts = fonts,
                 .forms = forms,
                 .width = page->width,
                 .height = page->height,
                 .contiguous = contiguous,
                 .plain_paths = plain_paths,
                 .closed = closed,
                 .painter = painter,
                 .part = part};
    allow(s, 0);
    s->page = (Program){.object = page->dict, .resources = page->resources, .box = page->box, .matrix = page->ctm};
    s->notes = s->page;
    State first = defaults();
    first.unit = longest(page->ctm);
    return parse(s, &s->page, first, page->contents);
}

void scene_free(Scene *s)
{
    for (Fragments *f = s->fragments; f; f = f->next)
        for (int i = 0; i <= f->count; ++i) {
            discard(&f->part[i].bytes);
            reset(&f->ahead[i].arena);
        }
    color_drop(s->colors);
    batch_drop(s);
    dust_drop(s->dust);
    reset(&s->marks);
    reset(&s->arena);
    *s = (Scene){0};
}
