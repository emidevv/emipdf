// SPDX-License-Identifier: AGPL-3.0-or-later
#include "content.h"
#include "repeat.h"
#include "text.h"
#include "mark.h"
#include "color.h"
#include "gradient.h"
#include "samples.h"
#include "image.h"
#include "codec.h"
#include "flate.h"
#include "points.h"
#include "dash.h"
#include "swarm.h"
#include "fast.h"
#include "native_fitz.h"
#include <string.h>

#define MAX_PROGRAM (1536u << 20)   // in one piece
#define MAX_READ ((size_t)8 << 30)  // piece by piece
#define MAX_KEPT (16u << 20)        // text of a form of which the marks are kept
#define MIN_LONG (512u << 10)       // text that is called long
#define MAX_DRAWS (1u << 23)
#define MAX_SAVES 128            // in a sheet
#define MAX_STATES (1 << 20)     // saved with q, without repetitions
#define MAX_PATTERNED (1 << 20)  // letters that are filled with a pattern one by one
#define MAX_OPERANDS 64

typedef enum { GRAY, RGB, CMYK, PATTERN, PAT_GRAY, PAT_RGB, PAT_CMYK, PAT_MODEL, MODEL, NO_INK } Space;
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
    bool lent;     // the form is drawn with an opacity, a mode or a mask that its marks get from the painter
    bool dyed;     // in a cell without a color of its own or behind d1: no operator changes the color
    bool separate; // TK false lets translucent glyphs darken one another
    bool adjust;   // automatic stroke adjustment (SA)
    bool shape;    // opacity and masks belong to the shape of a mark (AIS)
    bool knocks;   // in a knockout group, where a mark without any opacity makes a hole
    bool direct;   // the innermost group is one, so that each mark replaces those before it anyway
    double unit;   // how many pixels a unit of the program is long at most
    int again;     // so many more times it has been saved
} State;

typedef struct Memo {
    struct Memo *next, *outer;
    uint64_t hash;
    State initial;
    Program program;
} Memo;

// A form whose text was read as a part of the page, how often, and how long it was.
typedef struct Opened {
    struct Opened *next;
    int id, times;
    size_t text;
    bool crowded;  // most of it are small marks that were seen and painted in pieces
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
// The marks of a text object, as far as they stand in a row under one clip. They follow this mark, which
// can hold letters of its own: so many are older.
typedef struct {
    Draw *before, *last;
    const Clip *clip;
    int letters;
    bool open, knocks;  // whether one of them may let show through what is below it
} TextRun;
typedef struct Parser {
    Scene *scene;
    Program *program;      // that gets the marks
    const struct Parser *previous;  // one level out, also for patterns and glyphs
    struct Parser *outer;  // who reads the text around a form that is read in its place
    Obj resources;
    Matrix base;           // of that form: its patterns lie in the same space
    bool isolated, knockout;  // it is such a group,
    const Draw *below;        // drawn on this mark and those before it, as far as they are not painted yet,
    Box seen;                 // and seen here at most
    State g, *stack;
    int depth, room, pending_clip;  // of the saved states, and how many the stack can hold
    bool text, hidden;
    size_t marks, hidden_at, compatibility;  // marked contents that are open, and which of them hid what is in it
    bool measured, uncolored;  // d0 or d1 was there, and it was d1
    Matrix text_m, line_m;
    Builder path, glyphs;
    struct {
        unsigned at;   // number of the last mark, if it can be joined to the next stroke
        double width;  // its original pen width
    } band;
    bool clipping_text;
    TextRun run;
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
    struct Windows *windows;  // through which a form is drawn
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
    ColorModel *stand[3];  // and what stands in for these,
    Obj stead[3];          // as definitions for pictures and compound spaces
    bool abbreviated;      // these have spaces of their own under the short names for inline pictures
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
    Bytes rest;            // the program behind the operation at hand, if that is read on its own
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
static bool lend(const Parser *p, bool glyph)
{
    const Ink *b = glyph ? &p->g.fill : &p->g.stroke;
    return p->g.lent || (!inherited(p) && (b->alpha != 1 || b->mode != NORMAL || b->mask));
}

// Whether a fill and its outline are a group.
static bool paired(Program *p, const State *g)
{
    p->lending = true;
    return p->knockout || g->lent || g->stroke.alpha != 1 || g->stroke.mode != NORMAL || g->stroke.mask;
}

// An outline that was written where the one before it was, and how many times.
typedef struct Again {
    const Vertex *outline;
    Matrix place;
    unsigned turn;
    int times;
} Again;

static Parser *parser(Scene *s, Program *program, Obj resources, State initial)
{
    Parser *p = mem_zero(1, sizeof *p);
    if (!p) return NULL;
    p->scene = s;
    p->program = program;
    p->resources = resources;
    p->previous = s->open;
    s->open = p;
    p->g = initial;
    p->text_m = p->line_m = p->base = IDENTITY;
    ++s->turn;
    return p;
}

static void parser_drop(Parser *p)
{
    p->scene->open = p->previous;
    ++p->scene->turn;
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
static bool stay(Parser *p, Ink *ink, Moved *last, Matrix place);
typedef struct {
    size_t text, cells;
} Crowd;
static Crowd herd_done(const Scene *s);
static bool herd_paint(Parser *p);
static bool close_letters(Parser *p);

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
    if (!p->thinnest || p->thinnest * fmin(a->unit, b->unit) >= ROUND_TRACE) c.unit = a->unit;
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

// Whether there is no room for so many more programs in each other. Every viewer stops somewhere.
static bool too_deep(const Scene *s, int more)
{
    return s->depth - s->here + more >= MAX_CALLS || mem_stack_over();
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
            if (too_deep(s, m->program.nested)) continue;  // here not all that is in it can be there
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

// What is seen of a program that is switched off, or that lies in itself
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

// What lies too deep in others is left out.
static Program *left_out(Scene *s, bool pattern)
{
    s->lacking = true;
    return nothing(s, pattern);
}

// Whether an ink leaves no mark, as before the first pattern of a space of patterns is chosen.
static bool blank(const Scene *s, Ink ink) { return ink.pattern && ink.pattern == s->empty[true]; }

// A program is used in another one, with this matrix.
static Program *nest(Program *outer, Program *p, Matrix m)
{
    if (!p || !p->first) return p;
    if (outer->nested <= p->nested) outer->nested = p->nested + 1;
    if (!p->pattern) outer->lines |= p->lines;
    double width = p->thinnest * longest(m);
    if (p->thinnest && (!outer->thinnest || width < outer->thinnest)) outer->thinnest = fmax(width, 1e-300);
    return p;
}

static Program *glyph_from(Parser *parent, Obj dict, Obj res, State initial)
{
    Scene *s = parent->scene;
    bool cycle = false;
    Program *p = recall(s, dict, res, &initial, false, &cycle);
    if (cycle) return nothing(s, false);
    if (!p || p->complete) return p;
    // The box in the font and in d1 does not clip. A million em is plenty.
    const Matrix m = p->matrix = font_space(parent->g.font);
    const double far = 1e6 / fmax(fmax(fabs(m.a), fabs(m.b)), fmax(fabs(m.c), fabs(m.d)));
    p->box = (Box){-far, -far, far, far};
    p->glyph = p->inside = true;
    initial.unit *= longest(m);
    ++s->depth;
    bool valid = matrix_ok(m) && parse(s, p, initial, dict);
    --s->depth;
    return valid ? p : NULL;
}

// A Type 3 glyph that is more than one filled outline is a small program. It
// starts with the colors of the text, and d1 at its start leaves it with the
// color for fills alone.
static Program *glyph_program(Parser *parent, Obj dict, Matrix placed)
{
    Scene *s = parent->scene;
    const State *g = &parent->g;
    Obj res = font_resources(g->font);
    if (missing(res)) res = parent->resources;
    if (res.kind && res.kind != DICT) return NULL;
    if (too_deep(s, 1)) return left_out(s, false);
    State initial = defaults();
    initial.fill.color = g->fill.color;
    initial.stroke.color = g->stroke.color;
    initial.fill.pattern = g->fill.pattern;
    initial.stroke.pattern = g->stroke.pattern;
    initial.fill_space = initial.stroke_space = RGB;
    const Matrix own = font_space(g->font), there = concat(placed, own);
    if (!stay(parent, &initial.fill, parent->moved, there) || !stay(parent, &initial.stroke, parent->moved + 1, there))
        return NULL;
    initial.lent = lend(parent, true);
    initial.dyed = g->dyed;
    initial.knocks = g->knocks;
    initial.direct = g->direct;
    if (inherited(parent)) {
        initial.fill.alpha = g->fill.alpha;
        initial.stroke.alpha = g->stroke.alpha;
        initial.fill.mode = initial.stroke.mode = g->fill.mode;
    }
    initial.unit = s->depth < FINE_DEPTH ? g->unit * longest(placed) : 0;
    Program *p = glyph_from(parent, dict, res, initial);
    if (p && p->lines) {
        // Only for lines and texts the rest of the state around matters (ISO 32000-1, 9.6.5).
        initial.pen = g->pen;
        initial.adjust = g->adjust;
        initial.leading = g->leading;
        initial.char_space = g->char_space;
        initial.word_space = g->word_space;
        initial.hscale = g->hscale;
        initial.rise = g->rise;
        initial.text_mode = g->text_mode;
        initial.separate = g->separate;
        p = glyph_from(parent, dict, res, initial);
    }
    return nest(parent->program, p, placed);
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
    Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    if (d->kind == FORM && d->child && own_opacities(d->child)) {
        // Its group is as large as the program that it lies in, however little it paints.
        for (const Draw *e = d->child->first; e; e = e->next) b = hull(b, mark_box(e));
        return b;
    }
    if (d->kind == FORM && d->child) return mapped_box(concat(d->ctm, d->child->matrix), d->child->box);
    if (d->kind == IMAGE) return mapped_box(d->ctm, (Box){0, 0, 1, 1});
    if (d->kind != FILL && (d->kind != STROKE || !(d->pen.width > 0)))
        return (Box){-INFINITY, -INFINITY, INFINITY, INFINITY};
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

// Where the pixels lie in a form is not known yet: this is its box and about a pixel around it.
// unit: how many pixels a unit is long.
static Box widened(double unit, Box b)
{
    const double pixel = unit > 0 ? 1 / unit : 0;
    const double x = fmax(pixel, .01 * (b.x1 - b.x0)), y = fmax(pixel, .01 * (b.y1 - b.y0));
    return (Box){b.x0 - x, b.y0 - y, b.x1 + x, b.y1 + y};
}

// Leave out the marks of a program that lie beyond its box: it can be drawn very many times. Do all
// the others lie within the box? Then it clips nothing.
static bool only_inside(Program *p, double unit)
{
    const Box around = widened(unit, p->box);
    Draw **next = &p->first;
    bool inside = true;
    p->last = NULL;
    for (Draw *d = p->first; d; d = d->next) {
        const Box b = mark_box(d);
        if (b.x1 < around.x0 || b.x0 > around.x1 || b.y1 < around.y0 || b.y0 > around.y1) continue;
        inside = inside && contains(p->box, b);
        *next = p->last = d;
        next = &d->next;
    }
    *next = NULL;
    return inside;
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
bool picture_masked(File *file, Obj image)
{ return !missing(get(file, image, "SMask")) || get(file, image, "SMaskInData").num > 0; }

static bool vast(File *file, Obj image)
{
    enum { VAST = 8192 };
    return get(file, image, "Width").num >= VAST && get(file, image, "Height").num >= VAST;
}

// Marks that hide all there is beneath them look the same in a knockout group as in
// any other. Those that let something through may only cover what the group is drawn on.
static bool hiding(File *file, const Program *p, int depth, int *left);
static bool opaque_letters(const Letters *l, int *left)
{
    for (; l; l = l->next)
        for (int i = 0; i < l->n; ++i)
            if (--*left < 0 || l->v[i].hand->alpha != 1) return false;
    return true;
}
static bool hiding_mark(File *file, const Draw *d, int depth, int *left)
{
    const Ink ink = d->ink;
    return --*left >= 0 && ink.alpha == 1 && ink.mode == NORMAL && !ink.mask &&
           (d->kind != LETTERS || opaque_letters(d->letters, left)) &&
           (d->kind != FORM || d->stroke_alpha == 1) &&
           (d->kind != IMAGE || d->samples || !picture_masked(file, d->resource)) &&
           (!d->child || hiding(file, d->child, depth + 1, left)) &&
           (!ink.pattern || ink.pattern->shading.kind || hiding(file, ink.pattern, depth + 1, left));
}
static bool hiding(File *file, const Program *p, int depth, int *left)
{
    if (!p || depth > 8) return false;
    for (const Draw *d = p->first; d; d = d->next)
        if (!hiding_mark(file, d, depth, left)) return false;
    return true;
}
// Whether a mark is one element of the group around it. The marks of a form that is no group are its elements,
// and so are the glyphs of a text and the marks of a batch.
static bool single_element(const Draw *d)
{ return d->kind == FORM ? d->child->group : d->kind == FILL || d->kind == STROKE || d->kind == SHADING || d->kind == IMAGE; }

// Whether a knockout group is like any other: all its marks hide what is beneath them. What an opacity
// that belongs to the shape of a mark lets through is the same in both (ISO 32000-1, 11.4.6).
static bool knocks_nothing(File *file, const Program *p, int depth, int *left)
{
    if (depth > 8) return false;
    if (!depth && p->first && p->first == p->last && single_element(p->first)) return true;
    for (const Draw *d = p->first; d; d = d->next) {
        Draw mark = *d;
        if (d->shaped) {
            mark.ink.alpha = mark.stroke_alpha = 1;
            mark.ink.mask = NULL;
        }
        if (d->child && d->child->shaped) {
            if (!knocks_nothing(file, d->child, depth + 1, left)) return false;
            mark.child = NULL;
        }
        if (!hiding_mark(file, &mark, depth, left)) return false;
    }
    return true;
}
// Batches hide it, too, but are only painted on the page itself.
bool mark_hides(File *file, const Draw *d)
{
    int left = 4096;
    return d->kind != BATCH && hiding_mark(file, d, 0, &left);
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
    if (too_deep(p->scene, 1 + ink->pattern->nested)) {
        ink->pattern = left_out(p->scene, true);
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
    if (!visible) return pattern || mask ? NULL : nothing(s, false);
    if (too_deep(s, 1)) return left_out(s, pattern);
    Obj group = get(file, dict, "Group");
    if (!name(get(file, group, "S"), "Transparency")) group = (Obj){0};
    State initial = (pattern || mask) ? defaults() : parent->g;
    if (pattern && (parent->g.dyed || get(file, dict, "PaintType").num == 2)) {
        if (color->color.r >= 0) {
            Program *stencil = subprogram(parent, dict, &(Ink){.color = {-1, -1, -1}}, false);
            Program *dyed = repeat_ink(s, &parent->palette, stencil, color->color, MAX_DRAWS);
            if (dyed) return dyed;
        }
        initial.fill.color = initial.stroke.color = color->color;
        initial.fill_space = initial.stroke_space = RGB;
        initial.dyed = true;
    }
    if (initial.fill.pattern || initial.stroke.pattern) {
        Matrix m;
        Box box;
        frame(file, dict, &m, &box);
        m = concat(initial.ctm, m);
        if (!stay(parent, &initial.fill, parent->moved, m) || !stay(parent, &initial.stroke, parent->moved + 1, m))
            return NULL;
    }
    const bool knockout = !pattern && word(get(file, group, "K"), "true");
    initial.knocks |= knockout;
    if (pattern || mask || !missing(group)) initial.direct = knockout;
    initial.ctm = pattern ? parent->base : IDENTITY;
    initial.clip = NULL;
    initial.lent = pattern || mask || !missing(group) ? 0 : lend(parent, false);
    // What a group is drawn with applies to it as a whole.
    if (!missing(group) || !inherited(parent)) {
        initial.fill.mode = initial.stroke.mode = NORMAL;
        initial.fill.alpha = initial.stroke.alpha = 1;
    }
    initial.fill.own = initial.stroke.own = 0;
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
    if (!missing(group)) {
        // Colours blend in RGB, the space of the picture, also in a page or a
        // group that names another one, as in most viewers.
        p->group = true;
        p->isolated = word(get(file, group, "I"), "true");
        p->knockout = knockout;
    }
    initial.unit *= longest(p->matrix);
    // Cells of less than two pixels are seen as a tint, which wider lines would
    // make darker. Here all lines count as too fine to be seen.
    if (pattern && fmin(p->dx, p->dy) * initial.unit < 2) initial.unit *= 1e-9;
    ++s->depth;
    const bool valid = parse(s, p, initial, dict);
    --s->depth;
    int left = 65536;
    if (!valid) return NULL;
    p->knockout = p->knockout && !knocks_nothing(file, p, 0, &left);
    if (p->knockout && p->shaped) return NULL;
    p->inside = only_inside(p, initial.unit) && !pattern && !mask;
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

// Rectangles that tile a box have no interior boundary, with either
// fill rule. Require the entire side to coincide, without overlap.
static bool tiled_box(Path path, Matrix m, Box inside)
{
    if (!matrix_ok(m) || !axial(m)) return false;
    Box whole = {0};
    for (int i = 0, end; i < path.n; i = end) {
        for (end = i + 1; end < path.n && path.v[end].verb != MOVE; ++end)
            if (end - i >= 6) return false;
        Box b;
        if (!path_box((Path){path.v + i, end - i}, &b)) return false;
        if (!i) whole = b;
        else {
            const bool across = b.y0 == whole.y0 && b.y1 == whole.y1 && (b.x0 == whole.x1 || b.x1 == whole.x0);
            const bool down = b.x0 == whole.x0 && b.x1 == whole.x1 && (b.y0 == whole.y1 || b.y1 == whole.y0);
            if (!across && !down) return false;
            whole = hull(whole, b);
        }
    }
    return contains(mapped_box(m, whole), inside);
}

// Whether a clip takes nothing from what can be seen. A long stack has upright clips cut as
// exactly as others.
static bool cuts_nothing(const Parser *p, Path path, Matrix ctm, bool even)
{
    const Clip *c = p->g.clip;
    const Box all = visible(p, c), exact = c ? c->tight : all, inside = shrunk(p, all);
    Box tight, seen;
    const bool upright = clip_boxes(p, path, ctm, &tight, &seen);
    if (!nonempty(all) || !contains(seen, inside)) return false;
    if (upright) return contains(tight, shrunk(p, exact));
    if (path.n >= 8 && tiled_box(path, on_page(p) ? concat(p->scene->page.matrix, ctm) : ctm, shrunk(p, exact)))
        return true;
    if (on_page(p)) return surrounds(path, concat(p->scene->page.matrix, ctm), even, inside);
    // A slanted side close to the box could shade a pixel that the box shows whole.
    return surrounds(path, ctm, even, widened(p->g.unit, all));
}

// The clip of the last mark, or one around that, if it is the same as this one. Many programs write a clip
// anew for each mark in it.
static Clip *same_clip(const Parser *p, const Clip *all, Path path, Matrix ctm, bool even, bool shown)
{
    enum { FEW = 8 };
    const Clip *c = p->program->last ? p->program->last->clip : NULL;
    for (int i = 0; c && c->parent != p->g.clip && i < FEW; ++i) c = c->parent;
    if (!c || c->parent != p->g.clip || whole_chain(c)->parent != all || c->even != even || c->shown != shown ||
        memcmp(&c->ctm, &ctm, sizeof ctm) || !same_path(c->path, path))
        return NULL;
    return (Clip *)(uintptr_t)c;
}

// Cut what follows. A clip that takes nothing is left out: without it more marks can be painted
// together. All points of an outline are looked at only here, once for each that is read.
static bool add_clip(Parser *p, Path path, Matrix ctm, bool even, bool shown)
{
    path = without_points(path);
    if (cuts_nothing(p, path, ctm, even)) return true;
    const Clip *around = p->g.clip, *all = whole_chain(p->held ? p->held : around);
    shown |= around && around->shown;
    Clip *clip = same_clip(p, all, path, ctm, even, shown);
    if (clip) {
        p->g.clip = clip;
        return true;
    }
    clip = new_clip(p, around, path, ctm, even, shown);
    if (!clip) return false;
    if (all != around) {
        Clip *whole = take(marks(p), 1, sizeof *whole);
        if (!whole) return false;
        *whole = clip_within(all, path, ctm, even);
        whole->shown = clip->shown;
        whole->seen = clip->seen;
        whole->tight = clip->tight;
        clip->whole = whole;
    }
    p->g.clip = clip;
    return true;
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
    Obj res = get(file, form, "Resources");
    if (res.kind != DICT) res = around;
    const Obj names = get(file, res, "XObject");
    const char *before = file_note(file, names, NULL);
    if (before || depth == DEEP) return before == &yes;
    file_note(file, names, &no);  // for a form that contains itself
    Lexer list = elements(names);
    for (int i = 0; i < MANY && token(&list).kind == NAME; ++i) {
        Obj v = resolve(file, object(&list));
        if (!name(get(file, v, "Subtype"), "Form") || !extensive(file, v, res, depth + 1)) continue;
        file_note(file, names, &yes);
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
    const unsigned dusted = s->dusted;
    const bool special = p->isolated || p->knockout;
    int left = lengthy ? 1 << 14 : 256;
    if (special && !promised(s->file, p->resources, false, 0, &left)) s->painter.paint = NULL;
    Memo memo = {.outer = unfinished(s), .program = {.object = form}};
    s->running = &memo;
    p->palette = outer->palette;
    p->layered = outer->layered;
    p->letter_batches = outer->letter_batches;
    // The threads that prepare what comes next around it are needed here.
    const bool flowing = s->flowing;
    const Streaming reading = lengthy ? pause_stream(file_pool(s->file)) : NO_STREAM;
    s->flowing = flowing && !reading;
    bool ok = close_letters(outer) && read_text(p, form) && close_letters(p);
    s->flowing = flowing;
    resume_stream(file_pool(s->file), reading);
    outer->palette = p->palette;
    outer->layered = p->layered;
    outer->letter_batches = p->letter_batches;
    s->running = memo.outer;
    if (special) s->painter = painter;
    if (!ok || !special || changes_nothing(p)) return ok ? 1 : -1;
    if (s->parts != parts || s->dusted != dusted) {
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
// is drawn many times is read once, or a few times if it is very long, unless it is short and lies in a
// clip that is no box: the painters open a form only in a box. An annotation has no name for its form.
static int read_here(Parser *outer, Obj form, const Obj *key)
{
    enum { MOST = 1 << 16, SHORT = 1 << 12, OFTEN = 4, SPARSE = 64 };
    Scene *s = outer->scene;
    File *file = s->file;
    const State *g = &outer->g;
    // A form read inline needs room on this thread's stack only. Programs
    // kept for the painter still have the separate limit in too_deep().
    if (s->closed || !page_text(outer) || !form.id || mem_stack_over()) return 0;
    if (s->openings >= MOST && get(file, form, "Length").num < MIN_LONG) return 0;
    const bool lengthy = extensive(file, form, outer->resources, 0), in_box = boxed(outer, g->clip);
    if (!lengthy && in_box && key && comes_again(outer, *key)) return 0;
    const Obj own = get(file, form, "Group"), res = get(file, form, "Resources");
    const bool group = name(get(file, own, "S"), "Transparency"), isolated = group && word(get(file, own, "I"), "true"),
               knockout = group && word(get(file, own, "K"), "true"), first = !s->page.first && !s->parts && !s->dusty;
    if (g->fill.mask || (group && (g->fill.alpha != 1 || (g->fill.mode != NORMAL && !first)))) return 0;
    Matrix m;
    Box box;
    frame(file, form, &m, &box);
    State inner = *g;
    inner.ctm = concat(g->ctm, m);
    inner.knocks |= knockout;
    if (group) inner.direct = knockout;
    if (!nonempty(box) || !matrix_ok(m) || !matrix_ok(inner.ctm)) return 0;
    Path edge;
    if (!outline(marks(outer), box, &edge)) return -1;
    Box tight, seen;
    (void)clip_boxes(outer, edge, inner.ctm, &tight, &seen);
    seen = intersect(visible(outer, g->clip), seen);
    if (!nonempty(seen)) return 1;
    for (const Memo *memo = unfinished(s); memo; memo = memo->outer)
        if (memo->program.object.id == form.id) return 1;  // it stops there
    Opened **chain = s->opened + (unsigned)form.id % (sizeof s->opened / sizeof *s->opened), *opened = *chain;
    while (opened && opened->id != form.id) opened = opened->next;
    // One that is used again is kept, unless it is too long for that, or as good in pieces. The longer it is,
    // the more often it has to come.
    if (opened && opened->text < MAX_KEPT * (size_t)(opened->times < OFTEN ? opened->times : OFTEN) &&
        !opened->crowded && (in_box || opened->text >= SHORT))
        return 0;
    if (!opened) {
        if (!(opened = take(&s->arena, 1, sizeof *opened))) return -1;
        *opened = (Opened){.next = *chain, .id = form.id};
        *chain = opened;
        ++s->openings;
    }
    if (group) {
        inner.fill.alpha = inner.stroke.alpha = 1;
        inner.fill.mode = inner.stroke.mode = NORMAL;
    }
    const size_t decoded = s->decoded;
    const Crowd before = herd_done(s);
    ++s->depth;
    ++s->here;
    Parser *p = parser(s, outer->program, res.kind == DICT ? res : outer->resources, inner);
    int done = -1;
    if (p) {
        p->outer = outer;
        p->isolated = isolated || !key;  // what an annotation blends is blended with the paper, too
        p->knockout = knockout;
        p->below = s->page.last;
        p->seen = seen;
        p->base = inner.ctm;
        if (add_clip(p, edge, inner.ctm, false, false)) done = read_within(p, form, lengthy);
        parser_drop(p);
    }
    --s->here;
    --s->depth;
    ++opened->times;
    opened->text = s->decoded - decoded;
    const Crowd after = herd_done(s);
    opened->crowded = after.text - before.text > opened->text / 2 && after.cells - before.cells > opened->text / SPARSE;
    return done;
}

// Programs often frame a mark, like a turned line of text, with a slanted box
// that it does not touch. Without this clip it can be painted with its
// neighbours, unless they are cut and go into a layer for the clip.
// A mark reaches beyond its outline by `reach` in its own space.
enum { DEEP = 8 };
static Clip *needed(Parser *p, Path path, Matrix m, double reach)
{
    Fence *f = &p->fence;
    Clip *clip = p->g.clip;
    if (p->program->last && p->program->last->clip == clip) return clip;
    if (clip != f->of) {
        if (boxed(p, clip)) return clip;
        const Clip *chain[DEEP];
        bool slanted[DEEP], ok = true;
        int n = 0, last = 0;
        *f = (Fence){.of = clip};
        for (const Clip *c = clip; c && n < DEEP; c = c->parent) {
            const int sides = f->n;
            Box b;
            chain[n] = c;
            slanted[n] = !axial(c->ctm) || !path_box(c->path, &b);
            if (slanted[n] && !fence_polygon(f, c)) {
                f->n = sides;  // this one stays, and those around it
                break;
            }
            if (slanted[n]) last = n;
            ++n;
        }
        f->rest = (Clip *)(uintptr_t)chain[last]->parent;
        for (int i = last; ok && i--;)
            if (!slanted[i]) {
                const Clip *c = chain[i];
                Clip *own = new_clip(p, f->rest, c->path, c->ctm, c->even, c->shown);
                ok = own != NULL;
                if (ok) f->rest = own;
            }
        // Keep a shared nonrectangular intersection intact. Dropping an
        // inner fence on just the first marks can split the clip layer
        // and antialias the two boundaries separately where they cross.
        if (!ok || (f->n && f->rest && !boxed(p, f->rest))) f->n = 0;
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

// A mark in a stack of many clips keeps its place there.
static bool stacked(const Clip *c) { return c && whole_chain(c)->depth > DEEP; }

static void hold(Parser *p, Path path, Matrix m, double reach)
{
    p->held = p->g.clip;
    if (p->g.clip && !stacked(p->g.clip)) p->g.clip = needed(p, path, m, reach);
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
    return herd_paint(p) && s->painter.settle(s->painter.page, s);
}

static Draw *emit_into(Parser *p, Program *program, DrawKind kind)
{
    Scene *s = p->scene;
    if (++s->nodes > MAX_DRAWS) return NULL;
    // A painted text clip shares its edges with the marks that follow.
    // Keep this page together for a single coverage calculation.
    if (p->g.clip && p->g.clip->shown) {
        if (program != &s->page || s->flowing || s->dusty || (kind != FILL && kind != STROKE)) return NULL;
        s->painted_clip = true;
    }
    if (s->dusty && page_text(p) && !settle(p)) return NULL;
    Draw *op = take(marks(p), 1, sizeof *op);
    if (!op) return NULL;
    if (!p->g.clip) p->layered = false;
    const Ink *a = &p->g.fill, *b = &p->g.stroke;
    const bool shaped = p->g.shape && p->g.knocks && (a->alpha != 1 || b->alpha != 1 || a->mask || b->mask);
    if (shaped) p->program->shaped = true;
    *op = (Draw){.kind = kind,
                 .ctm = p->g.ctm,
                 .clip = program == p->program ? p->g.clip : NULL,  // the parts of a pair are cut as a whole
                 .adjust = kind == STROKE && p->g.adjust,
                 .shaped = shaped || (p->run.open && p->g.shape),
                 .stroke_alpha = p->g.stroke.alpha,
                 .ink = kind == STROKE ? p->g.stroke : p->g.fill,
                 .pen = p->g.pen};
    if (kind == STROKE) {
        Program *own = p->program;
        double width = p->g.unit > 0 ? op->pen.width * longest(op->ctm) : 0;
        if (width > 0 && (!own->thinnest || width < own->thinnest)) own->thinnest = fmax(width, 1e-300);
        own->lines = true;
    }
    if (kind == FORM || kind == SHADING) op->ink.pattern = NULL;
    const Program *pattern = nest(program, op->ink.pattern, IDENTITY);  // it may come from outside
    if (kind == SHADING || kind == IMAGE || op->ink.mask || (pattern && (pattern->shading.kind || pattern->rich)))
        program->rich = true;
    program->drawn += pattern ? 1 + pattern->drawn : 1;
    if (op->ink.mode != NORMAL) program->blends = p->program->blends = true;
    if (op->ink.mode != NORMAL || (pattern && pattern->mingles)) program->mingles = p->program->mingles = true;
    if (op->ink.mode != NORMAL || (pattern && pattern->mixes)) program->mixes = p->program->mixes = true;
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
    const double limit = trace_limit(op->pen.cap, op->pen.join, op->pen.dash != NULL);
    if (!finer_than(width, scale, limit) || !lines_have_space(lines_of(op->path), scale)) return true;
    for (Path all = op->path;;) {
        Vertex *some = NULL;
        int like = 0, step = 0;
        for (bool sort = false;; sort = true) {
            int rest = like, n = 0;
            for (int i = 0, next; i < all.n; i = next) {
                for (next = i + 1; next < all.n && all.v[next].verb != MOVE; ++next) {}
                const double length = scale * path_extent((Path){all.v + i, next - i});
                // Keep the same width increments for short marks with either pen.
                const int here = (int)(trace_floor(length, limit) / THINNEST * STEPS);
                if (!i) step = here;
                if (sort) memcpy(some + (here == step ? n : rest), all.v + i, (size_t)(next - i) * sizeof *some);
                *(here == step ? &n : &rest) += next - i;
            }
            like = n;
            if (sort || like == all.n) break;
            if (!(some = take(marks(p), all.n, sizeof *some))) return false;
        }
        op->pen.width = fmax(width, (step * THINNEST / STEPS) / scale);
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
    // Marks that follow each other, or a layer of others. A path costs as much as so many of them.
    enum { FEW = 1 << 20, PATH = 32 };
    const Draw *last = p->program->last;
    const bool layer = last && last->kind == POINTS;
    if (last != p->loose && !layer) p->loosened = 0;
    const Matrix m = concat(p->program->matrix, p->g.ctm);
    const bool dots = stroke && p->g.pen.cap == 1 && page_text(p) && boxed(p, p->g.clip) &&
                      points_touch(run, p->g.pen.width, layer);
    const int n = dots || points_joined(run, longest(m)) ? 0 : points_count(run, FEW - p->loosened);
    const bool fits = points_fit(run, m, p->g.pen);
    const int most = p->loosened + n;
    const double unit = stroke && n && !fits ? fabs(m.a) + fabs(m.b) : 0;
    bool together = fits && (!n || (!stroke && layer));
    while (run && !together) {
        Draw *d = emit(p, stroke ? STROKE : FILL);
        const int made = d ? points_next(marks(p), &run, &d->path, &d->pen, &d->ink.color,
                                         p->loosened < FEW ? unit : 0) : 0;
        if (!made || (stroke && !show_line(p, p->program, d))) return false;
        p->loose = p->program->last;
        p->loosened += made + PATH;
        together = fits && p->loosened > FEW && run && points_whole(run);
    }
    if (p->loosened < most) p->loosened = most;
    if (!run) return true;
    Draw *d = emit(p, stroke ? STROKE : FILL);
    if (!d) return false;
    d->kind = POINTS;
    p->program->rich = true;
    d->points = run;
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
    // The flat tile painter cannot open a group that blends its
    // contents. Render the cell with its group hierarchy intact.
    if (child->rich || form->ink.alpha != 1 || form->stroke_alpha != 1 || (p->pattern && child->mixes))
        p->rich = true;
    // What an isolated group blends stays within it.
    if (child->blends && !child->isolated) p->blends = true;
    if (child->mingles && !child->isolated) p->mingles = true;
    if (child->mixes) p->mixes = true;
    if (child->shaped) p->shaped = true;
    if (child->lending && !child->group) p->lending = true;
    p->drawn += child->drawn;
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
// it in the page and in the forms around a form as well, and a form there that
// draws nothing is the only thing on which they cannot differ.
static bool absent(Parser *p, const char *kind, Obj key)
{
    Scene *s = p->scene;
    if (key.kind != NAME) return true;
    s->forms = NULL;  // another page can have the name
    for (const Parser *q = s->open; q; q = q->previous) {
        Obj v = named(s, q->resources, kind, key);
        if (!missing(v)) {
            if (strcmp(kind, "XObject") || name(field(v, "Subtype"), "Image")) return false;
            Program *form = subprogram(p, v, NULL, false);
            if (!form || form->first) return false;
        }
        if (!q->outer && (q->program->pattern || q->program->glyph)) break;
    }
    return true;
}

// A stencil of a few samples in the cell of a pattern, as the hatches of maps
// are, covers an area like any other: rectangles in the unit square. A pattern
// of such areas needs no copy of the picture for each cell.
// Keep the stencil grid out of the stack frame for each nested form.
static __attribute__((noinline)) bool stencil_area(Scene *s, Obj picture, Path *area)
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
// Each mark keeps its own ink and transform. The group invocation is
// neutral so neither the soft mask nor the opacity is applied twice,
// and it has the clip.
static Program *paired_group(Parser *p)
{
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
    const Ink *ink = &p->g.fill;
    const uint8_t own =
        ink->own | OWN_FILL | OWN_STROKE | (ink->mode != NORMAL ? OWN_MODE : 0) | (ink->mask ? OWN_MASK : 0);
    *call = (Draw){.kind = FORM,
                   .ctm = IDENTITY,
                   .clip = p->g.clip,
                   .child = group,
                   .ink = {.alpha = 1, .own = own},
                   .stroke_alpha = 1};
    return group;
}

static int paint_now(Parser *p);

// Whether marks can be painted before all of the page is read.
static bool in_parts(const Scene *s) { return !s->painted_clip && s->painter.paint && (!s->waits || s->decoded > LONG_TEXT); }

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
    if ((p->g.knocks && ink->alpha != 1) || !in_window(p)) return 0;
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
    if (!herd_paint(p)) return -1;
    ++s->dusted;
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
    if (!herd_paint(p)) return -1;
    ++s->dusted;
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
    if (p->parted == STAYS || s->painter.whole) return 0;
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

// A solid area may be painted one pen width at a time. Where two opaque
// butt strokes share an entire edge, antialias only the outer boundary.
// Compare widths in path space, before show_line widens a fine stroke.
static bool band_pen(const Parser *p, Path path)
{
    const State *g = &p->g;
    return path.n == 2 && path.v[0].verb == MOVE && path.v[1].verb == LINE && page_text(p) &&
           !p->outer && !p->text && !p->knockout && !g->knocks && !g->adjust && !g->pen.dash &&
           !g->pen.cap && g->pen.width > 0 && plain(g->stroke) && !(g->clip && g->clip->shown);
}

static bool extend_band(Parser *p, Draw *d, Path path)
{
    const State *g = &p->g;
    if (!d || !p->band.at || p->band.at != p->scene->nodes || p->scene->dusty ||
        d->kind != STROKE || d->path.n != 2 ||
        d->clip != g->clip || memcmp(&d->ctm, &g->ctm, sizeof d->ctm) ||
        memcmp(&d->ink.color, &g->stroke.color, sizeof d->ink.color)) return false;

    Point a = d->path.v[0].p, b = d->path.v[1].p;
    const Point x = path.v[0].p, y = path.v[1].p;
    const bool up = a.x == b.x;
    if (up == (a.y == b.y)) return false;
    if (up) {
        if (x.x != y.x || !((x.y == a.y && y.y == b.y) || (x.y == b.y && y.y == a.y))) return false;
    } else {
        if (x.y != y.y || !((x.x == a.x && y.x == b.x) || (x.x == b.x && y.x == a.x))) return false;
    }
    const double dist = up ? x.x - a.x : x.y - a.y;
    const double width = p->band.width + g->pen.width;
    if (!isfinite(width) || !(fabs(2 * fabs(dist) - width) <= 1e-8 * fmin(p->band.width, g->pen.width))) return false;

    Vertex *v = take(marks(p), 2, sizeof *v);
    if (!v) return false;
    const double shift = copysign(.5 * g->pen.width, dist);
    if (up) a.x = b.x += shift;
    else a.y = b.y += shift;
    v[0] = (Vertex){a, MOVE};
    v[1] = (Vertex){b, LINE};
    d->path.v = v;
    d->pen.width = width;
    return true;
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
    // Clips stay as they are: boxes among them are cut at whole pixels, other shapes are not.
    if (!p->pending_clip && p->path.n <= SHORT_PATH) tidy_outline(&p->path, !stroke);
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
    if ((!p->g.knocks || p->g.shape) && !p->g.fill.alpha) fill = false;
    if ((!p->g.knocks || p->g.shape) && !p->g.stroke.alpha) stroke = false;
    fill &= !blank(p->scene, p->g.fill);
    stroke &= !blank(p->scene, p->g.stroke);
    if (!p->hidden && path.n) {
        Program *target = p->program;
        if (fill && stroke && paired(target, &p->g) && !(target = paired_group(p))) return false;
        if (fill) {
            // Where a fill leaves nothing out, its shading is one without a path.
            const Program *ink = p->g.fill.pattern;
            const bool all = target == p->program && ink && ink->shading.kind &&
                             missing(get(p->scene->file, ink->shading, "Background")) &&
                             cuts_nothing(p, path, p->g.ctm, even);
            Draw *op = emit_into(p, target, all ? SHADING : FILL);
            if (!op) return false;
            if (all) {
                op->resource = ink->shading;
                op->ctm = ink->matrix;
            } else {
                op->path = path;
                op->even = even;
            }
        }
        if (stroke) {
            const bool band = !fill && !p->pending_clip && band_pen(p, path);
            Draw *op = target->last;
            if (band && extend_band(p, op, path)) {
                if (++p->scene->nodes > MAX_DRAWS) return false;
            } else {
                op = emit_into(p, target, STROKE);
                if (!op) return false;
                // To count its many dashes twice is not worth it.
                op->path = op->pen.dash ? path_once(path, marks(p)) : path;
            }
            if (band) {
                p->band.at = p->scene->nodes;
                p->band.width = op->pen.width;
            }
            if (!show_line(p, target, op)) return false;
        }
    }
    if (p->pending_clip) {
        const Draw *last = p->program->last;
        if (last && last->clip == p->g.clip && !boxed(p, p->g.clip)) p->layered = true;
        if (stacked(p->g.clip)) p->g.clip = needed(p, path, p->g.ctm, 0);
        // Without a path nothing is cut away.
        if (path.n && !add_clip(p, path, p->g.ctm, p->pending_clip == 2, false)) return false;
        p->pending_clip = 0;
    }
    return true;
}

// All there is to see of the program at hand, the page or the box of a form or of a cell,
// and a matrix that leads there. A glyph has no box that clips.
static bool sight(const Parser *p, Matrix *m, Box *b)
{
    const Scene *s = p->scene;
    const Program *own = p->program;
    *b = own->box;
    if (own == &s->page || own == &s->notes) {
        *m = concat(own->matrix, *m);
        *b = (Box){0, 0, s->width, s->height};
    }
    const double x = 1e-6 * (b->x1 - b->x0), y = 1e-6 * (b->y1 - b->y0);
    *b = (Box){b->x0 + x, b->y0 + y, b->x1 - x, b->y1 - y};
    return !own->glyph;
}

// Whether a soft mask hides nothing of that: it is opaque all over, and white if its light counts.
static bool idle_mask(const Parser *p, Program *mask, bool alpha)
{
    Box b;
    int points = 1 << 14;
    Matrix m = p->g.ctm;
    for (const Draw *d = mask->first; d && !alpha; d = d->next) {
        const Ink *a = &d->ink;
        if ((d->kind != FILL && d->kind != STROKE) || a->mode != NORMAL || a->mask || a->pattern ||
            !(a->color.r == 1 && a->color.g == 1 && a->color.b == 1))
            return false;
    }
    const Draw group = {.kind = FORM, .child = mask, .ink = {.alpha = 1}, .stroke_alpha = 1};
    return sight(p, &m, &b) && hides(&(Placed){&group, m, m, b}, b, &points);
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

// Fill all that is to see with one colour.
static bool flood(Parser *p, Matrix back, Color color)
{
    const Box b = mapped_box(back, visible(p, p->g.clip));
    const double w = b.x1 - b.x0, h = b.y1 - b.y0;
    if (!nonempty(b)) return true;
    const Ink ink = p->g.fill;
    p->g.fill.pattern = NULL;
    p->g.fill.color = color;
    bool ok = rectangle(&p->path, b.x0 - .1 * w, b.y0 - .1 * h, 1.2 * w, 1.2 * h) && finish(p, true, false, false);
    p->g.fill = ink;
    return ok;
}

// Fill the place of a picture of one colour. In a page it is known which pixels that takes.
static bool fill_picture(Parser *p, Color color)
{
    const Scene *s = p->scene;
    const Matrix ctm = p->g.ctm;
    const Ink ink = p->g.fill;
    const Matrix m = picture_place(concat(s->page.matrix, ctm), (Box){0, 0, s->width, s->height}, NULL);
    Matrix back;
    if (!invert(s->page.matrix, &back)) return false;
    p->g.ctm = concat(back, m);
    p->g.fill.pattern = NULL;
    p->g.fill.color = color;
    const bool ok = rectangle(&p->path, 0, 0, 1, 1) && finish(p, true, false, false);
    // The clip has moved if the marks so far have been painted.
    p->g.ctm = ctm;
    p->g.fill = ink;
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

// Whether letters are filled, outlined, both or not shown: 0 to 3. The procedure of a glyph
// chooses itself how it paints (ISO 32000-1, 9.3.6).
static unsigned letter_mode(const State *g)
{
    if (font_procedural(g->font)) return g->text_mode == 3 ? 3 : 0;
    return g->text_mode & 3;
}

// Glyphs in one pattern are a single shape. Where they overlap, the nonzero rule
// covers what one after the other would cover if all of them wind the same way.
static bool run_goes_on(Parser *p, bool fill, bool stroke);
static bool show_joined(Parser *p)
{
    if (!p->joined.n) return true;
    ++p->scene->turn;
    bool stroke = letter_mode(&p->g) == 1;
    if (!run_goes_on(p, !stroke, stroke)) return false;
    Draw *op = ++p->patterned <= MAX_PATTERNED ? emit(p, stroke ? STROKE : FILL) : NULL;
    if (!op || !freeze(&p->joined, marks(p), &op->path)) return false;
    p->joined.n = 0;
    if (stroke) {
        if (!show_line(p, p->program, op)) return false;
    } else op->ctm = IDENTITY;
    p->run.last = p->program->last;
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
    bool packed = stamp && !small && !s->plain_paths && !(p->g.shape && p->run.open) &&
                  target == p->program && !target->pattern && !target->glyph &&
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
    // It can begin in an earlier text, and it hides what is below it.
    if (p->run.open) p->run = (TextRun){.before = first, .last = first, .clip = p->run.clip, .open = true};
    return true;
}

// How many times this outline is written at this place, with nothing but others at the same place
// in between. There can be millions of marks without a width on one letter.
static int times_here(Scene *s, const Vertex *outline, Matrix m)
{
    enum { BITS = 10 };
    const bool same = !memcmp(&s->place, &m, sizeof m);
    s->place = m;
    if (!same) return 1;
    if (!s->again) {
        if (!(s->again = take(&s->arena, 1 << BITS, sizeof *s->again))) return 1;
        memset(s->again, 0, sizeof *s->again << BITS);
    }
    Again *a = s->again + ((uint32_t)((uintptr_t)outline / 8) * 2654435761u >> (32 - BITS));
    if (a->outline != outline || a->turn != s->turn || memcmp(&a->place, &m, sizeof m)) *a = (Again){outline, m, s->turn, 0};
    return ++a->times;
}

// The same mark again and again darkens only its edges, and after thousands of times not even those.
static bool settled(const Ink *ink, int times)
{
    return times * ink->alpha > 2048 && ink->mode == NORMAL && !ink->mask && !ink->pattern;
}

// Whether one more of them makes no difference. In two colors the last one is always seen.
static bool needless(const State *g, bool fill, bool stroke, int times)
{
    if (times == 1 || (fill && stroke && memcmp(&g->fill.color, &g->stroke.color, sizeof g->fill.color))) return false;
    return (!fill || settled(&g->fill, times)) && (!stroke || settled(&g->stroke, times));
}

// ---- Text knockout -------------------------------------------------------
// The glyphs of a text object are one knockout group (ISO 32000-1, 9.3.8): a later one takes the place
// of those before it. That differs from painting one after the other only where a mark lets something
// through and lies on an earlier one of its text. So glyphs are marks like any other until the text ends.
// Then the stretches from the first to the last of such marks become groups. TK false, and a group
// around the text that is a knockout group itself, leave all marks as they are.
typedef struct {
    Draw *d;
    const Written *letter;  // one of those that are a mark together
    Box box;
    bool hides, grouped, first;  // first: of a stretch that has to be a group
    int from, to;                // a stack of these stretches
} Shown;

// The outline of a mark, if it has no more to it.
static bool shown_outline(const Shown *e, Path *path, Matrix *m)
{
    if (!e->letter && e->d->kind != FILL) return false;
    *path = e->d->path;
    *m = e->d->ctm;
    if (e->letter) *path = letter_outline(e->letter, m, &(Box){0});
    return true;
}

// How far an outline reaches to both sides in each band of a box. Curves count with all their control points.
enum { BANDS = 16 };
static void reach_in_bands(const Shown *e, Box b, double (*side)[2])
{
    Path path;
    Matrix m;
    const bool known = shown_outline(e, &path, &m);
    const double high = (b.y1 - b.y0) / BANDS;
    for (int i = 0; i < BANDS; ++i) {
        side[i][0] = known ? INFINITY : e->box.x0;
        side[i][1] = known ? -INFINITY : e->box.x1;
    }
    Point first = {0}, last = {0};
    for (int i = 0, n; known && i < path.n; i += n) {
        const Vertex *v = path.v + i;
        n = v->verb == CONTROL && i + 2 < path.n ? 3 : 1;
        const Point p = map(m, v[n - 1].p.x, v[n - 1].p.y);
        // The line that closes a part of the outline comes before the next one.
        const bool closes = v->verb == MOVE || v->verb == CLOSE;
        for (int end = 0; end < 1 + (i + n == path.n); ++end) {
            const Point to = closes || end ? first : p, from = end && !closes ? p : last;
            Box part = {fmin(from.x, to.x), fmin(from.y, to.y), fmax(from.x, to.x), fmax(from.y, to.y)};
            for (int k = 0; k + 1 < n && !end; ++k) {
                const Point q = map(m, v[k].p.x, v[k].p.y);
                part = hull(part, (Box){q.x, q.y, q.x, q.y});
            }
            const double slope = n > 1 || from.y == to.y ? 0 : (to.x - from.x) / (to.y - from.y);
            const int lo = (int)fmin(BANDS, fmax(0, floor((part.y0 - b.y0) / high))),
                      hi = (int)fmax(-1, fmin(BANDS - 1, floor((part.y1 - b.y0) / high)));
            for (int k = i ? lo : BANDS; k <= hi; ++k) {
                double x0 = part.x0, x1 = part.x1;
                if (slope) {
                    const double y0 = fmax(part.y0, b.y0 + k * high), y1 = fmin(part.y1, b.y0 + (k + 1) * high),
                                 u = from.x + (y0 - from.y) * slope, w = from.x + (y1 - from.y) * slope;
                    x0 = fmax(x0, fmin(u, w));
                    x1 = fmin(x1, fmax(u, w));
                }
                side[k][0] = fmin(side[k][0], x0);
                side[k][1] = fmax(side[k][1], x1);
            }
        }
        if (v->verb == MOVE) first = p;
        last = v->verb == CLOSE ? first : p;
    }
}

// Whether two marks can have a place in common. The boxes of slanted letters often do when they do not.
static bool overlap(const Shown *a, const Shown *b)
{
    const Box c = intersect(a->box, b->box);
    if (!nonempty(c)) return false;
    if (!isfinite(c.x0 + c.y0 + c.x1 + c.y1)) return true;
    double p[BANDS][2], q[BANDS][2];
    reach_in_bands(a, c, p);
    reach_in_bands(b, c, q);
    for (int i = 0; i < BANDS; ++i)
        if (fmin(p[i][1], q[i][1]) > fmax(p[i][0], q[i][0])) return true;
    return false;
}

// Whether this mark can be painted on those before it, whatever they are. What black multiplies is black.
static bool shows_nothing(Scene *s, const Draw *d, const Written *letter, int *left)
{
    const Ink *ink = &d->ink;
    if (letter) return letter->hand->alpha == 1;
    if (ink->mode == MULTIPLY && ink->alpha == 1 && !ink->mask && !ink->pattern && !ink->color.r && !ink->color.g &&
        !ink->color.b && d->kind != FORM)
        return true;
    return hiding_mark(s->file, d, 0, left);
}

static int letters_in(const Draw *d)
{
    int n = 0;
    for (const Letters *l = d && d->kind == LETTERS ? d->letters : NULL; l; l = l->next) n += l->n;
    return n;
}

// The marks of a run, each letter for itself. Without v they are only counted.
static int list_run(Parser *p, Shown *v)
{
    enum { GLYPHS = 1 << 18 };
    const TextRun *r = &p->run;
    int n = 0, left = 1 << 20, glyphs = GLYPHS;
    const Draw *end = r->last->next;
    for (Draw *d = r->before ? r->before : p->program->first; d && d != end; d = d->next) {
        int skip = d == r->before ? r->letters : 0;
        for (Letters *l = d->kind == LETTERS ? d->letters : NULL; l; l = l->next)
            for (int i = 0; i < l->n; ++i) {
                if (--skip >= 0) continue;
                const Written *w = l->v + i;
                if (v) {
                    Matrix m;
                    v[n] = (Shown){.d = d, .letter = w};
                    (void)letter_outline(w, &m, &v[n].box);
                }
                ++n;
            }
        if (d == r->before || d->kind == LETTERS) continue;
        if (v) {
            const Program *child = d->kind == FORM ? d->child : NULL;
            v[n] = (Shown){.d = d, .box = mark_box(d)};
            // The box of a glyph with a program of its own is of no use.
            if (child && child->glyph) v[n].box = mapped_box(concat(d->ctm, child->matrix), extent(child, &glyphs));
        }
        ++n;
    }
    for (int i = 0; v && i < n; ++i)
        v[i].hides = !p->g.lent && shows_nothing(p->scene, v[i].d, v[i].letter, &left);
    return n;
}

// Finds the stretches that have to be groups. Are there any?
static bool find_stretches(Shown *v, int n, Box *block)
{
    enum { ROW = 64 };
    int64_t left = 1 << 24;
    int found = 0;
    for (int j = 0; j < n; ++j) {
        if (j % ROW == 0) block[j / ROW] = (Box){INFINITY, INFINITY, -INFINITY, -INFINITY};
        int from = j;
        for (int k = 0; !v[j].hides && k * ROW < j && from == j; ++k) {
            if ((left -= 1) > 0 && !nonempty(intersect(block[k], v[j].box))) continue;
            for (int i = k * ROW; i < j && i < (k + 1) * ROW && from == j; ++i)
                if ((left -= 1) < 0 || overlap(v + i, v + j)) from = i;
        }
        block[j / ROW] = hull(block[j / ROW], v[j].box);
        if (from == j) continue;
        while (found && v[found - 1].to >= from) from = v[--found].from < from ? v[found].from : from;
        v[found].from = from;
        v[found++].to = j;
    }
    for (int i = 0; i < found; ++i) {
        v[v[i].from].first = true;
        for (int j = v[i].from; j <= v[i].to; ++j) v[j].grouped = true;
    }
    return found > 0;
}

// A mark takes its place in a group of letters, whose clip cuts them all.
static void group_mark(Program *group, Draw *d)
{
    const Program *child = d->child, *pattern = d->ink.pattern;
    d->clip = NULL;
    d->pattern_glyph = false;
    if (d->kind == FILL) d->stamp = NULL;
    group->shaped |= d->shaped;
    if (child || d->kind == IMAGE || d->kind == SHADING || d->ink.mask ||
        (pattern && (pattern->shading.kind || pattern->rich)))
        group->rich = true;
    const bool blends = d->ink.mode != NORMAL;
    group->blends |= blends || (child && child->blends && !child->isolated);
    group->mingles |= blends || (pattern && pattern->mingles) || (child && child->mingles && !child->isolated);
    group->mixes |= blends || (pattern && pattern->mixes) || (child && child->mixes);
    group->drawn += 1 + (pattern ? pattern->drawn : 0) + (child ? child->drawn : 0);
    if (pattern && group->nested <= pattern->nested) group->nested = pattern->nested + 1;
    if (child && group->nested <= child->nested) group->nested = child->nested + 1;
    if (group->last) group->last->next = d;
    else group->first = d;
    group->last = d;
    d->next = NULL;
}

// What makes up one letter: its fill and its outline are marks of the group, but a glyph with a program of its
// own is one mark, whatever is in that. An opacity that such a program gets from outside stays with its marks.
static bool group_letter(Parser *p, Program *group, Draw *d)
{
    if (d->kind == FORM && is_pair(d->child)) {
        for (Draw *part = d->child->first, *next; part; part = next) {
            next = part->next;
            group_mark(group, part);
        }
        return true;
    }
    const Program *child = d->child;
    if (d->kind == FORM && child->glyph && child->first != child->last && plain(d->ink) && d->stroke_alpha == 1) {
        Program *whole = take(&p->scene->arena, 1, sizeof *whole);
        if (!whole) return false;
        *whole = *child;
        whole->group = true;
        whole->isolated = !child->mingles;
        d->child = whole;
    }
    group_mark(group, d);
    return true;
}

// Whether only some of the marks have a mode or a mask of their own, and others get that from outside.
static bool unlike(const Shown *v, int n)
{
    for (int i = 1; i < n; ++i)
        if ((v[i].d->ink.own ^ v->d->ink.own) & (OWN_MODE | OWN_MASK)) return true;
    return false;
}

static bool group_run(Parser *p, Shown *v, int n)
{
    const TextRun run = p->run;
    Program *program = p->program, *group = NULL;
    Draw *rest = run.last->next, *tail = run.before, *call = NULL;
    Arena *arena = marks(p);
    if (n && v->d == run.before) {
        // Its older letters stay.
        int left = run.letters;
        Letters *l = run.before->letters;
        for (; left > l->n; l = l->next) left -= l->n;
        l->n = left;
        l->next = NULL;
    }
    if (tail) tail->next = NULL;
    else program->first = NULL;
    for (int i = 0, end; i < n; i = end) {
        // Letters stay together if none of them is in a group.
        bool apart = v[i].d == run.before;
        for (end = i; end < n && v[end].d == v[i].d; ++end) apart |= v[end].grouped;
        Draw *whole = v[i].d;
        for (int j = i; j < end; ++j) {
            Shown *e = v + j;
            if (!apart && j > i) break;
            Draw *d = e->letter && apart ? letter_fill(arena, whole, e->letter) : whole;
            if (!d || (d != whole && ++p->scene->nodes > MAX_DRAWS)) return false;
            d->next = NULL;
            if (e->grouped && !group) {
                group = take(arena, 1, sizeof *group);
                call = take(arena, 1, sizeof *call);
                if (!group || !call || ++p->scene->nodes > MAX_DRAWS) return false;
                *group = (Program){.box = program->box,
                                   .matrix = IDENTITY,
                                   .complete = true,
                                   .group = true,
                                   .knockout = true,
                                   .text_group = true};
                *call = (Draw){.kind = FORM,
                               .ctm = IDENTITY,
                               .clip = run.clip,
                               .child = group,
                               .ink = {.alpha = 1, .own = OWN_FILL | OWN_STROKE},
                               .stroke_alpha = 1};
                if (tail) tail->next = call;
                else program->first = call;
                tail = call;
            }
            if (e->grouped) {
                call->ink.own |= d->ink.own;
                if (!group_letter(p, group, d)) return false;
            } else {
                if (tail) tail->next = d;
                else program->first = d;
                tail = d;
            }
            const bool ends = j + 1 == n || !v[j + 1].grouped || v[j + 1].first;
            if (e->grouped && ends) {
                Box box = {INFINITY, INFINITY, -INFINITY, -INFINITY};
                for (int k = j; k == j || !v[k + 1].first; --k) box = hull(box, v[k].box);
                box = intersect(program->box, widened(p->g.unit, box));
                if (nonempty(box)) group->box = box;
                // Normal marks need not know what is below the group.
                group->isolated = !group->mingles;
                if (program->nested <= group->nested) program->nested = group->nested + 1;
                program->rich |= group->rich;
                group = NULL;
            }
        }
    }
    tail->next = rest;
    if (!rest) program->last = tail;
    return true;
}

static bool close_letters(Parser *p)
{
    enum { MANY = 1 << 22 };
    const TextRun r = p->run;
    bool ok = true;
    if (r.open && r.knocks && r.last && !(r.clip && r.clip->shown)) {
        const int n = list_run(p, NULL);
        Shown *v = n > 1 && n < MANY ? mem_new((size_t)n, sizeof *v) : NULL;
        Box *block = v ? mem_new((size_t)n / 64 + 1, sizeof *block) : NULL;
        ok = n < 2 || n >= MANY || (v && block);
        if (v && block) {
            list_run(p, v);
            if (find_stretches(v, n, block) && !(p->g.lent && unlike(v, n))) {
                ok = group_run(p, v, n);
                p->line = p->first_letter = p->last_letter = NULL;
                p->tail = NULL;
                p->letters = 0;
                p->short_run = 0;
            }
        }
        mem_free(block);
        mem_free(v);
    }
    p->run = (TextRun){0};
    return ok;
}

// The next mark belongs to the text at hand. What it is painted with can change from glyph to glyph.
static bool run_goes_on(Parser *p, bool fill, bool stroke)
{
    const State *g = &p->g;
    TextRun *r = &p->run;
    Draw *last = p->program->last;
    // An AIS glyph can let the earlier letters through, but a later
    // knockout must still be able to replace all of them.
    const bool single = !p->text || g->separate || g->direct;
    if (r->open && (single || r->last != last || r->clip != g->clip) && !close_letters(p)) return false;
    if (single) return true;
    if (!r->open) *r = (TextRun){.before = p->program->last, .last = p->program->last, .clip = g->clip, .open = true,
                                 .letters = letters_in(p->program->last)};
    r->knocks |= g->lent || (fill && !plain(g->fill)) || (stroke && !plain(g->stroke));
    // Drawn with another state it can come out in another way.
    if (!page_text(p)) p->program->lending = true;
    return true;
}

static bool show(Parser *p, Obj str)
{
    if (!p->g.font && !p->g.font_size) return true;  // none was chosen
    if (!p->g.font || !unquote(str, &p->string, str.raw.len)) return false;
    p->program->lines = true;
    unsigned mode = letter_mode(&p->g);
    const bool clip = p->g.text_mode >= 4 && !font_procedural(p->g.font);
    if (clip && !p->text) return false;
    bool fill = (mode == 0 || mode == 2) && !blank(p->scene, p->g.fill);
    bool stroke = (mode == 1 || mode == 2) && !blank(p->scene, p->g.stroke);
    if (!fill && !stroke && !font_procedural(p->g.font)) mode = 3;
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
                ++p->scene->turn;
                if (!run_goes_on(p, true, true)) return false;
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
                    p->run.knocks |= child->sets_paint || child->rich || child->mixes;
                    p->run.last = op;
                }
            }
            const int times = glyph.path.n ? times_here(p->scene, glyph.path.v, m) : 1;
            const bool seen = glyph.path.n && !needless(&p->g, fill, stroke, times);
            if (seen && !p->g.text_mode && !p->g.clip && mark_pattern_glyph(p->scene, p->program, p->g.fill)) {
                if (!run_goes_on(p, true, false) || !letter(p, p->program, glyph.path, NULL, m, false)) return false;
                p->program->last->pattern_glyph = p->scene->packed = true;
                p->run.last = p->program->last;
            } else if (seen && fill && !stroke && p->g.fill.pattern && p->g.fill.alpha == 1) {
                if (times == 1 && !join_glyph(p, glyph.path, m)) return false;
            } else if (seen && mode == 1 && p->g.stroke.pattern && p->g.stroke.alpha == 1 &&
                       p->g.stroke.mode == NORMAL && !p->g.stroke.mask && determinant(text) > 0 && matrix_ok(text) &&
                       p->g.pen.width > 0) {
                // Stroke the run in user space, leaving the pen under the current CTM.
                if (times == 1 && !join_glyph(p, glyph.path, text)) return false;
            } else if (seen && mode != 3) {
                if (((fill && p->g.fill.pattern) || (stroke && p->g.stroke.pattern)) && ++p->patterned > MAX_PATTERNED)
                    return false;
                if (!run_goes_on(p, fill, stroke)) return false;
                Program *target = fill && stroke && paired(p->program, &p->g) ? paired_group(p) : p->program;
                if (!target) return false;
                if (!stroke) hold(p, glyph.path, m, 0);
                bool ok = (!fill || letter(p, target, glyph.path, stroke ? NULL : glyph.stamp, m,
                                           !stroke && !clip && !glyph.procedure.kind)) &&
                          (!stroke || stroke_glyph(p, target, glyph.path, text));
                if (!stroke) let_go(p);
                if (!ok) return false;
                p->run.last = p->program->last;
            }
            if (clip) {
                p->clipping_text = true;
                // MuPDF gives up a page on which the mask or a pattern of such a text changes the matrix.
                p->shown |= mode != 3 && !p->g.fill.mask && !p->g.fill.pattern && !p->g.stroke.pattern;
                for (int j = 0; j < glyph.path.n && times == 1; ++j) {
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

// The numbers of a list of dashes, as many as there is room for. How many are there? -1: it is none.
static int dash_lengths(File *f, Obj a, double *v, int room)
{
    enum { MOST = 1 << 20 };
    int n = 0;
    Lexer q = elements(a);
    for (Obj x; (x = f ? resolve(f, object(&q)) : token(&q)).kind != END; ++n) {
        if (x.kind != NUMBER || n == MOST || x.num < 0 || x.num > 1e30) return -1;
        if (n < room) v[n] = x.num;
    }
    return n;
}

// Of a long list that stands in an object, so that it is read once.
typedef struct LongDash {
    const Byte *place;
    struct LongDash *next;
    Dash dash;
} LongDash;

// Lengths are taken in turn for lines and gaps, so a list says the same as the part that it repeats.
static int without_repeats(const double *v, int n)
{
    for (int k = 1, same; 2 * k <= n; ++k) {
        if (n % k) continue;
        for (same = k; same < n && v[same] == v[same - k]; ++same) {}
        if (same == n) return k;
    }
    return n;
}

static bool read_dash(Parser *p, Obj a, bool indirect, Dash *d)
{
    enum { FEW = 8, SHORT = 256 };
    Scene *s = p->scene;
    LongDash **kept = s->dashes + ((uintptr_t)a.raw.data * UINT64_C(0x9e3779b97f4a7c15) >> 56);
    for (const LongDash *v = indirect ? *kept : NULL; v; v = v->next)
        if (v->place == a.raw.data) {
            *d = v->dash;
            return true;
        }
    File *f = indirect ? s->file : NULL;
    double few[SHORT], period = 0, on = 0;
    int n = dash_lengths(f, a, few, SHORT);
    if (n <= SHORT) n = without_repeats(few, n);
    *d = (Dash){.n = n};
    if (n <= 0) return !n;
    d->lengths = take(&s->arena, (size_t)n, sizeof *d->lengths);
    if (!d->lengths) return false;
    if (n > SHORT) dash_lengths(f, a, d->lengths, n);
    else memcpy(d->lengths, few, (size_t)n * sizeof *few);
    for (int i = 0; i < n; ++i) {
        if (!(i & 1)) on += d->lengths[i];
        period += d->lengths[i];
    }
    if (period < 1e-30) return false;
    d->duty = n % 2 ? 0.5 : on / period;
    d->period = n % 2 ? 2 * period : period;
    if (n > FEW && !index_dash(d, &s->arena)) return false;
    if (n > SHORT && indirect) {
        LongDash *v = take(&s->arena, 1, sizeof *v);
        if (!v) return false;
        *v = (LongDash){a.raw.data, *kept, *d};
        *kept = v;
    }
    return true;
}

static bool set_dash(Parser *p, Obj a, double phase, bool indirect)
{
    Dash list;
    if (a.kind != ARRAY || !(fabs(phase) < 1e30) || !read_dash(p, a, indirect, &list)) return false;
    p->g.pen.dash = NULL;
    if (!list.n) return true;
    list.phase = fmod(phase, list.period);
    if (list.phase < 0 && (list.phase += list.period) >= list.period) list.phase = 0;
    size_t n = 1;
    for (const Dash *few = list.coarse; few; few = few->coarse) ++n;
    Dash *d = take(&p->scene->arena, n, sizeof *d);
    if (!d) return false;
    p->g.pen.dash = d;
    for (const Dash *from = &list; from; from = from->coarse, ++d) {
        *d = *from;
        d->phase = list.phase;
        if (d->coarse) d->coarse = d + 1;
    }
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

// Pictures and shadings are decoded outside the resource scope that paints them.
static Obj with_space(Parser *p, Obj v)
{
    if (!p->odd) return v;
    File *file = p->scene->file;
    const Obj space = field(v, "ColorSpace"), mapped = color_remap(file, space, p->stead);
    if (mapped.raw.data == space.raw.data) return v;
    return mapped.kind == INVALID ? mapped : file_changed(file, v, space.raw, mapped.raw);
}

// Whether all colorants of a space, or of the one below its palette, are named None: they produce no
// output (ISO 32000-1, 8.6.6.4 and 8.6.6.5).
static bool without_ink(File *f, Obj space)
{
    if (name(resolve(f, item(space, 0)), "Indexed")) space = resolve(f, item(space, 1));
    Obj names = resolve(f, item(space, 1));
    if (name(resolve(f, item(space, 0)), "Separation")) return name(names, "None");
    if (!name(resolve(f, item(space, 0)), "DeviceN") || names.kind != ARRAY) return false;
    Lexer it = elements(names);
    Obj key = object(&it);
    while (name(resolve(f, key), "None")) key = object(&it);
    return !key.kind && item(names, 0).kind;
}

static bool set_space(Parser *p, Obj space, bool stroke)
{
    if (space.kind != NAME) return true;
    Space kind;
    ColorModel *model = NULL;
    if (!name(space, "DeviceGray") && !name(space, "DeviceRGB") && !name(space, "DeviceCMYK") &&
        !name(space, "Pattern")) {
        const Obj key = space;
        space = named(p->scene, p->resources, "ColorSpace", key);
        if (missing(space)) return absent(p, "ColorSpace", key);
    }
    // An array with nothing but a name, or but another array, stands for it.
    for (int i = 0; i < 4 && space.kind == ARRAY && !item(space, 1).kind; ++i)
        space = resolve(p->scene->file, item(space, 0));
    if (p->odd && space.kind == ARRAY) space = color_remap(p->scene->file, space, p->stead);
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
            if (!model && !without_ink(p->scene->file, base)) return false;
        }
    } else if (space.kind == ARRAY && without_ink(p->scene->file, space)) {
        kind = NO_INK;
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
    bool unchosen = kind == NO_INK || (kind >= PATTERN && kind < MODEL);
    ink->pattern = unchosen ? nothing(p->scene, true) : NULL;
    ink->color = (Color){0};
    if (unchosen) return ink->pattern;
    if (kind == CMYK) return cmyk_color(p, NULL, 0, &ink->color);
    if (kind == GRAY && p->odd & ODD_GRAY) model = p->stand[0];
    if (kind == RGB && p->odd & ODD_RGB) model = p->stand[1];
    if (model) return color_convert(model, NULL, 0, &ink->color);
    return true;
}

// The colour of a small picture without a mask that has only one
static bool picture_even(File *file, Obj picture, const Samples *samples, Color *color)
{
    enum { MOST = 64 };
    const double w = samples ? samples->w : get(file, picture, "Width").num,
                 h = samples ? samples->h : get(file, picture, "Height").num;
    DecodedImage img = {0};
    DecodedMask mask = {0};
    if (!(w >= 1 && h >= 1 && w * h <= MOST)) return false;
    if (samples ? samples->stencil || samples->keyed || !decode_inline_image(file, samples, &img)
                : picture_masked(file, picture) || field(picture, "Mask").kind ||
                      !load_decoded_image_direct(file, picture, &img, &mask))
        return false;
    const size_t n = (size_t)img.w * (size_t)img.h;
    bool even = !img.stencil && !img.empty && !img.alpha && !mask.alpha && !mask.bits;
    if (even && img.rgb8) {
        even = !memcmp(img.rgb8, img.rgb8 + 3, 3 * (n - 1));
        *color = (Color){img.rgb8[0] / 255., img.rgb8[1] / 255., img.rgb8[2] / 255.};
    } else if (even && img.rgb) {
        even = !memcmp(img.rgb, img.rgb + 3, 3 * (n - 1) * sizeof *img.rgb);
        *color = (Color){img.rgb[0] / 65535., img.rgb[1] / 65535., img.rgb[2] / 65535.};
    } else if (even && img.bits) {
        const int first = img.bits[0] >> 7;
        for (size_t i = 0; even && i < n; ++i) {
            const size_t x = i % (size_t)img.w, y = i / (size_t)img.w;
            even = (img.bits[y * img.stride + x / 8] >> (7 - x % 8) & 1) == first;
        }
        const uint16_t *v = img.two[first];
        *color = (Color){v[0] / 65535., v[1] / 65535., v[2] / 65535.};
    } else even = false;
    decoded_image_free(&img);
    decoded_mask_free(&mask);
    return even;
}

// What is kept of a shading or a picture, by its place: its colour if it has only one. Of a shading also its box,
// and how it reads without that.
typedef struct {
    const Byte *of;
    Obj open;
    Box box;
    Color color;
    bool even, boxed;
} Tone;
enum { TONES = 1 << 10 };
struct Tones {
    Tone v[TONES];
    size_t text;  // of all that had a box
};

// A dictionary as if it had no such entry.
static Obj without(Arena *a, Obj dict, const char *key)
{
    Byte *text = take(a, dict.raw.len, 1);
    Lexer s = elements(dict);
    if (!text) return dict;
    memcpy(text, dict.raw.data, dict.raw.len);
    for (;;) {
        const Byte *from = s.p;
        const Obj k = token(&s);
        if (k.kind != NAME) break;
        (void)object(&s);
        if (name(k, key)) memset(text + (from - dict.raw.data), ' ', (size_t)(s.p - from));
    }
    dict.raw.data = text;
    return dict;
}

static const Tone *tone(Scene *s, Obj paint, bool picture)
{
    enum { LONG = 1024, MOST_TEXT = 32 << 20 };
    if (!s->tones) {
        if (!(s->tones = take(&s->arena, 1, sizeof *s->tones))) return NULL;
        memset(s->tones, 0, sizeof *s->tones);
    }
    Tone *t = s->tones->v + ((uintptr_t)paint.raw.data >> 4) % TONES;
    if (t->of != paint.raw.data) {
        // The data of a mesh are found behind its dictionary.
        const bool room = !picture && paint.raw.len < LONG && s->tones->text < MOST_TEXT &&
                          get(s->file, paint, "ShadingType").num < 4;
        *t = (Tone){.of = paint.raw.data, .open = paint};
        t->boxed = room && field(paint, "BBox").kind && read_box(get(s->file, paint, "BBox"), &t->box);
        if (t->boxed) {
            t->open = without(&s->arena, paint, "BBox");
            s->tones->text += paint.raw.len;
        }
        t->even = picture ? picture_even(s->file, paint, NULL, &t->color) : shading_even(s->file, t->open, &t->color);
    }
    return t;
}

// A shading as if it had no /BBox, if that cuts nothing from what can be seen of it. Then all painters
// of shadings can be asked.
static Obj open_shading(const Parser *p, const Tone *t, Obj shading, Matrix m)
{
    File *file = p->scene->file;
    Matrix back, local;
    double d[4] = {0, 1, 0, 1};
    if (!t || !t->boxed || !invert(on_page(p) ? concat(p->scene->page.matrix, m) : m, &back)) return shading;
    Box seen = mapped_box(back, shrunk(p, visible(p, p->g.clip)));
    if (get(file, shading, "ShadingType").num == 1 && read_matrix(get(file, shading, "Matrix"), &local) &&
        (!field(shading, "Domain").kind || numbers(get(file, shading, "Domain"), d, 4)))
        seen = intersect(seen, mapped_box(local, (Box){d[0], d[2], d[1], d[3]}));
    return !nonempty(seen) || contains(t->box, seen) ? t->open : shading;
}

static bool set_color(Parser *p, Obj *a, int n, bool stroke)
{
    Space space = stroke ? p->g.stroke_space : p->g.fill_space;
    Ink *ink = stroke ? &p->g.stroke : &p->g.fill;
    if (space == NO_INK) return true;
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
        if (missing(pat)) return absent(p, "Pattern", a[components]);
        File *file = p->scene->file;
        bool colorless = get(file, pat, "PatternType").num == 1 && get(file, pat, "PaintType").num == 2;
        // The color in front of a pattern is for one that has none itself.
        if (p->g.dyed) colorless = false;
        if (colorless && space == PATTERN) return false;
        if (colorless && space == PAT_MODEL && !model) return (ink->pattern = nothing(p->scene, true)) != NULL;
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
            // It can bring its own graphics state, which no viewer asks for.
            Obj shading = with_space(p, get(file, pat, "Shading"));
            Matrix m;
            if (without_ink(file, get(file, shading, "ColorSpace")))
                return (ink->pattern = nothing(p->scene, true)) != NULL;
            if (field(pat, "OC").kind || shading.kind != DICT || !read_matrix(get(file, pat, "Matrix"), &m)) return false;
            const Tone *t = determinant(m) ? tone(p->scene, shading, false) : NULL;
            shading = open_shading(p, t, shading, concat(p->base, m));
            if (t && t->even && shading.raw.data == t->open.raw.data) {
                ink->color = t->color;
                ink->pattern = NULL;
                return true;
            }
            Program *g = ++p->scene->nodes > MAX_DRAWS ? NULL : take(&p->scene->arena, 1, sizeof *g);
            if (!g) return false;
            *g = (Program){
                .object = pat, .pattern = true, .complete = true, .shading = shading, .matrix = concat(p->base, m)};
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

// By the operators for all spaces. Of too many numbers the first ones count, and too few change nothing.
static bool choose_color(Parser *p, Obj *a, int n, bool stroke)
{
    const Space space = stroke ? p->g.stroke_space : p->g.fill_space;
    const ColorModel *model = stroke ? p->g.stroke_model : p->g.fill_model;
    const int parts = space == GRAY ? 1 : space == RGB ? 3 : space == CMYK ? 4 : space == MODEL ? color_parts(model) : 0;
    bool numbers = n < parts;
    for (int i = 0; i < n; ++i) numbers = numbers && a[i].kind == NUMBER;
    return numbers || set_color(p, a, parts && n > parts ? parts : n, stroke);
}

// Where a color is given from outside, operators that set one have no effect
// (ISO 32000-1, 8.6.8). Of a pattern, the marks are drawn in the color there is.
static bool keep_color(Parser *p, Obj *a, int n, bool stroke)
{
    Space *space = stroke ? &p->g.stroke_space : &p->g.fill_space, own = *space;
    (stroke ? &p->g.stroke : &p->g.fill)->pattern = NULL;
    if (p->uncolored || !n || a[n - 1].kind != NAME) return true;
    *space = PATTERN;
    bool ok = set_color(p, a, n, stroke);
    *space = own;
    return ok;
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
    if (d.kind != DICT) return false;
    File *f = p->scene->file;
    uint8_t own = 0;
    Lexer s = elements(d);
    for (;;) {
        Obj k = token(&s);
        if (k.kind == END) break;
        Obj v = resolve(f, object(&s));
        if (k.kind != NAME || v.kind <= INVALID) return false;
        if (name(k, "Type") || name(k, "OPM") || name(k, "RI") || word(v, "null") || vendor(k)) continue;
        // Overprint concerns printing inks and has no effect on RGB.
        // Shape and opacity (AIS) only differ under a knockout group.
        if (word(v, "true") || word(v, "false")) {
            if (name(k, "SA")) {
                p->g.adjust = word(v, "true");
                continue;
            }
            if (name(k, "OP") || name(k, "op")) continue;
            if (name(k, "AIS")) p->g.shape = word(v, "true");
            if (name(k, "TK")) p->g.separate = word(v, "false");
            if (name(k, "AIS") || name(k, "TK")) continue;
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
            own |= name(k, "ca") ? OWN_FILL : OWN_STROKE;
        } else if (name(k, "BM")) {
            Blend mode;
            if (!blend_mode(f, v, &mode)) return false;
            p->g.fill.mode = p->g.stroke.mode = mode;
            own |= OWN_MODE;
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
                if (!mask || !mask->group) return false;
                if (!field(v, "TR").kind && idle_mask(p, mask, alpha)) mask = NULL, options = NULL;
            }
            p->g.fill.mask = p->g.stroke.mask = mask;
            p->g.fill.mask_options = p->g.stroke.mask_options = options;
            p->g.fill.mask_ctm = p->g.stroke.mask_ctm = p->g.ctm;
            own |= OWN_MASK;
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
    p->program->sets_paint |= own != 0;
    // The marks of the page itself are in no form.
    if (page_text(p)) own = 0;
    p->g.fill.own |= own;
    p->g.stroke.own |= own;
    return true;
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

// What is noted at a rule about layers that has been read: every page can ask for it a million times.
static char seen_by_rule, hidden_by_rule, no_rule;

// A part of a visibility expression that is being read.
typedef struct {
    Lexer rest;
    Obj rule;
    enum { ALL_OF, ANY_OF, NONE_OF } kind;
    bool value;
    size_t parts;
} Clause;

static bool clause(Clause *c, Obj rule)
{
    *c = (Clause){.rest = elements(rule), .rule = rule};
    Obj op = token(&c->rest);
    c->value = name(op, "And");
    c->kind = c->value ? ALL_OF : name(op, "Or") ? ANY_OF : NONE_OF;
    return c->kind != NONE_OF || name(op, "Not");
}

// Whether a visibility expression (ISO 32000-1, 8.11.2.2) shows its marks. One that is wrong, or that has no end
// because it contains itself, hides nothing. Parts that are objects of their own are read once.
static bool expression(const Layers *l, File *f, Obj rule)
{
    enum { DEEPEST = 1 << 20 };
    const char *known = rule.id ? file_note(f, rule, NULL) : NULL;
    if (known) return known != &hidden_by_rule;
    size_t n = 1, room = 64;
    Clause *open = mem_new(room, sizeof *open);
    bool ok = open && clause(open, rule), value = true;
    while (ok && n) {
        Clause *c = open + n - 1;
        Obj part = object(&c->rest);
        if (part.kind) {
            part = resolve(f, part);
            if (missing(part)) continue;
            known = part.kind == ARRAY && part.id ? file_note(f, part, NULL) : NULL;
            if (part.kind == ARRAY && !known) {
                if (n == room) {
                    Clause *more = room < DEEPEST ? mem_resize(open, room * 2, sizeof *open) : NULL;
                    if (!more) break;
                    open = more;
                    room *= 2;
                }
                ok = clause(open + n++, part);
                continue;
            }
            ok = known ? known != &no_rule : part.kind == DICT;
            value = known ? known == &seen_by_rule : layer_on(l, f, part);
        } else {
            ok = c->kind != NONE_OF || c->parts == 1;
            if (!ok) break;
            value = c->value != (c->kind == NONE_OF);
            if (c->rule.id) file_note(f, c->rule, value ? &seen_by_rule : &hidden_by_rule);
            if (!--n) break;
            --c;
        }
        c->value = c->kind == ALL_OF ? c->value && value : c->value || value;
        ++c->parts;
    }
    if (n) value = true;
    while (open && n--)
        if (open[n].rule.id) file_note(f, open[n].rule, &no_rule);
    mem_free(open);
    return value;
}

// Whether a group, or a rule about several of them, lets its marks be seen.
// What is wrong in it hides nothing, as in most viewers.
static bool optional(Scene *s, Obj d, bool *visible)
{
    File *f = s->file;
    const char *before = file_note(f, d, NULL);
    *visible = before != &hidden_by_rule;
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
        if (rule.kind == ARRAY) *visible = expression(l, f, rule);
        else if (list.kind == DICT) *visible = layer_on(l, f, list) != off;
        else if (list.kind == ARRAY) {
            Lexer it = elements(list);
            size_t count = 0;
            for (Obj group; (group = object(&it)).kind;) {
                group = resolve(f, group);
                if (missing(group)) continue;
                ++count;
                bool fits = layer_on(l, f, group) != off;
                result = every ? result && fits : result || fits;
            }
            *visible = !count || result;
        }
    }
    file_note(f, d, *visible ? &seen_by_rule : &hidden_by_rule);
    return true;
}

// Office programs multiply matrices in a printer's units and leave a skew of a
// few billionths, and so do two turns that cancel out. If it moves nothing in the
// box by more than a millionth of the box, it goes, so that rectangles stay rectangles.
static Matrix unslanted(Matrix m, Box b)
{
    if ((!m.b && !m.c) || (!m.a && !m.d)) return m;
    bool turned = fabs(m.b) > fabs(m.a);
    double k = turned ? fabs(m.a / m.b) + fabs(m.d / m.c) : fabs(m.b / m.a) + fabs(m.c / m.d);
    if (!(k < 1e-6) || !matrix_ok(m)) return m;
    double reach = fmax(fmax(fabs(b.x0 - m.e), fabs(b.x1 - m.e)), fmax(fabs(b.y0 - m.f), fabs(b.y1 - m.f)));
    if (!(k * reach < 1e-6 * fmax(b.x1 - b.x0, b.y1 - b.y0))) return m;
    if (turned) m.a = m.d = 0;
    else m.b = m.c = 0;
    return m;
}

static bool save(Parser *p)
{
    // Most small programs never save. Each used slot is written in full.
    if (p->depth == p->room) {
        int more = p->room ? (p->room < 1 << 16 ? 4 : 2) * p->room : 128;
        State *stack = p->depth < MAX_STATES ? mem_resize(p->stack, (size_t)more, sizeof *stack) : NULL;
        if (!stack) return false;
        p->stack = stack;
        p->room = more;
    }
    p->stack[p->depth++] = p->g;
    return true;
}

#define OP2(a, b) (((a) << 8) | (b))
#define OP3(a, b, c) (((a) << 16) | ((b) << 8) | (c))
// Of too many operands the last ones count, as if they were taken from a stack.
#define LAST(n_)                   \
    do {                           \
        if (count > (n_)) {        \
            a += count - (n_);     \
            count = (n_);          \
        }                          \
    } while (0)
#define REQUIRE(n_)                      \
    do {                                 \
        LAST(n_);                        \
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

// ---- A form seen through several clips ----

static bool operations(Parser *p, Bytes text, size_t from, size_t to);

// Calls of one form in the same place, each through an upright box of its own
enum { WINDOWS = 256 };
typedef struct Windows {
    State first, last;  // before the first call and after the last one
    Clip *clip[WINDOWS];
    Box box[WINDOWS];  // in the space of the program
    int n;
} Windows;

// The next call of a form, if only clips and changes of the place come before it: where these end, or NULL
static const Byte *next_call(const Parser *p, Obj form, const Byte **behind)
{
    static const char *const silent[] = {"q", "Q", "re", "W", "n", "cm", "m", "l", "h", "W*"};
    enum { MOST = 64, WORDS = sizeof silent / sizeof *silent };
    Lexer s = lexer(p->rest);
    const Byte *end = s.p;
    Obj last = {0};
    for (int i = 0; i < MOST; ++i) {
        const Obj v = token(&s);
        *behind = s.p;
        if (v.kind == NUMBER || v.kind == NAME) {
            last = v;
            continue;
        }
        if (word(v, "Do"))
            return last.kind == NAME && named(p->scene, p->resources, "XObject", last).id == form.id ? end : NULL;
        int k = 0;
        while (k < WORDS && !word(v, silent[k])) ++k;
        if (k == WORDS) return NULL;
        end = s.p;
    }
    return NULL;
}

// How much rounding in the file may leave between two boxes, or lay twice
static double sliver(const State *g) { return g->unit > 0 ? 1e-3 / g->unit : 0; }

static bool add_window(Windows *w, State now)
{
    const State *first = &w->first;
    Clip *c = now.clip;
    State was = *first;
    Box b;
    was.clip = now.clip = NULL;
    was.again = now.again = 0;
    if (w->n == WINDOWS || !c || c->shown || c->parent != first->clip->parent || memcmp(&was, &now, sizeof now) ||
        !axial(c->ctm) || !path_box(c->path, &b))
        return false;
    b = mapped_box(c->ctm, b);
    for (int i = 0; i < w->n; ++i) {
        const Box both = intersect(b, w->box[i]);
        if (fmin(both.x1 - both.x0, both.y1 - both.y0) > sliver(first)) return false;
    }
    w->box[w->n] = b;
    w->clip[w->n++] = c;
    return true;
}

// Boxes that adjoin along a whole side are one: first those side by side, then those above each other, and again.
static int merge(Box *b, int n, double near)
{
    for (int idle = 0, across = 1; idle < 2; across = !across) {
        const int before = n;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                const Box u = b[i], v = b[j];
                const double gap = across ? v.x0 - u.x1 : v.y0 - u.y1, from = across ? v.y0 - u.y0 : v.x0 - u.x0,
                             to = across ? v.y1 - u.y1 : v.x1 - u.x1;
                if (i == j || !(fabs(gap) <= near && fabs(from) <= near && fabs(to) <= near)) continue;
                b[i] = (Box){fmin(u.x0, v.x0), fmin(u.y0, v.y0), fmax(u.x1, v.x1), fmax(u.y1, v.y1)};
                b[j] = b[--n];
                if (i == n) i = j;
                j = -1;
            }
        idle = n == before ? idle + 1 : 0;
    }
    return n;
}

static bool call_form(Parser *p, Obj form, Obj key)
{
    const int here = read_here(p, form, &key);
    if (here) return here > 0;
    Program *child = subprogram(p, form, NULL, false);
    if (!child || !child->first) return child;
    const Box all = child->box;
    Vertex corner[4] = {
        {{all.x0, all.y0}, MOVE}, {{all.x1, all.y0}, LINE}, {{all.x1, all.y1}, LINE}, {{all.x0, all.y1}, LINE}};
    hold(p, (Path){corner, 4}, concat(p->g.ctm, child->matrix), 0);
    Draw *d = emit(p, FORM);
    let_go(p);
    if (!d) return false;
    d->ink.pattern = NULL;
    d->resource = form;
    d->child = child;
    if (!child->group && inherited(p)) as_it_is(d);
    take_in(p->program, d);
    return true;
}

static bool find_windows(Parser *p, Obj form, Windows *w)
{
    for (const Byte *behind = p->rest.data, *end = behind + p->rest.len; add_window(w, p->g);) {
        p->rest = (Bytes){behind, (size_t)(end - behind)};
        const Byte *call = next_call(p, form, &behind);
        if (!call) break;
        if (!operations(p, p->rest, 0, (size_t)(call - p->rest.data))) return false;
        p->rest = (Bytes){call, (size_t)(end - call)};
        if (p->path.n || p->pending_clip) break;
    }
    w->last = p->g;
    return true;
}

static bool call_through(Parser *p, Obj form, Obj key, Windows *w)
{
    const int n = merge(w->box, w->n, sliver(&w->first));
    const bool fewer = n < w->n;
    bool ok = true;
    for (int i = 0; ok && i < n; ++i) {
        Path path;
        p->g = w->first;
        p->g.clip = w->clip[i];
        if (fewer) {
            p->g.clip = (Clip *)(uintptr_t)w->first.clip->parent;
            ok = outline(marks(p), w->box[i], &path) && add_clip(p, path, IDENTITY, false, false);
        }
        ok = ok && call_form(p, form, key);
    }
    p->g = w->last;
    return ok;
}

// The same form may be called again, in the same place, through another box beside the first one. Nothing is
// drawn in between, so these calls are made at once, and through one box where several adjoin.
static bool call_forms(Parser *p, Obj form, Obj key)
{
    if (!p->g.clip || !p->rest.len || p->path.n || p->pending_clip) return call_form(p, form, key);
    Windows *const w = mem_new(1, sizeof *w);  // too much for the stack, with many forms in each other
    if (!w) return false;
    w->first = w->last = p->g;
    w->n = 0;
    p->windows = w;
    const bool ok = find_windows(p, form, w) && (w->n ? call_through(p, form, key, w) : call_form(p, form, key));
    p->windows = NULL;
    mem_free(w);
    return ok;
}

static bool operate(Parser *p, Obj *a, int count, unsigned op)
{
    State *g = &p->g;
    File *file = p->scene->file;
    Obj res = p->resources;
    Builder *b = &p->path;
    if ((op >> 8 != 'T' && op != '\'' && op != '"') || op == OP2('T', 'r')) ++p->scene->turn;
    if (g->dyed) switch (op) {
        case 'g':
        case 'k':
        case OP2('r', 'g'):
        case OP2('c', 's'): return keep_color(p, a, 0, false);
        case 'G':
        case 'K':
        case OP2('R', 'G'):
        case OP2('C', 'S'): return keep_color(p, a, 0, true);
        case OP2('s', 'c'):
        case OP3('s', 'c', 'n'): return keep_color(p, a, count, false);
        case OP2('S', 'C'):
        case OP3('S', 'C', 'N'): return keep_color(p, a, count, true);
        case OP2('s', 'h'):
            if (p->uncolored) return false;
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
        if (!p->scene->strange) NUM(op == OP2('d', '0') ? 2 : 6);
        if (!p->program->glyph || p->measured) return false;
        p->measured = true;
        // The glyph has the color of the text, and an image in it is a stencil.
        p->uncolored = op == OP2('d', '1');
        if (p->uncolored) g->stroke = g->fill;
        g->dyed = g->dyed || p->uncolored;
        return true;
    case OP2('B', 'X'):
        REQUIRE(0);
        ++p->compatibility;
        return true;
    case OP2('E', 'X'):
        REQUIRE(0);
        if (p->compatibility) --p->compatibility;
        return true;
    case OP2('M', 'P'): REQUIRE(1); return a[0].kind == NAME;
    case OP2('D', 'P'): REQUIRE(2); return a[0].kind == NAME && (a[1].kind == NAME || a[1].kind == DICT);
    case 'i': NUM(1); return true;
    case 'q':
        REQUIRE(0);
        if (p->depth && !memcmp(g, p->stack + p->depth - 1, offsetof(State, again))) {
            int *again = &p->stack[p->depth - 1].again;
            return *again < INT_MAX && ++*again;
        }
        return save(p);
    case 'Q':
        REQUIRE(0);
        if (b->n) return false;
        if (!p->depth) return true;  // one too many has no effect
        *g = p->stack[p->depth - 1];
        if (g->again) --p->stack[p->depth - 1].again;
        else --p->depth;
        g->again = 0;
        return true;
    case OP2('c', 'm'):
        NUM(6);
        if (b->n) return false;
        g->ctm = unslanted(concat(g->ctm, (Matrix){V(0), V(1), V(2), V(3), V(4), V(5)}), p->program->box);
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
    case 'k':
        LAST(op == 'g' ? 1 : op == 'k' ? 4 : 3);
        g->fill_space = op == 'g' ? GRAY : op == 'k' ? CMYK : RGB;
        return set_color(p, a, count, false);
    case OP2('R', 'G'):
    case 'G':
    case 'K':
        LAST(op == 'G' ? 1 : op == 'K' ? 4 : 3);
        g->stroke_space = op == 'G' ? GRAY : op == 'K' ? CMYK : RGB;
        return set_color(p, a, count, true);
    case OP2('c', 's'):
    case OP2('C', 'S'): REQUIRE(1); return set_space(p, a[0], op == OP2('C', 'S'));
    case OP2('s', 'c'):
    case OP3('s', 'c', 'n'): return choose_color(p, a, count, false);
    case OP2('S', 'C'):
    case OP3('S', 'C', 'N'): return choose_color(p, a, count, true);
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
        if ((image && !stencil) || shade) {
            if (without_ink(file, get(file, v, "ColorSpace"))) return true;
            v = with_space(p, v);
            if (v.kind != DICT) return false;
            const Tone *t = shade || on_page(p) ? tone(p->scene, v, image) : NULL;
            if (shade) v = open_shading(p, t, v, g->ctm);
            Matrix back;
            if (t && t->even && v.raw.data == t->open.raw.data && !b->n && !p->pending_clip && !p->text &&
                invert(on_page(p) ? concat(p->scene->page.matrix, g->ctm) : g->ctm, &back))
                return shade ? flood(p, back, t->color) : fill_picture(p, t->color);
        }
        // A form without data draws nothing.
        if (!shade && !image) return file_packed(file, v) || call_forms(p, v, a[0]);
        Path area;
        bool hatch = stencil && p->program->pattern && stencil_area(p->scene, v, &area);
        Vertex corner[4] = {{{0, 0}, MOVE}, {{1, 0}, LINE}, {{1, 1}, LINE}, {{0, 1}, LINE}};
        hold(p, (Path){corner, shade ? 0 : 4}, g->ctm, 0);
        Draw *d = emit(p, hatch ? FILL : shade ? SHADING : IMAGE);
        let_go(p);
        if (!d) return false;
        if (hatch) {
            d->path = area;
            return true;
        }
        if (!stencil) d->ink.pattern = NULL;
        d->resource = v;
        d->letter = image && p->program->glyph;
        d->vast = image && vast(file, v);
        // The mask of a picture replaces that of the state (ISO 32000-1, 11.6.4.3). Colours that
        // are left out do not, as in other viewers.
        if (image && (picture_masked(file, v) || get(file, v, "Mask").kind == DICT)) {
            d->ink.mask = NULL;
            d->ink.own |= OWN_MASK;
        }
        return true;
    }
    case OP2('B', 'T'):
        REQUIRE(0);
        // In a knockout group it makes no difference whether a text is one mark or
        // its glyphs are: the later ones replace the earlier ones in any case.
        if (p->clipping_text || !close_letters(p)) return false;
        p->text = true;
        p->line_m = p->text_m = IDENTITY;
        return true;
    case OP2('E', 'T'):
        REQUIRE(0);
        if (!close_letters(p)) return false;
        if (p->clipping_text) {
            // A text object contributes one compound clip at ET. Taking
            // the intersection after each glyph would erase adjacent text.
            // Through nothing but blanks nothing is seen.
            Path path;
            const bool blank = !p->glyphs.n;
            const Box none = {0, 0, 0, 0};
            if (!(blank ? outline(marks(p), none, &path) : freeze(&p->glyphs, marks(p), &path)) ||
                !add_clip(p, path, IDENTITY, false, p->shown && !blank))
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
        // Where there is no font, or none that can be read, viewers take a usual one. But
        // a form can also refer to the font of an outer resource dictionary.
        if (font.kind ? font.kind != DICT
                      : !p->scene->depth && a[0].kind == NAME && !named_field(get(file, res, "Font"), a[0]).kind)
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
        ++p->marks;
        if (name(a[0], "OC")) {
            // Without the name of a layer it belongs to none.
            bool visible = true;
            const Obj layer = count == 2 ? named(p->scene, res, "Properties", a[1]) : (Obj){0};
            if (count == 2 && missing(layer) && !absent(p, "Properties", a[1])) return false;
            if (!optional(p->scene, layer, &visible)) return false;
            if (!visible && !p->hidden) p->hidden = true, p->hidden_at = p->marks;
        }
        return true;
    }
    case OP3('E', 'M', 'C'):
        REQUIRE(0);
        if (p->marks && p->marks-- == p->hidden_at) p->hidden = false;
        return true;
    // Viewers pass over a word that they do not know, and drop what stood before it.
    default: p->scene->strange = true; return true;
    }
}

// Digits with letters behind them, as in 1e-05 or -inf, are no number. Some
// viewers read one word there and some a number and a word, which comes to the
// same if the letters are not an operator. The last word can be cut short.
static bool misread(Obj v, bool last)
{
    static const char operators[] =
        " b B b* B* BDC BI BMC BT BX c cm CS cs d d0 d1 Do DP EI EMC ET EX f F f* G g gs h i ID "
        "j J K k l m M MP n q Q R re RG rg ri s S SC sc SCN scn sh T* Tc Td TD Tf Tj TJ TL Tm Tr Ts Tw Tz v w W W* y ";
    if (v.kind != KEYWORD) return false;
    const Byte *p = v.raw.data, *end = p + v.raw.len;
    if (!(digit(*p) || *p == '-' || *p == '+' || *p == '.')) return false;
    while (p < end && (digit(*p) || *p == '-' || *p == '+' || *p == '.')) ++p;
    char word[24];
    const size_t n = (size_t)(end - p);
    if (last || !n || n > 16 || !((*p | 32) >= 'a' && (*p | 32) <= 'z')) return true;
    word[0] = ' ';
    memcpy(word + 1, p, n);
    memcpy(word + 1 + n, " ", 2);
    return strstr(operators, word);
}

// What viewers read where nothing else is possible: a second point begins another number, and what closes
// nothing is a strange word, or tells that this part of a text begins within something.
static Obj mend(Lexer *s, Lexer from, bool partial)
{
    (void)spaces(&from);
    const Byte *a = from.p, *end = a, *point;
    if (a < from.end && (*a == ')' || *a == '>') && !partial) {
        s->p = a + 1;
        return (Obj){.raw = {a, 1}, .kind = KEYWORD};
    }
    while (end < from.end && (digit(*end) || *end == '-' || *end == '+' || *end == '.')) ++end;
    point = memchr(a, '.', (size_t)(end - a));
    point = point ? memchr(point + 1, '.', (size_t)(end - point) - 1) : NULL;
    from.end = point ? point : a;
    const Obj v = token(&from);
    if (v.kind != NUMBER || from.p != point) return (Obj){.kind = INVALID};
    s->p = point;
    return v;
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
        int left = 1 << 14;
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
        Clip *old = inner, *whole = (Clip *)(uintptr_t)old->whole, *c = take(to, 1, sizeof *c);
        if (!c || (whole && !keep_clips(to, &whole))) return false;
        Vertex *v = whole ? (Vertex *)(uintptr_t)whole->path.v : take(to, old->path.n, sizeof *v);
        if (!v) return false;
        inner = (Clip *)(uintptr_t)old->parent;
        if (!whole) memcpy(v, old->path.v, (size_t)old->path.n * sizeof *v);
        *c = clip_within(kept, (Path){v, old->path.n}, old->ctm, old->even);
        c->whole = whole;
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
    p->run = (TextRun){0};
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
    Windows *w = p->windows;
    ok = ok && (!w || (keep_clips(kept, &w->first.clip) && keep_clips(kept, &w->last.clip)));
    for (int i = 0; ok && w && i < w->n; ++i) ok = keep_clips(kept, &w->clip[i]);
    return ok;
}

// Whether a batch was not what its beginning promised, in this text or one around it.
static bool interrupted(const Parser *p)
{
    for (; p; p = p->outer)
        if (p->chunk && atomic_load_explicit(p->chunk->interrupted, memory_order_acquire)) return true;
    return false;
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
    for (Parser *q = p; q; q = q->outer)
        if (!close_letters(q)) return -1;
    const Streaming reading = pause_stream(file_pool(s->file));
    s->promised = s->parts || independent(p);
    const int done = interrupted(p) ? -1 : s->painter.paint(s->painter.page, s);
    resume_stream(file_pool(s->file), reading);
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
        last->kind == SHADING || last->kind == POINTS || last->ink.pattern ||
        ((p->layered || last->clip == p->g.clip) && !boxed(p, last->clip)) || layer_goes_on(s))
        return true;
    return paint_now(p) >= 0;
}

// Is it time to paint what is there?
static bool room_used(const Parser *p)
{
    const Scene *s = p->scene;
    // A later glyph of the same text may knock out an earlier one. Wait
    // for ET without increasing the allowance for the next text object.
    // Keep the existing bound on a single very long text or batch.
    return in_parts(s) && p->program == &s->page &&
           (s->waits || s->marks.held + s->batched > s->most ||
            (s->marks.held > s->full && (!p->run.open || s->marks.held >= 4 * s->part)));
}

// Most of a long drawing are numbers and operators of one or two letters. They
// are taken from the text without making objects of them. Anything else is left
// to the reader of all operations, from the beginning of the operation. Stops
// also where a path gets longer than most, and between marks if others than
// tiny ones may be read together.
static bool plain_operations(Parser *p, Lexer *s, int most, bool pack, const Byte *until)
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
            ok = !b->n || close_path(b);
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
        if (!b->n && (q >= until || (pack && !p->scene->dusty && --p->wait <= 0) || room_used(p))) return true;
    }
    return true;
}

// A text can stop within a string or an array, and nothing follows then. What else
// cannot be read is an error, although the lexer goes to the end. Viewers do not
// agree on which bracket is the end of an array with others in it.
static bool open_end(Lexer s)
{
    for (bool array = false;;) {
        while (s.p < s.end && white(*s.p)) ++s.p;
        const Byte *from = s.p;
        Obj v = token(&s);
        if (v.kind == END) return true;
        if (misread(v, false) || (array && v.kind == RBRACKET)) return false;
        array |= v.kind == ARRAY;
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

// Whether a batch comes next. Behind it the lexer goes on.
static bool batch_found(Parser *p, Lexer *s, Batch *batch, bool final)
{
    const bool continuing = p->resume && p->resume->open;
    if (s->p < s->end && *s->p == 'B' && p->g.text_mode) return false;
    // Keep a saved paint under a path clip with the clip renderer.
    // A pre-rasterized batch loses the joint edge coverage.
    if (!continuing && p->g.clip && s->p < s->end && *s->p == 'q' && !boxed(p, p->g.clip)) return false;
    return batch_probe(batch, s, concat(p->program->matrix, p->g.ctm), p->g.pen, p->g.fill_space == RGB, final,
                       continuing, p->scene->reading == AS_ONE);
}

// Tiny shapes on a page of moderate length are better off as such:
// where they touch, their cells tell that nothing shows through.
static bool batch_blurs(Parser *p, const Batch *batch)
{ return batch->kind == POLYGONS && !p->chunk && in_parts(p->scene) && in_window(p); }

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

// ---- Very many small marks -----------------------------------------------
// Other threads read the text ahead, without knowing in which state it begins, and place its marks
// when this one has found out. Where something comes that a swarm cannot paint, the usual way goes
// on from there.
enum { HERD_TEXT = 1 << 20, ROLLS = 64, SHORT_ROLL = 1 << 11, LONG_ROLL = 1 << 17, KNOWN = 1024 };
typedef struct Known {
    struct Known *next;
    const Byte *raw, *within;  // the dictionary or space, and the resources of a form that has none
    char op;
    bool ok;  // or a roll ends there
    Patch patch;
} Known;
typedef struct Herd {
    Swarm *swarm;
    Known *known[KNOWN];
    size_t piece, longest;  // bytes for each roll, and at most
    double dense;   // so much of a tile's list for each of them, by the last ones
    bool large;     // a mark comes that has to be placed alone
    bool pending;   // there are marks that are placed and not painted
    bool running;   // it came to the end of the text without trouble
    bool knockout;  // it reads in such a group
    size_t pause;   // bytes that are left to the usual way after a vain try
    size_t done;    // bytes that were painted so far,
    size_t cells;   // and what of their marks can be seen, in numbers for the tiles
    size_t words;   // of small forms
    Bytes text;
    size_t from, end[ROLLS];  // where the first roll begins, and where each should end
    Roll roll[ROLLS], form;
    Trail trail, lead[ROLLS];  // the path that is not finished at the end so far, and before each roll
    Stretch stretch[ROLLS];
    Placement group[ROLLS];
    // Before each roll, the states that it takes back and the one in which it begins, the last first,
    // and how many were saved
    State *kept;
    Look *look;
    int first[ROLLS + 1], room;
    struct {
        int depth;
        size_t marks, compatibility;
    } level[ROLLS];
    const Patch *patch[ROLLS][ROLL_NAMES];
} Herd;

static void herd_drop(Herd *h)
{
    if (!h) return;
    swarm_drop(h->swarm);
    for (int i = 0; i < ROLLS; ++i) mem_free(h->roll[i].w);
    mem_free(h->form.w);
    mem_free(h->kept);
    mem_free(h->look);
    mem_free(h);
}

static Crowd herd_done(const Scene *s) { return s->herd ? (Crowd){s->herd->done, s->herd->cells} : (Crowd){0}; }

static bool herd_paint(Parser *p)
{
    Herd *h = p->scene->herd;
    if (!h || !h->pending) return true;
    h->pending = false;
    return swarm_paint(h->swarm, file_pool(p->scene->file), p->scene->dust);
}

// The pixels that clips leave, as far as they are upright boxes. `others`: there are more.
static bool clip_pixels(const Scene *s, const Clip *clip, Box *out, bool *others)
{
    enum { CLIPS = 128 };
    int left = CLIPS;
    *out = (Box){0, 0, s->width, s->height};
    for (const Clip *c = clip; c; c = c->parent) {
        const Matrix m = concat(s->page.matrix, c->ctm);
        Box b;
        if (!--left || !matrix_ok(m) || c->shown) return false;
        if (axial(m) && path_box(c->path, &b)) *out = intersect(*out, clip_area(m, b));
        else *others = true;
    }
    return true;
}

static Look look_of(const Scene *s, const State *g)
{
    static const int known[] = {[GRAY] = IN_GRAY, [RGB] = IN_RGB, [CMYK] = IN_CMYK, [NO_INK] = 0};
    Look l = {.m = concat(s->page.matrix, g->ctm), .pen = g->pen};
    const Ink *ink[2] = {&g->fill, &g->stroke};
    const Space space[2] = {g->fill_space, g->stroke_space};
    ColorModel *const model[2] = {g->fill_model, g->stroke_model};
    bool others = false;
    const bool clear = clip_pixels(s, g->clip, &l.clip, &others);
    if (others) l.seen = g->clip;
    for (int i = 0; i < 2; ++i) {
        l.color[i] = ink[i]->color;
        l.alpha[i] = ink[i]->alpha;
        l.space[i] = known[space[i]];
        l.model[i] = space[i] == MODEL && color_shared(model[i]) ? model[i] : NULL;
        l.odd[i] = (ink[i]->pattern || (space[i] >= PATTERN && space[i] < MODEL) ? WITH_PATTERN : 0) |
                   (ink[i]->mode != NORMAL ? WITH_BLENDING : 0) | (ink[i]->mask ? WITH_MASK : 0) |
                   (clear ? 0 : WITH_CLIP);
    }
    return l;
}

static const Patch *patch_for(Parser *p, char op, Bytes text);
static bool odd_defaults(Parser *p, Obj spaces_dict);
static bool small_text(File *file, Obj form, size_t limit, Buffer *text);

// Read a text that has to consist of small marks and of what sets their state.
static bool compile(Parser *p, Bytes text, Symbol *f)
{
    enum { MARKS = 1 << 16, WORDS = 8 << 20 };
    Scene *s = p->scene;
    Herd *h = s->herd;
    Roll *r = &h->form;
    if (!odd_defaults(p, get(s->file, p->resources, "ColorSpace")) || p->odd ||
        !roll_read(r, text, 0, text.len) || r->to < text.len || r->lead || r->below || r->lenient.ended ||
        (h->words += r->n) > WORDS)
        return false;
    roll_cut(r);
    const int n = r->names;
    Word *w = take(&s->arena, r->n + 1, sizeof *w);
    RollName *names = take(&s->arena, n + 1, sizeof *names);
    const Patch **patch = take(&s->arena, n + 1, sizeof *patch);
    if (!w || !names || !patch) return false;
    memcpy(w, r->w, r->n * sizeof *w);
    memcpy(names, r->name, (size_t)n * sizeof *names);
    f->w = w;
    f->n = r->n;
    f->patch = patch;
    f->marks = r->marks;
    // The roll is needed for the forms in it.
    for (int i = 0; i < n; ++i)
        if (!(patch[i] = patch_for(p, names[i].op, names[i].text))) return false;
    for (const Word *q = w, *end = w + f->n; q < end && f->marks <= MARKS; q = roll_next(q))
        if (q->kind == NAMED && q->flag == 'D') f->marks += patch[q->n]->form->marks;
    return f->marks <= MARKS;
}

static const Symbol *symbol(Parser *p, Obj form)
{
    enum { NESTED = 8, LONG = 1 << 16 };
    Scene *s = p->scene;
    const Obj group = get(s->file, form, "Group"), res = get(s->file, form, "Resources");
    Symbol *f = take(&s->arena, 1, sizeof *f);
    bool visible = true, ok = f && form.kind == DICT && s->depth < NESTED && shown(s, form, &visible);
    if (!ok) return NULL;
    *f = (Symbol){.group = name(get(s->file, group, "S"), "Transparency")};
    if (!visible) return f;
    f->knockout = f->group && word(get(s->file, group, "K"), "true");
    (void)frame(s->file, form, &f->m, &f->box);
    Buffer text = {0};
    if (name(get(s->file, form, "Subtype"), "Form") && !file_packed(s->file, form) && matrix_ok(f->m) &&
        nonempty(f->box) && small_text(s->file, form, LONG, &text)) {
        s->decoded += text.len;
        ++s->depth;
        Parser *q = parser(s, p->program, res.kind == DICT ? res : p->resources, p->g);
        ok = q && compile(q, (Bytes){text.data, text.len}, f);
        if (q) parser_drop(q);
        --s->depth;
    } else ok = false;
    discard(&text);
    return ok ? f : NULL;
}

// What a dictionary or a space changes, by what is the same behind it in two states that differ in all.
// NULL for a layer that is hidden, for a form that is long or has other marks, and where a soft mask is
// set, whose place depends on the state.
static const Patch *patch_for(Parser *p, char op, Bytes text)
{
    Scene *s = p->scene;
    static const char *const own[4] = {"DeviceGray", "DeviceRGB", "DeviceCMYK", "Pattern"};
    static const Patch nothing = {0};
    const Obj key = {.raw = text, .kind = NAME};
    if (op == 'O') {
        bool visible = true;
        return optional(s, named(s, p->resources, "Properties", key), &visible) && visible ? &nothing : NULL;
    }
    int which = op == 'g' || op == 'D' ? 4 : 0;
    while (which < 4 && !name(key, own[which])) ++which;
    const char *const kind = op == 'g' ? "ExtGState" : op == 'D' ? "XObject" : "ColorSpace";
    const Obj v = which < 4 ? key : named(s, p->resources, kind, key);
    if (missing(v)) return NULL;
    // The name of a space of the device lies in the text, which goes.
    const Byte *raw = which < 4 ? (const Byte *)own[which] : v.raw.data;
    const Byte *within = op == 'D' && get(s->file, v, "Resources").kind != DICT ? p->resources.raw.data : NULL;
    Known **list = p->scene->herd->known + (((uintptr_t)raw >> 3) + (unsigned)op) % KNOWN, *k = *list;
    while (k && !(k->raw == raw && k->op == op && k->within == within)) k = k->next;
    if (k) return k->ok ? &k->patch : NULL;
    if (!(k = take(&s->arena, 1, sizeof *k))) return NULL;
    *k = (Known){.next = *list, .raw = raw, .within = within, .op = op};
    *list = k;
    if (op == 'D') {
        k->patch.form = symbol(p, v);
        k->ok = k->patch.form;
        return k->ok ? &k->patch : NULL;
    }
    static const Dash other = {0};
    static Program none;
    const State kept = p->g;
    State g[2] = {defaults(), defaults()};
    g[1].fill = g[1].stroke = (Ink){.alpha = .5, .mode = MULTIPLY, .mask = &none};
    g[1].pen = (Pen){2, 11, 1, 1, &other};
    g[1].font_size = 1;
    bool ok = true;
    for (int i = 0; i < 2; ++i) {
        p->g = g[i];
        ok = ok && (op == 'g' ? graphics(p, v) : set_space(p, key, op == 'C')) && !(p->g.shape && s->herd->knockout);
        g[i] = p->g;
    }
    p->g = kept;
    const State *a = g, *b = g + 1;
    k->ok = ok && !a->fill.mask;
    k->patch.to = look_of(s, a);
    if (op != 'g') k->patch.sets = op == 'C' ? SETS_LINE_SPACE : SETS_SPACE;
    else
        k->patch.sets = (a->fill.alpha == b->fill.alpha ? SETS_ALPHA : 0) |
                        (a->stroke.alpha == b->stroke.alpha ? SETS_LINE_ALPHA : 0) |
                        (a->pen.width == b->pen.width ? SETS_WIDTH : 0) | (a->pen.cap == b->pen.cap ? SETS_CAP : 0) |
                        (a->pen.join == b->pen.join ? SETS_JOIN : 0) |
                        (a->pen.miter == b->pen.miter ? SETS_MITER : 0) | (b->pen.dash != &other ? SETS_DASH : 0) |
                        (a->fill.mode == b->fill.mode ? SETS_BLENDING : 0) | (b->fill.mask != &none ? SETS_MASK : 0) |
                        (a->font_size == b->font_size ? SETS_FONT : 0);
    return k->ok ? &k->patch : NULL;
}

// Run the operations of a text which begin before a place.
static bool operations(Parser *p, Bytes text, size_t from, size_t to)
{
    Lexer s = {text.data + from, text.data + text.len};
    Obj a[MAX_OPERANDS];
    for (int n = 0; n || s.p < text.data + to;) {
        Lexer before = s;
        Obj v = token(&s);
        if (misread(v, s.p == s.end)) v.kind = INVALID;
        if (v.kind == KEYWORD) {
            unsigned op = 0;
            for (size_t i = 0; i < v.raw.len && i < 4; ++i) op = op * 256 + v.raw.data[i];
            if (!operate(p, a, n, op)) return false;
            n = 0;
            continue;
        }
        if (v.kind == ARRAY) v = object((s = before, &s));
        if (n == MAX_OPERANDS || v.kind < NUMBER || v.kind > ARRAY) return false;
        a[n++] = v;
    }
    return true;
}

// An operation that has to be done again at the end of a roll, and which of its clips it is, or -1
typedef struct {
    uint32_t at;
    int clip;
} Redo;
static void in_order(Redo *v, int *n, Redo next)
{
    int k = (*n)++;
    for (; k && v[k - 1].at > next.at; --k) v[k] = v[k - 1];
    v[k] = next;
}

// Bring the state to the end of a roll. Only the last operations count that set something.
static bool follow(Parser *p, int which)
{
    const Herd *h = p->scene->herd;
    const Roll *r = h->roll + which;
    for (int i = 0; i < r->below; ++i) p->g = p->stack[--p->depth];
    for (int d = 0; d <= r->depth; ++d) {
        const Level *l = r->level + d;
        const int states = d < r->depth ? l[1].states : r->states, clips = d < r->depth ? l[1].clips : r->clips;
        Redo v[SETTERS + 32 + ROLL_CLIPS];
        int n = 0;
        if (d && !save(p)) return false;
        for (int i = 0; i < SETTERS; ++i)
            if (l->last[i]) in_order(v, &n, (Redo){l->last[i] - 1, -1});
        for (int i = l->clips; i < clips; ++i) in_order(v, &n, (Redo){r->clip[i].at, i});
        for (unsigned i = (unsigned)states, sets = 0, own; i-- > (unsigned)l->states; sets |= own) {
            own = h->patch[which][r->state[i].name]->sets;
            if (own & ~sets) in_order(v, &n, (Redo){r->state[i].at, -1});
        }
        const Matrix m = p->g.ctm;
        for (int i = 0; i < n; ++i) {
            const int k = v[i].clip;
            if (k >= 0) p->g.ctm = concat(m, r->clip[k].turn);
            if (!operations(p, h->text, v[i].at, k >= 0 ? r->clip[k].end : v[i].at + 1)) return false;
            p->g.ctm = m;
        }
        if (l->turned) p->g.ctm = unslanted(concat(m, l->turn), p->program->box);
        if (!matrix_ok(p->g.ctm)) return false;
    }
    // Nothing is hidden here.
    const size_t ended = (size_t)r->marked.ended, closed = (size_t)r->lenient.ended;
    if (closed > p->compatibility) return false;
    p->marks = (ended < p->marks ? p->marks - ended : 0) + (size_t)r->marked.begun;
    p->compatibility += (size_t)r->lenient.begun - closed;
    return true;
}

static bool read_roll(void *ctx, int i, int slot)
{
    Herd *h = ctx;
    (void)slot;
    const size_t at = h->from + (size_t)i * h->piece, next = at + h->piece;
    h->end[i] = next < h->text.len ? roll_seam(h->text, next) : h->text.len;
    return roll_read(h->roll + i, h->text, i ? roll_seam(h->text, at) : at, h->end[i]);
}
static bool place_group(void *ctx, int i, int slot)
{
    Herd *h = ctx;
    swarm_place(h->swarm, h->group + i, slot);
    return h->group[i].how != NO_MEMORY;
}

// Note the state before a roll, for it and in case that it cannot be placed in full.
static bool keep_state(Parser *p, int i)
{
    Herd *h = p->scene->herd;
    const Roll *r = h->roll + i;
    const int first = i ? h->first[i] : 0, n = r->below + 1;
    if (first + n > h->room) {
        const int room = 2 * (first + n) + 64;
        State *kept = mem_resize(h->kept, (size_t)room, sizeof *kept);
        if (kept) h->kept = kept;
        Look *look = mem_resize(h->look, (size_t)room, sizeof *look);
        if (look) h->look = look;
        if (!kept || !look) return false;
        h->room = room;
    }
    h->first[i] = first;
    h->first[i + 1] = first + n;
    h->level[i].depth = p->depth;
    h->level[i].marks = p->marks;
    h->level[i].compatibility = p->compatibility;
    for (int k = 0; k < n; ++k) {
        h->kept[first + k] = k ? p->stack[p->depth - k] : p->g;
        h->look[first + k] = look_of(p->scene, h->kept + first + k);
    }
    return true;
}

static void go_back(Parser *p, int from, int to)
{
    const Herd *h = p->scene->herd;
    for (int i = from; i >= to; --i) {
        const State *kept = h->kept + h->first[i];
        p->depth = h->level[i].depth;
        p->marks = h->level[i].marks;
        p->compatibility = h->level[i].compatibility;
        for (int k = h->first[i + 1] - h->first[i]; --k;) p->stack[p->depth - k] = kept[k];
        p->g = *kept;
    }
}

// Find out what the names in a roll mean. Where one is unknown the roll ends.
static bool know_names(Parser *p, Bytes text, Roll *r, const Patch **patch)
{
    // It takes back only states that have a place of their own.
    int own = 0;
    while (own < r->below && own < p->depth && !p->stack[p->depth - 1 - own].again) ++own;
    size_t to = own < r->below ? r->taken[own] : r->to;
    for (int i = 0; i < r->names && r->name[i].at < to; ++i)
        if (!(patch[i] = patch_for(p, r->name[i].op, r->name[i].text))) to = r->name[i].at;
    return to == r->to || roll_read(r, text, r->from, to);
}

// Whether a path that goes on behind a roll can be painted before all of it is known
static bool long_line(const Parser *p, const Roll *r, Bytes text)
{
    const Scene *s = p->scene;
    const Look l = look_of(s, &p->g);
    return !s->painter.whole && !l.odd[1] && (l.alpha[1] == 1 || !s->herd->knockout) &&
           roll_fate(text, r->to) == STROKED;
}

// Without a path before a roll there is nothing to paint, and nothing to go on with: there it stops at once.
static bool begin_roll(const Herd *h, Roll *r)
{
    if (!r->lead || h->trail.how) return true;
    r->lead = r->w->kind != PAINT;
    return !r->lead || roll_read(r, h->text, r->from, r->from);
}

// Follow the text to the end of a roll. False if it cannot be placed after what stands before it.
static bool join_roll(Parser *p, int i)
{
    Herd *h = p->scene->herd;
    Roll *r = h->roll + i;
    const size_t end = h->end[i];
    h->lead[i] = h->trail;
    if (!know_names(p, h->text, r, h->patch[i]) || !begin_roll(h, r) || !keep_state(p, i) || !follow(p, i))
        return false;
    const double scale = longest(concat(p->scene->page.matrix, p->g.ctm)), width = p->g.pen.width;
    if (!roll_follow(r, &h->trail, p->g.pen.dash ? scale : 0)) return false;
    if (r->tail == SIZE_MAX || h->trail.how) return !h->trail.how || r->to == end;
    h->trail.how = r->to == end && long_line(p, r, h->text) ? STROKED : 0;
    h->trail.seed = (r->tail_at + 1) * 7919u;
    if (!h->trail.how) roll_cut(r);
    else if (finer_than(width, scale, trace_limit(p->g.pen.cap, p->g.pen.join, p->g.pen.dash != NULL))) {
        const Byte *text = h->text.data;
        h->trail.apart = lines_have_space(lines_ahead((Lexer){text + r->tail_at, text + h->text.len}), scale);
    }
    return true;
}

// Give what has been read to the threads that place it, in groups that are worth the way.
static int herd_groups(Parser *p, int n, size_t *at, bool *more)
{
    enum { LEAST = 100000, ALL = 64 << 20, MOST = 16 << 20 };
    Herd *h = p->scene->herd;
    int groups = 0, used = 0;
    double size = LEAST;
    for (bool on = true; used < n && on; ++used) {
        const Roll *r = h->roll + used;
        if (!join_roll(p, used)) return -1;
        h->stretch[used] = (Stretch){.roll = r, .patch = h->patch[used], .lead = h->lead[used],
                                     .tail = h->trail.how, .seed = h->trail.seed, .apart = h->trail.apart};
        if (size >= LEAST) {
            h->group[groups++] = (Placement){.v = h->stretch + used, .knockout = h->knockout};
            size = 0;
        }
        ++h->group[groups - 1].n;
        size += (double)(r->to - r->from) * (h->dense + .2);
        *at = r->to;
        // The roll before a seam in the middle of something goes beyond it. The next one is wrong then.
        on = r->to == h->end[used];
        *more = r->to >= h->end[used];
        if (r->full && r->to - r->from >= SHORT_ROLL) {
            *more = true;
            h->longest = (r->to - r->from) / 2;
        }
    }
    // Reading may have moved what they point to.
    for (int i = 0; i < used; ++i) h->stretch[i].look = h->look + h->first[i];
    for (int i = 0; i < groups; ++i) {
        h->group[i].most = ALL / groups < MOST ? ALL / groups : MOST;
        h->group[i].sorted = swarm_spare(h->swarm);
    }
    return groups;
}

// Large marks go quicker one after the other: what hides others is looked for first.
static bool large_marks(const Placement *v, int n)
{
    enum { TILES = 16 };
    size_t tried = 0, once = 0;
    for (int i = 0; i < n; ++i) {
        tried += v[i].tried;
        once += v[i].once;
    }
    return tried > TILES * once;
}

// Read and place what follows in the text, as much at a time as all threads can do together.
// Moves `at` on, and tells whether to go on from there. False after a failure.
static bool herd_step(Parser *p, size_t *at, bool *more)
{
    enum { ENOUGH = 24 << 20, WAITING = 96 << 20 };
    Herd *h = p->scene->herd;
    Pool *pool = file_pool(p->scene->file);
    const size_t start = *at;
    int n = 0;
    h->from = start;
    h->piece = (size_t)fmax(SHORT_ROLL, fmin(fmin(h->longest, 2 * (double)h->piece), ENOUGH / (ROLLS * h->dense)));
    while (n < (h->large ? 1 : ROLLS) && start + (size_t)n * h->piece < h->text.len) ++n;
    if (!together(pool, n, read_roll, h)) return false;
    const int groups = herd_groups(p, n, at, more);
    if (groups < 0) return false;
    bool ok = together(pool, groups, place_group, h), whole = true;
    size_t waiting = 0, cells = 0;
    int end = 0;
    for (int i = 0; i < groups; ++i) end += h->group[i].n;
    if (ok && !h->lead[0].how && large_marks(h->group, groups)) {
        for (int i = 0; i < groups; ++i) sorted_drop(h->group[i].sorted);
        go_back(p, end - 1, 0);
        h->trail = h->lead[0];
        *at = start;
        *more = false;
        return true;
    }
    for (int i = 0; i < groups; ++i) {
        const Placement *g = h->group + i;
        if (!ok || !whole) {
            sorted_drop(g->sorted);
            continue;
        }
        cells += g->cells;
        waiting = swarm_add(h->swarm, g->sorted);
        p->scene->dusty = h->pending = true;
        if (g->how == ALL_PLACED) continue;
        // Everything behind this place has been read in vain.
        whole = false;
        const int last = (int)(g->v - h->stretch) + g->roll;
        Roll *r = h->roll + last;
        go_back(p, end - 1, last);
        h->trail = h->lead[last];
        ok = roll_read(r, h->text, r->from, g->at) && begin_roll(h, r) && r->to == g->at && follow(p, last) &&
             roll_follow(r, &h->trail, 0);
        *at = g->at;
        *more = g->how == TOO_MUCH;
    }
    // A mark that needs more room than its share gets all of it once.
    const bool stuck = !whole && *more && *at == start;
    *more = *more && !(stuck && h->large);
    h->large = stuck && !h->large;
    if (*at > start) h->dense = fmax(.01, (double)cells / (double)(*at - start));
    h->cells += cells;
    return ok && ((whole && waiting <= WAITING) || herd_paint(p));
}

// Upright boxes, dots and short lines with round ends have a quicker way of their own if they are
// alike and stand in the text without much between them. What is set before the first one does not count.
static bool simplest(const Parser *p, const Roll *r, Bytes text)
{
    enum { ALIKE = 64 };
    if (p->scene->dusty || !axial(p->g.ctm) || !plain(p->g.fill) || !plain(p->g.stroke) || p->g.pen.dash) return false;
    int changes = 0, cap = p->g.pen.cap;
    bool lines = false, begun = false;
    for (const Word *w = r->w, *end = roll_end(r); w < end; w = roll_next(w)) {
        if (w->kind == SET && w->flag == 'J') cap = (int)w[1].v;
        if (w->kind == PAINT) {
            lines |= w->flag & STROKED;
            begun = true;
        } else changes += begun && w->kind != RING && w->kind != RECT;
    }
    return changes * ALIKE < r->marks && (!lines || cap == 1) && points_sample((Bytes){text.data, r->to});
}

// So have long runs of polygons in plain colours, and long paths of boxes under a thin pen.
static bool batch_suits(Parser *p, const Roll *r, Bytes text)
{
    enum { LONG = 1 << 16 };
    Batch batch;
    Lexer s = lexer(text);
    if (p->scene->plain_paths || p->scene->dusty || !plain(p->g.fill) || !plain(p->g.stroke)) return false;
    for (const Word *w = r->w, *end = roll_end(r); w < end; w = roll_next(w))
        if (w->kind == RING && w->flag & BENT) return false;
    return batch_found(p, &s, &batch, false) && batch.code.len >= LONG && !batch_blurs(p, &batch);
}

// The same of the first ones, as far as they can be placed by themselves, and whether they take no more than so
// many numbers. A path that goes on behind them is a line.
static bool small_marks(const Parser *p, const Look *first, double most)
{
    enum { SOME = 8 };
    const Herd *h = p->scene->herd;
    const Roll *r = h->roll;
    if (r->below > SOME) return true;
    // It can begin between q and Q.
    Look look[SOME + 1] = {*first};
    for (int k = 1; k <= r->below; ++k) look[k] = look_of(p->scene, p->stack + p->depth - k);
    const Stretch sample = {.roll = r, .patch = h->patch[0], .look = look, .tail = r->tail == SIZE_MAX ? 0 : STROKED};
    Placement trial = {.v = &sample, .n = 1, .most = 1 << 17};
    swarm_place(h->swarm, &trial, 0);
    sorted_drop(trial.sorted);
    if (trial.at < r->to) most *= (double)trial.at / (double)r->to;  // so far it went
    return (double)trial.cells <= most && !large_marks(&trial, 1);
}

// Whether the marks of a form are one picture each, which the ordinary way makes once: no filling has a line around it.
static bool one_picture_each(const Symbol *form)
{
    for (const Word *w = form->w, *end = w + form->n; w < end; w = roll_next(w)) {
        if (w->kind == PAINT && w->flag & STROKED && w->flag & FILLED) return false;
        if (w->kind == NAMED && w->flag == 'D') return false;
    }
    return true;
}

// Whether what comes is mostly small marks, and much more of it than of anything else
static bool herd_likes(Parser *p, Bytes text, bool refused)
{
    enum { SAMPLE = 1 << 14, LONGEST = 1024, MANY = 1 << 12, STACK = 4, PIECES = 150, NAMED_MARK = 64 };
    const Scene *s = p->scene;
    Herd *h = s->herd;
    Roll *r = h->roll;
    const size_t sample = text.len < SAMPLE ? text.len : SAMPLE;
    // A colour can take the place of a pattern.
    const Look l = look_of(s, &p->g);
    if (l.odd[0] & l.odd[1] & ~(unsigned)WITH_PATTERN) return false;
    if (!roll_read(r, text, 0, sample) || !know_names(p, text, r, h->patch[0])) return false;
    // What stands between clips inside each other is settled as a whole, with exact areas.
    if (r->clips > STACK) return false;
    size_t marks = (size_t)r->marks, named = 0, pictures = 0;
    if (r->tail != SIZE_MAX) {
        if (r->to < sample || !long_line(p, r, text)) roll_cut(r);
        else marks += (r->n - r->tail) / 16;
    }
    bool drawing = false, in_path = false, painted = false;
    for (const Word *w = r->w, *end = roll_end(r); w < end; w = roll_next(w)) {
        if (w->kind == PAINT) {
            painted = true;
            in_path = false;
        } else if (w->kind == RING || w->kind == RECT) {
            if (in_path || (w->kind == RING && w->n > 2)) drawing = true;
            in_path = true;
        } else if (painted && (w->kind == SET || w->kind == TURN)) drawing = true;
        if (w->kind != NAMED || w->flag != 'D') continue;
        const Symbol *form = h->patch[0][w->n]->form;
        named += (size_t)form->marks;
        if (one_picture_each(form)) pictures += (size_t)form->marks;
    }
    marks += named;
    // A swarm has a picture of its own, which takes as long as it saves with one or two bytes of text for each pixel.
    // Nobody knows how much comes after this piece: perhaps as much as there was.
    const double ahead = (double)text.len + (p->partial ? (double)s->decoded : 0);
    if (ahead * (1 + NAMED_MARK * (double)named / (double)r->to) < 1.5 * s->width * s->height) return false;
    // Extra digits in the coordinates do not make a drawing dense. Keep
    // related strokes together when there is less than one mark per 4x4
    // square. Runs of independent dots and lines can still use the swarm.
    if (drawing && !named && 16. * (double)marks * ahead < (double)r->to * s->width * s->height) return false;
    // Lines around curves would be dozens of pieces each. A name counts, too.
    const double most = 3 * pictures > marks ? PIECES * (double)pictures : INFINITY;
    // The text of forms is much longer than their names.
    return r->to >= sample / 2 && (text.len >= SAMPLE || marks >= MANY) && marks * LONGEST > r->to &&
           !simplest(p, r, text) && (refused || !batch_suits(p, r, text)) && small_marks(p, &l, most);
}

static bool herd_may(const Parser *p)
{
#ifdef EMIPDF_NO_HERD
    return false;
#endif
    const Scene *s = p->scene;
    return in_parts(s) && page_text(p) && !p->path.n && !p->pending_clip && !p->text &&
           !p->hidden && !p->uncolored && !p->odd && !p->clipping_text && !p->joined.n &&
           !(p->resume && p->resume->open);
}

// Keep the scratch space for inspecting a long run out of each recursive call to commands().
// Paint the small marks that come next: 1 if there were some, 0 if not, -1 after a failure.
// `next` is where to try again. A batch has already been refused up to another place.
static __attribute__((noinline)) int herd_marks(Parser *p, Lexer *s, const Byte **next, const Byte *refused)
{
    enum { PAUSE = 1 << 16, LONGEST_PAUSE = 1 << 19, LITTLE = 1 << 11, EARLY = 1 << 20 };
    Scene *c = p->scene;
    Herd *h = p->scene->herd;
    const size_t rest = (size_t)(s->end - s->p);
    // It may be the end of the text of a form up to which it came.
    const bool going = h && h->running;
    if (going) h->running = false;
    if (!herd_may(p)) return 0;
    *next = s->end;
    if (!going) {
        if (rest < LITTLE) return 0;
        // A short text can name forms, which count when they have been read.
        if (c->decoded < HERD_TEXT) {
            *next = s->p + LITTLE;
            return 0;
        }
        if (!h) {
            if (!(h = p->scene->herd = mem_zero(1, sizeof *h))) return 0;
            h->swarm = swarm_new(c->width, c->height, c->page.matrix, pool_threads(file_pool(c->file)),
                                 press_open(c->file, (Obj){0}));
            h->piece = PAUSE / 2;
            h->longest = LONG_ROLL;
            h->dense = .2;
            h->pause = PAUSE;
        }
        if (!h->swarm) return 0;
        *next = h->pause < rest ? s->p + h->pause : s->end;
        h->pause = h->pause < LONGEST_PAUSE ? 2 * h->pause : h->pause;
        if (!herd_likes(p, (Bytes){s->p, rest}, s->p < refused)) return 0;
    }
    if (!c->dust && !(c->dust = dust_new(c->width, c->height))) return 0;
    if (!c->dusty) {
        if (!batch_wait(c)) return -1;
        const Painter painter = c->painter;
        const int done = paint_now(p);
        // The ground of the page may still come.
        if (!done && c->marks.held < EARLY) c->painter = painter;
        if (done <= 0) return done;
    }
    h->text = (Bytes){s->p, rest};
    h->knockout = p->g.knocks;
    h->trail.how = 0;
    size_t at = 0;
    bool ok = true;
    for (bool more = true; ok && more && at < rest;) ok = herd_step(p, &at, &more);
    // What is painted in part has to go on as such.
    c->misled |= h->trail.how != 0;
    ++c->dusted;
    if (!ok || h->trail.how) return -1;
    h->running = at == rest;
    h->done += at;
    s->p += at;
    if (at >= PAUSE) {
        h->pause = PAUSE;
        *next = s->p;
    } else h->piece = PAUSE / ROLLS;
    return at > 0;
}

static bool commands(Parser *p, Bytes data, bool final, bool pack)
{
    p->unseen = data.len;
    p->ending = final;
    // Both the sequential reader and the parallel decoder guess where a
    // mark ends. An open string or operand at that boundary must force a
    // retry, or its continuation could be mistaken for drawing operators.
    const bool partial = p->partial || !final;
    Obj a[MAX_OPERANDS];
    Lexer s = lexer(data);
    int count = 0, ahead = LONG_PATH;
    const Byte *herd = s.p;
    const Byte *refused = s.p;  // the end of the last run whose marks are read one by one
    for (;;) {
        if (!count) s.p = pass_white(s.p, s.end);
        if (!count && room_used(p) && !paint_marks(p)) return false;
        if (!count && (s.p >= herd || (p->scene->herd && p->scene->herd->running)) &&
            herd_marks(p, &s, &herd, refused) < 0)
            return false;
        if (!count && !p->resume && (!pack || p->path.n || p->scene->dusty || (p->wait > 0 && !p->chunk)) &&
            !plain_operations(p, &s, ahead, pack, herd))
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
                if (!final) return true;
                if (p->resume && p->resume->open) return false;
            }
        }
        bool probe = pack && !p->odd && !p->g.dyed && !count && !p->path.n && !p->pending_clip && !p->text &&
                     !p->scene->dusty;
        if (probe && p->wait > 0 && !p->resume && !p->chunk) {
            --p->wait;
            probe = false;
        }
        bool look = probe && !p->hidden && plain(p->g.stroke) && worth_a_look(p);
        if (look && s.p >= refused && page_text(p) && plain(p->g.fill)) {
            Batch batch;
            Matrix m = concat(p->program->matrix, p->g.ctm);
            bool continuing = p->resume && p->resume->open;
            Lexer from = s;
            bool found = batch_found(p, &s, &batch, final);
            if (found && batch_blurs(p, &batch)) {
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
            const int done = found ? batch_marks(p, &s, batch, m, continuing) : 0;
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
        Lexer before = s;
        Obj v = token(&s);
        if (v.kind == INVALID || misread(v, s.p == s.end)) v = mend(&s, before, partial);
        // What is still open or has no operator at the end has no effect.
        if (partial && (v.kind == INVALID || (v.kind == END && count))) p->scene->miscut = true;
        if (v.kind == END || (v.kind == INVALID && s.p == s.end && open_end(before)))
            return !p->scene->miscut;
        if (v.kind >= RBRACKET && !partial) v.kind = KEYWORD;
        if (v.kind == KEYWORD) {
            if (v.raw.len > 3) {
                p->scene->strange = true;
                count = 0;
                continue;
            }
            unsigned op = 0;
            for (size_t i = 0; i < v.raw.len; ++i) op = op * 256 + v.raw.data[i];
            if (op == OP2('B', 'I')) {
                if (count || p->text || p->path.n || p->pending_clip || p->parted == PARTS) return false;
                Lexer start = s;
                Samples *image = p->odd || p->abbreviated ? NULL : inline_samples(p->scene->file, marks(p), &s);
                if (!image) {
                    s = start;
                    image = inline_picture(p->scene->file, marks(p), &s, p->resources, p->stead);
                }
                if (!image && partial) p->scene->miscut = true;
                if (!image || (!image->stencil && p->uncolored)) return false;
                Color only;
                if (!p->hidden && on_page(p) && picture_even(p->scene->file, (Obj){0}, image, &only)) {
                    if (!fill_picture(p, only)) return false;
                } else if (!p->hidden) {
                    Draw *d = emit(p, IMAGE);
                    if (!d) return false;
                    if (!image->stencil) d->ink.pattern = NULL;
                    d->samples = image;
                    d->letter = p->program->glyph;
                }
                continue;
            }
            p->rest = (Bytes){s.p, (size_t)(s.end - s.p)};
            if (!operate(p, a, count, op)) return false;
            s.p = p->rest.data;  // calls of the same form have been read together
            p->rest = (Bytes){0};
            count = 0;
            continue;
        }
        if (v.kind == ARRAY || v.kind == DICT) {
            s.p = v.raw.data;
            before = s;
            v = object(&s);
            if (v.kind == INVALID && partial) p->scene->miscut = true;
            else if (v.kind == INVALID && s.p == s.end && open_end(before)) continue;
        }
        if (count == MAX_OPERANDS || v.kind < NUMBER || v.kind > DICT) return false;
        a[count++] = v;
    }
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

static bool sheet_shape(Sheet *s, Model *form, Solid g, Point *v, int n, bool convex)
{
    if (n > 1 && v[0].x == v[n - 1].x && v[0].y == v[n - 1].y) --n;
    if (n < 3) return true;
    if (!convex && !square_edges(v, n) && !convex_fill(v, n)) return false;
    if (!form) return sheet_fill(s, v, n, g.ink, g.clip);
    if (++s->paths > 32768) return false;
    // What a box cuts ends with whole pixels of the page. Nobody knows them here.
    for (int i = 0; i < n; ++i)
        if (!(fabs(v[i].x) < 1e8 && fabs(v[i].y) < 1e8) || !contains(g.clip, (Box){v[i].x, v[i].y, v[i].x, v[i].y}))
            return false;
    Stamp *p = take(&s->templates, 1, sizeof *p + n * sizeof *v);
    if (!p) return false;
    *p = (Stamp){.n = n, .ink = g.ink, .inherited = g.inherited};
    memcpy(p->v, v, n * sizeof *v);
    if (form->last) form->last->next = p;
    else form->first = p;
    form->last = p;
    return true;
}

// A clip takes whole pixels, see touched(). The sheet counts in cells.
static Box sheet_clip(Box b)
{
    b = touched((Box){b.x0 / ZOOM, b.y0 / ZOOM, b.x1 / ZOOM, b.y1 / ZOOM});
    return (Box){ZOOM * b.x0, ZOOM * b.y0, ZOOM * b.x1, ZOOM * b.y1};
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
                const Point a = path[0], b = path[2];
                const Box box = {fmin(a.x, b.x), fmin(a.y, b.y), fmax(a.x, b.x), fmax(a.y, b.y)};
                g.clip = intersect(g.clip, form ? box : sheet_clip(box));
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

// It has a frame of its own: what it keeps is no use while forms in each other are read.
static __attribute__((noinline)) int sheet_page(Parser *p, Bytes code)
{
    Sheet sheet;
    Course c;
    if (!sheet_begin(p, &sheet, &c, code)) return 0;
    if (sheet_commands(&sheet, NULL, &c, code)) return sheet_end(p, &sheet, &c);
    sheet_drop(&sheet);
    return 0;
}

// ---- Text in pieces ------------------------------------------------------
static unsigned word_code(const Byte *p, size_t n) { return n == 1 ? *p : n == 2 ? OP2(p[0], p[1]) : 0; }

static bool ends_mark(const Byte *p, size_t n)
{
    switch (word_code(p, n)) {
    case 'Q':
    case 'S':
    case 's':
    case 'n':
    case 'F':
    case 'f':
    case 'B':
    case 'b':
    case OP2('f', '*'):
    case OP2('B', '*'):
    case OP2('b', '*'):
    case OP2('E', 'T'):
    case OP2('D', 'o'): return true;
    default: return false;
    }
}

// What the marks behind it look like. No path is open there.
static bool ends_setting(const Byte *p, size_t n)
{
    switch (word_code(p, n)) {
    case 'q':
    case 'w':
    case 'J':
    case 'j':
    case 'M':
    case 'd':
    case 'i':
    case 'g':
    case 'G':
    case 'k':
    case 'K':
    case OP2('c', 'm'):
    case OP2('r', 'g'):
    case OP2('R', 'G'):
    case OP2('g', 's'):
    case OP2('c', 's'):
    case OP2('C', 'S'):
    case OP2('s', 'c'):
    case OP2('S', 'C'): return true;
    default: return false;
    }
}

// Does what follows read like a program: not like the inside of a string, of a comment or of
// the data of a picture? The parser finds out if it was one all the same.
static bool reads_on(Bytes text, size_t from)
{
    enum { TOKENS = 32, NEAR = 4096 };
    Lexer s = {text.data + from, text.data + (text.len - from < NEAR ? text.len : from + NEAR)};
    for (int i = 0; i < TOKENS; ++i) {
        Obj v = token(&s);
        if (v.kind == END) break;
        if (s.p < s.end && (v.kind <= INVALID || (v.kind == KEYWORD && v.raw.len > 3))) return false;
    }
    return true;
}

// The end of the last operator that finishes a mark. If there is none, then of the last one that sets something.
static size_t last_cut(Bytes text)
{
    enum { TRIES = 64 };
    const Byte *d = text.data;
    int tries = 0;
    size_t setting = 0;
    // The line that was looked at last, and its first comment. A text can be one line.
    size_t line = SIZE_MAX, note = 0;
    for (size_t to = text.len, from; to > 2 && tries < TRIES; to = from) {
        // The word before to, between two white characters.
        while (to && !white(d[to - 1])) --to;
        while (to && white(d[to - 1])) --to;
        for (from = to; from && !white(d[from - 1]); --from) {}
        if (to == text.len || !from || to - from > 2) continue;
        const bool mark = ends_mark(d + from, to - from);
        if (!mark && (setting || !ends_setting(d + from, to - from))) continue;
        ++tries;
        if (line >= from) {
            for (line = from; line && d[line - 1] != '\n' && d[line - 1] != '\r';) --line;
            const Byte *sign = memchr(d + line, '%', from - line);
            note = sign ? (size_t)(sign - d) : from;
        }
        if (note < from || !reads_on(text, to)) continue;
        if (mark) return to;
        setting = to;
    }
    return setting;
}

// Where a text that goes on with the one before can be cut for the first time from here on: behind an
// operator that finishes a mark. A path or a text object can be much longer. Then it is a place in
// it, in a path where a part of it is closed, if there is one: a path of many parts is painted by
// several threads, and if that has begun, which is what divided means, it can be cut nowhere else.
static size_t first_cut(Bytes text, size_t from, bool divided)
{
    enum { NEAR = 1 << 14 };
    if (!text.len) return 0;
    const Byte *d = text.data;
    size_t part = 0, inner = 0, i = from < text.len ? from : text.len;
    // The first word may have begun in the text before, and the last one may go on in the next.
    while (i < text.len && !white(d[i])) ++i;
    while (i < from + NEAR || !(part || inner)) {
        while (i < text.len && white(d[i])) ++i;
        const Byte *word = d + i;
        while (i < text.len && !white(d[i])) ++i;
        const size_t len = (size_t)(d + i - word);
        if (i == text.len) break;
        if (*word < 'A' || len > 2) continue;
        if (ends_mark(word, len)) {
            if (reads_on(text, i)) return i;
        } else if (!part && (len == 1 ? *word == 'h' : word[0] == 'r' && word[1] == 'e')) {
            Lexer s = {d + i, d + text.len};
            if (token(&s).kind != NUMBER || !reads_on(text, i)) continue;
            part = i;
            if (divided) break;
        } else if (!inner && (len == 1 ? strchr("lcvy", *word) != NULL : word[0] == 'T' && (word[1] | 32) == 'j')) {
            if (reads_on(text, i)) inner = i;
        }
    }
    return part || divided ? part : inner;
}

// The streams of a program are read as one text. Each is plain here or packed by Flate:
// other filters in front of that are taken off.
typedef struct {
    Passage *v;
    int n, room;
    size_t load, own;  // of all data as if they were packed, and of those that are not in the file
    Arena kept;        // which are here
} Contents;

static void contents_close(Contents *c)
{
    mem_free(c->v);
    reset(&c->kept);
    *c = (Contents){0};
}

static bool contents_put(Contents *c, Passage passage)
{
    if (c->n == c->room) {
        const int room = c->room ? 2 * c->room : 4;
        Passage *v = mem_resize(c->v, (size_t)room, sizeof *v);
        if (!v) return false;
        c->v = v;
        c->room = room;
    }
    c->v[c->n++] = passage;
    return true;
}

// Fill a place in the list, if the filters in front came off well.
static bool contents_set(Contents *c, int at, Payload *s, bool ok)
{
    if (!ok || s->own.cap > MAX_PROGRAM - c->own || (s->own.data && !adopt(&c->kept, s->own.data))) {
        stream_close(s);
        return false;
    }
    c->own += s->own.cap;
    c->v[at] = (Passage){s->data, s->count > 0};
    return true;
}

static bool front_off(File *file, Payload *s)
{ return stream_front(file, s) && (!s->count || stream_flate(s) || stream_strip(file, s, 0, MAX_PROGRAM)); }

// Streams that wait for that, and their places. Several threads do it at the same time.
typedef struct {
    File *file;
    int n;
    size_t size;
    struct {
        Payload stream;
        int at;
    } v[256];
} Fronts;

static bool front_job(void *ctx, int index, int slot)
{
    (void)slot;
    Fronts *f = ctx;
    return front_off(f->file, &f->v[index].stream);
}

static bool fronts_off(Contents *c, Fronts *f)
{
    if (!f || !f->n) return true;
    Pool *pool = f->n > 1 && f->size >= (256u << 10) ? file_pool(f->file) : NULL;
    if (pool) file_share(f->file, true);
    bool ok = parallel(pool, f->n, front_job, f);
    if (pool) file_share(f->file, false);
    for (int i = 0; i < f->n; ++i) ok = contents_set(c, f->v[i].at, &f->v[i].stream, ok);
    f->n = 0;
    f->size = 0;
    return ok;
}

static bool contents_add(Contents *c, File *file, Obj stream, Fronts **fronts)
{
    enum { LONG = 1 << 20 };  // enough for several threads by itself
    Payload s;
    if (!stream_open(file, stream, &s)) return false;
    // Some producers leave null pieces in a split Contents array,
    // including a Filter entry but no bytes to pass to the filter.
    if (!s.data.len) return true;
    if (!contents_put(c, (Passage){0})) return false;
    const bool front = s.count && !stream_flate(&s);
    if (!front || !fronts || s.data.len >= LONG)
        return contents_set(c, c->n - 1, &s, !front || front_off(file, &s));
    Fronts *f = *fronts;
    if (!f) {
        *fronts = f = mem_new(1, sizeof *f);
        if (!f) return false;
        f->file = file;
        f->n = 0;
        f->size = 0;
    }
    if (f->n == sizeof f->v / sizeof *f->v && !fronts_off(c, f)) return false;
    f->v[f->n].stream = s;
    f->v[f->n++].at = c->n - 1;
    f->size += s.data.len;
    return true;
}

// A stream that is named again is unpacked for all places, if it says little: behind that are only blanks.
static void contents_unpack(Contents *c, Passage *v)
{
    enum { SHORT = 4096, STEP = 1 << 18, MOST = 64 << 20 };  // most: of all such texts
    if (c->own > MOST) return;
    Buffer text = {0};
    size_t used = 0;
    bool more = false;
    Pieces *p = pieces_open(v, 1);
    bool ok = p && pieces_next(p, &text, &used, SHORT, &more);
    const size_t len = text.len;
    Byte *plain = ok ? take(&c->kept, len + 1, 1) : NULL;
    if (plain) memcpy(plain, text.data, len);
    // Behind a comment one of the blanks can be its end.
    ok = plain && !(more && memchr(plain, '%', len));
    while (ok && more) {
        used = text.len;
        ok = pieces_next(p, &text, &used, STEP, &more);
        const Byte *end = text.data + text.len;
        ok = ok && pass_white(text.data + used, end) == end;
    }
    if (ok) {
        *v = (Passage){{plain, len}, false};
        c->own += len;
    }
    pieces_close(p);
    discard(&text);
}

static bool contents_list(Contents *c, File *file, Obj streams, Fronts **fronts)
{
    // A page can name the same stream many times.
    enum { SEEN = 256 };
    struct {
        int id, generation, at;
        bool again;
    } seen[SEEN] = {{0}}, *old;
    Lexer s = elements(streams);
    for (Obj v = object(&s); v.kind; v = object(&s)) {
        if (v.kind == INVALID || c->n == MAX_DRAWS) return false;
        // Null and all else that is no stream adds nothing.
        if (v.kind != REF) continue;
        old = seen + (unsigned)v.id % SEEN;
        if (old->id && old->id == v.id && old->generation == v.generation) {
            if (!c->v[old->at].data.data && !fronts_off(c, *fronts)) return false;
            if (!old->again && c->v[old->at].packed) contents_unpack(c, c->v + old->at);
            old->again = true;
            if (!contents_put(c, c->v[old->at])) return false;
            continue;
        }
        const int at = c->n;
        const Kind kind = resolve(file, v).kind;
        if (kind != DICT && kind > INVALID) continue;
        if (!contents_add(c, file, v, fronts)) return false;
        if (c->n == at) continue;
        old->id = v.id;
        old->generation = v.generation;
        old->at = at;
        old->again = false;
    }
    return fronts_off(c, *fronts);
}

static bool contents_open(Contents *c, File *file, Obj streams)
{
    enum { PLAIN = 4 };  // times as long as packed text
    *c = (Contents){0};
    Fronts *fronts = NULL;
    const bool ok = streams.kind == ARRAY ? contents_list(c, file, streams, &fronts)
                                          : streams.kind == DICT && contents_add(c, file, streams, NULL);
    mem_free(fronts);
    int n = 0;
    for (int i = 0; i < c->n; ++i) {
        const Passage v = c->v[i];
        if (!v.data.len) continue;
        c->load += v.packed ? v.data.len : v.data.len / PLAIN;
        c->v[n++] = v;
    }
    c->n = n;
    return ok;
}

// The whole text of a form, if it is short and can be read.
static bool small_text(File *file, Obj form, size_t limit, Buffer *text)
{
    Contents c;
    bool ok = contents_open(&c, file, form) && c.load <= limit;
    for (int i = 0; ok && i < c.n; ++i)
        ok = c.v[i].packed ? flate(c.v[i].data, text, limit, file_pool(file))
                           : append(text, c.v[i].data.data, c.v[i].data.len, limit);
    contents_close(&c);
    return ok;
}

// The text in pieces. If there is another thread, it decodes the next one meanwhile. The first one
// tells whether the text is a long one.
enum { PIECE = 1 << 18, FIRST_PIECE = HERD_TEXT, LONG_PIECE = 1 << 22 };
typedef struct {
    Pool *pool;  // or NULL
    Pieces *flow;
    Buffer text;
    size_t used, piece;
    bool more, ok;
    Ticket ticket;
} Feed;

static bool decode_ahead(void *ctx, int index, int slot)
{
    (void)index;
    (void)slot;
    Feed *f = ctx;
    f->used = f->text.len;
    f->ok = pieces_next(f->flow, &f->text, &f->used, f->piece, &f->more);
    return true;
}

static bool feed_begin(Feed *f, const Contents *c)
{
    f->flow = pieces_open(c->v, c->n);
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
    const size_t want = text->len + size;
    do {
        if (!receive_ticket(f->pool, &f->ticket) || !f->ok ||
            (f->text.len > f->used && !append(text, f->text.data + f->used, f->text.len - f->used, MAX_PROGRAM)))
            return false;
        *more = f->more;
        f->piece = size;
        if (*more) submit(f->pool, &f->ticket, decode_ahead, f, 0, true);
    } while (*more && text->len < want);
    return true;
}

// Read the text as it is decoded, a piece at a time, and forget what is read. Try to paint
// a sheet first, which is too large for the stack: such forms can lie in each other.
typedef struct {
    Sheet sheet;
    Course course;
} Trial;
static bool read_pieces(Parser *p, const Contents *c, bool try)
{
    Scene *s = p->scene;
    Buffer text = {0};
    size_t used = 0, size = FIRST_PIECE;
    Trial *t = try ? mem_new(1, sizeof *t) : NULL;
    Pool *pool = file_pool(s->file);
    Feed feed = {.pool = begin_brief(pool) ? pool : NULL, .piece = size};
    bool ok = feed_begin(&feed, c), sheeted = false;
    s->miscut |= !ok;
    const size_t decoded = s->decoded;
    for (bool more = true; ok && more;) {
        size_t before = text.len - used;
        ok = !mem_page_over() && feed_next(&feed, &text, &used, size, &more) &&
             (s->decoded += text.len - used - before) <= MAX_READ;
        s->miscut |= !ok;
        if (!ok) break;
        p->partial = more;
        // A piece begins between two operators. Blanks there need no room, however many they are.
        used = (size_t)(pass_white(text.data + used, text.data + text.len) - text.data);
        Bytes part = {text.data + used, text.len - used};
        if (more && !part.len) {
            size = size < LONG_PIECE ? 2 * size : LONG_PIECE;
            continue;
        }
        if (more) part.len = last_cut(part);
        if (more && !part.len) {
            size *= 2;
            continue;
        }
        if (try) sheeted = t && sheet_begin(p, &t->sheet, &t->course, part);
        try = false;
        ok = sheeted ? sheet_commands(&t->sheet, NULL, &t->course, part) : commands(p, part, true, !s->plain_paths);
        used += part.len;
        // All threads together read more than one of them.
        size = s->herd && s->herd->running ? LONG_PIECE : PIECE;
    }
    (void)finish_stream(feed.pool);  // before what it reads and writes goes
    pieces_close(feed.flow);
    p->partial = false;
    discard(&feed.text);
    discard(&text);
    int done = sheeted && ok ? sheet_end(p, &t->sheet, &t->course) : 0;
    if (sheeted && !ok) sheet_drop(&t->sheet);
    mem_free(t);
    if (!sheeted) return ok;
    if (done || s->miscut) return done > 0;
    s->decoded = decoded;
    return read_pieces(p, c, false);
}

// A longer text is decoded by all threads in pieces of a few MB. Each piece lives as long as a batch
// of marks reads it.
typedef struct Fragment {
    struct Fragment *next;
    Chunk chunk;
    PointsAhead ahead;
    Ticket scan;
    bool first;  // it begins with a stream
    bool blank;  // there is no word in it
} Fragment;
typedef struct Fragments {
    struct Fragments *next;
    FlateFlow *flow;
    Fragment *first, **last;
    size_t rest;  // of the last one behind its cut
    int waiting;  // behind the one that is being read
    bool ended;
    _Atomic bool interrupted;
} Fragments;

static Fragments *fragments_open(Scene *s, const Contents *c, Bytes sample)
{
    // Tiny marks let go of their text at once: many small pieces are better.
    const bool marks = points_sample(sample);
    Fragments *f = take(&s->arena, 1, sizeof *f);
    if (!f) return NULL;
    *f = (Fragments){.next = s->fragments,
                     .flow = (marks ? flate_fine : flate_start)(c->v, c->n, MAX_READ, file_pool(s->file)),
                     .rest = SIZE_MAX / 2};  // there is none in front of the first
    if (!f->flow) return NULL;
    f->last = &f->first;
    s->flowing = true;
    return s->fragments = f;
}

static bool fragments_close(Scene *s, Fragments *f, bool ok)
{
    const bool sound = flate_end(f->flow);
    f->flow = NULL;
    s->flowing = false;
    s->miscut |= ok && !sound;
    return ok && sound && !atomic_load_explicit(&f->interrupted, memory_order_acquire);
}

// Receive some more pieces. Those of tiny marks have them collected by other threads.
static bool fragments_ahead(Parser *p, Fragments *f, int count, bool marks)
{
    enum { LEAST = 1 << 20 };  // that a piece has to read
    Scene *s = p->scene;
    const bool divided = p->resume && p->resume->open;
    while (f->waiting < count && !f->ended) {
        Fragment *v = take(&s->arena, 1, sizeof *v);
        if (!v) return false;
        *v = (Fragment){.scan = {.done = true, .valid = true},
                        .chunk = {.flow = f->flow, .interrupted = &f->interrupted}};
        *f->last = v;
        f->last = &v->next;
        Buffer *text = &v->chunk.bytes;
        s->miscut |= !flate_next(f->flow, text, &v->first);
        if (s->miscut || (s->decoded += text->len) > MAX_READ) return false;
        ++f->waiting;
        f->ended = !text->len;
        v->ahead.text = bytes(text);
        v->blank = text->len && pass_white(text->data, text->data + text->len) == text->data + text->len;
        v->ahead.from = v->blank ? 0 : first_cut(v->ahead.text, f->rest < LEAST ? LEAST - f->rest : 0, divided);
        f->rest = (v->ahead.from ? 0 : f->rest) + text->len - v->ahead.from;
        if (marks && v->ahead.from) submit(file_pool(s->file), &v->scan, points_ahead, &v->ahead, 0, true);
    }
    return true;
}

// Whether only blanks follow the last mark of a text, so that more of them can be read by themselves.
static bool ends_blank(Bytes text)
{
    const Byte *end = text.data + text.len;
    return pass_white(text.data + last_cut(text), end) == end;
}

// Marks do not end where a piece does. The end of one is taken from the next pieces. Blanks between two marks
// are not: they can be more than there is room for twice.
static bool read_fragments(Parser *p, Fragments *f)
{
    Pool *pool = file_pool(p->scene->file);
    size_t skip = 0;
    bool marks = false, ok = fragments_ahead(p, f, 1, false);
    for (Fragment *v = f->first, *next; ok && v; v = next) {
        --f->waiting;
        Buffer *text = &v->chunk.bytes;
        bool blank = v->blank, held = false;  // the text so far; the last piece, which had to go with it
        ok = receive_ticket(pool, &v->scan);
        for (;;) {
            ok = ok && fragments_ahead(p, f, marks ? 2 + pool_threads(pool) / 2 : 1, marks);
            next = v->next;
            if (!ok || !next) break;
            if (next->blank && (blank || (!held && ends_blank((Bytes){text->data + skip, text->len - skip})))) break;
            held = next->blank;
            blank = false;
            const Bytes more = bytes(&next->chunk.bytes);
            const size_t cut = next->ahead.from;
            ok = (!next->first || append(text, " ", 1, MAX_PROGRAM)) &&
                 append(text, more.data, cut ? cut : more.len, MAX_PROGRAM);
            if (cut) break;
            // Nothing in it could be cut.
            v->next = next->next;
            if (!v->next) f->last = &v->next;
            --f->waiting;
            flate_recycle(f->flow, &next->chunk.bytes);
        }
        if (!ok) break;
        atomic_init(&v->chunk.readers, 1);
        v->ahead.text = bytes(text);
        p->chunk = &v->chunk;
        p->ahead = &v->ahead;
        const Draw *before = p->program->last;
        ok = text->len == skip || commands(p, (Bytes){text->data + skip, text->len - skip}, !next, true);
        p->ahead = NULL;
        // Only batches still read the text, and count as its readers.
        chunk_release(&v->chunk);
        ok = ok && !interrupted(p);
        marks = p->program->last && p->program->last != before && p->program->last->kind == POINTS;
        skip = next ? next->ahead.from : 0;
    }
    p->chunk = NULL;
    return ok;
}

// Damaged data count up to the damage. A string that is open there has no end and no operator.
// The library's reader does not hand out the last few of these bytes, but it knows where it
// stopped, and data which end there are read in full.
static bool salvage(Bytes raw, Buffer *out, size_t most)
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
            for (size_t n; ok && (n = fz_read(ctx, data, part, sizeof part));) ok = append(out, part, n, most);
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
    return ok;
}

static bool program_bytes(Parser *p, const Contents *c, Buffer *out)
{
    Scene *s = p->scene;
    // No letter, cell or form that is read by itself says as much as a page can.
    const size_t most = page_text(p) ? MAX_PROGRAM : MAX_PROGRAM / 4;
    for (int i = 0; i < c->n; ++i) {
        const Bytes raw = c->v[i].data;
        const size_t before = out->len;
        if (before && !append(out, " ", 1, most)) return false;
        // An array may have very many tiny unfiltered members. Copy
        // their already bounded slices directly from the file mapping.
        if (!c->v[i].packed) {
            if (!append(out, raw.data, raw.len, most)) return false;
            continue;
        }
        const size_t at = out->len;
        if (flate_append(raw, out, most, file_pool(s->file))) continue;
        out->len = at;
        // What has taken that much room is not damaged but too long.
        if (out->cap > most / 2 || !salvage(raw, out, most)) return false;
    }
    return true;
}

static size_t passage_peek(const Passage *v, Byte *text, size_t cap)
{
    if (v->packed) return flate_peek(v->data, text, cap);
    const size_t n = v->data.len < cap ? v->data.len : cap;
    memcpy(text, v->data.data, n);
    return n;
}

static bool read_program(Parser *p, const Contents *c)
{
    enum { SAMPLE = 1 << 16, LONG = 128 << 10, VERY_LONG = 32 << 20 };
    Scene *s = p->scene;
    if (page_text(p) && s->reading != AS_ONE && c->load >= LONG) {
        const Passage *longest = c->v;
        for (int i = 1; i < c->n; ++i)
            if (c->v[i].data.len > longest->data.len) longest = c->v + i;
        Byte *text = mem_new(SAMPLE, 1);
        if (!text) return false;
        const Bytes sample = {text, passage_peek(longest, text, SAMPLE)};
        const bool together = c->load >= VERY_LONG && s->reading == BY_ALL && !s->flowing;
        Fragments *all = together ? fragments_open(s, c, sample) : NULL;
        // A path or a text object that goes on and on is better read as one.
        const Byte *rest = text + last_cut(sample), *end = text + sample.len;
        const bool in_pieces = rest > text + sample.len / 4 || pass_white(rest, end) == end;
        mem_free(text);
        if (all) return fragments_close(s, all, read_fragments(p, all));
        if (in_pieces) return read_pieces(p, c, true);
    }
    // What came out of other filters is not there twice.
    const bool here = c->own && c->n == 1 && !c->v->packed;
    Buffer text = {0};
    bool ok = here || program_bytes(p, c, &text);
    const Bytes all = here ? c->v->data : bytes(&text);
    ok = ok && (s->decoded += all.len) <= MAX_READ;
    const int ready = ok ? sheet_page(p, all) : 0;
    if (ok) ok = ready ? ready > 0 : commands(p, all, true, !s->plain_paths);
    discard(&text);
    return ok;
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
    Pen pen = n->pen;
    if (n->style == SQUARE || n->style == OVAL) {
        // A border half as wide as the figure fills it.
        pen.width = fmin(pen.width, fmin(r.x1 - r.x0, r.y1 - r.y0) / 2);
        const double w = (r.x1 - r.x0 - pen.width) / 2, h = (r.y1 - r.y0 - pen.width) / 2;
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
    bool filled = n->filled && n->style >= SQUARE && n->style != POLYLINE, line = pen.width > 0;
    if (!note_mark(p, form, b, filled ? &n->inside : NULL, line ? &n->tint : NULL, &pen)) return false;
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
    Matrix fit;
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
    } else {
        // Its lines are read with the size that it has on the page, on which depends how wide thin ones are.
        Matrix own;
        Box box;
        frame(p->scene->file, n->normal, &own, &box);
        if (!fitted(n, p->program->matrix, own, box, &fit)) return true;
        p->g.ctm = fit;
        form = matrix_ok(fit) ? subprogram(p, n->normal, NULL, false) : NULL;
        p->g.ctm = IDENTITY;
    }
    if (!form) return false;
    if (!form->first) return true;
    if (n->style > NOTE_ICON) fit = in_place(p->program->matrix, n, (Matrix){1, 0, 0, 1, -n->rect.x0, -n->rect.y1});
    else if (n->style && !fitted(n, p->program->matrix, form->matrix, form->box, &fit)) return true;
    if (!matrix_ok(fit)) return false;
    Draw *op = emit(p, FORM);
    if (!op) return false;
    op->resource = n->normal;
    op->child = form;
    op->ctm = fit;
    if (n->style) op->ink.alpha = n->alpha;
    if (n->style == HIGHLIGHT) {
        op->ink.mode = MULTIPLY;
        p->program->blends = p->program->mingles = p->program->mixes = true;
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
    enum { MOST = 1 << 20 };
    size_t left = 256u << 20;
    list = resolve_within(f, list, &left);
    if (list.kind != ARRAY) return list.kind != INVALID;
    // The form can ask the viewer to draw all of its fields anew.
    Obj redraw = get(f, get(f, catalog(f), "AcroForm"), "NeedAppearances");
    Lexer s = elements(list);
    for (int n = 0; left && n < MOST; ++n) {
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
        // The picture can have a layer of its own.
        if (!make && !shown(p->scene, normal, &visible)) return false;
        if (!visible) continue;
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

// Files often say that their RGB is sRGB. It is drawn as that in any case. The other
// replacements hold where a colour of the device is chosen (ISO 32000-1, 8.6.5.6), so
// the black with which every page begins stays as it is.
static bool odd_defaults(Parser *p, Obj spaces_dict)
{
    static const char *const key[3] = {"DefaultGray", "DefaultRGB", "DefaultCMYK"};
    Scene *s = p->scene;
    p->abbreviated = field(spaces_dict, "G").kind || field(spaces_dict, "RGB").kind || field(spaces_dict, "CMYK").kind;
    for (int i = 0; i < 3; ++i) {
        const Obj stead = field(spaces_dict, key[i]), d = resolve(s->file, stead);
        if (missing(d) || (i < 2 && color_plain(s, d, 2 * i + 1)) || (i == 2 && name(d, "DeviceCMYK"))) continue;
        p->odd |= (uint8_t)(1 << i);
        p->stead[i] = stead;
        p->stand[i] = color_model(s, d);
        static const Obj ink[4] = {{.kind = NUMBER}, {.kind = NUMBER}, {.kind = NUMBER}, {.kind = NUMBER, .num = 1}};
        Color c;
        if (!p->stand[i] || !color_convert(p->stand[i], ink, i + 1 + (i > 0), &c)) return false;
    }
    return true;
}

// Read the contents of a page, a form, a pattern or a glyph from the start to the end.
static bool read_text(Parser *p, Obj streams)
{
    Scene *s = p->scene;
    if (!odd_defaults(p, get(s->file, p->resources, "ColorSpace"))) return false;
    Contents contents;
    bool ok = contents_open(&contents, s->file, streams);
    // A long text takes the library long, too.
    if (!s->depth) pool_patience(file_pool(s->file), (double)contents.load / 2e6);
    ok = ok && read_program(p, &contents);
    contents_close(&contents);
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
        parser_drop(p);
        return false;
    }
    program->draws = s->nodes;
    bool valid = empty || read_text(p, streams);
    valid = valid && close_letters(p);
    if (!s->depth) {
        p->g = defaults();
        p->g.unit = initial.unit;
        p->hidden = false;
        p->odd = 0;
        memset(p->stead, 0, sizeof p->stead);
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

bool interpret(Scene *s, File *file, FontCache **fonts, const Page *page, FormCache **forms, Reading reading,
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
                 .reading = reading,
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
    herd_drop(s->herd);
    for (const Fragments *f = s->fragments; f; f = f->next)
        for (Fragment *v = f->first; v; v = v->next) {
            discard(&v->chunk.bytes);
            reset(&v->ahead.arena);
        }
    color_drop(s);
    batch_drop(s);
    dust_drop(s->dust);
    reset(&s->marks);
    reset(&s->arena);
    *s = (Scene){0};
}
