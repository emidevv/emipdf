# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hundreds of clips one inside the other, with all kinds of paint between them. Each drawing is
written as a program for the renderer and as steps that are followed here, along many lines through
each row of pixels. There a clip or a paint is a list of stretches. Quick ways with such nests must
come to the same areas, and a hundred thousand levels must not take long.
"""

from math import ceil, cos, pi, sin
from random import Random
from resource import RUSAGE_CHILDREN, getrusage
from subprocess import TimeoutExpired
import sys
import tempfile
from pdfwriter import document, render

SIDE = 48
LINES, SAMPLES = 16, 32  # in a pixel, down and across
WIDTH = SIDE * SAMPLES
PAGE = [[(0, 0), (SIDE, 0), (SIDE, SIDE), (0, SIDE)]]
MODES = {
    "Normal": lambda under, paint: paint,
    "Multiply": lambda under, paint: under * paint,
    "Screen": lambda under, paint: under + paint - under * paint,
    "Difference": lambda under, paint: abs(under - paint),
}


class Drawing:
    def __init__(self):
        self.code, self.steps, self.matrix, self.saved = [], [], (1, 0, 0, 1, 0, 0), []

    def turn(self, *m):
        a, b, c, d, e, f = self.matrix
        k, l, m, n, o, p = m
        self.matrix = (
            k * a + l * c, k * b + l * d, m * a + n * c, m * b + n * d, o * a + p * c + e, o * b + p * d + f
        )  # fmt: skip
        self.code.append(f"{k:.6f} {l:.6f} {m:.6f} {n:.6f} {o:.6f} {p:.6f} cm")

    def save(self):
        self.saved.append(self.matrix)
        self.steps.append(("q",))
        self.code.append("q")

    def restore(self):
        self.matrix = self.saved.pop()
        self.steps.append(("Q",))
        self.code.append("Q")

    def draw(self, shape, rule="", color=None, alpha=1, clip=False, mode="Normal"):
        """Fill an outline, or clip with it, or both."""
        a, b, c, d, e, f = self.matrix
        sides = []
        for points in shape:
            put = [(x * a + y * c + e, SIDE - x * b - y * d - f) for x, y in points]
            for (x, y), (u, v) in zip(put, put[1:] + put[:1]):
                if y != v:
                    low, high = sorted(((y, x), (v, u)))
                    sides.append((low[0], high[0], low[1], (u - x) / (v - y), 1 if v > y else -1))
        if color:
            self.steps.append(("fill", sides, rule, color, alpha, mode))
            self.code.append(f"/{mode} gs /A{round(alpha * 10)} gs {'%.4f %.4f %.4f' % color} rg")
        if clip:
            self.steps.append(("clip", sides, rule))
        self.code += [
            " ".join(f"{x:.6f} {y:.6f} {'l' if i else 'm'}" for i, (x, y) in enumerate(points)) + " h"
            for points in shape
        ]
        self.code.append((f"W{rule} " if clip else "") + (f"f{rule}" if color else "n"))

    def box(self, x, y, u, v):
        """Clip with an upright rectangle."""
        self.draw([[(x, y), (u, y), (u, v), (x, v)]], clip=True)
        self.code[-2:] = [f"{x:.6f} {y:.6f} {u - x:.6f} {v - y:.6f} re W n"]


def stretches(sides, rule, y):
    out, winding, begin = [], 0, 0
    for x, turn in sorted((x + (y - low) * slope, turn) for low, high, x, slope, turn in sides if low <= y < high):
        was = winding & 1 if rule else winding
        winding += turn
        now = winding & 1 if rule else winding
        at = min(max(ceil(x * SAMPLES - 0.5), 0), WIDTH)
        if now and not was:
            begin = at
        elif was and not now and at > begin:
            out.append((begin, at))
    return out


def common(one, other):
    return [(max(a, c), min(b, d)) for a, b in one for c, d in other if max(a, c) < min(b, d)]


def follow(steps, y):
    """The colours along a line."""
    colors, seen, saved = [(1, 1, 1)] * WIDTH, [(0, WIDTH)], []
    for kind, *rest in steps:
        if kind == "q":
            saved.append(seen)
        elif kind == "Q":
            seen = saved.pop()
        elif seen and kind == "clip":
            seen = common(seen, stretches(*rest, y))
        elif seen:
            sides, rule, color, alpha, mode = rest
            blend = MODES[mode]
            for a, b in common(seen, stretches(sides, rule, y)):
                if alpha == 1 and mode == "Normal":
                    colors[a:b] = [color] * (b - a)
                else:
                    new = {
                        c: tuple(v + alpha * (blend(v, w) - v) for v, w in zip(c, color)) for c in set(colors[a:b])
                    }
                    colors[a:b] = [new[c] for c in colors[a:b]]
    return colors


def compare(work, binary, drawing, name):
    states = " ".join(f"/A{i} << /ca {i / 10} /CA {i / 10} >>" for i in range(1, 11))
    states += " ".join(f"/{mode} << /BM /{mode} >>" for mode in MODES)
    pdf = document("\n".join(drawing.code), (), f"/ExtGState << {states} >>", (SIDE, SIDE))
    out = render(work, binary, pdf, SIDE)
    assert out, "refused"
    far, total, rows = 0, 0, range(2, SIDE, 5)
    for row in rows:
        lines = [follow(drawing.steps, row + (i + 0.5) / LINES) for i in range(LINES)]
        for column in range(SIDE):
            part = [c for line in lines for c in line[column * SAMPLES : (column + 1) * SAMPLES]]
            for k, sum_ in enumerate(map(sum, zip(*part))):
                off = abs(out[2][3 * (row * SIDE + column) + k] - 255 * sum_ / len(part))
                far, total = max(far, off), total + off
    mean = total / (3 * SIDE * len(rows))
    assert far <= 7 and mean <= 0.6, f"{far:.1f} levels off, {mean:.2f} on average"


# ---- Clips ----


def corners(n, x, y, r, turn=0.0, tips=1.0):
    points = [(r * (tips if i & 1 else 1), turn + 2 * pi * i / n) for i in range(n)]
    return [(x + s * cos(a), y + s * sin(a)) for s, a in points]


def polygon(d, r, x, y, size, color):
    d.draw([corners(r.choice((3, 4, 5, 6, 24)), x, y, 1.2 * size, 7 * r.random())], clip=True)


def star(d, r, x, y, size, color):
    d.draw([corners(2 * r.choice((4, 5, 7)), x, y, size, 7 * r.random(), 1.4)], r.choice(("", "*")), clip=True)


def holed(d, r, x, y, size, color):
    hole = corners(5, x + size * sin(3 * size), y + size * cos(3 * size), 0.2 * size)
    d.draw([corners(8, x, y, 1.2 * size, 0.1 * size), hole], "*", clip=True)


def box(d, r, x, y, size, color):
    d.box(*(v + sign * size * r.uniform(0.9, 1.1) for sign in (-1, 1) for v in (x, y)))


def notched(d, r, x, y, size, color):
    """A rectangle, and yet not one."""
    a, b, c, e = (v + sign * size * r.uniform(0.9, 1.1) for sign in (-1, 1) for v in (x, y))
    d.draw([[(a, b), (c, b), (c, e), (0.5 * (a + c), e - 0.02), (a, e)]], clip=True)


def painted(d, r, x, y, size, color):
    d.draw([corners(6, x, y, 1.1 * size, 7 * r.random())], r.choice(("", "*")), color, clip=True)


def turned(d, r, x, y, size, color):
    """One drawing in a space that turns, shrinks and moves more and more."""
    if d.matrix[0] == 1:
        d.turn(SIDE * 0.6, 0, 0, SIDE * 0.6, SIDE / 2, SIDE / 2)
    s, a = 0.99, 0.03
    d.turn(s * cos(a), s * sin(a), -s * sin(a), s * cos(a), 0.004 * sin(0.1 * size), 0.003)
    d.draw([corners(6, 0, 0, 1)], "", color, clip=True)


# ---- Paint ----


def page(d, r, color, alpha=1):
    d.draw(PAGE, "", color, alpha)


def half(d, r, color, alpha=1):
    a, b, u, v = r.choice(((0, 0, 0.5, 1), (0.5, 0, 1, 1), (0, 0, 1, 0.5), (0, 0.5, 1, 1)))
    d.draw([[(SIDE * x, SIDE * y) for x, y in ((a, b), (u, b), (u, v), (a, v))]], "", color, alpha)


def patch(d, r, color, alpha=1):
    x, y, size = r.uniform(0.2, 0.8) * SIDE, r.uniform(0.2, 0.8) * SIDE, r.uniform(0.5, 1) * SIDE
    d.draw([corners(r.choice((3, 5, 8)), x, y, size, r.random())], "*", color, alpha)


def glass(d, r, color):
    r.choice((page, half, patch))(d, r, color, r.choice((0.2, 0.5, 0.9)))


def blended(d, r, color):
    mode = r.choice(list(MODES))
    d.draw(PAGE, "", tuple(1 - v / 9 for v in color) if mode == "Multiply" else color, r.choice((0.5, 1)), mode=mode)


def aside(d, r, color):
    """Under more clips that the next levels do not have"""
    d.save()
    for _ in range(r.choice((1, 3))):
        polygon(d, r, SIDE / 2, SIDE / 2, SIDE * r.uniform(0.2, 0.5), None)
    r.choice((page, half, picture))(d, r, color)
    d.restore()


def line(d, r, color):
    """A stroke is painted, the outlines of its dashes are followed."""
    x, y, u, v = 0, r.uniform(0, SIDE), SIDE, r.uniform(0, SIDE)
    length = ((u - x) ** 2 + (v - y) ** 2) ** 0.5
    p, q = (v - y) / length, (x - u) / length
    on, off = r.choice(((2 * SIDE, 0), (5, 3), (0.5, 0.3)))
    dashes, at = [], 0
    while at < length:
        a, b = ((x - k * q, y + k * p) for k in (at, min(at + on, length)))
        dashes.append([(a[0] + p, a[1] + q), (b[0] + p, b[1] + q), (b[0] - p, b[1] - q), (a[0] - p, a[1] - q)])
        at += on + off
    d.draw(dashes, "", color)
    pen = f"{'%.4f %.4f %.4f' % color} RG 2 w [{f'{on} {off}' if off else ''}] 0 d"
    d.code[-len(dashes) - 1 :] = [f"{pen} {x:.6f} {y:.6f} m {u:.6f} {v:.6f} l S"]


def inline(size, place, color):
    sample = "".join(f"{round(255 * v):02x}" for v in color)
    return f"q {place} cm BI /W {size} /H {size} /BPC 8 /CS /RGB /F /AHx ID {size**2 * sample}> EI Q"


def picture(d, r, color):
    """A picture of one colour, which is seen only if it is small"""
    x, y, u, v = r.choice(((0, 0, 1, 1), (0, 0, 0.5, 1), (0, 0.5, 1, 1)))
    d.draw([[(SIDE * a, SIDE * b) for a, b in ((x, y), (u, y), (u, v), (x, v))]], "", color)
    place = f"{SIDE * (u - x)} 0 0 {SIDE * (v - y)} {SIDE * x} {SIDE * y}"
    d.code[-2:] = [inline(r.choice((1, 2, 8, 9)), place, color)]


def nothing(d, r, color):
    pass


def nest(seed, levels, clips, paints):
    d, r = Drawing(), Random(seed)
    if blended in paints:  # on two colours
        d.draw(PAGE, "", (0.9, 0.8, 0.7))
        if seed % 2:
            half(d, r, (0.4, 0.6, 0.3))
        blended(d, r, (0.3, 0.7, 0.8))
    if clips != [turned]:  # a box around everything would take whole pixels
        d.draw([corners(24, SIDE / 2, SIDE / 2, 0.6 * SIDE)], clip=True)
    for i in range(levels):
        t = i / levels
        color = tuple(0.5 + 0.2 * cos(9 * t + 2 * c + r.random()) for c in range(3))
        x, y = SIDE / 2 + 3 * sin(0.05 * i), SIDE / 2 + 3 * cos(0.037 * i)
        r.choice(clips)(d, r, x, y, SIDE * 0.5 * (1 - t) + 1, color)
        r.choice(paints)(d, r, color)
    return d


def tree(seed, levels, paints):
    """Every now and then the clips go on from one that was there before."""
    d, r, size, kept = Drawing(), Random(seed), SIDE * 0.55, []
    d.draw(PAGE, "", (0.9, 0.8, 0.7))
    d.draw([corners(24, SIDE / 2, SIDE / 2, 0.6 * SIDE)], clip=True)
    for i in range(levels):
        color = tuple(0.5 + 0.4 * cos(0.3 * i + 2 * c + r.random()) for c in range(3))
        if r.random() < 0.1 and len(kept) < 5:
            d.save()
            kept.append(size)
        elif r.random() < 0.05 * len(kept):
            d.restore()
            size = kept.pop()
        size *= 0.98
        x, y = (SIDE / 2 + r.uniform(-0.1, 0.1) * size for _ in range(2))
        r.choice((polygon, polygon, star, holed, box, painted))(d, r, x, y, size, color)
        r.choice(paints)(d, r, color)
    while kept:
        d.restore()
        half(d, r, (kept.pop() / SIDE,) * 3)
    return d


def moved(seed, levels, later):
    """Clips around one point under a frame with a hole, and then some around another point"""
    d, r = Drawing(), Random(seed)
    d.draw([corners(8, SIDE / 2, SIDE / 2, 0.7 * SIDE), corners(5, 0.4 * SIDE, 0.6 * SIDE, 0.05 * SIDE)], "*", clip=True)
    for i in range(levels + later):
        color = tuple(0.5 + 0.2 * cos(0.03 * i + 2 * c + r.random()) for c in range(3))
        x, size = (0.5, 0.6 - 0.35 * i / levels) if i < levels else (0.35, 0.3 - 0.29 * (i - levels) / later)
        d.draw([corners(6, x * SIDE, SIDE / 2, size * SIDE, 0.1 * i)], clip=True)
        (page if i < levels else half)(d, r, color)
    return d


def apart(marks, shrink, *paints):
    """The clips are not in each other: each is there for one mark. They become smaller, or stay the same."""
    d, r = Drawing(), Random(marks)
    for i in range(marks):
        d.save()
        d.draw([corners(14, SIDE / 2, SIDE / 2, SIDE * (0.4 - shrink * i / marks), 0, 1.4)], clip=True)
        r.choice(paints)(d, r, tuple(0.5 + 0.4 * cos(0.05 * i + 2 * c) for c in range(3)))
        d.restore()
    return d


def within(seed, levels):
    """Some marks lie wholly inside of the first clips. The later clips only take corners away, so that the edge
    of the first one is always the border of the paint."""
    d, r = Drawing(), Random(seed)
    page(d, r, (0.9, 0.2, 0.1))
    middle = SIDE / 2
    d.draw([corners(5, middle, middle, 0.45 * SIDE, r.random())], clip=True)
    for i in range(levels):
        page(d, r, (0.1, 0.2 + 0.5 * (i & 1), 0.3 + 0.6 * (i & 1)))
        a, far = 0.3 * r.randrange(21), 2 * SIDE
        u, v = far * cos(a), far * sin(a)
        x, y = middle + 0.35 * SIDE * cos(a), middle + 0.35 * SIDE * sin(a)
        d.draw([[(x - v, y + u), (x + v, y - u), (x + v - u, y - u - v), (x - v - u, y + u - v)]], clip=True)
        if i < 6:
            d.draw([corners(5, middle, middle, 3)], "", (0.9, 0.9, 0.1 * i))
    return d


def bare(seed, levels):
    """Clips without paint between them"""
    d = nest(seed, levels, [polygon], [nothing])
    page(d, Random(seed), (0.2, 0.4, 0.7))
    return d


CASES = {
    "half a page after each": ([polygon], [half]),
    "holes that move": ([holed], [page]),
    "stars": ([star], [page]),
    "outlines that are painted": ([painted], [nothing]),
    "a space that turns": ([turned], [nothing]),
    "boxes": ([box], [page]),
    "boxes and what is almost one": ([box, notched, notched], [page]),
    "translucent paint": ([polygon], [glass]),
    "blended paint": ([polygon], [blended]),
    "marks with clips of their own": ([polygon], [page, aside]),
    "lines": ([polygon], [line, page]),
    "pictures": ([polygon], [picture, page]),
    "pictures in outlines": ([painted], [picture, nothing, nothing]),
}
ALL = [polygon, star, holed, box, notched, painted], [page, half, patch, glass, aside, line, picture, nothing]


def sheet(i):
    return f"0 .{i % 10} 1 rg 0 0 {SIDE} {SIDE} re f"


def many(work, binary, shape, paint):
    code = "\n".join(f"{shape(0.0002 * i)} W n {paint(i)}" for i in range(100000))
    before = getrusage(RUSAGE_CHILDREN).ru_utime
    assert render(work, binary, document(code, size=(SIDE, SIDE)), 1000, 60), "refused"
    # Other processes can take the time on the clock.
    assert getrusage(RUSAGE_CHILDREN).ru_utime - before < 15, "too slow"


def framed(work, binary):
    """Every tenth paint is an outline with its line, translucent as a whole. Of two paints that do not touch
    each could as well be a mark of its own."""
    circle = "1 0 m 1 .5523 .5523 1 0 1 c -.5523 1 -1 .5523 -1 0 c -1 -.5523 -.5523 -1 0 -1 c .5523 -1 1 -.5523 1 0 c"
    within, line = "-.5 -.4 .7 .6 re", "-.6 -.5 .9 .8 re -.5 -.4 .7 .6 re f*"
    pages = []
    for frame in "-.55 -.45 .8 .7 re B", f"{within} f 0 g {line}":
        code = [".1 w 23 0 0 23 24 24 cm"]
        for i in range(100):
            code.append(f".985 0 0 .985 0 0 cm {circle} W n 0 .{i % 10} 1 rg /A{5 if i % 10 == 5 else 10} gs")
            code.append(frame if i % 10 == 5 else "-2 -2 4 4 re f")
        states = "/ExtGState << /A5 << /ca .5 /CA .5 >> /A10 << /ca 1 >> >>"
        before = getrusage(RUSAGE_CHILDREN).ru_utime
        pages.append(render(work, binary, document("\n".join(code), (), states, (SIDE, SIDE)), 1000, 60))
        assert pages[-1], "refused"
        assert getrusage(RUSAGE_CHILDREN).ru_utime - before < 6, "too slow"
    far = max(abs(a - b) for a, b in zip(pages[0][2], pages[1][2]))
    assert far <= 24, f"{far} levels apart"


def hexagon(t):
    points = corners(6, SIDE / 2, SIDE / 2, 24 - t, 9 * t)
    return " ".join(f"{x:.4f} {y:.4f} {'l' if i else 'm'}" for i, (x, y) in enumerate(points)) + " h"


with tempfile.TemporaryDirectory() as work:
    tests = [(name, compare, nest(1, 300, *kinds), name) for name, kinds in CASES.items()]
    tests += [(f"mixture {i}", compare, nest(i, 200, *ALL), i) for i in range(6)]
    tests += [(f"tree {i}", compare, tree(i, 200, ALL[1]), i) for i in range(6)]
    tests += [("blended paint in a tree", compare, tree(7, 200, [blended, page, half]), 7)]
    tests += [("blended paint in fewer clips", compare, nest(3, 90, [polygon], [blended, page]), 3)]
    tests += [("marks that no clip cuts", compare, within(1, 40), 1)]
    tests += [("rings and others", compare, moved(1, 260, 60), 1), ("no paint", compare, bare(1, 300), 1)]
    tests += [("clips one after the other", compare, apart(1000, 0.38, page), 1)]
    tests += [("lines in such clips", compare, apart(400, 0.38, line, page), 1)]
    tests += [("the same clip again", compare, apart(1000, 0, page), 1)]
    tests += [("100000 boxes", many, lambda t: f"{t:.4f} {t:.4f} {SIDE - 2 * t:.4f} {SIDE - 2 * t:.4f} re", sheet)]
    tests += [("100000 hexagons", many, hexagon, sheet), ("lines around paint", framed)]
    tests += [("100000 pictures", many, hexagon, lambda i: inline(1, f"{SIDE} 0 0 {SIDE} 0 0", (0, i % 10 / 10, 1)))]
    wrong = []
    for name, test, *rest in tests:
        try:
            test(work, sys.argv[1], *rest)
        except (AssertionError, TimeoutExpired) as e:
            wrong.append(f"{name}: {e}")
    assert not wrong, "\n".join(wrong)
    print(f"{len(tests)} drawings with many levels of clips")
