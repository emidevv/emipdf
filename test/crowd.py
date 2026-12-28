#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Very many small marks. A page full of them looks the same whichever way it is drawn: comments
between them make enough text of it for the way that reads and paints them in pieces. Marks that
are smaller than a pixel take the area that they have."""

from math import cos, pi, sin
from pathlib import Path
import random
import sys
import tempfile
import zlib
from pdfwriter import document, render, stream

SIDE, STEP = 400, 5
ROUND = 0.5522847498
RESOURCES = """/Font << /font << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>
/ExtGState << /half << /ca .5 /CA .4 >> /pen << /LW .7 /LC 2 /LJ 1 /ML 3 >> >>
/ColorSpace << /spot [/Separation /Spot /DeviceRGB
<< /FunctionType 2 /Domain [0 1] /N 1 /C0 [1 1 1] /C1 [.1 .3 .8] >>] >>"""


def number(v):
    return f"{v:.3f}".rstrip("0").rstrip(".")


def points(places, last=""):
    return " ".join(f"{number(x)} {number(y)} {'l' if i else 'm'}" for i, (x, y) in enumerate(places)) + last


def around(r, n, radius, turn=1):
    first, step = r.uniform(0, 2 * pi), 2 * pi * turn / n
    return [(radius * cos(first + i * step), radius * sin(first + i * step)) for i in range(n)]


def circle(a, b):
    k, j = ROUND * a, ROUND * b
    curves = [(a, j, k, b, 0, b), (-k, b, -a, j, -a, 0), (-a, -j, -k, -b, 0, -b), (k, -b, a, -j, a, 0)]
    return f"{number(a)} 0 m " + " ".join(" ".join(map(number, c)) + " c" for c in curves) + " h"


def shape(r):
    """A path around the origin that reaches one point at most to each side, and whether it is a line."""
    size, kind = r.uniform(0.3, 1), r.randrange(8)
    if kind == 0:
        return points([(0, 0), (0, 0)]), True
    if kind == 1:
        return points(around(r, 2, size)), True
    if kind == 2:
        return points(around(r, 3, size)), True
    if kind == 3:
        return points(around(r, r.randrange(3, 7), size), " h"), False
    if kind == 4:
        return points(around(r, 5, size, 2), " h"), False
    if kind == 5:
        return circle(size, r.uniform(0.3, 1)), False
    if kind == 6:
        return f"{number(-size)} {number(-size)} {number(size)} {number(1.7 * size)} re", False
    return " ".join(points([(x, y) for x in (at, at + 0.4)], " h" if r.random() < 0.3 else "")
                    for at, y in ((-1, -0.6), (-0.5, 0.3), (0.4, 0.8))), True


def color(r, line):
    v = [number(r.random()) for _ in range(4)]
    kind = r.randrange(5)
    if kind == 4:
        return f"/spot {'CS' if line else 'cs'} {v[0]} {'SCN' if line else 'scn'}"
    n, op = ((1, "g"), (3, "rg"), (4, "k"), (3, "sc"))[kind]
    space = f"/DeviceRGB {'CS' if line else 'cs'} " if op == "sc" else ""
    return space + " ".join(v[:n]) + " " + (op.upper() if line else op)


def mark(r, x, y):
    """One mark in its square."""
    path, line = shape(r)
    paint = "S" if line else r.choice(("f", "f*", "f", "f*", "s", "S", "B", "b*"))
    before = [color(r, 0), color(r, 1)]
    if paint in "Ss" or r.random() < 0.1:
        before += [f"{r.randrange(3)} J {r.randrange(3)} j {r.choice((1, 2, 4, 10))} M {number(r.uniform(0.2, 0.9))} w"]
    if r.random() < 0.05:
        before += ["/pen gs"]
    if r.random() < 0.05:
        before += ["0 w"]
    if paint not in ("B", "b*") and r.random() < 0.2:
        before += ["/half gs"]
    if r.random() < 0.1:
        before += [f"{round(x) - 1} {round(y) - 1} {r.randrange(1, 4)} 2 re W n"]
    a, turn = r.uniform(0, 2 * pi), r.random() < 0.3
    m = [cos(a), sin(a), -sin(a), cos(a)] if turn else [1, 0, 0, 1]
    if r.random() < 0.1:
        m = [m[0] * 0.5, m[1] * 0.5, m[2], m[3]]
    return f"q {' '.join(before)} {' '.join(map(number, m))} {number(x)} {number(y)} cm {path} {paint} Q"


def page(seed):
    r = random.Random(seed)
    places = [(x, y) for y in range(0, SIDE, STEP) for x in range(0, SIDE, STEP)]
    r.shuffle(places)
    return [mark(r, x + STEP / 2 + r.uniform(-0.3, 0.3), y + STEP / 2) for x, y in places]


def draw(work, binary, code, side, forms=(), pack=stream):
    names = " ".join(f"/F{i} {i + 4} 0 R" for i in range(len(forms)))
    resources = f"{RESOURCES} /XObject << {names} >>"
    out = render(work, binary, document(code, forms, resources, (side, side), pack=pack), side)
    assert out, code[:200]
    return out[2]


def long_text(lines):
    """The lines, with comments between them if they are not enough."""
    lack = 1300000 - sum(map(len, lines))
    return ("\n%" + lack // len(lines) * "-" + "\n" if lack > 0 else "\n").join(lines)


def specks():
    """Marks around the origin: path, operator, state and area."""
    w, a = 0.18, 0.09
    ring = points([(a, 0), (0, a), (-a, 0), (0, -a)], " h")
    turned = points([(-a, -a / 3), (a / 3, -a), (a, a)], " h")
    return {
        "dots": (points([(0, 0), (0, 0)]), "S", f"1 J {w} w", pi * w * w / 4),
        "closed dots": ("0 0 m h", "S", f"1 J {w} w", pi * w * w / 4),
        "bars": (points([(-a, 0), (a, 0)]), "S", f"0 J {w} w", 2 * a * w),
        "slanted bars": (points([(-a / 2, -a / 2), (a / 2, a / 2)]), "S", f"2 J {a} w", (2**0.5 * a + a) * a),
        "diamonds": (ring, "f*", "", 2 * a * a),
        "triangles": (turned, "f", "", 14 / 9 * a * a),
        "circles": (circle(a, a), "f", "", pi * a * a),
        "outlines": (circle(a / 2, a / 2), "s", f"{a} w", pi * a * a),
        "boxes": (f"{-a} {-a} {2 * a} {1.5 * a} re", "f", "", 3 * a * a),
        "framed boxes": (f"{-a / 2} {-a / 2} {a} {a} re", "B", f"{a} w", (2 * a) ** 2),
        "gray boxes": (f"{-a} {-a} {2 * a} {2 * a} re", "f", "/half gs", 2 * a * a),
    }


def moved(path, x, y):
    """The path at another place."""
    out, odd, box = [], False, path.endswith("re")
    for i, part in enumerate(path.split()):
        if part[0] in "-.0123456789":
            shift = 0 if box and i > 1 else y if odd else x
            out.append(f"{float(part) + shift:.4f}")
            odd = not odd
        else:
            out.append(part)
    return " ".join(out)


def check_specks(work, binary, name, speck, together):
    """Marks whose colour changes across the page, on others that cover it."""
    path, paint, state, area = speck
    side, step, r = 48, 0.25, random.Random(1)
    count = round(side / step)
    code = ["1 1 0 rg 0 0 m 0 48 l 48 48 l 48 0 l h f .5 0 1 rg"]
    code += [f"{x / 2} {y / 2} .5 .5 re f" for y in range(2 * side) for x in range(2 * side)]
    code += [state]
    for j in range(count):
        for i in range(0, count, together):
            v = f"{(i + together / 2) / count:.3f} {(j + 0.5) / count:.3f} 0"
            code.append(f"{v} rg {v} RG")
            at = [((i + k + 0.5) * step + r.uniform(-1, 1) / 32, (j + 0.5) * step + r.uniform(-1, 1) / 32)
                  for k in range(together)]
            if together == 1:
                code.append(f"q 1 0 0 1 {at[0][0]:.4f} {at[0][1]:.4f} cm {path} {paint} Q")
            else:
                code.append(" ".join(moved(path, *place) for place in at) + " " + paint)
    out = draw(work, binary, long_text(code), side)
    share, worst, mean = area / step**2, 0, 0
    for y in range(2, side - 2):
        for x in range(2, side - 2):
            right = (0.5 * (1 - share) + share * (x + 0.5) / side, share * (1 - (y + 0.5) / side), 1 - share)
            off = [out[3 * (side * y + x) + i] - 255 * right[i] for i in range(3)]
            worst = max(worst, *map(abs, off))
            mean += off[2] / (side - 4) ** 2
    # A screen stands for what is seen through marks that belong together. Lines around so small
    # a shape are made of pieces.
    pieces = "/half" in state and together > 1 or name in ("outlines", "framed boxes")
    assert worst < (32 if pieces else 6) and abs(mean) < (12 if pieces else 1), (name, together, worst, mean)


def check_page(work, binary, seed):
    """The whole page, and its marks in small parts, each on a page of its own."""
    parts = 8
    marks = page(seed)
    whole = draw(work, binary, long_text(marks), SIDE)
    few = [draw(work, binary, "\n".join(marks[i::parts]), SIDE) for i in range(parts)]
    off = [abs(a - min(b)) for a, *b in zip(whole, *few)]
    assert sum(off) < 0.3 * len(off) and max(off) < 24, (seed, sum(off) / len(off), max(off))


def check_forms(work, binary):
    """Marks above each other, some of them in forms and groups that change nothing. After each form
    come a few that are so simple that they are painted in another way."""
    side, r = 200, random.Random(9)
    group = "/Group << /S /Transparency /I {} /K {} >>"
    kinds = ["", group.format("false", "false"), group.format("true", "false"), group.format("false", "true")]
    inside, behind = [], []
    for kind in kinds:
        marks = [mark(r, r.uniform(0, side), r.uniform(0, side)) for _ in range(1300)]
        # Only the last of the marks above each other counts in the last kind of group.
        inside.append([m.replace("/half gs", "") for m in marks] if kind == kinds[-1] else marks)
        behind.append([f"{color(r, 0)} {r.randrange(side)} {r.randrange(side)} 2 2 re f" for _ in range(60)])
    fields = f"/Type /XObject /Subtype /Form /BBox [0 0 {side} {side}] "
    forms = [stream(long_text(marks), fields + kind) for marks, kind in zip(inside, kinds)]
    code = [line for i, few in enumerate(behind) for line in (f"/F{i} Do", *few)]
    text = [line for marks, few in zip(inside, behind) for line in marks + few]
    # Marks through which others are seen are not the same in every pixel.
    off = [abs(a - b) for a, b in zip(draw(work, binary, long_text(text), side),
                                      draw(work, binary, "\n".join(code), side, forms))]
    assert sum(off) < len(off) and max(off) < 80, (sum(off) / len(off), max(off))


def check_long(work, binary):
    """In a text that is decoded by many threads other marks come first, which these paint meanwhile."""
    side, r = 200, random.Random(5)

    def words(left):
        places = [(left + r.uniform(0, side), r.uniform(0, side)) for _ in range(2000)]
        return "".join(f"BT /font 2 Tf {number(x)} {number(y)} Td (many words) Tj ET\n" for x, y in places)

    marks = long_text([mark(r, r.uniform(0, side), r.uniform(0, side)) for _ in range(1300)])
    unseen, seen = words(2 * side), words(0)
    pack = lambda text: stream(zlib.compress(text.encode(), 0), "/Filter /FlateDecode", False)
    long = draw(work, binary, unseen * (1 + (34 << 20) // len(unseen)) + seen + marks, side, pack=pack)
    off = [abs(a - b) for a, b in zip(long, draw(work, binary, seen + marks, side))]
    assert sum(off) < len(off) and max(off) < 80, (sum(off) / len(off), max(off))


def check_turns(work, binary):
    """A clip is open however often its path goes round in one direction."""
    side, r = 200, random.Random(3)
    marks = [f".8 .9 1 rg {r.randrange(side)} {r.randrange(side)} 2 2 re f" for _ in range(3000)]
    places = [(x, y) for y in range(10, side, 20) for x in range(10, side, 20)]
    for i, (x, y) in enumerate(places):
        sizes = [4 + k / 100 for k in range(64 << i % 2)]
        rings = " ".join(points([(x - a, y), (x, y + a), (x + a, y), (x, y - a)], " h") for a in sizes)
        marks.append(f"q {rings} W n 0 g {x - 5} {y - 5} 10 10 re f Q")
    out = draw(work, binary, long_text(marks), side)
    hidden = [(x, y) for x, y in places if any(out[3 * ((side - 1 - y) * side + x) :][:3])]
    assert not hidden, hidden


def check(binary):
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for seed in range(4):
            check_page(work, binary, seed)
        check_forms(work, binary)
        check_long(work, binary)
        check_turns(work, binary)
        for name, speck in specks().items():
            for together in (1, 7):
                check_specks(work, binary, name, speck, together)
    print("Small marks look the same in every number, and specks take their area")


if __name__ == "__main__":
    check(sys.argv[1])
