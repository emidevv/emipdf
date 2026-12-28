#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Random groups, soft masks, opacities and blend modes against the formulas of the standard.

All marks cover whole cells of a grid. So each cell has one colour, and it is worked out here
with ISO 32000-1, 11.4.6 to 11.4.8, which hold for every kind of group.
usage: layers.py BINARY [FIRST SEED] [NUMBER OF PAGES]"""

import random
import sys
import tempfile
from pdfwriter import document, render, stream

SIDE, CELL = 8, 6  # cells of a page, points and pixels of a cell
MODES = (
    "Normal Multiply Screen Overlay Darken Lighten ColorDodge ColorBurn "
    "HardLight SoftLight Difference Exclusion Hue Saturation Color Luminosity"
).split()


def light(c):
    return 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]


def with_light(c, wanted):
    c = [v + wanted - light(c) for v in c]
    low, high = min(c), max(c)
    if low < 0:
        c = [wanted + (v - wanted) * wanted / (wanted - low) for v in c]
    if high > 1:
        c = [wanted + (v - wanted) * (1 - wanted) / (high - wanted) for v in c]
    return c


def with_range(c, wanted):
    low, high = min(c), max(c)
    return [(v - low) * wanted / (high - low) if high > low else 0 for v in c]


def hard(b, s):
    return 2 * b * s if s <= 0.5 else b + (2 * s - 1) - b * (2 * s - 1)


def soft(b, s):
    root = ((16 * b - 12) * b + 4) * b if b <= 0.25 else b**0.5
    return b - (1 - 2 * s) * b * (1 - b) if s <= 0.5 else b + (2 * s - 1) * (root - b)


EACH = {
    "Normal": lambda b, s: s,
    "Multiply": lambda b, s: b * s,
    "Screen": lambda b, s: b + s - b * s,
    "Overlay": lambda b, s: hard(s, b),
    "Darken": min,
    "Lighten": max,
    "ColorDodge": lambda b, s: 0 if b <= 0 else min(1, b / (1 - s)) if s < 1 else 1,
    "ColorBurn": lambda b, s: 1 if b >= 1 else 1 - min(1, (1 - b) / s) if s > 0 else 0,
    "HardLight": hard,
    "SoftLight": soft,
    "Difference": lambda b, s: abs(b - s),
    "Exclusion": lambda b, s: b + s - 2 * b * s,
}


def blend(mode, b, s):
    if mode in EACH:
        return [EACH[mode](x, y) for x, y in zip(b, s)]
    if mode == "Hue":
        return with_light(with_range(s, max(b) - min(b)), light(b))
    if mode == "Saturation":
        return with_light(with_range(b, max(s) - min(s)), light(b))
    return with_light(s, light(b)) if mode == "Color" else with_light(b, light(s))


PLAIN = {"ca": 1, "CA": 1, "BM": "Normal", "light": 1}
CURVES = {
    "/Identity": lambda v: v,
    "<< /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 2 >>": lambda v: 1 - v * v,
    "<< /FunctionType 3 /Domain [0 1] /Bounds [.5] /Encode [0 1 1 0] /Functions ["
    + "<< /FunctionType 2 /Domain [0 1] /C0 [.2] /C1 [1] /N 1 >> " * 2
    + "] >>": lambda v: 0.2 + 0.8 * (2 * v if v < 0.5 else 2 - 2 * v),
}


class Mark:
    """A rectangle of cells: painted with a colour, a picture, or a pattern."""

    def __init__(self, r, own):
        x, y = r.randrange(SIDE), r.randrange(SIDE)
        self.box = (x, y, r.randint(x + 1, SIDE), r.randint(y + 1, SIDE)) if r.random() < 0.8 else (0, 0, SIDE, SIDE)
        self.own = own
        self.kind = r.choice(["fill"] * 5 + ["line", "both", "picture", "masked", "pattern", "shading"])
        if self.kind == "line":
            self.box = (*self.box[:3], self.box[1] + 1)
        if self.kind in ("both", "picture", "masked"):  # of two samples by two
            self.box = tuple(v & ~1 for v in self.box[:2]) + tuple(v + 1 & ~1 for v in self.box[2:])
        self.colors = [[r.randrange(256) / 255 for _ in range(3)] for _ in range(4)]
        self.seen = [r.randrange(256) / 255 for _ in range(4)]

    def at(self, x, y):
        x0, y0, x1, y1 = self.box
        return x0 <= x < x1 and y0 <= y < y1

    def stroked(self, x, y):
        """Whether the cell is under a line of the mark, or it lies within its outline."""
        x0, y0, x1, y1 = self.box
        return self.kind == "line" or (self.kind == "both" and (x in (x0, x1 - 1) or y in (y0, y1 - 1)))

    def source(self, x, y):
        """The shape, the opacity and the colour of the mark in a cell."""
        x0, y0, x1, y1 = self.box
        if self.kind == "both":
            return 1, 1, self.colors[self.stroked(x, y)]
        if self.kind in ("fill", "line", "shading"):
            return 1, 1, self.colors[0]
        if self.kind == "pattern":
            return (1, 1, self.colors[(x & 1) ^ (y & 1)]) if x & 1 or y & 1 else (0, 0, self.colors[0])
        k = 2 * (y1 - 1 - y) // (y1 - y0) * 2 + 2 * (x - x0) // (x1 - x0)
        return 1, self.seen[k] if self.kind == "masked" else 1, self.colors[k]

    def code(self, page, bank):
        x0, y0, x1, y1 = (CELL * v for v in self.box)
        rgb = " ".join(f"{v:.5f}" for v in self.colors[0])
        box = f"{x0} {y0} {x1 - x0} {y1 - y0}"
        if self.kind == "fill":
            return f"{rgb} rg {box} re f "
        if self.kind == "both":
            line = " ".join(f"{v:.5f}" for v in self.colors[1])
            half = CELL / 2
            inner = f"{x0 + half} {y0 + half} {x1 - x0 - CELL} {y1 - y0 - CELL}"
            return f"{rgb} rg {line} RG {CELL} w {inner} re B "
        if self.kind == "line":
            return f"{rgb} RG {CELL} w {x0} {y0 + CELL / 2} m {x1} {y0 + CELL / 2} l S "
        if self.kind == "shading":
            ends = f"/Function << /FunctionType 2 /Domain [0 1] /C0 [{rgb}] /C1 [{rgb}] /N 1 >>"
            fields = f"/ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 {SIDE * CELL} 9] /Extend [true true] {ends}"
            return f"q {box} re W n /{bank.name('Shading', f'<< {fields} >>')} sh Q "
        if self.kind == "pattern":
            other = " ".join(f"{v:.5f}" for v in self.colors[1])
            pair = f"{CELL} 0 {CELL} {CELL} re 0 {CELL} {CELL} {CELL} re f"
            cell = f"{rgb} rg {CELL} {CELL} {CELL} {CELL} re f {other} rg {pair}"
            step = 2 * CELL
            fields = f"/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 {step} {step}] /XStep {step} /YStep {step}"
            name = bank.name("Pattern", page.add(stream(cell, fields + " /Resources << >>")))
            return f"/Pattern cs /{name} scn {box} re f "
        data = bytes(round(255 * v) for c in self.colors for v in c)
        fields = "/Subtype /Image /Width 2 /Height 2 /BitsPerComponent 8 "
        mask = ""
        if self.kind == "masked":
            data_seen = bytes(round(255 * v) for v in self.seen)
            mask = "/SMask " + page.add(stream(data_seen, fields + "/ColorSpace /DeviceGray"))
        name = bank.name("XObject", page.add(stream(data, fields + f"/ColorSpace /DeviceRGB {mask}")))
        return f"q {x1 - x0} 0 0 {y1 - y0} {x0} {y0} cm /{name} Do Q "


class Clip:
    """A rectangle of cells, or what is left of it without a corner."""

    def __init__(self, r):
        x, y = r.randrange(SIDE - 2), r.randrange(SIDE - 2)
        self.box = (x, y, r.randint(x + 2, SIDE), r.randint(y + 2, SIDE))
        self.corner = (r.randrange(x + 1, self.box[2]), r.randrange(y + 1, self.box[3])) if r.random() < 0.5 else None

    def holds(self, x, y):
        x0, y0, x1, y1 = self.box
        return x0 <= x < x1 and y0 <= y < y1 and not (self.corner and x >= self.corner[0] and y >= self.corner[1])

    def code(self):
        x0, y0, x1, y1 = self.box
        u, v = self.corner or (x1, y1)
        corners = ((x0, y0), (x1, y0), (x1, v), (u, v), (u, y1), (x0, y1))
        path = " l ".join(f"{CELL * x} {CELL * y}" + " m" * (not i) for i, (x, y) in enumerate(corners))
        return path.replace(" m l ", " m ") + " l h W n "


class Form:
    """Marks that are moved together. They are a group unless it is None."""

    def __init__(self, r, own, items, group):
        self.shift = (r.randint(-2, 2), r.randint(-2, 2)) if r.random() < 0.3 else (0, 0)
        self.own, self.items, self.group = own, items, group

    def code(self, page, bank):
        dx, dy = (CELL * v for v in self.shift)
        return f"1 0 0 1 {dx} {dy} cm /{bank.name('XObject', page.form(self.items, self.group))} Do "


class Mask:
    def __init__(self, r, items):
        self.items = items
        self.alpha = r.random() < 0.5
        self.knockout = r.random() < 0.3
        self.paper = [r.randrange(256) / 255 for _ in range(3)] if r.random() < 0.4 else None
        self.curve = r.choice(list(CURVES))
        self.shift = (r.randint(-1, 1), 0) if r.random() < 0.3 else (0, 0)

    def seen(self, x, y):
        _, a, c = composed(self.items, x - self.shift[0], y - self.shift[1], PLAIN, ([0, 0, 0], 0), self.knockout)
        if self.alpha:
            return CURVES[self.curve](a)
        return CURVES[self.curve](light([a * v + (1 - a) * p for v, p in zip(c, self.paper or (0, 0, 0))]))

    def entry(self, page):
        paper = "/BC [" + " ".join(f"{v:.5f}" for v in self.paper) + "]" if self.paper else ""
        kind = "Alpha" if self.alpha else "Luminosity"
        return f"<< /S /{kind} /G {page.form(self.items, (True, self.knockout))} /TR {self.curve} {paper} >>"


def leaves(items, x, y, state):
    """Marks and groups with the state that they are drawn in and the place of the cell in them."""
    for item in items:
        if item.clip and not item.clip.holds(x, y):
            continue
        now = {**state, **item.own}
        if "SMask" in item.own:
            now["light"] = item.own["SMask"].seen(x, y) if item.own["SMask"] else 1
        if isinstance(item, Mark):
            if item.at(x, y):
                # The mask of a picture takes the place of the current one.
                yield item, x, y, {**now, "light": 1} if item.kind == "masked" else now
        elif item.group:
            yield item, x - item.shift[0], y - item.shift[1], now
        else:
            yield from leaves(item.items, x - item.shift[0], y - item.shift[1], now)


def composed(items, x, y, state, ground, knockout):
    """The shape, the opacity and the colour of a group whose initial backdrop is the ground."""
    c0, a0 = ground
    c, a, shape, own = c0, a0, 0, 0
    for item, u, v, now in leaves(items, x, y, state):
        cb, ab, before = (c0, a0, 0) if knockout else (c, a, own)
        if isinstance(item, Mark):
            f, q, s = item.source(u, v)
        else:
            isolated, inner = item.group
            f, q, s = composed(item.items, u, v, PLAIN, ([0, 0, 0], 0) if isolated else (cb, ab), inner)
        q *= now["light"] * now["CA" if isinstance(item, Mark) and item.stroked(u, v) else "ca"]
        mixed = blend(now["BM"], cb, s)
        rest = a
        own = (1 - f) * own + (f - q) * before + q
        a = a0 + own - a0 * own
        if a > 0:
            c = [
                ((1 - f) * rest * old + (f - q) * ab * b + q * ((1 - ab) * p + ab * m)) / a
                for old, b, p, m in zip(c, cb, s, mixed)
            ]
        shape = shape + f - shape * f
    if own > 0:
        c = [v + (v - v0) * (a0 / own - a0) for v, v0 in zip(c, c0)]
    return shape, own, c


class Bank:
    """The resources of one content stream."""

    def __init__(self):
        self.kinds = {}

    def name(self, kind, value):
        names = self.kinds.setdefault(kind, [])
        names.append(value)
        return f"{kind[0]}{len(names)}"

    def entry(self):
        return " ".join(
            f"/{kind} << {' '.join(f'/{kind[0]}{i} {v}' for i, v in enumerate(names, 1))} >>"
            for kind, names in self.kinds.items()
        )


class Page:
    def __init__(self):
        self.extra = []

    def add(self, record):
        self.extra.append(record)
        return f"{len(self.extra) + 3} 0 R"

    def codes(self, items):
        bank, code = Bank(), ""
        for item in items:
            state, x = "", 0
            for key, value in item.own.items():
                if isinstance(value, Mask):
                    x = value.shift[0] * CELL
                    value = value.entry(self)
                state += f"/{key} {'/None' if value is None else f'/{value}' if key == 'BM' else value} "
            code += "q "
            if state:
                # A mask stays where it was set.
                code += f"1 0 0 1 {x} 0 cm /{bank.name('ExtGState', f'<< {state}>>')} gs 1 0 0 1 {-x} 0 cm "
            code += (item.clip.code() if item.clip else "") + item.code(self, bank) + "Q\n"
        return code, bank.entry()

    def form(self, items, group):
        code, resources = self.codes(items)
        far = 2 * SIDE * CELL
        fields = f"/Type /XObject /Subtype /Form /BBox [{-far} {-far} {far} {far}] /Resources << {resources} >>"
        if group:
            isolated, knockout = (str(v).lower() for v in group)
            fields += f" /Group << /S /Transparency /CS /DeviceRGB /I {isolated} /K {knockout} >>"
        return self.add(stream(code, fields))


def drawing(r, depth, modes):
    items = []
    for _ in range(r.randint(1, 4)):
        own = {}
        if r.random() < 0.4:
            own["ca"], own["CA"] = r.choice((0.25, 0.5, 0.8, 1)), r.choice((0.4, 1))
        if r.random() < 0.3:
            own["BM"] = r.choice(modes)
        if depth and r.random() < 0.15:
            own["SMask"] = Mask(r, drawing(r, depth - 1, modes)) if r.random() < 0.8 else None
        if depth and r.random() < 0.6:
            group = (r.random() < 0.5, r.random() < 0.4) if r.random() < 0.8 else None
            items.append(Form(r, own, drawing(r, depth - 1, modes), group))
        else:
            items.append(Mark(r, own))
        items[-1].clip = Clip(r) if r.random() < 0.2 else None
    return items


def page(seed):
    r = random.Random(seed)
    modes = MODES if seed % 3 else ("Normal", "Multiply", "Screen", "Darken")
    return drawing(r, seed % 4, modes)


def check(work, binary, seed):
    """By how much the picture of a page is off at most."""
    global CELL
    CELL = 40 if seed % 5 == 1 else 6  # also larger than what is painted at once
    items, paper = page(seed), Page()
    code, resources = paper.codes(items)
    pixels, points = CELL * (1 + seed % 2), SIDE * CELL
    width = SIDE * pixels
    result = render(work, binary, document(code, paper.extra, resources, size=(points, points)), width)
    assert result, f"page {seed} is not drawn"
    worst, last, half = 0, pixels - 1, pixels // 2
    for y in range(SIDE):
        for x in range(SIDE):
            _, a, c = composed(items, x, y, PLAIN, ([0, 0, 0], 0), False)
            wanted = [255 * (1 - a + a * v) for v in c]
            for px, py in ((0, 0), (last, 0), (half, half), (0, last), (last, last)):
                k = 3 * ((width - 1 - (y * pixels + py)) * width + x * pixels + px)
                worst = max(worst, *(abs(p - w) for p, w in zip(result[2][k : k + 3], wanted)))
    return worst


if __name__ == "__main__":
    first, count = [int(v) for v in sys.argv[2:4]] or [1, 300]
    with tempfile.TemporaryDirectory() as folder:
        off = {seed: check(folder, sys.argv[1], seed) for seed in range(first, first + count)}
    # Every layer is rounded to 8 bits. ColorDodge and ColorBurn make more of that than others.
    far = [seed for seed, v in off.items() if v > (12 if seed % 3 else 4)]
    assert not far, f"pages {far} are off by up to {max(off.values()):.0f}"
    print(count, "pages of random groups, masks and modes passed")
