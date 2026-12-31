#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""All glyphs of a text object are one knockout group, whatever is opaque, blended, masked or patterned in it.

What to expect comes from the formula of ISO 32000-1, 11.4.6, and the coverage of each glyph, taken
from a picture of that glyph alone in black. No part of it is drawn with a group or with two glyphs."""

from pdfwriter import document, render, stream
import sys
import tempfile

W, H, SCALE = 110, 72, 2
STATES = {
    "Full": "/ca 1 /CA 1 /BM /Normal /SMask /None",
    "Half": "/ca .5 /CA .5",
    "Fill": "/ca .4 /CA 1",
    "Line": "/ca 1 /CA .4",
    "None": "/ca 0 /CA 0",
    "Multiply": "/BM /Multiply",
    "Screen": "/BM /Screen",
    "Exclusion": "/BM /Exclusion /ca .7 /CA .7",
    "Normal": "/BM /Normal",
    "Mask": "/SMask << /Type /Mask /S /Luminosity /G 6 0 R >>",
    "Free": "/SMask /None",
    "Shape": "/AIS true",
    "Opacity": "/AIS false",
    "Off": "/TK false",
    "On": "/TK true",
}
FONT = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"


def type3(program):
    return (
        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 900 700] /FontMatrix [.001 0 0 .001 0 0] /FirstChar 72 "
        f"/LastChar 72 /Widths [900] /Encoding << /Differences [72 /H] >> /CharProcs << /H {program} 0 R >> "
        "/Resources << >> >>"
    )


def form(code, group=""):
    return stream(code, f"/Type /XObject /Subtype /Form /BBox [0 0 {W} {H}] {group}")


def stripes(color):
    return stream(
        f"{color} rg 0 0 4 8 re f",
        "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 8 8] /XStep 8 /YStep 8 /Resources << >>",
    )


STATE = "/ExtGState << " + " ".join(f"/{k} << {v} >>" for k, v in STATES.items()) + " >>"
LETTERS = "BT /F 60 Tf 1 0 0 rg 1 0 0 1 18 14 Tm (H) Tj /Half gs 0 0 1 rg 1 0 0 1 30 14 Tm (H) Tj ET"
EXTRA = [
    FONT,
    type3(7),
    form(f".6 g 0 0 {W} {H} re f", "/Group << /S /Transparency /CS /DeviceGray >>"),
    stream("900 0 0 0 800 700 d1 0 0 800 700 re f"),
    type3(9),
    # The two halves of a glyph overlap and have the colour of the text.
    stream("900 0 d0 0 0 500 700 re f 300 0 500 700 re f"),
    form(LETTERS),
    form(LETTERS, "/Group << /S /Transparency >>"),
    form(LETTERS, "/Group << /S /Transparency /K true >>"),
    form("/Group Do", "/Group << /S /Transparency /K true >>"),
    type3(15),
    stream("900 0 0 0 800 700 d1 300 0 200 700 re f"),
    stripes("0 0 0"),
    stripes("0 0 1"),
]
RES = (
    "/Font << /F 4 0 R /P 5 0 R /C 8 0 R /O 14 0 R >> /Pattern << /Black 16 0 R /Blue 17 0 R >> "
    "/XObject << /Plain 10 0 R /Group 11 0 R /Knock 12 0 R /Nest 13 0 R >> " + STATE
)

BLEND = {
    "Normal": lambda b, s: s,
    "Multiply": lambda b, s: b * s,
    "Screen": lambda b, s: b + s - b * s,
    "Exclusion": lambda b, s: b + s - 2 * b * s,
}
RED, BLUE, GREEN, GRAY = (1, 0, 0), (0, 0, 1), (0, 0.6, 0), (0.3, 0.3, 0.3)


class Glyph:
    """What one glyph is painted with: alpha is the opacity of the whole mark, with a mask .6 of that. soft: the opacity
    is one of its shape. A glyph that is filled and outlined is two marks, each a glyph for this formula."""

    def __init__(
        self,
        x,
        color,
        setup="",
        alpha=1.0,
        mode="Normal",
        text="H",
        tr=0,
        font="F",
        size=60,
        line=None,
        soft=False,
        pattern="",
    ):
        self.x, self.color, self.setup, self.alpha, self.mode = x, color, setup, alpha, mode
        self.text, self.tr, self.font, self.size, self.line, self.soft = text, tr, font, size, line, soft
        self.pattern = pattern

    def show(self, tr=None):
        return (
            f"/{self.font} {self.size} Tf {self.tr if tr is None else tr} Tr 1 0 0 1 {self.x} 14 Tm ({self.text}) Tj "
        )

    def code(self):
        states = " ".join(f"/{v} gs" for v in self.setup.split())
        if self.pattern:
            return f"{states} /Pattern cs /{self.pattern} scn {self.show()}"
        rg, line = (" ".join(map(str, c)) for c in (self.color, self.line[0] if self.line else self.color))
        return f"{states} {rg} rg {line} RG {self.show()}"

    def marks(self):
        """Pairs of a picture of the shape and what it is painted with."""
        if self.pattern:
            return [("/Pattern cs /Black scn " + self.show(), self.color, self.alpha)]
        if self.font == "C":
            # Its second half lies on the first one, and the whole glyph on those before it.
            return [
                (self.show(), self.color, self.alpha),
                (self.show().replace("/C ", "/O "), self.color, self.alpha, True),
            ]
        if self.line:
            return [(self.show(0), self.color, self.alpha), (self.show(1), *self.line)]
        return [(self.show(), self.color, self.alpha)]


def main(binary, work, verbose=False):
    cache = {}

    def picture(code):
        if code not in cache:
            pdf = document("4 w " + code, EXTRA, RES, size=(W, H))
            result = render(work, binary, pdf, W * SCALE)
            assert result, "refused: " + code
            cache[code] = result[2]
        return cache[code]

    def expected(objects, ground):
        """Text objects over an opaque ground, or on blank paper, which blends with nothing."""
        want = [(ground or (1, 1, 1))[i % 3] for i in range(W * H * SCALE * SCALE * 3)]
        edges = [0] * len(want)
        for glyphs in objects:
            below = want[:]
            for g in glyphs:
                for shape, color, alpha, *soft in g.marks():
                    alone = picture(f"0 g 0 G BT {shape} ET")
                    for i, v in enumerate(alone):
                        if v == 255:
                            continue
                        edges[i] += v > 0
                        cover, c = 1 - v / 255, color[i % 3]
                        if g.soft or soft:
                            want[i] += cover * alpha * (c - want[i])
                            continue
                        mixed = BLEND[g.mode](below[i], c) if ground else c
                        want[i] += cover * ((1 - alpha) * below[i] + alpha * mixed - want[i])
        # Two edges in one pixel can lie beside or above one another: their coverages do not say it all.
        return [None if n > 1 else v for n, v in zip(edges, want)]

    def worst(objects, code, ground):
        paper = " ".join(map(str, ground)) + f" rg 0 0 {W} {H} re f " if ground else ""
        got = picture(paper + code)
        return max(abs(a - 255 * b) for a, b in zip(got, expected(objects, ground)) if b is not None)

    G = Glyph
    texts = {
        # the opacity changes within the object
        "opaque, translucent": [G(18, RED), G(30, BLUE, "Half", 0.5)],
        "opaque twice, translucent": [G(10, RED), G(24, GREEN), G(36, BLUE, "Half", 0.5)],
        "translucent, opaque, translucent": [G(10, RED, "Half", 0.5), G(22, GREEN, "Full"), G(34, BLUE, "Half", 0.5)],
        "opaque, translucent, opaque, translucent": [
            G(8, RED),
            G(18, BLUE, "Half", 0.5),
            G(30, GREEN, "Full"),
            G(40, GRAY, "Half", 0.5),
        ],
        "two opacities": [G(18, RED, "Half", 0.5), G(30, BLUE, "Fill", 0.4)],
        "opaque, without any opacity": [G(18, RED), G(30, BLUE, "None", 0)],
        "opaque lines, translucent fill": [G(18, RED, tr=1), G(30, BLUE, "Half", 0.5)],
        "opaque fill, translucent lines": [G(18, RED), G(30, BLUE, "Line", 0.4, tr=1)],
        "opaque, nothing apart": [G(4, RED, text="I"), G(60, BLUE, "Half", 0.5)],
        "two stretches": [
            G(0, RED, size=30),
            G(8, BLUE, "Half", 0.5, size=30),
            G(40, GREEN, "Full", size=30),
            G(70, RED, size=30),
            G(80, GRAY, "Half", 0.5, size=30),
        ],
        # fills with outlines
        "opaque, both translucent": [G(18, RED), G(30, BLUE, "Half", 0.5, tr=2, line=(GREEN, 0.5))],
        "opaque, outline translucent": [G(18, RED), G(30, BLUE, "Line", 1, tr=2, line=(GREEN, 0.4))],
        "both opaque, fill translucent": [
            G(18, RED, tr=2, line=(GREEN, 1)),
            G(30, BLUE, "Fill", 0.4, tr=2, line=(GRAY, 1)),
        ],
        "both translucent twice": [
            G(18, RED, "Half", 0.5, tr=2, line=(GREEN, 0.5)),
            G(30, BLUE, "Line", 1, tr=2, line=(GRAY, 0.4)),
        ],
        # and so do modes and masks
        "opaque, multiplied": [G(18, RED), G(30, BLUE, "Multiply", mode="Multiply")],
        "opaque, multiplied by black": [G(18, RED), G(30, (0, 0, 0), "Multiply", mode="Multiply")],
        "multiplied twice": [G(18, RED, "Multiply", mode="Multiply"), G(30, GREEN, "Multiply", mode="Multiply")],
        "translucent, excluded": [G(18, RED, "Half", 0.5), G(30, GREEN, "Exclusion", 0.7, "Exclusion")],
        "blended, then normal": [G(18, RED, "Screen", mode="Screen"), G(30, BLUE, "Normal Half", 0.5)],
        "opaque, multiplied outline": [
            G(18, RED),
            G(30, GREEN, "Multiply Half", 0.5, "Multiply", tr=2, line=(GRAY, 0.5)),
        ],
        "opaque, masked": [G(18, RED), G(30, BLUE, "Mask", 0.6)],
        "masked, free, translucent": [G(8, RED, "Mask", 0.6), G(20, GREEN, "Free"), G(32, BLUE, "Half", 0.5)],
        # an opacity of the shape lets through the glyphs below
        "opaque, soft": [G(18, RED), G(30, BLUE, "Half Shape", 0.5, soft=True)],
        "opaque, translucent, soft": [G(8, RED), G(20, GREEN, "Half", 0.5), G(32, BLUE, "Shape", 0.5, soft=True)],
        "opaque, soft, translucent": [G(10, RED), G(20, GREEN, "Half Shape", 0.5, soft=True),
                                       G(30, BLUE, "Opacity", 0.5)],
        "opaque, soft mask, translucent": [G(10, RED), G(20, GREEN, "Mask Shape", 0.6, soft=True),
                                            G(30, BLUE, "Free Opacity Half", 0.5)],
        "opaque, soft program, translucent": [G(10, RED), G(20, GREEN, "Half Shape", 0.5, font="P", soft=True),
                                               G(30, BLUE, "Opacity", 0.5)],

        # glyphs with programs of their own
        "opaque, translucent program": [G(18, RED), G(40, BLUE, "Half", 0.5, font="P")],
        "opaque program, translucent": [G(18, RED, font="P"), G(40, BLUE, "Half", 0.5)],
        "programs": [G(10, RED, font="P"), G(30, BLUE, "Half", 0.5, font="P")],
        "programs with colors": [G(10, RED), G(30, GREEN, "Half", 0.5, font="C")],
        # patterns that leave places out
        "opaque, stripes": [G(18, RED), G(30, BLUE, pattern="Blue")],
        "opaque, translucent stripes": [G(18, RED), G(30, BLUE, "Half", 0.5, pattern="Blue")],
        "stripes, translucent": [G(18, BLUE, pattern="Blue"), G(30, GREEN, "Half", 0.5)],
    }

    def text(glyphs):
        return "BT " + "".join(g.code() for g in glyphs) + "ET "

    cases = {name: ([v], text(v)) for name, v in texts.items()}
    red, blue, far = G(18, RED), G(30, BLUE, "Half", 0.5), G(90, GRAY, "Full", size=20)
    # Where the text ends, or TK is false, glyphs lie on one another as ever.
    cases["two texts"] = ([[red], [blue]], text([red]) + text([blue]))
    cases["in the second text"] = ([[red], [far, blue]], text([red]) + text([far, blue]))
    cases["in both texts"] = (
        [[red, blue], [G(22, GREEN, "Full"), G(40, GRAY, "Half", 0.5)]],
        text([red, blue]) + text([G(22, GREEN, "Full"), G(40, GRAY, "Half", 0.5)]),
    )
    cases["TK false"] = ([[red], [blue]], "/Off gs " + text([red, blue]))
    cases["TK false, saved"] = ([[red, blue]], "q /Off gs Q " + text([red, blue]))
    cases["TK false, then true"] = ([[red, blue]], "/Off gs /On gs " + text([red, blue]))
    cases["without an end"] = ([[red, blue]], text([red, blue])[:-3])
    cases["in a clip"] = ([[red, blue]], f"0 0 {W} {H} re W n " + text([red, blue]))
    cases["in a slanted clip"] = ([[red, blue]], "-500 0 m 50 -500 l 600 0 l 50 600 l h W n " + text([red, blue]))
    # Forms: one that is no group, a group, a knockout group, and a common group in one.
    for form in ("Plain", "Group", "Knock", "Nest"):
        cases["in the form " + form] = ([[red, blue]], f"/{form} Do")
    # What a form that is no group is drawn with applies to each mark in it, and not to the text as a whole.
    masked = [G(18, RED, alpha=0.6), G(30, BLUE, alpha=0.3)]
    cases["in a masked form"] = ([masked], "/Mask gs /Plain Do")
    cases["in a form, masked later"] = ([[red, blue], masked], "/Plain Do /Mask gs /Plain Do")
    failed = []
    for name, (objects, code) in cases.items():
        blends = any(g.mode != "Normal" for glyphs in objects for g in glyphs)
        for ground in ((0.9, 0.8, 0.4), None) if blends or name.startswith("opaque") else ((0.9, 0.8, 0.4),):
            off = worst(objects, code, ground)
            if verbose:
                print(f"{off:7.2f}  {name}" + (" on blank paper" if not ground else ""))
            if off > 1.5:
                failed.append(f"{name}: {off:.1f}")
    return failed


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        wrong = main(sys.argv[1], d, "-v" in sys.argv)
        assert not wrong, wrong
    print("knockout of all glyphs in a text object: opacities, modes, masks and glyph programs")
