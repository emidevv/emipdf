#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Very many small marks look the same whatever stands around them: operators that show nothing, states in
each other, more names than anybody needs, forms, groups, clips of any shape, and single marks of any other kind."""

from pathlib import Path
import random
import sys
import tempfile
from crowd import circle, long_text, mark, points
from pdfwriter import document, render, stream

SIDE, NAMES = 160, 1500
FORM = "/Type /XObject /Subtype /Form "
PAGE = FORM + f"/BBox [0 0 {SIDE} {SIDE}] "
OBJECTS = [  # from number 4 on
    "<< /Type /OCG /Name (on) >>",
    "<< /Type /OCG /Name (off) >>",
    stream("1 g " + " ".join(f"{x} 0 20 {SIDE} re f" for x in range(0, SIDE, 40)),
           PAGE + "/Group << /S /Transparency /CS /DeviceGray >> /Resources << >>"),
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    stream(bytes(range(0, 252, 7)), "/Type /XObject /Subtype /Image /Width 4 /Height 3 /BitsPerComponent 8 "
                                    "/ColorSpace /DeviceRGB "),
    stream("0 .5 0 rg 0 0 5 9 re f .9 .2 0 rg 5 0 5 9 re f", "/Type /Pattern /PatternType 1 /PaintType 1 "
           "/TilingType 1 /BBox [0 0 10 9] /XStep 10 /YStep 9 /Resources << >> "),
]
RESOURCES = f"""/ExtGState << /half << /ca .5 /CA .4 >> /dark << /BM /Multiply >> /pen << /LW .7 /LC 2 /LJ 1 /ML 3 >>
/veil << /SMask << /S /Luminosity /G 6 0 R >> >>
{" ".join(f"/n{i} << /LW {i % 9 / 8 + .2} >>" for i in range(NAMES))} >>
/Properties << /on 4 0 R /off 5 0 R >> /Font << /font 7 0 R >> /Pattern << /cells 9 0 R >>
/Shading << /sky << /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 160 160] /Extend [true true]
/Function << /FunctionType 2 /Domain [0 1] /C0 [.9 1 .3] /C1 [.1 0 .6] /N 1 >> >> >>
/ColorSpace << /spot [/Separation /Spot /DeviceRGB
<< /FunctionType 2 /Domain [0 1] /N 1 /C0 [1 1 1] /C1 [.1 .3 .8] >>] >>"""
CATALOG = "/OCProperties << /OCGs [4 0 R 5 0 R] /D << /BaseState /ON /OFF [5 0 R] >> >> "
STAR = points([(80, 150), (30, 10), (155, 95), (5, 95), (130, 10)], " h")
SHAPES = [
    "1 0 0 1 80 80 cm " + circle(70, 75) + " W",
    STAR + " W*",
    "80 5 m 155 80 l 80 155 l 5 80 l h W",
    f"1 .2 -.2 1 20 0 cm 10 10 120 110 re {circle(30, 30)} W*",
    STAR + " W n 20 70 m 150 60 l 120 150 l h W",
    "BT 7 Tr /font 90 Tf 5 50 Td (AB) Tj ET",
]


def crowd(seed, count=2400):
    r = random.Random(seed)
    return [mark(r, r.uniform(0, SIDE), r.uniform(0, SIDE)) for _ in range(count)]


def without_trace():
    """What marks can stand in or behind."""
    marks = crowd(1)
    around = [
        ("/OC /on BDC", "EMC"), ("/Span << /MCID 3 /T (a\\)b) >> BDC", "EMC"), ("/A BMC /B BMC", "EMC EMC"),
        ("/A MP /B << /C [1 (x)] >> DP", ""), ("BX", "EX"), ("/Perceptual ri 3 i", ""),
        ("/A BMC q BX", "EX Q EMC"), ("", "EMC"), ("n", ""), ("S", "n n"),
    ]  # fmt: skip
    yield "operators", [f"{a} {m} {b}" for m, (a, b) in zip(marks, around * len(marks))], marks
    yield "names", [f"q /n{i % NAMES} gs /n{i * 7 % NAMES} gs Q {m}" for i, m in enumerate(marks)], marks
    deep = []
    for i, m in enumerate(marks):
        deep += [f"q .{i % 9} g 1 0 0 1 {i % 5} 2 cm 1 0 0 1 -{i % 5} -2 cm" if i % 240 < 120 else "Q", m]
    yield "states", deep, marks


def forms():
    """Forms and what they stand for."""
    marks, r = crowd(2), random.Random(3)
    places = [f"q 1 0 0 1 {r.uniform(-60, 60):.2f} {r.uniform(-60, 60):.2f} cm" for _ in range(60)]
    many = [marks[i::60] for i in range(60)]
    text = "\n".join(many[0])
    page = f"0 0 {SIDE} {SIDE} re W n"
    yield "one form", [f"{p} /F0 Do Q" for p in places], [f"{p} {page} {text} Q" for p in places], [stream(text, PAGE)]
    yield "many forms", [f"/F{i} Do" for i in range(60)], sum(many, []), [stream("\n".join(v), PAGE) for v in many]
    frame = "/BBox [25 30 130 140] /Matrix [1 .1 -.2 .9 14 -7] "
    around = " ".join(["q 1 .1 -.2 .9 14 -7 cm 25 30 105 110 re W n .7 0 0 .7 9 20 cm", text, "Q"])
    yield (
        "forms in forms",
        [f"{p} /F1 Do Q" for p in places],
        [f"{p} {around} Q" for p in places],
        [stream(text, PAGE), stream("q .7 0 0 .7 9 20 cm /F0 Do Q", FORM + frame)],
    )
    opaque = [[m.replace("/half gs", "") for m in v] for v in many]
    groups = [f"/Group << /S /Transparency /I {a} /K {b} >>" for a in ("true", "false") for b in ("true", "false")]
    packed = [stream("\n".join(v), PAGE + groups[i % 4]) for i, v in enumerate(opaque)]
    yield "groups", [f"/F{i} Do" for i in range(60)], sum(opaque, []), packed


def draw(work, binary, code, objects=()):
    names = " ".join(f"/F{i} {i + 4 + len(OBJECTS)} 0 R" for i in range(len(objects)))
    resources = f"{RESOURCES} /XObject << /dots 8 0 R {names} >>"
    # A text that is not packed is at hand as a whole.
    pack = lambda text: stream(text, compress=False)
    pdf = document(code, [*OBJECTS, *objects], resources, (SIDE, SIDE), catalog=CATALOG, pack=pack)
    out = render(work, binary, pdf, SIDE)
    assert out, code[:200]
    return out[2]


def compare(work, binary, name, code, plain, mean, most, objects=()):
    off = [abs(a - b) for a, b in zip(draw(work, binary, code, objects), draw(work, binary, plain))]
    assert sum(off) <= mean * len(off) and max(off) <= most, (name, sum(off) / len(off), max(off))


def check(binary):
    marks = crowd(4)
    some = {
        "mask": "q 1 0 0 1 20 0 cm /veil gs {} Q",
        "hidden": "/OC /off BDC 0 g 9 9 99 99 re f BX EMC {}",
        "unknown": "BX BX 7 nothing EX {} EX",
        "closed": "h {} h n",
        "blended": "n q /dark gs {} Q",
        "letter": "BT /font 14 Tf 1 .3 -.2 1 70 40 Tm (g) Tj ET {}",
        "picture": "q 40 5 -9 30 {x} 60 cm /dots Do Q {}",
        "shading": "q {x} 20 30 30 re W n /sky sh Q {}",
        "pattern": "q /Pattern cs /cells scn {x} 90 30 25 re f Q {}",
    }
    whole = [
        (k, [v.format(m, x=i % 130) if i % 97 == 9 else "n " + m for i, m in enumerate(marks)]) for k, v in some.items()
    ]
    whole += [(shape, [f"q {shape} n", *marks, "Q"]) for shape in SHAPES]
    corners = [[(i % 160, i % 151), (i % 160 + 40, i % 157), (i % 163, i % 149 + 30)] for i in range(len(marks))]
    whole += [("clips", [f"q {points(c, ' h')} W n {m} Q" for c, m in zip(corners, marks)])]
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for name, code, plain, *objects in [*without_trace(), *forms()]:
            compare(work, binary, name, long_text(code), long_text(plain), 0, 0, *objects)
        # Marks through which others are seen, and edges above each other, are not the same in every pixel
        # where a short text is drawn as a whole.
        for name, code in whole:
            compare(work, binary, name, long_text(code), "\n".join(code), 1.5, 100)
    print("Small marks look the same whatever stands around them")


if __name__ == "__main__":
    check(sys.argv[1])
