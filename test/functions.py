#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Functions in shadings, pictures and masks of every colour space, against fills with the colours that Python calculates."""

from pathlib import Path
import math
import sys
import tempfile
from pdfwriter import document, render, stream

SIDE = 16
LAB = "[/Lab << /WhitePoint [.9505 1 1.089] /Range [-100 100 -100 100] >>]"
TINTS = [
    stream("{dup .5 mul exch dup dup mul exch 1 exch sub 0}", "/FunctionType 4 /Domain [0 1] /Range [0 1 0 1 0 1 0 1]"),
    stream(
        "{3 copy add add 3 div 4 1 roll dup .5 gt {exch} if sub abs}",
        "/FunctionType 4 /Domain [0 1 0 1 0 1] /Range [0 1 0 1 0 1]",
    ),
    "<< /FunctionType 3 /Domain [0 1] /Bounds [.4] /Encode [0 1 1 0] /Functions [8 0 R 9 0 R] >>",
    stream("{dup sin abs exch 1 exch sub dup 3 exp}", "/FunctionType 4 /Domain [0 1] /Range [0 1 0 1 0 1]"),
    "<< /FunctionType 2 /Domain [0 1] /N 1.5 /C0 [0 .2 1] /C1 [1 .7 .1] >>",
]


def spaces(first):
    """Name, components, and the largest value of each."""
    ref = [f"{first + i} 0 R" for i in range(5)]
    yield "/DeviceGray", [1]
    yield "/DeviceRGB", [1] * 3
    yield "/DeviceCMYK", [1] * 4
    yield LAB, [100, 60, 60]
    yield f"[/Separation /Spot /DeviceCMYK {ref[0]}]", [1]
    yield f"[/DeviceN [/A /B /C] /DeviceRGB {ref[1]}]", [1] * 3
    yield f"[/Separation /Two /DeviceRGB {ref[2]}]", [1]


def wave(x, y, k):
    """A value from 0 to 1 that needs a loop, a branch and integers."""
    s = (x / 16 + k / 7) / 2
    for i in range(6):
        s = 3.25 * s * (1 - s)
        s = 1 - s if s > 0.75 else s * 0.9 + 0.05
    t = int(y * 97) * 13 + 5 * k
    return (s + (t ^ 37) % 64 / 64) / 2


def program(tops):
    code = "{"
    for k, top in enumerate(tops):
        code += f"{k + 1} index {k + 1} index exch 16 div {k} 7 div add 2 div "
        code += "dup 1 exch sub mul 3.25 mul dup .75 gt {1 exch sub} {.9 mul .05 add} ifelse " * 6
        code += f"exch 97 mul cvi 13 mul {5 * k} add 37 xor 64 mod 64 div add 2 div {top} mul "
    return code + f"{len(tops) + 2} {len(tops)} roll pop pop}}"


def field(space, tops, first, whole):
    """The same values from a function shading, and as one fill for each pixel."""
    limits = " ".join(f"0 {top}" for top in tops)
    common = f"/FunctionType 4 /Domain [0 {SIDE} 0 {SIDE}] /Range "
    fn = stream(program(tops), common + f"[{limits}]")
    shading = f"<< /ShadingType 1 /ColorSpace {space} /Domain [0 {SIDE} 0 {SIDE}] /Function {first - 1} 0 R >>"
    fills = ["/C cs"]
    for y in range(SIDE):
        for x in range(SIDE):
            values = " ".join(f"{top * wave(x + .5, y + .5, k):.7f}" for k, top in enumerate(tops))
            fills.append(f"{values} sc {x} {y} 1 1 re f")
    resources = f"/ColorSpace << /C {space} >> /Shading << /S {shading} >> /Pattern << /P << /PatternType 2 /Shading {shading} >> >>"
    painted = "/S sh" if whole else f"/Pattern cs /P scn 0 0 {SIDE} {SIDE} re f"
    return [document(code, [fn, *TINTS], resources, size=(SIDE, SIDE)) for code in (painted, " ".join(fills))]


def axis(space, tops, first):
    """An axial shading from left to right."""
    limits = " ".join(f"0 {top}" for top in tops)
    code = "{" + " ".join(f"dup {7 + 3 * k} mul sin 1 add 2 div {top} mul exch" for k, top in enumerate(tops)) + " pop}"
    fn = stream(code, f"/FunctionType 4 /Domain [0 1] /Range [{limits}]")
    shading = f"<< /ShadingType 2 /ColorSpace {space} /Coords [0 0 {8 * SIDE} 0] /Function {first - 1} 0 R >>"
    fills = ["/C cs"]
    for x in range(8 * SIDE):
        t = (x + 0.5) / (8 * SIDE)
        values = " ".join(f"{top * (math.sin(math.radians((7 + 3 * k) * t)) + 1) / 2:.7f}" for k, top in enumerate(tops))
        fills.append(f"{values} sc {x} 0 1 {SIDE} re f")
    resources = f"/ColorSpace << /C {space} >> /Shading << /S {shading} >>"
    return [document(code, [fn, *TINTS], resources, size=(8 * SIDE, SIDE)) for code in ("/S sh", " ".join(fills))]


def picture(space, parts, first, bits):
    """A picture of inks, and as one fill for each sample."""
    top = (1 << bits) - 1
    samples = [(x * 7919 + y * 104729 + k * 31337) * 2654435761 % (1 << 32) >> (32 - bits)
               for y in range(SIDE) for x in range(SIDE) for k in range(parts)]
    data = b"".join(v.to_bytes(bits // 8, "big") for v in samples)
    image = stream(data, f"/Subtype /Image /Width {SIDE} /Height {SIDE} /BitsPerComponent {bits} /ColorSpace {space}")
    fills = ["/C cs"]
    for i in range(SIDE * SIDE):
        values = " ".join(f"{v / top:.7f}" for v in samples[i * parts : (i + 1) * parts])
        fills.append(f"{values} scn {i % SIDE} {SIDE - 1 - i // SIDE} 1 1 re f")
    resources = f"/ColorSpace << /C {space} >> /XObject << /I {first - 1} 0 R >>"
    painted = f"{SIDE} 0 0 {SIDE} 0 0 cm /I Do"
    return [document(code, [image, *TINTS], resources, size=(SIDE, SIDE)) for code in (painted, " ".join(fills))]


def pieces(count):
    """A function stitched from very many pieces, black and white in turns, and what a pixel sees of them."""
    parts = "".join(f"<< /FunctionType 2 /Domain [0 1] /N 1 /C0 [{i % 2} 0 .5] /C1 [{i % 2} {i / count:.6f} .5] >>" for i in range(count))
    bounds = " ".join(f"{i / count:.7f}" for i in range(1, count))
    fn = f"<< /FunctionType 3 /Domain [0 1] /Bounds [{bounds}] /Encode [{'0 1 ' * count}] /Functions [{parts}] >>"
    shading = f"<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 {SIDE} 0] /Function 4 0 R >>"
    fills = [f".5 {(x + .5) / SIDE / 2:.6f} .5 rg {x} 0 1 {SIDE} re f" for x in range(SIDE)]
    resources = f"/Shading << /S {shading} >>"
    return [document(code, [fn], resources, size=(SIDE, SIDE)) for code in ("/S sh", " ".join(fills))]


def pieces_of_pieces(outer, inner):
    """More pieces than a table can have, all alike: a pixel sees their mean colour, wherever the page ends."""
    def stitched(count, part):
        bounds = " ".join(f"{i / count:.9f}" for i in range(1, count))
        return f"<< /FunctionType 3 /Domain [0 1] /Bounds [{bounds}] /Encode [{'0 1 ' * count}] /Functions [{part * count}] >>"

    parts = [stitched(outer, "5 0 R "), stitched(inner, "6 0 R "), "<< /FunctionType 2 /Domain [0 1] /N 1 /C0 [1 .2 0] /C1 [0 .3 1] >>"]
    shading = f"<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 {SIDE} 0] /Function 4 0 R >>"
    fills = f".5 .25 .5 rg 0 0 {SIDE} {SIDE} re f"
    return [document(code, parts, f"/Shading << /S {shading} >>", size=(SIDE, SIDE)) for code in ("/S sh", fills)]


def zeros():
    """A number and an angle from a negative zero, for one column of the pixels, are those of IEEE 754."""
    code = f"{{pop {SIDE // 2}.9 sub ceiling dup 1 exch div 0 gt {{1}} {{0}} ifelse exch 0 exch atan 360 div 0}}"
    fn = stream(code, f"/FunctionType 4 /Domain [0 {SIDE} 0 {SIDE}] /Range [0 1 0 1 0 1]")
    shading = f"<< /ShadingType 1 /ColorSpace /DeviceRGB /Domain [0 {SIDE} 0 {SIDE}] /Function 4 0 R >>"
    fills = f"0 .5 0 rg 0 0 {SIDE // 2 + 1} {SIDE} re f 1 0 0 rg {SIDE // 2 + 1} 0 {SIDE // 2 - 1} {SIDE} re f"
    return [document(code, [fn], f"/Shading << /S {shading} >>", size=(SIDE, SIDE)) for code in ("/S sh", fills)]


def compare(folder, binary, pair, side, what):
    a, b = (render(folder, binary, pdf, side) for pdf in pair)
    assert a and b and a[:2] == b[:2], what
    worst = max(abs(p - q) for p, q in zip(a[2], b[2]))
    assert worst <= 1, (what, worst)


def long_programs(folder, binary):
    """Twenty thousand operators for each of a million pixels, whatever the colours are."""
    rounds = "dup mul .7 add dup 1 gt {1 sub} if " * 2500
    for space, n in (("/DeviceGray", 1), ("/DeviceCMYK", 4), ("[/DeviceN [/A /B /C] /DeviceRGB 6 0 R]", 3)):
        code = "{add 32 div " + rounds + "dup " * (n - 1) + "}"
        fn = stream(code, f"/FunctionType 4 /Domain [0 {SIDE} 0 {SIDE}] /Range [{'0 1 ' * n}]")
        shading = f"<< /ShadingType 1 /ColorSpace {space} /Domain [0 {SIDE} 0 {SIDE}] /Function 4 0 R >>"
        pdf = document("/S sh", [fn, *TINTS], f"/Shading << /S {shading} >>", size=(SIDE, SIDE))
        assert render(folder, binary, pdf, 1000), space


if __name__ == "__main__":
    count = 0
    with tempfile.TemporaryDirectory() as work:
        for space, tops in spaces(5):
            for whole in (True, False):
                compare(Path(work), sys.argv[1], field(space, tops, 5, whole), SIDE, (space, whole))
            compare(Path(work), sys.argv[1], axis(space, tops, 5), 8 * SIDE, (space, "axial"))
            count += 3
        for space, tops in list(spaces(5))[4:]:
            for bits in (8, 16):
                compare(Path(work), sys.argv[1], picture(space, len(tops), 5, bits), SIDE, (space, "picture", bits))
                count += 1
        compare(Path(work), sys.argv[1], pieces(16 * 1250), SIDE, "pieces")
        for outer, inner in ((1024, 2048), (1100, 1300)):
            compare(Path(work), sys.argv[1], pieces_of_pieces(outer, inner), SIDE, (outer, inner))
        compare(Path(work), sys.argv[1], zeros(), SIDE, "zeros")
        long_programs(Path(work), sys.argv[1])
    print(f"{count + 4} shadings and pictures have the colours that Python calculates")
