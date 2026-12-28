#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Mixed marks, intersected clips and two kinds of gradient mask."""

import sys
import tempfile
from math import ceil, cos, floor, sin
from pathlib import Path
from resource import RUSAGE_CHILDREN, getrusage
from pdfwriter import document, render, stream


def layer(method):
    form = "/Type /XObject /Subtype /Form /BBox [0 0 32 32]"
    rgb = "/Group << /S /Transparency /I true /CS /DeviceRGB >>"
    gray = "/Group << /S /Transparency /I true /CS /DeviceGray >>"
    ramp = "/ShadingType 2 /Coords [0 0 32 0] /Extend [true true] /Function << /FunctionType 2 /Domain [0 1] /N 1 "
    tone = "/ColorSpace /DeviceGray " + ramp + "/C0 [0] /C1 [1] >>"
    color = "/ColorSpace /DeviceRGB " + ramp + "/C0 [0 0 1] /C1 [0 1 1] >>"
    mask = stream("/M sh", f"{form} {gray} /Resources << /Shading << /M << {tone} >> >> >>")
    leaf = stream("0 0 32 32 re W n 0 0 29 32 re W n /S sh", f"{form} /Resources << /Shading << /S << {color} >> >> >>")
    caller = (
        f"{form} {rgb} /Resources << /XObject << /F 5 0 R >> /ExtGState << "
        f"/T << /BM /ColorDodge /SMask << /S /{method} /G 4 0 R >> >> >> >>"
    )
    group = stream("q /T gs 0 0 32 32 re W n /F Do Q 1 0 0 rg 10 5 6 16 re f", caller)
    return document("/G Do", [mask, leaf, group], "/XObject << /G 6 0 R >>", size=(32, 32))


def nested(isolated, knockout):
    form = "/Type /XObject /Subtype /Form /BBox [0 0 32 32]"
    ext = "/Resources << /ExtGState << /M << /BM /Multiply /ca .5 >> /Z << /ca 0 >> >> >>"
    group = f"/Group << /S /Transparency /I {str(isolated).lower()} /K {str(knockout).lower()} /CS /DeviceRGB >>"
    child = stream("q /M gs 0 1 0 rg 0 0 32 32 re f Q /Z gs 16 0 16 32 re f", f"{form} {group} {ext}")
    outer = stream(
        "1 0 0 rg 0 0 32 32 re f /C Do",
        form + " /Group << /S /Transparency /I true /CS /DeviceRGB >> /Resources << /XObject << /C 4 0 R >> >>",
    )
    return document("/G Do", [child, outer], "/XObject << /G 5 0 R >>", size=(32, 32))


def windowed(knockout):
    form = "/Type /XObject /Subtype /Form /BBox [0 0 8 8]"
    state = "/ExtGState << /M << /ca .5 >> >>"
    group = "/Group << /S /Transparency /I false /K " + str(knockout).lower() + " >>"
    leaf = stream("/M gs 1 0 0 rg 0 0 8 8 re f 0 1 0 rg 4 0 4 8 re f", f"{form} {group} /Resources << {state} >>")
    outer = stream("/M gs /C Do", f"{form} {group} /Resources << {state} /XObject << /C 4 0 R >> >>")
    return document(
        "0 0 1 rg 0 0 24 24 re f 1 0 0 1 8 8 cm /G Do", [leaf, outer], "/XObject << /G 5 0 R >>", size=(24, 24)
    )


def foreground():
    fn = stream("{pop pop 1 0 0}", "/FunctionType 4 /Domain [0 16 0 32] /Range [0 1 0 1 0 1]")
    form = stream(
        "/R sh",
        "/Subtype /Form /BBox [0 0 16 32] /Group << /S /Transparency /I true >> "
        "/Resources << /Shading << /R << /ShadingType 1 /Domain [0 16 0 32] "
        "/ColorSpace /DeviceRGB /Function 4 0 R >> >> >>",
    )
    pattern = (
        "/Pattern << /P << /PatternType 2 /Matrix [32 0 0 32 0 0] /Shading << /ShadingType 2 "
        "/ColorSpace /DeviceRGB /Coords [0 0 1 0] /Extend [true true] "
        "/Function << /FunctionType 2 /Domain [0 1] /N 1 /C0 [0 0 0] /C1 [0 0 1] >> >> >> >>"
    )
    res = "/XObject << /F 5 0 R >> /ExtGState << /M << /BM /Screen /ca .5 >> /D << /BM /Difference >> >> " + pattern
    return document(
        "q /M gs /F Do Q /D gs 2 0 0 1 4 0 cm /Pattern cs /P scn 2 0 8 32 re f", [fn, form], res, size=(32, 32)
    )


def sparse():
    form = (
        "/Type /XObject /Subtype /Form /BBox [0 0 640 640] "
        "/Group << /S /Transparency /I true /CS /DeviceRGB >> "
        "/Resources << /ExtGState << /M << /BM /Multiply >> >> >>"
    )
    cell = stream("/M gs 1 0 0 rg 0 0 12 12 re f 0 1 0 rg 6 6 12 12 re f", form)
    calls = " ".join(f"q 1 0 0 1 {x} {y} cm /F Do Q" for x in range(0, 640, 32) for y in range(0, 640, 32))
    return document(calls, [cell], "/XObject << /F 4 0 R >>", size=(640, 640))


def backdrop(under):
    group = "/Type /XObject /Subtype /Form /BBox [0 0 64 64] /Group << /S /Transparency /I true /CS /DeviceRGB >>"
    # Expanding all occurrences would produce over a million fills.
    forms = [stream("1 0 0 rg 0 0 32 64 re f", group)]
    for k in range(7):
        bank = f" /Resources << /XObject << /F {4 + k} 0 R >> >>"
        forms.append(stream("/F Do " * 8, group + bank))
    res = "/XObject << /G 11 0 R >> /ExtGState << /A << /ca .5 >> /S << /BM /Screen >> >>"
    code = under + "q /A gs /G Do Q 0 g 2 44 14 14 re f q /S gs 0 0 1 rg 0 0 64 32 re f Q 0 1 0 rg 40 4 12 12 re f"
    return document(code, forms, res, size=(64, 64))


def field(layers):
    fn = stream("{pop pop 1 0 0}", "/FunctionType 4 /Domain [0 32 0 64] /Range [0 1 0 1 0 1]")
    form = "/Type /XObject /Subtype /Form /BBox [0 0 64 64]"
    leaf = stream(
        "0 0 32 64 re W n /R sh",
        form + " /Resources << /Shading << /R << /ShadingType 1 "
        "/Domain [0 32 0 64] /ColorSpace /DeviceRGB /Function 4 0 R >> >> >>",
    )
    parts = [fn, leaf]
    for k in range(layers):
        bank = f" /Resources << /XObject << /F {5 + k} 0 R >> >>"
        group = " /Group << /S /Transparency /I true /CS /DeviceRGB >>"
        parts.append(stream("/F Do " * 5, form + group + bank))
    res = f"/XObject << /G {5 + layers} 0 R >> /ExtGState << /A << /ca .5 >> /S << /BM /Screen >> >>"
    return document(
        "0 1 0 rg 0 42 32 22 re f q /A gs /G Do Q 0 g 2 44 14 14 re f "
        "q /S gs 0 0 1 rg 0 0 64 32 re f Q 0 1 0 rg 40 4 12 12 re f",
        parts,
        res,
        size=(64, 64),
    )


def ruled(retrace, wrapper=None):
    """Faint ruled paper repeated in a grid of isolated groups."""
    form = "/Type /XObject /Subtype /Form /BBox [0 0 64 64]"
    domain = "/Domain [0 64 0 64]"
    fn = stream("{pop pop 1 1 1}", f"/FunctionType 4 {domain} /Range [0 1 0 1 0 1]")
    sh = f"/ShadingType 1 {domain} /ColorSpace /DeviceRGB /Function 4 0 R"
    lines = " ".join(f"8 {y} m 56 {y} l" + (f" 8 {y} l" if retrace else "") for y in range(8, 57, 4))
    leaf = stream(f"/S sh 0 G .1 w 1 J 1 j {lines} S", f"{form} /Resources << /Shading << /S << {sh} >> >> >>")
    parts = [fn, leaf]
    draw = " ".join(f"q /M gs .5 0 0 .5 {x} {y} cm /F Do Q" for x in (0, 32) for y in (0, 32))
    for k in range(4):
        state = "/ExtGState << /M << /BM /Multiply >> >>"
        bank = f"/Resources << {state} /XObject << /F {5 + k} 0 R >> >>"
        parts.append(stream(draw, f"{form} /Group << /S /Transparency /I true /CS /DeviceRGB >> {bank}"))

    res = "/XObject << /F 9 0 R >>"
    if wrapper is None:
        return document("/F Do", parts, res, size=(64, 64))
    ink = "/Group << /S /Transparency >>" if wrapper else ""
    parts.append(stream("/F Do 0 g 11 14 17 20 re f", f"{form} {ink} /Resources << {res} >>"))
    clip = "0 0 64 64 re 38 38 m 38 58 l 58 38 l h W* n"
    return document(f"{clip} 1 g 0 0 64 64 re f /G Do", parts, "/XObject << /G 10 0 R >>", size=(64, 64))


def diagonal(back):
    """The frame of a reused form cuts off the ends of a quarter-pixel blue line on red."""
    domain = "/Domain [-20 20 -20 20]"
    fn = stream("{pop pop 1 0 0}", f"/FunctionType 4 {domain} /Range [0 1 0 1 0 1]")
    field = f"/ShadingType 1 {domain} /ColorSpace /DeviceRGB /Function 4 0 R"
    line = "-18 -24 m 18 24 l" + (" -18 -24 l" if back else "")
    form = stream(
        f"/L sh 0 0 1 RG .25 w 1 j {line} S",
        f"/Subtype /Form /BBox [-20 -20 20 20] /Resources << /Shading << /L << {field} >> >> >>",
    )
    frame = "0 0 96 96 re 1 1 2 2 re W* n 1 g 0 0 96 96 re f q .35 0 0 .35 12 12 cm /F Do Q"
    return document(f"{frame} .8 .6 -.6 .8 48.5 48 cm /F Do", [fn, form], "/XObject << /F 5 0 R >>", size=(96, 96))


def bands(scale, labelled=""):
    """Repeated waves folded against a grey background in an isolated group, with a text and a square in some blend mode."""
    frame = "/Subtype /Form /BBox [0 0 64 64]"
    domain = "/Domain [0 64 0 64]"
    fn = stream("{pop 50.625 mul sin 1 add 2 div dup dup}", f"/FunctionType 4 {domain} /Range [0 1 0 1 0 1]")
    field = f"/ShadingType 1 {domain} /ColorSpace /DeviceRGB /Function 4 0 R"
    parts = [fn, stream("/B sh", f"{frame} /Resources << /Shading << /B << {field} >> >> >>")]
    copies = " ".join(f"q {scale} 0 0 {scale} {x} {y} cm /F Do Q" for x in (0, 32) for y in (0, 32))
    for k in range(4):
        mode = "Difference" if k == 1 else "Multiply"
        paper = ".5 g 0 0 64 64 re f " if k == 1 else ""
        bank = f"/Resources << /ExtGState << /M << /BM /{mode} >> >> /XObject << /F {5 + k} 0 R >> >>"
        group = f"{frame} /Group << /S /Transparency /I true /CS /DeviceRGB >>"
        parts.append(stream(f"{paper}/M gs {copies}", f"{group} {bank}"))
    code = "/G Do"
    bank = "/XObject << /G 9 0 R >>"
    if labelled:
        bank += " /Font << /L << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>"
        bank += f" /ExtGState << /D << /BM /{labelled} >> >>"
        code += " BT /L 6 Tf 2 3 Td (Waves) Tj ET /D gs 1 g 48 0 16 16 re f"
    return document(code, parts, bank, size=(64, 64))


def half_edge():
    """Overlapping white squares with a half-pixel translation and a soft mask."""
    frame = "/Subtype /Form /BBox [0 0 64 64]"
    domain = "/Domain [0 64 0 64]"
    fn = stream("{pop pop 1 1 1}", f"/FunctionType 4 {domain} /Range [0 1 0 1 0 1]")
    field = f"/ShadingType 1 {domain} /ColorSpace /DeviceRGB /Function 4 0 R"
    parts = [fn, stream("/B sh", f"{frame} /Resources << /Shading << /B << {field} >> >> >>")]
    copies = " ".join(f"q .5 0 0 .5 {x} {y} cm /F Do Q" for x in (0, 32) for y in (0, 32))
    group = f"{frame} /Group << /S /Transparency /I true /CS /DeviceRGB >>"
    state = "/M << /BM /Multiply >> /D << /BM /Difference >> /T << /BM /Difference /SMask << /S /Luminosity /G 14 0 R >> >>"
    for k in range(8):
        bank = f"/Resources << /ExtGState << {state} >> /XObject << /F {5 + k} 0 R >> >>"
        edge = " q /D gs .5 0 0 .5 8.125 0 cm /F Do Q /T gs .5 0 0 .5 8.125 32 cm /F Do" if k == 7 else ""
        parts.append(stream(f"/M gs {copies}{edge}", f"{group} {bank}"))
    ramp = "/Function << /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >>"
    shade = f"/ShadingType 3 /Coords [24 48 0 24 48 64] /Extend [true true] /ColorSpace /DeviceGray {ramp}"
    mask = f"{frame} /Group << /S /Transparency /CS /DeviceGray >> /Resources << /Shading << /S << {shade} >> >> >>"
    parts.append(stream("/S sh", mask))
    return document("/G Do", parts, "/XObject << /G 13 0 R >>", size=(64, 64))


def turned(clip):
    """A half-opaque group on the slant whose marks take up little of its box."""
    form = stream(
        "1 0 0 rg -7 -5 9 10 re f -2 -5 9 10 re f",
        "/Type /XObject /Subtype /Form /BBox [-13 -13 13 13] /Group << /S /Transparency >>",
    )
    return document(
        f"/A gs {clip} .8 .6 -.6 .8 32 32 cm /G Do",
        [form],
        "/XObject << /G 4 0 R >> /ExtGState << /A << /ca .5 >> >>",
        size=(64, 64),
    )


def masked():
    """A group under a mask of so many small squares that all of it is painted on a finer grid."""
    form = "/Type /XObject /Subtype /Form /BBox [0 0 240 240] /Group << /S /Transparency /CS /{} >>"
    squares = " ".join(
        f"{2.5 + (i + j) % 2 / 8} w {52 + 4 * i} {53.25 + 4 * j} m {54.5 + 4 * i} {53.25 + 4 * j} l S"
        for i in range(27)
        for j in range(27)
    )
    sheet = "50 50 m 160 50 l 164 162 l 48 162 l h f"
    return document(
        "/M gs /G Do",
        [
            stream(f"1 G {squares}", form.format("DeviceGray")),
            stream(f"0 0 1 rg {sheet} 1 0 0 rg {sheet}", form.format("DeviceRGB /K true")),
        ],
        "/XObject << /G 5 0 R >> /ExtGState << /M << /BM /Multiply /SMask << /S /Luminosity /G 4 0 R >> >> >>",
        size=(240, 240),
    )


def many(levels):
    """Groups of four groups each, so that the last ones have a pixel each. Every level lets 0.9 through."""
    group = "/Type /XObject /Subtype /Form /BBox [0 0 1 1] /Group << /S /Transparency >> /Resources << {} >>"
    names = "/ExtGState << /G << /ca .9 /BM /Multiply >> >> /XObject << /F {} 0 R >>"
    four = "/G gs " + " ".join(f"q .5 0 0 .5 {x} {y} cm /F Do Q" for x in (0, 0.5) for y in (0, 0.5))
    forms = [stream(four, group.format(names.format(5 + k))) for k in range(levels)]
    forms.append(stream("1 0 0 rg 0 0 1 1 re f", group.format("")))
    side = 2**levels
    return document(f"/G gs {side} 0 0 {side} 0 0 cm /F Do", forms, names.format(4), (side, side))


def boughs(group):
    """Forms with four smaller ones in each, eight deep, like the leaves of a fern. All of them can be groups."""
    form = "/Type /XObject /Subtype /Form /BBox [-3 -1 3 11] " + group
    turns = ".85 -.04 .04 .85 0 1.6", ".2 .23 -.26 .22 0 1.6", "-.15 .26 .28 .24 0 .44", ".02 0 0 .16 0 0"
    four = " ".join(f"q {turn} cm /F Do Q" for turn in turns)
    forms = [stream(four, f"{form} /Resources << /XObject << /F {5 + k} 0 R >> >>") for k in range(8)]
    leaf = stream("-.6 0 1.2 9 re f", form)
    return document("0 .4 .1 rg 9 0 0 9 48 2 cm /F Do", [*forms, leaf], "/XObject << /F 4 0 R >>", (96, 96))


def ramps(group):
    """Groups of many ramps in each other, half opaque as a whole. The last of each is in a clip that is no box."""
    form = "/Type /XObject /Subtype /Form /BBox [0 0 1 1] " + group
    ramp = ("/Shading << /S << /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 1 1] /Extend [true true] "
            "/Function << /FunctionType 2 /Domain [0 1] /N 1 /C0 [1 .8 0] /C1 [0 .2 .9] >> >> >>")
    forms = [stream(f"/S sh {k / 64:g} g {k % 8 / 10:g} {k // 8 / 10:g} .2 .2 re f", f"{form} /Resources << {ramp} >>")
             for k in range(64)]

    def grid(n, first, count):
        names = " ".join(f"/F{k} {first + k} 0 R" for k in range(count))
        calls = [f"q {1 / n:g} 0 0 {1 / n:g} {k % n / n:g} {k // n / n:g} cm"
                 f"{' .5 0 m 1 .5 l .5 1 l 0 .5 l h W n' if k == n * n - 1 else ''} /F{k % count} Do Q"
                 for k in range(n * n)]
        return stream(" ".join(calls), f"{form} /Resources << /XObject << {names} >> >>")

    forms += [grid(8, 4, 64), grid(4, 68, 1)]
    page = " ".join(f"q 48 0 0 48 {1 + 50 * i} {1 + 50 * j} cm /F Do Q" for j in range(2) for i in range(2))
    state = f"/ExtGState << /A << /ca {'.5' if group else '1'} >> >>"
    return document("/A gs " + page, forms, f"/XObject << /F 69 0 R >> {state}", (100, 100))


def symbols(group):
    """Two hundred copies of a symbol, half opaque, in a translucent group over the page. Its ten boxes do not touch."""
    form = "/Type /XObject /Subtype /Form "
    boxes = " ".join(f"{k / 9:g} {1 - k / 9:g} .5 rg {k % 5 * 5} {k // 5 * 12} 4 9 re f" for k in range(10))
    symbol = stream(boxes, f"{form} /BBox [0 0 24 21] {group}")
    turns = [(cos(k), sin(k), 10 + 61 * k % 80, 10 + 37 * k % 80) for k in range(200)]
    calls = " ".join(f"q {c:.5f} {s:.5f} {-s:.5f} {c:.5f} {x} {y} cm /F Do Q" for c, s, x, y in turns)
    names = "/Resources << /XObject << /F 4 0 R >> /ExtGState << /A << /ca .5 >> >> >>"
    whole = stream("/A gs " + calls, f"{form} /BBox [0 0 100 100] /Group << /S /Transparency /I true >> {names}")
    names = "/XObject << /F 5 0 R >> /ExtGState << /A << /ca .8 >> >>"
    return document("/A gs /F Do", [symbol, whole], names, (100, 100))


def parted():
    """Groups of two marks that blend, in opposite corners of each. Nothing is painted in the other two."""
    keys = "/Group << /S /Transparency /I true >> /Resources << /ExtGState << /M << /BM /Multiply >> >> >>"
    marks = "/M gs 1 .9 .8 rg 0 0 9 9 re f .8 .9 1 rg 5 5 9 9 re f"
    places = [(16.3 * i + 1.1, 16.7 * j + 0.4) for j in range(6) for i in range(6)]
    code = "0 .6 1 rg 0 0 100 100 re f " + " ".join(f"q 1 0 0 1 {x:g} {y:g} cm /X Do Q" for x, y in places)
    form = stream(marks, "/Type /XObject /Subtype /Form /BBox [0 0 14 14] " + keys)
    corners = [corner for x, y in places for corner in ((x, y + 9), (x + 9, y))]
    return document(code, [form], "/XObject << /X 4 0 R >>", size=(100, 100)), corners


def check(binary):
    with tempfile.TemporaryDirectory() as work:
        # A round join at a reversal covers exactly the round cap.
        single, doubled = [render(Path(work), binary, ruled(back), 112) for back in (False, True)]
        assert single and doubled and single[:2] == doubled[:2]
        assert max(abs(a - b) for a, b in zip(single[2], doubled[2])) <= 1
        # Thirteen lines, each 48 units long and a tenth wide.
        assert abs(255 - sum(single[2]) / len(single[2]) - 255 * 13 * 48 * .1 / 64**2) < .5
        # Once the outer clip is applied, a nonisolated group with
        # default ink must leave the same filtering as a plain form.
        plain, group = [render(Path(work), binary, ruled(False, wrapper), 112) for wrapper in (False, True)]
        assert plain and plain == group
        for back in (False, True):
            out = render(Path(work), binary, diagonal(back), 96)
            assert out
            for y in range(24, 72):
                k = 3 * (96 * y + 48)
                assert tuple(out[2][k : k + 3]) == (191, 0, 64), (back, y, out[2][k : k + 3])
            # Projecting the sloping edges onto the central column gives
            # 50 pixels of line, including both partially covered ends.
            assert abs(sum(255 - v for v in out[2][3 * 48 :: 3 * 96]) / 255 - 50 / 4) < .1
        # Nine waves repeated sixteen times make one half-wave per
        # pixel. The mean of .5 * abs(sin(x)) is 1/pi. Rounding the
        # scale by less than a thousandth of a pixel should be invisible.
        waves = [render(Path(work), binary, bands(scale), 288) for scale in (".5", ".50000003", ".49999997")]
        assert all(waves)
        fixed = waves[0][2]
        for _, _, pixels in waves:
            assert sum(abs(v - 81) for v in pixels) / len(pixels) < 1.5
            assert sum(abs(a - b) for a, b in zip(fixed, pixels)) / len(pixels) < .1
        # Text and a blend along the bottom must leave the waves above them alone.
        for mode, negative in ("Difference", True), ("Exclusion", True), ("Darken", False), ("Multiply", False):
            labelled = render(Path(work), binary, bands(".5", mode), 288)
            top = 3 * 288 * 144
            assert labelled and labelled[2][:top] == fixed[:top]
            assert min(labelled[2][3 * 288 * 240 :]) < 8
            square = 3 * (260 * 288 + 260)
            assert abs(labelled[2][square] - (255 - fixed[square] if negative else fixed[square])) <= 2, mode
        # The second white square turns [32.5,160.5] black. The
        # edge pixels should be half black after the final blend.
        edge = render(Path(work), binary, half_edge(), 256)
        assert edge
        for x in (32, 160):
            column = edge[2][3 * (160 * 256 + x) : 3 * (224 * 256 + x) : 3 * 256]
            mean = sum(column) / len(column)
            assert abs(mean - 127.5) < 25, (x, mean)
        # In the upper square the radial mask falls linearly from
        # white at (96,64) to black 256 pixels away.
        for x, y in ((48, 40), (75, 82), (117, 34), (149, 90)):
            distance = ((x + .5 - 96) ** 2 + (y + .5 - 64) ** 2) ** .5
            v = edge[2][3 * (256 * y + x)]
            assert abs(v - 255 * distance / 256) < 16, (x, y, v)
        out = render(Path(work), binary, masked(), 240)
        assert out
        for i in range(27):
            for j in range(27):
                for x, target in ((52 + 4 * i, (255, 0, 0)), (55 + 4 * i, (255, 255, 255))):
                    k = 3 * ((239 - 52 - 4 * j) * 240 + x)
                    assert tuple(out[2][k : k + 3]) == target, (x, j, out[2][k : k + 3])
        print("A group under a mask of 729 squares passed")
        for clip in ("", "29 20 7 24 re W n"):
            out = render(Path(work), binary, turned(clip), 64)
            assert out, clip
            for x in range(64):
                for y in range(64):
                    u, v = x + 0.5 - 32, 31.5 - y
                    far = max(abs(0.8 * u + 0.6 * v) - 7, abs(0.8 * v - 0.6 * u) - 5)
                    if clip:
                        far = max(far, -3 - u, u - 4)
                    if abs(far) < 0.8:
                        continue
                    target, k = (255, 128, 128) if far < 0 else (255, 255, 255), 3 * (64 * y + x)
                    assert max(abs(p - q) for p, q in zip(target, out[2][k : k + 3])) <= 1, (
                        clip,
                        x,
                        y,
                        target,
                        out[2][k : k + 3],
                    )
        for method in ("Alpha", "Luminosity"):
            out = render(Path(work), binary, layer(method), 128)
            assert out, method

            def pixel(x, y):
                k = 3 * (y * 128 + x)
                return out[2][k : k + 3]

            for x in (4, 21, 32, 89, 109):
                t = (x + 0.5) / 128
                a = 1 if method == "Alpha" else t
                target = [255 * (1 - a), 255 * (1 - a + a * t), 255]
                assert max(abs(p - q) for p, q in zip(target, pixel(x, 75))) <= 1, (method, x, target, pixel(x, 75))
            assert pixel(48, 75) == bytes([255, 0, 0])
            assert pixel(121, 75) == bytes([255, 255, 255])
        for under in ("", "0 1 0 rg 41 45 12 12 re f "):
            out = render(Path(work), binary, backdrop(under), 64)
            assert out
            # Blue in Screen over half-transparent red keeps half
            # the red. Over transparent black it stays pure blue.
            for x, y, target in (
                (12, 12, (128, 0, 255)),
                (37, 12, (0, 0, 255)),
                (45, 12, (0, 255, 0)),
                (12, 48, (0, 0, 0)),
                (21, 48, (255, 128, 128)),
                (47, 50, (0, 255, 0) if under else (255, 255, 255)),
            ):
                k = 3 * ((63 - y) * 64 + x)
                rgb = out[2][k : k + 3]
                assert max(abs(p - q) for p, q in zip(target, rgb)) <= 1, (x, y, target, rgb)
        # Five copies at each level, with another mark below the group.
        for layers in (1, 3):
            out = render(Path(work), binary, field(layers), 64)
            assert out
            for x, y, target in (
                (12, 12, (128, 0, 255)),
                (37, 12, (0, 0, 255)),
                (21, 48, (128, 128, 0)),
                (21, 39, (255, 128, 128)),
            ):
                k = 3 * ((63 - y) * 64 + x)
                rgb = out[2][k : k + 3]
                assert max(abs(p - q) for p, q in zip(target, rgb)) <= 1, (layers, x, y, target, rgb)
        for isolated in (False, True):
            for knockout in (False, True):
                out = render(Path(work), binary, nested(isolated, knockout), 64)
                assert out, (isolated, knockout)
                for x in (8, 48):
                    target = (255, 0, 0) if x > 32 and knockout else (128, 128 * isolated, 0)
                    k = 3 * (32 * 64 + x)
                    rgb = out[2][k : k + 3]
                    assert max(abs(p - q) for p, q in zip(target, rgb)) <= 1, (isolated, knockout, x, rgb)
        print("All four nested combinations of isolation and knockout passed")
        for knockout in (False, True):
            out = render(Path(work), binary, windowed(knockout), 24)
            assert out
            for x in range(24):
                for y in range(24):
                    target = (0, 0, 255)
                    if 8 <= x < 16 and 8 <= y < 16:
                        target = (64, 0, 191) if x < 12 else (0, 64, 191) if knockout else (32, 64, 159)
                    k = 3 * (24 * y + x)
                    assert max(abs(p - q) for p, q in zip(target, out[2][k : k + 3])) <= 1
        print("Both nonisolated group windows and all 1,152 pixels passed")
        # A half-opaque red form under a blue Difference gradient. The
        # pattern stays in page coordinates when the path is transformed.
        out = render(Path(work), binary, foreground(), 32)
        assert out
        for x in range(32):
            k = 3 * (15 * 32 + x)
            rgb = out[2][k : k + 3]
            if 8 <= x < 24:
                target = (128 if x < 16 else 0, 0, 255 * (x + 0.5) / 32)
            else:
                target = (255, 128, 128) if x < 16 else (255, 255, 255)
            assert max(abs(p - q) for p, q in zip(target, rgb)) <= 2, (x, rgb, target)
        out = render(Path(work), binary, sparse(), 640)
        assert out
        for y in range(640):
            for x in range(640):
                u, v = x % 32, (639 - y) % 32
                red, green = u < 12 and v < 12, 6 <= u < 18 and 6 <= v < 18
                target = bytes([255 * (not green), 255 * (not red), 255 * (not red and not green)])
                k = 3 * (y * 640 + x)
                assert out[2][k : k + 3] == target, (x, y, target, out[2][k : k + 3])
        print("All 409,600 pixels in 400 sparse, page-sized Multiply groups passed")
        out = render(Path(work), binary, many(9), 512)
        assert out, "many groups refused"
        want = 255 * (1 - 0.9**10)
        assert out[2][::3] == b"\xff" * 512**2 and max(abs(c - want) for c in out[2][1::3]) <= 1, "many groups"
        # Marks that hide what lies below them look the same in groups.
        plain, group = [render(Path(work), binary, boughs(g), 480) for g in ("", "/Group << /S /Transparency /I true >>")]
        assert plain and group and sum(abs(a - b) for a, b in zip(plain[2], group[2])) < .1 * len(plain[2]), "boughs"
        pages, used = [], [getrusage(RUSAGE_CHILDREN).ru_utime]
        for g in "", "/Group << /S /Transparency /I true >>":
            pages.append(render(Path(work), binary, ramps(g), 400))
            used.append(getrusage(RUSAGE_CHILDREN).ru_utime)
        plain, group = pages
        assert plain and group and sum(abs(a + 255 - 2 * b) for a, b in zip(plain[2], group[2])) < 2 * len(plain[2]), "ramps"
        assert used[2] - used[1] < 10 * (used[1] - used[0]) + 1, used
        # Symbols that are groups look like those that are none, and do not take longer.
        pages, used = [], [getrusage(RUSAGE_CHILDREN).ru_utime]
        for g in "", "/Group << /S /Transparency /I true >>":
            pages.append(render(Path(work), binary, symbols(g), 700))
            used.append(getrusage(RUSAGE_CHILDREN).ru_utime)
        plain, group = pages
        assert plain and group and sum(abs(a - b) for a, b in zip(plain[2], group[2])) < len(plain[2]), "symbols"
        assert used[2] - used[1] < 10 * (used[1] - used[0]) + 1, used
        page, corners = parted()
        out = render(Path(work), binary, page, 125)
        assert out, "groups with free corners refused"
        for x, y in corners:
            left, right = ceil(1.25 * x), floor(1.25 * (x + 5))
            for row in range(ceil(125 - 1.25 * (y + 5)), floor(125 - 1.25 * y)):
                k = 3 * (125 * row + left)
                assert out[2][k : k + 3 * (right - left)] == bytes([0, 153, 255]) * (right - left), (x, y, row)
    print("Both gradient mask methods, intersected clips and ordered group marks passed")


if __name__ == "__main__":
    check(sys.argv[1])
