#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Mixed marks, intersected clips and two kinds of gradient mask."""

import sys
import tempfile
from pathlib import Path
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
    print("Both gradient mask methods, intersected clips and ordered group marks passed")


if __name__ == "__main__":
    check(sys.argv[1])
