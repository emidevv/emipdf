#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Default device colour spaces selected through a base or tint transform."""

import sys
import tempfile

from pdfwriter import document, render, stream

LINEAR_RGB = (
    "[/CalRGB << /WhitePoint [.95047 1 1.08883] "
    "/Matrix [.4124 .2126 .0193 .3576 .7152 .1192 .1805 .0722 .9505] >>]"
)
OTHER_RGB = LINEAR_RGB.replace("/Matrix", "/Gamma [2.2 2.2 2.2] /Matrix")
CAL_GRAY = "[/CalGray << /WhitePoint [.95047 1 1.08883] /Gamma 3 >>]"
# The alternate receives the same numbers in each comparison.
RGB_TINT = "<< /FunctionType 2 /Domain [0 1] /C0 [.1 .3 .5] /C1 [.4 .6 .8] /N 1 >>"
GRAY_TINT = "<< /FunctionType 2 /Domain [0 1] /C0 [.2] /C1 [.7] /N 1 >>"
CMYK_TINT = "<< /FunctionType 2 /Domain [0 1] /C0 [.3 .2 .1 .1] /C1 [.7 .6 .5 .4] /N 1 >>"
SPOT = "[/Separation /Ink {} 4 0 R]"
FILL = "/Spot cs .4 scn 0 0 32 32 re f"
SIZE = (32, 32)


def colour_spaces(entries):
    return f"/ColorSpace << {entries} >>"


def fixtures():
    def compare(label, make, family, replacement):
        return label, make(f"/Device{family}", f"/Default{family} {replacement}"), make(replacement, "")

    def vectors(space, default, tint=RGB_TINT, code=FILL, definition=SPOT):
        entries = f"/Spot {definition.format(space)} {default}"
        return document(code, [tint], colour_spaces(entries), size=SIZE)

    yield compare("Separation fill and stroke", lambda c, d: vectors(
        c, d, code=FILL + " /Spot CS .85 SCN 4 w 4 16 m 28 16 l S"
    ), "RGB", LINEAR_RGB)
    yield compare("Separation DefaultGray", lambda c, d: vectors(c, d, tint=GRAY_TINT),
                  "Gray", CAL_GRAY)
    cmyk_default = "[/DeviceN [/A /B /C /D] /DeviceRGB 5 0 R]"
    cmyk_fn = stream("{ pop pop pop dup dup }", "/FunctionType 4 /Domain [0 1 0 1 0 1 0 1] /Range [0 1 0 1 0 1]")

    def process(space, default):
        return document(FILL, [CMYK_TINT, cmyk_fn], colour_spaces(f"/Spot {SPOT.format(space)} {default}"), size=SIZE)

    yield compare("Separation DefaultCMYK", process, "CMYK", cmyk_default)

    def devicen(space, default):
        fn = stream("{ mul dup dup }", "/FunctionType 4 /Domain [0 1 0 1] /Range [0 1 0 1 0 1]")
        return vectors(space, default, tint=fn, code=FILL.replace(".4", ".4 .7"),
                       definition="[/DeviceN [/A /B] {} 4 0 R]")

    yield compare("DeviceN alternate", devicen, "RGB", LINEAR_RGB)
    yield compare("Indexed over Separation", lambda c, d: vectors(
        c, d, code="/Spot cs 1 scn 0 0 32 32 re f", definition=f"[/Indexed {SPOT} 1 <31af>]"
    ), "RGB", LINEAR_RGB)

    def pattern(space, default):
        tile = stream("0 0 4 7 re f", "/Type /Pattern /PatternType 1 /PaintType 2 /TilingType 1 "
                      "/BBox [0 0 8 8] /XStep 8 /YStep 8 /Resources << >>")
        res = colour_spaces(f"/Spot [/Pattern {SPOT.format(space)}] {default}") + " /Pattern << /Tile 5 0 R >>"
        return document(FILL.replace(".4 scn", ".4 /Tile scn"), [RGB_TINT, tile], res, size=SIZE)

    yield compare("Uncoloured pattern base", pattern, "RGB", LINEAR_RGB)

    def shading(space, default):
        shade = (f"<< /ShadingType 2 /ColorSpace {SPOT.format(space)} /Coords [0 0 32 0] /Extend [true true] "
                 "/Function << /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [1] /N 1 >> >>")
        paint = "<< /Type /Pattern /PatternType 2 /Shading 5 0 R >>"
        res = colour_spaces(default) + " /Shading << /S 5 0 R >> /Pattern << /Paint 6 0 R >>"
        return document("q 0 0 32 16 re W n /S sh Q /Pattern cs /Paint scn 0 16 32 16 re f",
                        [RGB_TINT, shade, paint], res, size=SIZE)

    yield compare("Direct and pattern shading", shading, "RGB", LINEAR_RGB)

    def picture(space, default):
        image = stream(b"\x20\xc0", f"/Type /XObject /Subtype /Image /Width 2 /Height 1 "
                       f"/BitsPerComponent 8 /ColorSpace {SPOT.format(space)}")
        return document("32 0 0 32 0 0 cm /Pic Do", [RGB_TINT, image],
                        colour_spaces(default) + " /XObject << /Pic 5 0 R >>", size=SIZE)

    yield compare("Image XObject alternate", picture, "RGB", LINEAR_RGB)

    def inline(space, default):
        return vectors(space, default, code="32 0 0 32 0 0 cm BI /W 2 /H 1 /CS /Spot /BPC 8 /F /AHx ID 20c0> EI")

    yield compare("Named inline image alternate", inline, "RGB", LINEAR_RGB)

    def scopes(defaults):
        from_space = "7 0 R" if defaults else "8 0 R"
        own_space = "7 0 R" if defaults else "9 0 R"
        boxes = "/Type /XObject /Subtype /Form /BBox [0 0 8 32]"
        paint = "/Spot cs .4 scn 0 0 8 32 re f"
        entries = colour_spaces(f"/Spot {own_space}" + (f" /DefaultRGB {OTHER_RGB}" if defaults else ""))
        own = stream(paint, f"{boxes} /Resources << {entries} >>")
        entries = colour_spaces("/Spot 7 0 R")
        no_default = stream(paint, f"{boxes} /Resources << {entries} >>")
        inherited = stream(paint, boxes)
        extras = [RGB_TINT, inherited, own, SPOT.format("/DeviceRGB"), SPOT.format(LINEAR_RGB),
                  SPOT.format(OTHER_RGB), no_default, LINEAR_RGB]
        res = colour_spaces(f"/Spot {from_space}" + (" /DefaultRGB 11 0 R" if defaults else ""))
        res += " /XObject << /Inherited 5 0 R /Own 6 0 R /NoDefault 10 0 R >>"
        code = "q /Inherited Do Q q 1 0 0 1 8 0 cm /Own Do Q q 1 0 0 1 16 0 cm /NoDefault Do Q "
        code += "/Spot cs .4 scn 24 0 8 32 re f"
        return document(code, extras, res, size=SIZE)

    yield "Shared indirect space in three resource scopes", scopes(True), scopes(False)

    def scoped_pictures(defaults):
        def image(alternate):
            return stream(b"\x20\xc0", f"/Type /XObject /Subtype /Image /Width 2 /Height 1 "
                          f"/BitsPerComponent 8 /ColorSpace {SPOT.format(alternate)}")

        def form(object_id, default):
            resources = colour_spaces(default) + f" /XObject << /Pic {object_id} 0 R >>"
            fields = f"/Type /XObject /Subtype /Form /BBox [0 0 16 32] /Resources << {resources} >>"
            return stream("16 0 0 32 0 0 cm /Pic Do", fields)

        forms = ([form(5, f"/DefaultRGB {LINEAR_RGB}"), form(5, f"/DefaultRGB {OTHER_RGB}")] if defaults
                 else [form(8, ""), form(9, "")])
        images = [image("/DeviceRGB"), *forms, image(LINEAR_RGB), image(OTHER_RGB)]
        return document("/A Do 1 0 0 1 16 0 cm /B Do", [RGB_TINT, *images],
                        "/XObject << /A 6 0 R /B 7 0 R >>", size=SIZE)

    yield "Shared image in two resource scopes", scoped_pictures(True), scoped_pictures(False)

    def capped(defaults):
        fallback = "[/Separation /GrayInk /DeviceGray 5 0 R]"
        entries = f"/Spot {SPOT.format('/DeviceGray' if defaults else fallback)}"
        if defaults:
            entries += f" /DefaultGray {fallback}"
        return document(FILL.replace(".4", ".64"), [GRAY_TINT, GRAY_TINT], colour_spaces(entries), size=SIZE)

    yield "Default mentioning its own device space", capped(True), capped(False)

    def cycle(defaults):
        gray = "[/Separation /GrayInk /DeviceRGB 4 0 R]"
        rgb = "[/DeviceN [/A /B /C] /DeviceGray 5 0 R]"
        fn = stream("{ pop pop }", "/FunctionType 4 /Domain [0 1 0 1 0 1] /Range [0 1]")
        entries = f"/DefaultGray {gray} /DefaultRGB {rgb}" if defaults else ""
        entries += f" /Spot [/Separation /Ink {'/DeviceGray' if defaults else gray} 6 0 R]"
        return document(FILL, [RGB_TINT, fn, GRAY_TINT], colour_spaces(entries), size=SIZE)

    yield "Two defaults referencing each other's device space", cycle(True), cycle(False)

    # The same Lab object can appear on its own and as the base of another space.
    # A completely covered mark must not affect how the next mark gets its colour.
    lab = "[/Lab << /WhitePoint [.95047 1 1.08883] /Range [10 80 -80 -5] >>]"
    ramp = "<< /FunctionType 2 /Domain [0 1] /C0 [80 15 -10] /C1 [30 60 -45] /N 1 >>"
    for name, base, value in (
        ("tint", "[/Separation /Orange 4 0 R 5 0 R]", ".42"),
        ("palette", "[/Indexed 4 0 R 1 <000000A09031>]", "1"),
    ):
        res = colour_spaces(f"/L 4 0 R /M {base}")
        cover = f"/M cs {value} scn 0 0 32 32 re f"
        first = "/L cs 50 40 -30 scn 0 0 2 2 re f "
        yield (f"shared Lab {name}", document(first + cover, [lab, ramp], res, size=SIZE),
               document(cover, [lab, ramp], res, size=SIZE))


def check(work, binary):
    mismatches = []
    for label, subject, explicit in fixtures():
        expected = render(work, binary, explicit, SIZE[0])
        actual = render(work, binary, subject, SIZE[0])
        assert expected and expected[:2] == SIZE, f"{label}: explicit control did not render"
        assert min(expected[2]) < 250, f"{label}: explicit control did not paint"
        if actual != expected:
            mismatches.append(label)
            if actual:
                a, b = actual[2], expected[2]
                changed = sum(a[i:i + 3] != b[i:i + 3] for i in range(0, len(b), 3))
                delta = max(abs(x - y) for x, y in zip(a, b))
                print(f"{label}: {changed} pixels differ, maximum channel delta {delta}")
            else:
                print(f"{label}: native render failed")
        else:
            print(f"{label}: identical")
    assert not mismatches, ", ".join(mismatches)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(work, sys.argv[1])
