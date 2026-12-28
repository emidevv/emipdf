#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The first paint sees an empty backdrop, including a half-covered pixel."""

import sys
import tempfile
from pathlib import Path
from pdfwriter import document, render, stream

modes = (
    "Normal Multiply Screen Overlay Darken Lighten ColorDodge ColorBurn "
    "HardLight SoftLight Difference Exclusion Hue Saturation Color Luminosity"
).split()
with tempfile.TemporaryDirectory() as work:
    for mode in modes:
        res = "/ExtGState << /G << /ca .45 /BM /" + mode + " >> >>"
        pdf = document("/G gs .2 .6 .4 rg .5 0 1.5 1 re f", resources=res, size=(2, 1))
        output = render(Path(work), sys.argv[1], pdf, 2)
        assert output, mode
        for j, c in enumerate(output[2]):
            alpha = 0.45 * (0.5 if j < 3 else 1)
            target = 255 * (1 - alpha + alpha * (0.2, 0.6, 0.4)[j % 3])
            assert abs(target - c) <= 1, (mode, j, c, target)
    # Opaque red Difference on a half-opaque blue layer. Where the
    # backdrop is transparent the source stays red, elsewhere magenta.
    pdf = document(
        "q /A gs 0 0 1 rg 0 0 2 1 re f Q /B gs 1 0 0 rg 0 0 1 1 re f",
        resources="/ExtGState << /A << /ca .5 >> /B << /BM /Difference >> >>",
        size=(2, 1),
    )
    output = render(Path(work), sys.argv[1], pdf, 2)
    assert output and all(abs(p - q) <= 1 for p, q in zip(output[2], (255, 0, 127.5, 127.5, 127.5, 255))), output

    # For black Multiply and white Screen the RGB result on an opaque
    # backdrop must match the ordinary source-over operation. Compare
    # cropped and unclipped marks with a nontrivial transform and alpha.
    paper = ".8 .3 .54 rg 0 0 96 80 re f "
    for bm, code in (
        ("Multiply", "0 G 3 w 2 J 0 j .8 .3 -.4 .9 51.3 20.7 cm -8 3 m 2 22 l 6 -1 l S"),
        ("Screen", "1 g 35.25 31.7 12.5 31.9 re W n 33 36 m 57 16 32 67 56 48 c h f"),
        ("Multiply", "0 g .6 .8 -.8 .6 36.2 50.3 cm -8 -2 17 7 re f"),
    ):
        results = []
        for mode in ("Normal", bm):
            state = "/ExtGState << /M << /BM /" + mode + " /CA .56 /ca .56 >> >>"
            out = render(work, sys.argv[1], document(paper + "/M gs " + code, resources=state), 192)
            assert out
            results.append(out[2])
        assert max(abs(p - q) for p, q in zip(*results)) <= 1, bm

    # A translated soft mask has its own base. Only half the rectangular
    # mark should turn black, at the same offset as the clipping path.
    mask = stream(
        "1 g 2 1 4 8 re f",
        "/Type /XObject /Subtype /Form /BBox [0 0 10 10] "
        "/Resources << >> /Group << /S /Transparency /I true /CS /DeviceGray >>",
    )
    state = "/ExtGState << /M << /BM /Multiply /SMask << /S /Alpha /G 4 0 R >> >> >>"
    code = "1 0 0 1 53 24 cm /M gs 1 3 8 4 re W n 0 g 2 1 8 8 re f"
    masked = render(work, sys.argv[1], document(paper + code, [mask], state), 96)
    direct = render(work, sys.argv[1], document(paper + "0 g 55 27 4 4 re f"), 96)
    assert masked and masked == direct
    print("Three blended marks and a translated clipped soft mask passed")

    # A mask is as light as its whole pixels are: under a black one nothing is left
    # of a mark whose edges lie inside of pixels, whatever the light around the mask.
    form = "/Type /XObject /Subtype /Form /BBox [0 0 96 80]"
    group = form + " /Group << /S /Transparency /I true /CS /DeviceGray >>"
    state = "/ExtGState << /B << /BM /Multiply >> /M << /SMask << /S /Luminosity /BC [{}] /G 4 0 R >> >> >>"
    marks = "0 g 20.3 20.4 31.3 17.7 re f 70.2 60.1 m 90.6 62.3 80.1 20.9 64.7 33.2 c f"
    ways = ["/M gs " + marks, "/B gs /M gs " + marks, "/M gs /F Do", "/M gs /G Do", "/B gs /M gs /G Do", "/H Do"]
    for light, around, left in ((0, 0, ""), (0, 1, ""), (1, 0, marks), (1, 1, marks)):
        mask, own = stream(f"{light} g 0 0 96 80 re f", group), state.format(around)
        inner = stream("/M gs " + marks, f"{group} /Resources << {own} >>")
        objects = [mask, stream(marks, form), stream(marks, group), inner]
        direct = render(work, sys.argv[1], document(left), 96)
        for code in ways:
            pdf = document(code, objects, "/XObject << /F 5 0 R /G 6 0 R /H 7 0 R >> " + own)
            masked = render(work, sys.argv[1], pdf, 96)
            assert masked and direct
            assert max(abs(p - q) for p, q in zip(masked[2], direct[2])) <= 1, (light, around, code)
    print("Marks with edges inside of pixels under a black and a white soft mask passed")
print("16 bare-page modes, half-pixel edges and partial blue backdrop passed")
