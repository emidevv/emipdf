#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Two impressions of the same fine stripes. Blend each pair of colours before averaging the ink."""

import sys
import tempfile

from pdfwriter import document, render, stream


def stripes(mode, alpha, reflect):
    group = "/Type /XObject /Subtype /Form /BBox [0 0 32 32] /Group << /S /Transparency /I true /CS /DeviceRGB >>"
    parts = [stream("0 g 0 0 16 32 re f 1 g 16 0 16 32 re f", group + " /Resources << >>")]

    def add(code, more=""):
        resources = f" /Resources << /XObject << /Tile {len(parts) + 3} 0 R >> {more} >>"
        parts.append(stream(code, group + resources))

    # Each output pixel covers two periods. A reflection interchanges the black and white stripes.
    for _ in range(8):
        add(" ".join(f"q .5 0 0 .5 {x} {y} cm /Tile Do Q" for x in (0, 16) for y in (0, 16)))
    matrix = "-1 0 0 1 32 0 cm " if reflect else ""
    add("/Tile Do /Ink gs " + matrix + "/Tile Do", f"/ExtGState << /Ink << /BM /{mode} /ca {alpha} >> >>")
    return document("/Print Do", parts, f"/XObject << /Print {len(parts) + 3} 0 R >>", (32, 32))


def check(binary):
    with tempfile.TemporaryDirectory() as directory:
        for mode, same, reflected in (("Multiply", .5, 0), ("Screen", .5, 1), ("Difference", 0, 1)):
            for flip, color in enumerate((same, reflected)):
                for opacity in (1, .6):
                    image = render(directory, binary, stripes(mode, opacity, flip), 128)
                    assert image is not None and image[:2] == (128, 128)
                    target = 255 * (.5 * (1 - opacity) + color * opacity)
                    assert max(abs(c - target) for c in image[2]) <= 1, (mode, flip, opacity)
    print("Fine stripes blended in register and reflected passed")


if __name__ == "__main__":
    check(sys.argv[1])
