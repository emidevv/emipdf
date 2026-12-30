#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A hidden colour must not tint a neighbouring sample when an image is reduced."""

import sys
import tempfile

from pdfwriter import document, render, stream


def page(colours, opacities, bits, stencil, background, placement, interpolate):
    # A pair of adjacent samples always covers the same area in the tested pixels.
    common = "/Type /XObject /Subtype /Image /Width 64 /Height 64"
    if interpolate:
        common += " /Interpolate true"
    key = "Mask" if stencil else "SMask"
    desc = "/ImageMask true" if stencil else f"/ColorSpace /DeviceGray /BitsPerComponent {bits}"
    mask = bytes(opacities) * (64 * 64 * bits // (8 * len(opacities)))
    images = [
        stream(bytes(colours) * 2048, f"{common} /ColorSpace /DeviceRGB /BitsPerComponent 8 /{key} 5 0 R"),
        stream(mask, f"{common} {desc}"),
    ]
    bg = " ".join(map(str, background))
    code = f"{bg} rg 0 0 32 32 re f q {placement} cm /I Do Q"
    return document(code, images, "/XObject << /I 4 0 R >>", size=(32, 32))


def main():
    # Over an opaque backdrop the result is the average of each sample composited over it.
    cases = [
        ((255, 255, 255, 0, 0, 0), (255, 0), 8, False, (1, 1, 1), (255, 255, 255)),
        ((255, 0, 0, 0, 0, 255), (255, 0), 8, False, (1, 1, 1), (255, 128, 128)),
        ((255, 0, 0, 0, 0, 255), (192, 64), 8, False, (0, 1, 0), (96, 127, 32)),
        ((255, 0, 0, 0, 0, 255), (192, 192, 64, 64), 16, False, (0, 1, 0), (96, 127, 32)),
        ((255, 255, 0, 0, 0, 255), (0xAA,), 1, False, (0, 0, 0), (128, 128, 0)),
        ((255, 255, 0, 0, 0, 255), (0x55,), 1, True, (0, 0, 0), (128, 128, 0)),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for case in cases:
            for matrix in ("32 0 0 32 0 0", "0 32 -32 0 32 0", "-32 0 0 32 32 0", "16 0 0 16 8 8"):
                for smoothing in (False, True):
                    doc = page(*case[:-1], matrix, smoothing)
                    w, h, pixels = render(tmp, sys.argv[1], doc, 32)
                    assert (w, h) == (32, 32)
                    for y in range(8, 24):
                        for x in range(8, 24):
                            a = 3 * (32 * y + x)
                            got = tuple(pixels[a : a + 3])
                            assert max(abs(c - d) for c, d in zip(got, case[-1])) <= 1, (case, matrix, x, y, got)
    print("48 reduced pictures with aligned masks passed")


if __name__ == "__main__":
    main()
