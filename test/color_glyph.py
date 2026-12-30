# SPDX-License-Identifier: AGPL-3.0-or-later
"""Touching fills inside a colored Type 3 glyph meet at a subpixel boundary."""
import sys
import tempfile
from pdfwriter import document, render, stream


def check(work, binary):
    font = (
        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 100 100] /FontMatrix [.01 0 0 .01 0 0] "
        "/FirstChar 65 /LastChar 65 /Widths [100] /Encoding << /Differences [65 /A] >> "
        "/CharProcs << /A 5 0 R >> /Resources << >> >>"
    )
    for fraction in (0.25, 0.5, 0.75):
        x = 50 + fraction
        # Both marks fill the same path, through disjoint rectangular windows.
        left = f"q 0 0 {x} 100 re W n 1 0 0 rg 0 0 100 100 re f Q"
        right = f"q {x} 0 {100 - x} 100 re W n 0 0 1 rg 0 0 100 100 re f Q"
        for order in ((left, right), (right, left)):
            glyph = stream("100 0 d0 " + " ".join(order))
            for clip in ("", "10 25 80 50 re W n "):
                pdf = document(clip + "BT /F 100 Tf 0 0 Td (A) Tj ET", [font, glyph],
                               "/Font << /F 4 0 R >>", size=(100, 100))
                w, h, rgb = render(work, binary, pdf, 100)
                assert (w, h) == (100, 100)
                for y in (12, 42, 71, 86):
                    for i in (49, 50, 51):
                        f = 1.0 if i == 49 else 0.0 if i == 51 else fraction
                        want = (255, 255, 255) if clip and not 25 <= y < 75 else (255 * f, 0, 255 * (1 - f))
                        offset = (y * w + i) * 3
                        pixel = rgb[offset:offset + 3]
                        assert max(abs(a - b) for a, b in zip(pixel, want)) <= 1, (x, i, y, list(pixel), want)
    print("12 clipped two-color Type 3 glyphs passed in both painting orders")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(work, sys.argv[1])
