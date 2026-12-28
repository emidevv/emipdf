#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A picture that cannot be read is left out, and nothing else is.

Run it with the full engine, not with build/native: these pages go to MuPDF."""

from pdfwriter import document, render, stream
import sys
import tempfile

BEFORE, BEHIND = "0 .4 0 rg 4 4 30 30 re f ", " 0 0 1 rg 60 40 30 30 re f"
PLACE = "q 40 0 0 40 24 24 cm /X Do Q"
IMAGE = "/Type /XObject /Subtype /Image /Width %s /Height %s "
GRAY = "/ColorSpace /DeviceGray /BitsPerComponent 8 "
FORM = "/Type /XObject /Subtype /Form /BBox [0 0 96 80] /Group << /S /Transparency >> /Resources << %s >> "
CELL = "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 8 8] /XStep 8 /YStep 8 "
FAX = "/Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns -8 >> "
NOISE = bytes(i * i * 7919 >> 5 & 255 for i in range(4096))
HATCH = stream("1 0 0 rg 0 0 4 4 re f", CELL)
SMALL = IMAGE % (8, 8) + GRAY


def main(binary):
    many = "/DecodeParms << /Predictor 15 /Columns 2147483647 /Colors 32 >> "
    broken = {
        "of 3 bits": stream(NOISE, IMAGE % (5, 5) + "/BitsPerComponent 3 /ColorSpace /DeviceGray"),
        "of a giant size": stream(NOISE, IMAGE % (2147483647, 2147483647) + GRAY),
        "with giant rows": stream(NOISE, IMAGE % (64, 64) + many + GRAY),
        "a fax of no width": stream(NOISE, IMAGE % (64, 64) + FAX + "/ImageMask true", compress=False),
    }
    objects = lambda picture: f"/XObject << /X {picture} 0 R >> "
    pattern = "/Pattern << /P 5 0 R >> "
    masked = lambda more: stream(NOISE, SMALL + more)
    page = lambda paint, extra=(), names="": document(BEFORE + paint + BEHIND, extra, names)
    cases, plain = {}, page("")
    for title, picture in broken.items():
        cases[title] = page(PLACE, [picture], objects(4)), plain
        cases[title + ", in a form"] = page("/X Do", [stream(PLACE, FORM % objects(5)), picture], objects(4)), plain
        cases[title + ", painted with a pattern"] = (
            page("/Pattern cs /P scn " + PLACE, [picture, HATCH], objects(4) + pattern),
            plain,
        )
        if "fax" not in title:
            cases[title + ", as a soft mask"] = (
                page(PLACE, [masked("/SMask 5 0 R"), picture], objects(4)),
                page(PLACE, [masked("")], objects(4)),
            )
    inline = "q 40 0 0 40 24 24 cm BI /W 5 /H 5 /BPC 3 /CS /G ID 0123456789 EI Q"
    cases["inline, where the rest is lost, too"] = page(inline), document(BEFORE)
    with tempfile.TemporaryDirectory() as work:
        for title, (pdf, want) in cases.items():
            got, want = render(work, binary, pdf, 96), render(work, binary, want, 96)
            assert got and want, (title, "no picture")
            worst = max(abs(a - b) for a, b in zip(got[2], want[2]))
            assert worst <= 2, (title, "differs by", worst)
    print(len(cases), "pages with pictures that cannot be read passed")


if __name__ == "__main__":
    main(sys.argv[1])
