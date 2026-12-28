#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A fine line that is painted again makes its pixels darker each time, whatever draws it and where it lies.
Black ink of which a pixel gets the share c once leaves (1 - c) ** n of the paper after n times."""

from pathlib import Path
import sys
import tempfile
from pdfwriter import document, render, stream

SIDE = 200
BOX = "/Type /XObject /Subtype /Form /BBox [0 0 200 200]"
MARKS = {
    "lines": ".3 w 10 20.2 m 190 20.2 l S 20.4 10 m 20.4 190 l S 10 40 m 180 170 l S .5 w 30 180.3 m 50 180.3 l S",
    "a curve and a frame": ".3 w 30 30 m 60 190 140 190 170 30 c S 15.2 15.4 170 171 re S",
    "dashes": ".4 w [7 3] 0 d 10 60.2 m 190 120.2 l S [] 0 d",
    "boxes": "10 20.2 180 .3 re f 20.4 10 .3 180 re f 30 50.3 20 .3 re f 60 50.2 4 .6 re f",
    "boxes as paths": "10 20 m 190 20 l 190 20.4 l 10 20.4 l f 10 30 m 190 160 l 190 160.5 l 10 30.5 l f",
    "crossed boxes": "10 20.2 180 .3 re f 100.4 10 .3 180 re f 10 60.2 180 .3 re f 140.4 10 .3 180 re f",
    "a row of short lines": ".3 w " + " ".join(f"{k * 9 + 5} {k + 20.2} m {k * 9 + 12} {k + 20.2} l S" for k in range(20)),
    "many short lines": ".3 w "
    + " ".join(f"{k % 20 * 9 + 5} {k // 20 * 4 + 20.2} m {k % 20 * 9 + 12} {k // 20 * 4 + 20.2} l S" for k in range(300)),
    "many short boxes": " ".join(f"{k % 20 * 9 + 5} {k // 20 * 4 + 20.2} 7 .3 re f" for k in range(300)),
    "many wide boxes": " ".join(f"10 {k * 3 + 10.2} 180 .3 re f" for k in range(50)),
    "dots": "1 J .5 w " + " ".join(f"{k * 3 + 10.5} 50.4 m {k * 3 + 10.5} 50.4 l S" for k in range(50)),
    "text": "BT /F 9 Tf 10 100 Td (some words again and again) Tj ET",
}
FONT = "/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>"
PLACES = {
    "on the page": (lambda code: (code, "", [])),
    "on a white box": (lambda code: ("1 g 0 0 200 200 re f 0 g " + code, "", [])),
    "in a form": (lambda code: ("/X Do", "/XObject << /X 4 0 R >>", [stream(code, f"{BOX} /Resources << {FONT} >>")])),
    "in a group": (
        lambda code: (
            "/X Do",
            "/XObject << /X 4 0 R >>",
            [stream(code, f"{BOX} /Resources << {FONT} >> /Group << /S /Transparency /I true >>")],
        )
    ),
    "under a mask": (
        lambda code: (
            "/G gs " + code,
            "/ExtGState << /G << /SMask << /S /Luminosity /G 4 0 R >> >> >>",
            [stream("1 g 0 0 200 200 re f", f"{BOX} /Group << /S /Transparency /CS /DeviceGray >>")],
        )
    ),
    "translucent": (lambda code: ("/G gs " + code, "/ExtGState << /G << /ca .6 /CA .6 >> >>", [])),
    "in a box": (lambda code: ("12.3 13.4 170.5 169.6 re W n " + code, "", [])),
    "in a triangle": (lambda code: ("100 5 m 195 195 l 5 195 l h W n " + code, "", [])),
    "turned": (lambda code: (".96 .28 -.28 .96 25 -20 cm " + code, "", [])),
}


def check(binary):
    pages = 0
    with tempfile.TemporaryDirectory() as name:

        def draw(place, code):
            code, resources, extra = PLACES[place](code)
            pdf = document(code, size=(SIDE, SIDE), resources=f"{FONT} {resources}", extra=extra)
            out = render(Path(name), binary, pdf, SIDE)
            assert out, (place, code[:60])
            return out[2]

        # A pixel that a slanted clip cuts gets its share of all marks together, and curves are
        # divided into lines in more than one way, so that a value may be wrong by 3.
        whole = bytes(3 * SIDE * SIDE)
        for place in PLACES:
            clip = draw(place, "0 0 200 200 re f") if place == "in a triangle" else whole
            for title, code in MARKS.items():
                once = draw(place, code)
                assert min(once) < 230, (title, place, "nothing to be seen")
                for n in (2, 10):
                    pages += 1
                    low = [255 * (max(v - 3, 0) / 255) ** n - 2 for v in range(256)]
                    high = [255 * (min(v + 3, 255) / 255) ** n + 2 for v in range(256)]
                    got = draw(place, " ".join([code] * n))
                    wrong = [(a, b) for a, b, c in zip(once, got, clip) if c in (0, 255) and not low[a] <= b <= high[a]]
                    assert not wrong, (title, place, n, "times", len(wrong), wrong[:3])
    print(pages, "pages of marks that are painted again passed")


if __name__ == "__main__":
    check(sys.argv[1])
