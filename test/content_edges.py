#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The same picture with and without nesting, fragment boundaries and redundant masks."""

import sys
import tempfile
import zlib

from pdfwriter import document, render, stream


def forms(draw):
    # Clip and transform in an outer form. A mark after the call checks that both were restored.
    paint = ".8 .2 .3 rg 2 3 74 42 re f"
    after = ".2 .1 .5 rg 1 4 8 62 re f"
    reference = draw(document(f"q 1 0 0 1 12 7 cm 0 0 60 40 re W n {paint} Q {after}"))
    for count in (9, 320):
        extra = []
        for i in range(count):
            key = f"/Next {5 + i} 0 R" if i + 1 < count else ""
            fields = "/Type /XObject /Subtype /Form /BBox [0 0 60 40] /Resources << /XObject << " + key + " >> >>"
            if i == 0:
                fields += " /Matrix [1 0 0 1 12 7]"
            extra.append(stream("/Next Do" if key else paint, fields))
        assert draw(document("/Start Do " + after, extra, "/XObject << /Start 4 0 R >>")) == reference, count


def pieces(draw):
    # Repeat a modest stream by reference. Stored blocks keep it large even before decompression.
    def stored(data):
        return stream(zlib.compress(data.encode(), 0), "/Filter /FlateDecode", compress=False)

    start = ".1 .6 .8 rg 0 0 33 80 re f\n"
    end = ".9 .2 .4 rg 6 8 10 5 re f\n"
    item = r"BX (a \(label\) " + "1 0 0 rg 1 1 86 76 re f " * 887 + ") XX EX\n"
    block = item * 48 + start + end
    expect = draw(document(start + end))
    for repeat in (1, 39):
        assert draw(document(block, pack=stored, times=repeat)) == expect, repeat


def masks(draw):
    common = "/Type /XObject /Subtype /Image"
    soft = stream(bytes((64, 192, 255, 128)), common + " /ColorSpace /DeviceGray /Width 2 /Height 2 /BitsPerComponent 8")
    hard = stream(b"\xc0\xc0", common + " /ImageMask true /Width 2 /Height 2 /BitsPerComponent 1")
    key = "/Mask [22 22 107 107 210 210]"
    for w, h in ((9, 6), (37003, 7), (9, 34001)):
        def picture(fields):
            info = f"{common} /Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 {fields}"
            rgb = stream(bytes((22, 107, 210)) * (w * h), info)
            return draw(document("96 0 0 80 0 0 cm /A Do", [rgb, soft, hard], "/XObject << /A 4 0 R >>"))

        alpha = picture("/SMask 5 0 R")
        blank = picture(key)
        assert blank[2] == b"\xff" * len(blank[2]) and alpha != blank and alpha != picture(""), (w, h)
        assert picture(key + " /SMask null") == blank, (w, h)
        for mask in (key, "/Mask 6 0 R"):
            assert picture("/SMask 5 0 R " + mask) == alpha, (w, h, mask)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        def draw(pdf):
            result = render(directory, sys.argv[1], pdf, 96)
            assert result is not None
            return result

        for test in (forms, pieces, masks):
            test(draw)
            print(test.__name__, "passed")
