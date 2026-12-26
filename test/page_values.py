#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Inherited page geometry can contain references at either array level."""

from pdfwriter import document, render
import sys
import tempfile


def boxes(work, binary):
    code = "0.5 g 2 4 22 17 re f 1 0 0 rg 7 11 11 7 re f"
    for rotation in (0, 90, 180, 270):
        wanted = document(code, size=(48, 36), rotate=rotation, options="/CropBox [3.5 2 41 25]")
        expected = render(work, binary, wanted, 75)
        assert expected
        for crop in ("[3.5 7 0 R 41 25]", "8 0 R", "[41 25 6 0 R 2]"):
            pdf = document(
                code,
                ["48", "36", "3.5", "2", "[6 0 R 2 41 25]"],
                size=("4 0 R", "5 0 R"),
                rotate=rotation,
                options="/CropBox " + crop,
            )
            assert render(work, binary, pdf, 75) == expected
    # A MediaBox that is none is that of a letter page, a CropBox that is none the MediaBox.
    letter = render(work, binary, document(code, size=(612, 792)), 75)
    for target in ("99 0 R", "/bad", "[48]", "0", "null"):
        assert render(work, binary, document(code, [target], size=("4 0 R", 36)), 75) == letter
    assert render(work, binary, document(code, ["4 0 R"], size=("4 0 R", 36)), 75) is None
    plain = render(work, binary, document(code), 75)
    for crop in ("[0 0 4 0 R]", "[0 0 4 0 R 48 32]", "[0 4 0 R 48 48]", "[200 200 300 300]"):
        assert render(work, binary, document(code, ["48"], options="/CropBox " + crop), 75) == plain
    print("12 rotated or indirect page boundaries identical, 9 that are none left out, an endless one declined")


def empty_pages(work, binary):
    base = document([], ["null"], size=(20, 32))
    expected = render(work, binary, base, 32)
    assert expected == (20, 32, b"\xff" * (20 * 32 * 3))
    field = b"/Contents []"
    for replacement in (
        b"",
        b"/Contents null",
        b"/Contents 4 0 R",
        b"/Contents 6 0 R",
        b"/Contents 5 0 R",
        b"/Contents 0",
        b"/Contents /bad",
    ):
        # Keep the byte offsets fixed when changing the page dictionary.
        # Reserve enough whitespace in the original for an indirect reference.
        # Object 5 is a reference to itself. Object 6 is absent, which means null.
        data = document([], ["null", "5 0 R"], size=(20, 32), options="    ")
        marker = b"    " + field
        data = data.replace(marker, replacement.ljust(len(marker)))
        assert replacement in data and marker not in data
        ok = replacement in (b"", b"/Contents null", b"/Contents 4 0 R", b"/Contents 6 0 R")
        assert render(work, binary, data, 32) == (expected if ok else None), replacement
    print("4 optional Contents values identical and 3 invalid values declined")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        boxes(work, sys.argv[1])
        empty_pages(work, sys.argv[1])
