#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A page that would never end costs its own time and no more: those after it are drawn as always.

Run it with build/trial, which waits two seconds for a page."""

from pathlib import Path
from pdfwriter import document, stream
import json
import subprocess
import sys
import tempfile

SIZE, LEVELS = 100, 24
MASKED = f"/M gs 0 0 {SIZE} {SIZE} re f "


def masks():
    """Each one needs the next one twice, and never at the same place."""
    form = f"/Type /XObject /Subtype /Form /BBox [0 0 {SIZE} {SIZE}] /Group << /S /Transparency /CS /DeviceGray >> "
    for level in range(LEVELS):
        yield stream(MASKED + ".9 .1 -.1 .9 5 0 cm " + MASKED, form + f"/Resources << {state(5 + level)} >>")
    yield stream("1 g 0 0 50 50 re f", form)


def state(number):
    return f"/ExtGState << /M << /SMask << /S /Luminosity /G {number} 0 R >> >> >> "


def shading():
    """With a function that our own code leaves to MuPDF."""
    function = "<< /FunctionType 2 /Domain [0 1] /N 1 /C0 [1 0 0] /C1 [0 0 1] >>"
    for _ in range(12):
        function = f"<< /FunctionType 3 /Domain [0 1] /Bounds [] /Encode [0 1] /Functions [{function}] >>"
    return f"/Shading << /S << /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 {SIZE} 0] /Function {function} >> >> "


def draw(binary, work, pages):
    """What the lines say about the pages, and the pictures."""
    out = Path(work) / "out"
    names = [str(n) for n in pages]
    run = subprocess.run([binary, Path(work) / "case.pdf", str(SIZE), out, *names], capture_output=True, check=True)
    lines = [json.loads(line) for line in run.stdout.splitlines()]
    pictures = {int(p.stem[5:]): p.read_bytes() for p in Path(work).glob("out*")}
    return [(v["n"], v.get("error"), v.get("mupdf")) for v in lines if v["paso"] == "pagina"], pictures


def main(binary):
    # Ours, one without an end for us, MuPDF's, one without an end for MuPDF.
    pages = "1 0 0 rg 9 9 50 50 re f", MASKED, "/S sh", "/S sh " + MASKED
    pdf = document(pages[0], list(masks()), state(4) + shading(), (SIZE, SIZE), more=pages[1:])
    with tempfile.TemporaryDirectory() as alone, tempfile.TemporaryDirectory() as after:
        for work in alone, after:
            (Path(work) / "case.pdf").write_bytes(pdf)
        ours, library, late = (1, None, None), (3, None, True), "time limit"
        lines, wanted = draw(binary, alone, [1, 3])
        assert lines == [ours, library] and sorted(wanted) == [1, 3], lines
        lines, pictures = draw(binary, after, [2, 1, 4, 3, 1])
        assert lines == [(2, late, None), ours, (4, late, None), library, ours], lines
        assert pictures == wanted
    print("Pages after two that do not end passed")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
