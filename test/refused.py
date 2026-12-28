#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shadings that the engine's own evaluators refuse still get their colours.

Run it with the full engine, not with build/native: these pages go to MuPDF,
whose shading functions mesh.c replaces. Their lines say so.
"""

from pathlib import Path
from resource import RUSAGE_CHILDREN, getrusage
import json
import subprocess
import sys
import tempfile
from pdfwriter import document, render, stream
from wavelets import flat

SIDE = 32


def nested(depth, a, b):
    """A straight function inside more stitching functions than gradient.c reads."""
    text = f"<< /FunctionType 2 /Domain [0 1] /N 1 /C0 [{a}] /C1 [{b}] >>"
    for _ in range(depth):
        text = f"<< /FunctionType 3 /Domain [0 1] /Bounds [] /Encode [0 1] /Functions [{text}] >>"
    return text


def chain(steps):
    """x and y go through products that need more than 32 bits, kept below 65521."""
    code, x, y = "cvi exch cvi exch 40000 add exch 50000 add exch ", 50000, 40000
    constants = [(k * 7919 + 13) % 65521 for k in range(steps)]
    for k in constants:
        code += f"dup dup mul {k} add 3 -1 roll add 65521 mod "

    def color(px, py):
        a, b = x + px, y + py
        for k in constants:
            a, b = b, (b * b + k + a) % 65521
        return a / 65521, b / 65521, 0.5

    return "{ " + code + "65521 div exch 65521 div exch .5 }", color


def cases():
    deep = nested(12, "1 0 .25", "0 1 .25")
    ramp = lambda x, y: (1 - (x + 0.5) / SIDE, (x + 0.5) / SIDE, 0.25)
    corners = b"".join(bytes((x, y, x)) for y in (0, 255) for x in (0, 255))
    lattice = (
        f"/ShadingType 5 /VerticesPerRow 2 /BitsPerCoordinate 8 /BitsPerComponent 8 /Decode [0 {SIDE} 0 {SIDE} 0 1] "
    )
    triangles = b"".join(
        bytes((0, *v)) for v in ((0, 0, 0), (255, 0, 255), (0, 255, 0), (255, 0, 255), (0, 255, 0), (255, 255, 255))
    )
    free = lattice.replace("Type 5 /VerticesPerRow 2", "Type 4 /BitsPerFlag 8")
    spot = f"/ColorSpace [/Separation /Spot /DeviceRGB {deep}]"
    calls = f"/ShadingType 1 /ColorSpace /DeviceRGB /Domain [0 {SIDE} 0 {SIDE}] "
    rgb = f"/FunctionType 4 /Domain [0 {SIDE} 0 {SIDE}] /Range [0 1 0 1 0 1]"
    yield "axial", f"<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 {SIDE} 0] /Function {deep} >>", [], ramp
    yield "mesh with a function", "4 0 R", [stream(corners, lattice + f"/ColorSpace /DeviceRGB /Function {deep}")], ramp
    yield "free triangles", "4 0 R", [stream(triangles, free + f"/ColorSpace /DeviceRGB /Function {deep}")], ramp
    yield "mesh in a strange space", "4 0 R", [stream(corners, lattice + spot)], ramp
    # Entries that MuPDF repairs. What follows on the page has to be there too.
    yield (
        "short coordinates",
        f"<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 {SIDE}] /Function {deep} >>",
        [],
        ramp,
    )
    yield (
        "seven bits",
        "4 0 R",
        [stream(corners, lattice.replace("Coordinate 8", "Coordinate 7") + f"/ColorSpace /DeviceRGB /Function {deep}")],
        ramp,
    )
    yield "no data", f"<< {lattice} /ColorSpace /DeviceRGB /Function {deep} >>", [], lambda x, y: (1, 1, 1)
    program, color = chain(6)
    yield "whole numbers", f"<< {calls} /Function 4 0 R >>", [stream(program, rgb)], lambda x, y: color(x, SIDE - 1 - y)
    # Not a rule of the format, but what MuPDF makes of broken programs.
    for name, code in (
        ("too few numbers", "{ pop pop pop .75 .25 .5 }"),
        ("no such number", f"{{ 9 index pop {SIDE} div exch {SIDE} div exch .5 }}"),
        ("no such copies", f"{{ {SIDE} div exch {SIDE} div exch 50 copy .5 }}"),
    ):
        yield name, f"<< {calls} /Function 4 0 R >>", [stream(code, rgb)], None


def from_library(binary, path):
    run = subprocess.run([Path(binary).resolve(), path, "32", path.with_name("out"), "1"], capture_output=True, check=True)
    return json.loads(run.stdout.splitlines()[-1]).get("mupdf", False)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        done = 0
        for name, shading, extra, color in cases():
            for pattern in (False, True):
                resources = f"/Shading << /S {shading} >>"
                code = "/S sh"
                if pattern:
                    resources = f"/Pattern << /P << /PatternType 2 /Shading {shading} >> >>"
                    code = f"/Pattern cs /P scn 0 0 {SIDE} {SIDE} re f"
                pdf = document(code + " 0 1 0 rg 0 0 1 1 re f", extra, resources, size=(SIDE, SIDE))
                out = render(Path(work), sys.argv[1], pdf, SIDE)
                assert out, (name, pattern)
                corner = 3 * SIDE * (SIDE - 1)
                assert tuple(out[2][corner : corner + 3]) == (0, 255, 0), (name, pattern, "the next mark is lost")
                if color:
                    want = [255 * v for y in range(SIDE) for x in range(SIDE) for v in color(x, y)]
                    want[corner : corner + 3] = 0, 255, 0
                    worst = max(abs(a - b) for a, b in zip(out[2], want))
                    assert worst < 2, (name, pattern, worst)
                else:
                    assert len(set(out[2])) > 1, (name, pattern, "one colour")
                done += 1
        path = Path(work) / "case.pdf"
        assert from_library(sys.argv[1], path)
        # A picture in JPEG 2000 on such a page that has many more samples than are seen
        size = "/Subtype /Image /Width 4200 /Height 4200 /BitsPerComponent 8 /ColorSpace /DeviceRGB /Filter /JPXDecode"
        picture = stream(flat(4200, (), 16, parts=3, halvings=5), f"/Type /XObject {size}", False)
        shading = f"<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 {SIDE} 0] /Function {nested(12, '1 0 0', '0 1 0')} >>"
        resources = f"/Shading << /S {shading} >> /XObject << /I 4 0 R >>"
        out = render(Path(work), sys.argv[1], document("/S sh q 16 0 0 16 8 8 cm /I Do Q", [picture], resources, (SIDE, SIDE)), SIDE)
        at = 3 * (SIDE * SIDE // 2 + SIDE // 2)
        assert tuple(out[2][at : at + 3]) == (128, 128, 128), out[2][at : at + 3]
        assert from_library(sys.argv[1], path)
        # A note without a picture that is much longer than its box: letters beyond it cost nothing
        note = "/Type /Annot /Subtype /FreeText /Rect [10 10 90 90] /DA (/Helv 12 Tf 0 0 1 rg) /Contents"
        seen = []
        for words in (200, 200000):
            pdf = document("", [f"<< {note} ({'word ' * words}) >>"], options="/Annots [4 0 R]")
            seen.append(render(Path(work), sys.argv[1], pdf, SIDE))
        assert seen[0] == seen[1] and len(set(seen[0][2])) > 3
        before = getrusage(RUSAGE_CHILDREN).ru_utime
        assert from_library(sys.argv[1], path)
        assert getrusage(RUSAGE_CHILDREN).ru_utime - before < 5
        path.write_bytes(document("0 0 5 5 re f"))
        assert not from_library(sys.argv[1], path)
    print(done, "shadings that nobody but MuPDF or an interpreter can evaluate have their colours")
