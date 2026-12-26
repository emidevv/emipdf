#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Clips, groups and soft masks inside each other, with a word that is painted
and is a clip, on a page that goes to the library: such a page is drawn once
more and finer, but may not take many times the memory for it. Then forms and
patterns beyond the depth that the library follows, which need a clean end."""

from pdfwriter import document, render, stream
from pathlib import Path
import os
import subprocess
import sys
import tempfile

SIZE = 400
FACE = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
NOTE = "<< /Type /Annot /Subtype /Text /Rect [360 360 380 380] /Contents (x) >>"  # has no picture
WORD = "0 0 1 rg 1 0 0 RG BT /F 80 Tf 6 Tr 80 200 Td (Word) Tj ET 0 .6 0 rg 0 0 400 260 re f "


def ring(i):
    a, b = 4 + i * 0.04, 396 - i * 0.04
    return f"200 {a:.2f} m {b:.2f} 200 l 200 {b:.2f} l {a:.2f} 200 l h "


def nested(kind, levels):
    """Objects from 4: a font, a note, a mask, then the forms."""
    fonts = "/Font << /F 4 0 R >>"
    state = {
        "clips": "",
        "groups": "/ExtGState << /G << /ca .9999 >> >>",
        "masks": "/ExtGState << /G << /SMask << /S /Luminosity /G 6 0 R >> >> >>",
    }[kind]
    form = f"/Type /XObject /Subtype /Form /BBox [0 0 {SIZE} {SIZE}] "
    extra = [FACE, NOTE, stream(f"1 g {ring(0)} f", form + "/Group << /S /Transparency /CS /DeviceGray >>")]
    if kind == "clips":
        code = "".join(ring(i) + "W n " for i in range(levels)) + WORD
    else:
        code = "/G gs /X Do"
        for i in range(levels):
            extra.append(
                stream(
                    f"{ring(i)} W n " + (code if i < levels - 1 else WORD),
                    form
                    + ("/Group << /S /Transparency /I true >> " if kind == "groups" else "")
                    + f"/Resources << {fonts} {state} /XObject << /X {8 + i} 0 R >> >>",
                )
            )
    return document(code, extra, f"{fonts} {state} /XObject << /X 7 0 R >>", (SIZE, SIZE), options="/Annots [5 0 R]")


def too_deep():
    """300 forms in each other, and patterns that fill with themselves."""
    form = f"/Type /XObject /Subtype /Form /BBox [0 0 {SIZE} {SIZE}] /Group << /S /Transparency >> "
    chain = [stream("/X Do 0 0 9 9 re f", form + f"/Resources << /XObject << /X {5 + i} 0 R >> >>") for i in range(300)]
    yield document("/X Do", [*chain, stream("0 0 9 9 re f", form)], "/XObject << /X 4 0 R >>", (SIZE, SIZE))
    own = "/Font << /F 4 0 R >> /Pattern << /P 5 0 R >>"
    use = "/Pattern cs /Pattern CS /P scn "
    for code in (
        "0 0 20 20 re f",
        "BT /F 40 Tf 5 5 Td (AB) Tj ET",
        "BT /F 40 Tf 5 5 Td (AB) Tj ET 0 0 20 20 re f",
        "q 30 0 0 30 0 0 cm BI /W 8 /H 1 /IM true /F /AHx ID 55> EI Q",
    ):
        tile = "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 50 50] /XStep 50 /YStep 50 "
        yield document(
            use + f"0 0 {SIZE} {SIZE} re f",
            [FACE, stream(use + code, tile + f"/Resources << {own} >>")],
            own,
            (SIZE, SIZE),
        )


def draw(work, binary, pdf):
    path, prefix = Path(work) / "case.pdf", Path(work) / "out"
    image = prefix.with_name("out_p1.ppm")
    image.unlink(missing_ok=True)
    path.write_bytes(pdf)
    with open(os.devnull, "w") as null:
        process = subprocess.Popen([Path(binary).resolve(), path, "800", prefix, "1"], stdout=null, stderr=null)
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
    assert not process.returncode and image.exists()
    return image.read_bytes().split(b"\n", 3)[3], usage.ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1024)


def main(binary):
    with tempfile.TemporaryDirectory() as work:
        first = None
        for kind in ("clips", "groups", "masks"):
            few, _ = draw(work, binary, nested(kind, 2))
            many, peak = draw(work, binary, nested(kind, 40))
            for data in (few, many):
                # Every group rounds the colour once more.
                green = sum(r < 60 and 140 < g < 160 and b < 60 for r, g, b in zip(data[::3], data[1::3], data[2::3]))
                first = first or green
                assert 12000 < green and abs(green - first) < 400, (kind, green, first)
            assert peak < 600, (kind, peak)
        for pdf in too_deep():
            render(work, binary, pdf, 200)
    print("Clips, groups and soft masks in each other passed")


if __name__ == "__main__":
    main(sys.argv[1])
