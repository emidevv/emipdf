# SPDX-License-Identifier: AGPL-3.0-or-later
"""Streaming area reduction with an analytically known asymmetric input."""

import sys
import tempfile
import zlib
from pdfwriter import document, render, stream


def fixture(rotate, reflected, reverse, huge=False, interpolate="true"):
    factor = 8192 if huge else 6
    w, h = 8 * factor, 5 * factor
    comp = zlib.compressobj(1)
    payload = bytearray()
    for j in range(5):
        row = b"".join(bytes((8 + 32 * i, 18 + 32 * j, 30 + 8 * i + 16 * j)) * factor for i in range(8))
        # Mix None and Up prediction, including changes of source color.
        payload += comp.compress(b"\0" + row)
        repeated = b"\2" + bytes(3 * w)
        for _ in range(factor - 1):
            payload += comp.compress(repeated)
    payload += comp.flush()
    decode = "1 0 0 1 1 0" if reverse else "0 1 0 1 0 1"
    hint = f"/Interpolate {interpolate}" if interpolate else ""
    desc = (
        f"/Type /XObject /Subtype /Image /ColorSpace /DeviceRGB /Width {w} /Height {h} "
        f"/BitsPerComponent 8 {hint} /Decode [{decode}] /Filter [/FlateDecode] "
        f"/DecodeParms [<< /Predictor 15 /Columns {w} /Colors 3 >>]"
    )
    ctm = "-8 0 0 5 8 0" if reflected else "8 0 0 5 0 0"
    pdf = document(
        ["1 0 6 5 re W n q ", f"{ctm} cm /I Do Q"],
        [stream(payload, desc, False)],
        "/XObject << /I 4 0 R >>",
        (8, 5),
        rotate,
    )
    expected = []
    for j in range(5):
        row = []
        for x in range(8):
            i = 7 - x if reflected else x
            r, g, b = 8 + 32 * i, 18 + 32 * j, 30 + 8 * i + 16 * j
            if reverse:
                r, b = 255 - r, 255 - b
            row.append(bytes((r, g, b)) if 1 <= x < 7 else b"\xff" * 3)
        expected.append(row)
    for _ in range(rotate // 90):
        expected = list(zip(*expected[::-1]))
    return pdf, (len(expected[0]), len(expected), b"".join(b"".join(row) for row in expected))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        for i in range(16):
            for hint in ("true", "false", None):
                data, answer = fixture(90 * (i % 4), bool(i & 4), bool(i & 8), interpolate=hint)
                assert render(work, sys.argv[1], data, 8) == answer, (i, hint)
        print("48 RGB reductions with both interpolation hints and no hint passed", flush=True)
        desc = (
            "/Type /XObject /Subtype /Image /ColorSpace /DeviceGray /Width 8 /Height 8 "
            "/BitsPerComponent 1 /Filter /JBIG2Decode"
        )
        # A standalone JBIG2 file is invalid inside PDF. Recovery must
        # preserve the painted backdrop, including near the image edge.
        bad = stream(bytes.fromhex("974A42320D0A1A0A 03 00000001 33 00 00 00000000"), desc, False)
        data = document("0 1 0 rg 0 0 8 8 re f 8 0 0 8 0 0 cm /I Do", [bad], "/XObject << /I 4 0 R >>", size=(8, 8))
        assert render(work, sys.argv[1], data, 8) == (8, 8, bytes([0, 255, 0]) * 64)
        print("Invalid JBIG2 file organization preserved the backdrop")
        if "--huge" in sys.argv:
            for hint in ("true", "false", None):
                data, answer = fixture(270, True, False, True, interpolate=hint)
                assert render(work, sys.argv[1], data, 8, 90) == answer
                print("2,684,354,560-pixel identity Decode passed, interpolation", hint)
