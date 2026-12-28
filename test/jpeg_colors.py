# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether the colours of a JPEG are luminance and differences: the mark of Adobe says so, then /ColorTransform, then JFIF
and the names of the components."""

import itertools
import sys
import tempfile
from pdfwriter import document, jpeg, render, stream

SAMPLE = 120, 90, 180, 60


def answer(n, mark, given, names, jfif):
    """The first three numbers after decoding."""
    y, u, v = SAMPLE[0], SAMPLE[1] - 128, SAMPLE[2] - 128
    if not (mark if mark is not None else given if given is not None else n == 3 and (jfif or not names)):
        return SAMPLE[:3]
    color = y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u
    return color if n == 3 else [255 - c for c in color]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        for n, marks, names in (3, (None, 0, 1), None), (3, (None, 0, 1), b"RGB"), (4, (None, 0, 2), None):
            space = "/DeviceRGB" if n == 3 else "[/DeviceN [/A /B /C /D] /DeviceRGB 5 0 R]"
            for mark, given, jfif in itertools.product(marks, (None, 0, 1), (False, True)):
                fields = f"/Type /XObject /Subtype /Image /Width 8 /Height 8 /BitsPerComponent 8 /ColorSpace {space}"
                fields += " /Filter /DCTDecode"
                if given is not None:
                    fields += f" /DecodeParms << /ColorTransform {given} >>"
                parts = [
                    stream(jpeg([SAMPLE[:n]], 1, mark, names, jfif), fields, False),
                    stream("{ pop }", "/FunctionType 4 /Domain [0 1 0 1 0 1 0 1] /Range [0 1 0 1 0 1]"),
                ]
                pdf = document("40 0 0 40 0 0 cm /I Do", parts, "/XObject << /I 4 0 R >>", (40, 40))
                out = render(work, sys.argv[1], pdf, 40)
                want = [min(255, max(0, c)) for c in answer(n, mark, given, names, jfif)]
                middle = out and out[2][3 * (20 * 40 + 20) :][:3]
                case = n, mark, given, names, jfif
                assert out and max(abs(a - b) for a, b in zip(middle, want)) < 2, (case, middle and list(middle), want)
        print("JPEG colours with every mark and /ColorTransform passed", flush=True)
