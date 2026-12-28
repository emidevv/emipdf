#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Distinct forms with an escaped name each; small pictures, each with a soft mask of its own, or all in one row
within a clip; and a very long form that is drawn again and again, of which little can be seen."""

import sys
import tempfile
import time
from pathlib import Path
from pdfwriter import document, render, stream


def forms(n):
    streams = [
        stream(
            f"{i % 100} {i // 100} 1 1 re f",
            f"/Type /XObject /Subtype /Form /BBox [0 0 100 {n // 100}] /Resources << >>",
            compress=False,
        )
        for i in range(n)
    ]
    resources = "/XObject << " + " ".join(f"/#46{i} {4 + i} 0 R" for i in range(n)) + " >>"
    # Also exercise two small subdictionaries following the large one.
    resources += " /ColorSpace << /K /DeviceRGB >> /ExtGState << /O << /ca 1 >> >>"
    ops = "\n".join(f"/O gs /K cs 0 0 0 sc /F{i} Do" for i in range(n))
    return document(ops, streams, resources, size=(100, n // 100)), bytes(3 * n)


def pictures(n):
    kind = "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace"
    colors = [bytes((i % 251, i // 251, 99)) for i in range(n)]
    extra = []
    for i, color in enumerate(colors):
        extra.append(stream(color, f"{kind} /DeviceRGB /SMask {5 + 2 * i} 0 R", False))
        extra.append(stream(b"\xff", f"{kind} /DeviceGray", False))
    resources = "/XObject << " + " ".join(f"/I{i} {4 + 2 * i} 0 R" for i in range(n)) + " >>"
    ops = "\n".join(f"q 1 0 0 1 {i % 100} {(n - 1 - i) // 100} cm /I{i} Do Q" for i in range(n))
    return document(ops, extra, resources, size=(100, n // 100)), b"".join(colors)


def row(n):
    speck = stream(b"\0\0\xff", "/Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceRGB")
    line = "/I Do 1 0 0 1 4 0 cm\n" * 99 + "/I Do 1 0 0 1 -396 -4 cm\n"
    ops = f"10 0 80 {n // 100} re W n .25 0 0 .25 .25 {n // 100 - 0.75} cm " + line * (n // 100)
    answer = (b"\xff" * 30 + b"\0\0\xff" * 80 + b"\xff" * 30) * (n // 100)
    return document(ops, [speck], "/XObject << /I 4 0 R >>", size=(100, n // 100)), answer


def one_form(n):
    idle = "q 1 0 0 1 0 0 cm Q\n" * (1 << 19)
    unseen = "".join(f"{200 + i % 97} {300 + i % 89} {3 + i % 5} 4 re f\n" for i in range(1 << 19))
    marks = "0 0 100 100 re f 1 0 0 rg 0 0 50 100 re f\n", idle, unseen, "0 0 1 rg 50 0 50 100 re f"
    shape = stream("".join(marks), "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << >>", False)
    ops = "\n".join(f"q .02 0 0 .02 {2 * (i % 50)} {2 * (i // 50)} cm /F Do Q" for i in range(n // 4))
    answer = b"\xff\0\0\0\0\xff" * (n // 2)
    return document(ops, [shape], "/XObject << /F 4 0 R >>", size=(100, n // 100)), answer


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        for n in map(int, sys.argv[2:]):
            assert n % 100 == 0
            for fixture in forms, pictures, row, one_form:
                pdf, answer = fixture(n)
                start = time.monotonic()
                out = render(Path(d), sys.argv[1], pdf, max(100, n // 100), 90)
                elapsed = time.monotonic() - start
                assert out and out[2] == answer, fixture.__name__
                print(n, fixture.__name__, round(elapsed, 4), flush=True)
