#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Each resource has a distinct form and one escaped name."""

import sys
import tempfile
import time
from pathlib import Path
from pdfwriter import document, render, stream


def fixture(n):
    assert n % 100 == 0
    forms = [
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
    return document(ops, forms, resources, size=(100, n // 100))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        for n in map(int, sys.argv[2:]):
            pdf = fixture(n)
            start = time.monotonic()
            out = render(Path(d), sys.argv[1], pdf, max(100, n // 100), 90)
            elapsed = time.monotonic() - start
            assert out and out[2] == bytes(3 * n)
            print(n, round(elapsed, 4), flush=True)
