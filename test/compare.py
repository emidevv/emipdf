#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Draw PDFs with and without the fast paths and compare the pictures.

    make && make build/slow && make build/native
    python3 test/compare.py --native build/native file.pdf ...

Every page is drawn by the normal build and by build/slow, in which all fast
paths with a switch are off. The output gives the largest and the mean
difference over all colour values, in levels of 0 to 255, and both page times
of a single run. A page that MuPDF draws in both builds says nothing about the
fast paths. With --native such pages are marked. The exit code is 1 if a page
differs by more than two levels or if only one of the builds has drawn it.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def draw(binary, file, side, page):
    """Return (picture or None, seconds or None, pages in the file, error)."""
    with tempfile.TemporaryDirectory() as work:
        run = subprocess.run([binary, file, str(side), f"{work}/out", str(page)], capture_output=True, text=True)
        picture = Path(work, f"out_p{page}.ppm")
        steps = [json.loads(v) for v in run.stdout.splitlines()]
        last = steps[-1] if steps else {}
        error = last.get("error") or (f"exit code {run.returncode}" if run.returncode else "")
        data = None if error or not picture.exists() else picture.read_bytes()
        return data, last.get("s"), max((v.get("paginas", 0) for v in steps), default=0), error


def difference(a, b):
    """Return the largest and the mean difference of two pictures of one size."""
    (*head, x), (*other, y) = a.split(b"\n", 3), b.split(b"\n", 3)
    if head != other or len(x) != len(y):
        return None
    if x == y:
        return 0, 0.0
    gaps = [abs(u - v) for u, v in zip(x, y)]
    return max(gaps), sum(gaps) / len(gaps)


def slower(a, b):
    if a == b:
        return "same time"
    name, ratio = ("slow", b / a if a else 0) if b > a else ("normal", a / b if b else 0)
    return f"{name} build slower" + (f", {ratio:.1f} times" if ratio else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path, metavar="file.pdf")
    parser.add_argument("--size", type=int, default=1000, help="long side in pixels (default 1000)")
    parser.add_argument("--pages", type=int, nargs="+", help="page numbers instead of all")
    parser.add_argument("--normal", type=Path, default=ROOT / "emipdf")
    parser.add_argument("--slow", type=Path, default=ROOT / "build/slow")
    parser.add_argument("--native", type=Path, help="a build without MuPDF as fallback")
    opts = parser.parse_args()
    normal, slow = opts.normal.resolve(), opts.slow.resolve()
    for binary in filter(None, (normal, slow, opts.native)):
        if not binary.exists():
            parser.error(f"{binary} is missing, build it first")
    good = True
    for file in opts.files:
        if not file.exists():
            parser.error(f"{file} is missing")
        pages = opts.pages or [1]
        for page in pages:
            a, s, count, error = draw(normal, file, opts.size, page)
            b, t, _, trouble = draw(slow, file, opts.size, page)
            if not opts.pages and page == 1:
                pages.extend(range(2, count + 1))
            label = f"{file.name} page {page}:"
            if a is None and b is None:
                print(label, f"not drawn by either build ({error})", flush=True)
                continue
            if a is None or b is None:
                print(label, f"only one build has drawn it ({error or trouble})", flush=True)
                good = False
                continue
            gap = difference(a, b)
            if gap is None:
                print(label, "the pictures differ in size", flush=True)
                good = False
                continue
            note = ""
            if opts.native and draw(opts.native.resolve(), file, opts.size, page)[0] is None:
                note = " (drawn by MuPDF)"
            print(
                label,
                f"largest {gap[0]}, mean {gap[1]:.5f}, normal {s:.4f} s, slow {t:.4f} s, {slower(s, t)}{note}",
                flush=True,
            )
            good = good and gap[0] <= 2
    return not good


if __name__ == "__main__":
    sys.exit(main())
