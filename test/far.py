#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Files of 2 to 5 GB, whose objects lie before and behind 2^31 and 2^32 bytes.

Run it with the full engine: MuPDF draws the second page. The files are almost
nothing but holes and take no room on the disk.
"""

from pathlib import Path
import json
import subprocess
import sys
import tempfile
from pdfwriter import stream
from refused import nested

GB = 1 << 30
PLACES = [15, 2 * GB - 100, 2 * GB + 9, 4 * GB - 100, 4 * GB + 9]


def objects():
    picture = bytes(range(192))
    size = "/Subtype /Image /Width 8 /Height 8 /BitsPerComponent 8 /ColorSpace"
    page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 32 32] /Resources 9 0 R /Contents %d 0 R >>"
    shading = f"/ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 32 0] /Function {nested(12, '1 0 0', '0 0 1')}"
    return [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Count 2 /Kids [3 0 R 4 0 R] >>",
        page % 5,
        page % 6,
        stream("q 30 0 0 14 1 17 cm /A Do Q q 30 0 0 14 1 1 cm /B Do Q"),
        stream("/S sh q 30 0 0 14 1 1 cm /A Do Q"),
        stream(picture, f"{size} /DeviceRGB"),
        stream(picture[::-1], f"{size} /DeviceRGB /SMask 10 0 R"),
        f"<< /XObject << /A 7 0 R /B 8 0 R >> /Shading << /S << {shading} >> >> >>",
        stream(picture[:64], f"{size} /DeviceGray"),
    ]


def write(path, length, order, table):
    """The objects in this order, spread over the places in front of the end of the file."""
    places = [p for p in PLACES if p < length - 9999] + [length - 9999]
    records = objects()
    offsets = {}
    with path.open("wb") as f:
        f.write(b"%PDF-1.7\n")
        for i, number in enumerate(order):
            f.seek(max(f.tell(), places[i * len(places) // len(order)]))
            offsets[number] = f.tell()
            body = records[number - 1]
            f.write(b"%d 0 obj\n" % number + (body.encode() if isinstance(body, str) else body) + b"\nendobj\n")
        start = f.tell()
        last = len(records) + 1
        if table:
            f.write(b"xref\n0 %d\n0000000000 65535 f \n" % last)
            f.write(b"".join(b"%010d 00000 n \n" % offsets[i] for i in range(1, last)))
            f.write(b"trailer << /Size %d /Root 1 0 R >>\n" % last)
        else:
            offsets[last] = start
            rows = bytes(6) + b"".join(b"\1" + offsets[i].to_bytes(5, "big") for i in range(1, last + 1))
            f.write(b"%d 0 obj\n" % last)
            f.write(stream(rows, f"/Type /XRef /Size {last + 1} /W [1 5 0] /Root 1 0 R") + b"\nendobj\n")
        f.write(b"startxref\n%d\n%%%%EOF\n" % start)


def pictures(work, binary):
    r = subprocess.run([binary, work / "far.pdf", "64", work / "far", "1", "2"], capture_output=True, timeout=60)
    assert r.returncode == 0, r.returncode
    lines = [json.loads(line) for line in r.stdout.splitlines()]
    assert not any("error" in line for line in lines), lines
    out = []
    for page in (1, 2):
        image = work / f"far_p{page}.ppm"
        out.append(image.read_bytes())
        image.unlink()
    return out


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve()
    up = list(range(1, 11))
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        write(work / "far.pdf", 20000, up, True)
        want = pictures(work, binary)
        assert all(len(set(v[-9999:])) > 50 for v in want)
        done = 0
        for length in (2 * GB - 1, 2 * GB + 77777, 4 * GB + 77777, 5 * GB):
            for order in (up, up[::-1], [7, 1, 9, 5, 3, 10, 2, 6, 8, 4]):
                for table in (True, False):
                    write(work / "far.pdf", length, order, table)
                    assert pictures(work, binary) == want, (length, order, table)
                    done += 1
    print(done, "files of 2 to 5 GB have the pictures of a small one")
