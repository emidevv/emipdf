# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small, deterministic PDF writer for independent regression fixtures."""

from pathlib import Path
import json
import subprocess
import zlib


def stream(data, fields="", compress=True, trailing=b""):
    if isinstance(data, str):
        data = data.encode("ascii")
    if compress:
        fields += " /Filter /FlateDecode"
        data = zlib.compress(data) + trailing
    return f"<< {fields} /Length {len(data)} >>\nstream\n".encode("ascii") + data + b"\nendstream"


def document(
    contents, extra=(), resources="", size=(96, 80), rotate=0, options="", catalog="", pack=stream
):
    """Object numbers 4 through 3+len(extra) are available to callers."""
    records = [f"<< /Type /Catalog /Pages 2 0 R {catalog}>>", "<< /Type /Pages /Count 1 /Kids [3 0 R] >>", None, *extra]
    if isinstance(contents, (str, bytes)):
        contents = [contents]
    refs = []
    for code in contents:
        refs.append(f"{len(records) + 1} 0 R")
        records.append(pack(code))
    records[2] = (
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {size[0]} {size[1]}] "
        f"/Rotate {rotate} /Resources << {resources} >> {options} "
        f"/Contents [{' '.join(refs)}] >>"
    )
    pdf = bytearray(b"%PDF-1.7\n%\x91\x92\x93\x94\n")
    offsets = []
    for i, record in enumerate(records, 1):
        offsets.append(len(pdf))
        pdf += f"{i} 0 obj\n".encode()
        pdf += record.encode("ascii") if isinstance(record, str) else record
        pdf += b"\nendobj\n"
    start = len(pdf)
    count = len(records) + 1
    pdf += f"xref\n0 {count}\n0000000000 65535 f \n".encode()
    for pos in offsets:
        pdf += f"{pos:010d} 00000 n \n".encode()
    pdf += f"trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    return pdf


def render(directory, binary, pdf, side, timeout=30):
    """Return (width,height,bytes) or None for a clean refusal."""
    path = Path(directory) / "case.pdf"
    prefix = Path(directory) / "out"
    image = prefix.with_name("out_p1.ppm")
    image.unlink(missing_ok=True)
    path.write_bytes(pdf)
    r = subprocess.run(
        [Path(binary).resolve(), path, str(side), prefix, "1"], capture_output=True, timeout=timeout, check=True
    )
    lines = [json.loads(v) for v in r.stdout.splitlines()]
    if "error" in lines[-1]:
        return None
    magic, dims, maxval, rgb = image.read_bytes().split(b"\n", 3)
    w, h = map(int, dims.split())
    assert magic == b"P6" and maxval == b"255" and w * h * 3 == len(rgb)
    return w, h, rgb
