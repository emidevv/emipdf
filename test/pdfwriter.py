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


def jpeg(blocks, across, mark=None, names=None, jfif=False):
    """A JPEG of flat blocks of 8 by 8 pixels, so many across, each with a level for every component.
    mark: what the segment of Adobe says about the colours. names: of the components."""
    parts = names or range(1, 1 + len(blocks[0]))
    bits, before = "", [128] * len(parts)
    for block in blocks:
        for v, b in zip(block, before):
            n = abs(v - b).bit_length()
            bits += f"{n:04b}" + (f"{v - b if v > b else v - b + (1 << n) - 1:0{n}b}" if n else "") + "0"
        before = block
    bits += "1" * (-len(bits) % 8)
    data = int(bits, 2).to_bytes(len(bits) // 8, "big").replace(b"\xff", b"\xff\0")
    height, width = 8 * len(blocks) // across, 8 * across
    segments = [
        (0xDB, bytes([0, *[8] * 64])),
        (0xC0, bytes([8, *divmod(height, 256), *divmod(width, 256), len(parts), *(v for i in parts for v in (i, 17, 0))])),
        (0xC4, bytes([0, 0, 0, 0, 12, *[0] * 12, *range(12)])),
        (0xC4, bytes([16, 1, *[0] * 16])),
        (0xDA, bytes([len(parts), *(v for i in parts for v in (i, 0)), 0, 63, 0])),
    ]
    if mark is not None:
        segments.insert(0, (0xEE, b"Adobe\0\x64\0\0\0\0" + bytes([mark])))
    if jfif:
        segments.insert(0, (0xE0, b"JFIF\0\1\1\0\0\1\0\1\0\0"))
    head = b"".join(bytes([255, kind, *divmod(2 + len(v), 256)]) + v for kind, v in segments)
    return b"\xff\xd8" + head + data + b"\xff\xd9"


def document(
    contents,
    extra=(),
    resources="",
    size=(96, 80),
    rotate=0,
    options="",
    catalog="",
    pack=stream,
    box=None,
    times=1,
    more=(),
):
    """Object numbers 4 through 3+len(extra) are available to callers. The page names its contents so many times.
    more: what further pages draw."""
    records = [f"<< /Type /Catalog /Pages 2 0 R {catalog}>>", None, None, *extra]

    def page(contents):
        refs = []
        for code in [contents] if isinstance(contents, (str, bytes)) else contents:
            records.append(pack(code))
            refs.append(f"{len(records)} 0 R")
        return (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [{' '.join(map(str, box or (0, 0, *size)))}] "
            f"/Rotate {rotate} /Resources << {resources} >> {options} "
            f"/Contents [{' '.join(refs * times)}] >>"
        )

    records[2], kids = page(contents), "3 0 R"
    for contents in more:
        records.append(page(contents))
        kids += f" {len(records)} 0 R"
    records[1] = f"<< /Type /Pages /Count {1 + len(more)} /Kids [{kids}] >>"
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


def render(directory, binary, pdf, side, timeout=30, hole=(0, 0)):
    """Return (width,height,bytes) or None for a clean refusal. Zeros at a place, so many, take no room on the disk."""
    path = Path(directory) / "case.pdf"
    prefix = Path(directory) / "out"
    image = prefix.with_name("out_p1.ppm")
    image.unlink(missing_ok=True)
    with path.open("wb") as f:
        f.write(pdf[: hole[0]])
        f.seek(hole[1], 1)
        f.write(pdf[hole[0] :])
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
