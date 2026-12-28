#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build small mixed-revision PDFs in memory. Run with build/native."""

import sys
import tempfile
from pdfwriter import document, render, stream


RED = bytes((255, 0, 0)) * 16**2
BLUE = bytes((0, 0, 255)) * 16**2
BASE = document("1 0 0 rg 0 0 16 16 re f", size=(16, 16))
INK = stream("0 0 1 rg 0 0 16 16 re f")
PAGE = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 16 16] /Contents 6 0 R >>"


def anchor(pdf):
    return int(pdf.rsplit(b"startxref\n", 1)[1].split()[0])


def finish(pdf, target):
    return pdf + f"startxref\n{target}\n%%EOF\n".encode()


def add(pdf, obj, body, gen=0):
    return pdf + f"{obj} {gen} obj\n".encode() + body + b"\nendobj\n"


def table(pdf, rows, prev, extra=""):
    text = "xref\n"
    for obj, (kind, offset, gen) in sorted(rows.items()):
        text += f"{obj} 1\n{offset:010d} {gen:05d} {'n' if kind else 'f'} \n"
    size = max(max(rows) + 1, int(pdf.rsplit(b"/Size ", 1)[1].split()[0]))
    text += f"trailer << /Size {size} /Prev {prev} {extra} >>\n"
    return finish(pdf + text.encode(), len(pdf))


def xstream(pdf, rows, prev=None, widths=(1, 4, 2), complete=False):
    rows = dict(rows)
    rows[7] = (1, len(pdf), 0)
    if complete:
        rows = {i: rows.get(i, (0, 0, 65535)) for i in range(8)}
    fields = f"/Type /XRef /Size {max(rows) + 1} /W [" + " ".join(map(str, widths)) + "]"
    if not complete:
        fields += " /Index [" + " ".join(f"{i} 1" for i in sorted(rows)) + "]"
    if prev is not None:
        fields += f" /Prev {prev}"
    else:
        fields += " /Root 1 0 R"
    data = b"".join(v.to_bytes(w, "big") for i in sorted(rows) for v, w in zip(rows[i], widths) if w)
    return add(pdf, 7, stream(data, fields))


def forward():
    # A first-page table before the objects points forward to the main
    # table. Keep the two sets of entries disjoint, as in a web layout.
    head = b"%PDF-1.7\nxref\n4 1\n!!!!!!!!!! 00000 n \ntrailer << /Size 5 /Root 1 0 R /Prev @@@@@@@@@@ >>\n"
    data = head + b"startxref\n0\n%%EOF\n"
    shift = len(data) - BASE.index(b"1 0 obj")
    offsets = [BASE.index(f"{i} 0 obj".encode()) + shift for i in range(1, 5)]
    data += BASE[BASE.index(b"1 0 obj") : anchor(BASE)]
    main = len(data)
    data = data.replace(b"!!!!!!!!!!", f"{offsets[3]:010d}".encode())
    data = data.replace(b"@@@@@@@@@@", f"{main:010d}".encode())
    rows = "".join(f"{pos:010d} 00000 n \n" for pos in offsets[:3])
    return finish(
        data + b"xref\n0 4\n0000000000 65535 f \n" + rows.encode() + b"trailer << /Size 4 >>\n", head.index(b"xref")
    )


def fixtures():
    old = anchor(BASE)
    rows = {i: (1, BASE.index(f"{i} 0 obj".encode()), 0) for i in range(1, 5)}
    body = BASE[:old]
    packed = finish(xstream(body, rows, complete=True), len(body))
    yield "forward", forward(), RED
    yield "complete", packed, RED
    for initial in (BASE, packed):
        prev = anchor(initial)
        updated = add(initial, 4, INK)
        entry = {4: (1, len(initial), 0)}
        yield "table over either", table(updated, entry, prev), BLUE
        for w in ((1, 4, 2), (0, 3, 0), (2, 8, 4)):
            yield "stream over either", finish(xstream(updated, entry, prev, w), len(updated)), BLUE
        free = {3: (0, 0, 1)}
        erased = table(initial, free, prev)
        yield "free in table", erased, None
        yield "free in stream", finish(xstream(initial, free, prev), len(initial)), None
        # A reference to the old generation must not read the new page.
        newer = add(erased, 3, PAGE, 1)
        content = add(newer, 6, INK)
        entries = {3: (1, len(erased), 1), 6: (1, len(newer), 0)}
        yield "stale generation", table(content, entries, anchor(erased)), None
        tree = b"<< /Type /Pages /Count 1 /Kids [3 1 R] >>"
        live = add(content, 2, tree)
        entries[2] = (1, len(content), 0)
        yield "new generation", table(live, entries, anchor(erased)), BLUE

    # Page 3 lives in object stream 5, discoverable only via the hybrid
    # supplement. A subsequent deletion must mask even this packed page.
    objstm = stream(b"3 0 " + PAGE, "/Type /ObjStm /N 1 /First 4")
    objects = add(BASE, 5, objstm)
    content = add(objects, 6, INK)
    extra = xstream(content, {3: (2, 5, 0)})
    parts = {5: (1, len(BASE), 0), 6: (1, len(objects), 0), 7: (1, len(content), 0)}
    hybrid = table(extra, parts, old, f"/XRefStm {len(content)}")
    yield "hybrid", hybrid, BLUE
    yield "newer direct", table(hybrid, {3: rows[3]}, anchor(hybrid)), RED
    yield "newer free", table(hybrid, {3: (0, 0, 1)}, anchor(hybrid)), None
    changed = stream(b"3 0 " + PAGE.replace(b"6 0 R", b"4 0 R"), "/Type /ObjStm /N 1 /First 4 /Extends 5 0 R")
    revision = add(hybrid, 8, changed)
    entries = {3: (2, 8, 0), 8: (1, len(hybrid), 0)}
    yield "extended collection", finish(xstream(revision, entries, anchor(hybrid)), len(revision)), RED

    data = BASE
    for _ in range(128):
        data = table(data, {4: rows[4]}, anchor(data))
    yield "long chain", data, RED
    # A history that cannot be followed: the objects are looked for in the file.
    yield "self link", table(BASE, rows, len(BASE)), RED
    first = table(BASE, rows, "!!!!!!!!!!")
    loop = first.replace(b"!!!!!!!!!!", f"{len(first):010d}".encode())
    yield "two links", table(loop, rows, len(BASE)), RED
    yield "supplement loop", table(BASE, rows, old, f"/XRefStm {len(BASE)}"), RED
    yield "bad offset", table(BASE, rows, 1 << 52), RED
    yield "no such encryption", table(table(BASE, rows, old, "/Encrypt 8 0 R"), rows, len(BASE)), RED
    for _ in range(1024):
        data = table(data, {4: rows[4]}, anchor(data))
    yield "chain limit", data, RED


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        count = 0
        for name, pdf, expected in fixtures():
            result = render(work, sys.argv[1], pdf, 16, 5)
            assert result == (None if expected is None else (16, 16, expected)), name
            count += 1
        print(count, "cross-reference and revision checks passed")
