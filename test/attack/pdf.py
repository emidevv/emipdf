"""Small PDF writer shared by the make_NAME.py scripts of this folder."""

import os
import sys
import zlib


def stream(data, extra=b"", pack=False):
    if pack:
        data = zlib.compress(data, 9)
        extra = b"/Filter /FlateDecode " + extra
    return b"<< %s/Length %d >>\nstream\n%s\nendstream" % (extra + b" " if extra else b"", len(data), data)


def page(content=b"", resources=b"", extra=b"", side=500, pack=False):
    """Objects 1 to 4: catalog, page tree, page and its contents. Further objects start at 5."""
    return {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        3: b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] /Resources << %s >> /Contents 4 0 R %s >>"
        % (side, side, resources, extra),
        4: stream(content, pack=pack),
    }


def assemble(objects, root=1, trailer=b""):
    """A file with a classic cross-reference table."""
    out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    size = max(objects) + 1
    at = {}
    for n in sorted(objects):
        at[n] = len(out)
        out += b"%d 0 obj\n%s\nendobj\n" % (n, objects[n])
    xref = len(out)
    out += b"xref\n0 %d\n" % size
    for n in range(size):
        out += b"%010d %05d %s \n" % (at.get(n, 0), 0 if n in at else 65535, b"n" if n in at else b"f")
    out += b"trailer\n<< /Size %d /Root %d 0 R %s >>\nstartxref\n%d\n%%%%EOF\n" % (size, root, trailer, xref)
    return bytes(out)


def assemble_packed(objects, packed, root=1):
    """A file with a cross-reference stream; the objects of `packed` ({number: text}) lie in one object stream."""
    out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    objects = dict(objects)
    host = max(max(objects), max(packed)) + 1
    head, body = [], bytearray()
    for n in sorted(packed):
        head.append(b"%d %d " % (n, len(body)))
        body += packed[n] + b"\n"
    head = b"".join(head)
    objects[host] = stream(bytes(head + body), b"/Type /ObjStm /N %d /First %d" % (len(packed), len(head)), pack=True)
    at = {}
    for n in sorted(objects):
        at[n] = len(out)
        out += b"%d 0 obj\n%s\nendobj\n" % (n, objects[n])
    size = host + 2
    rows = {n: (1, at[n], 0) for n in at}
    rows.update({n: (2, host, i) for i, n in enumerate(sorted(packed))})
    rows[host + 1] = (1, len(out), 0)
    table = b"".join(
        b"%c%s%s" % (t, a.to_bytes(4, "big"), b.to_bytes(3, "big"))
        for t, a, b in (rows.get(n, (0, 0, 0)) for n in range(size))
    )
    xref = len(out)
    out += b"%d 0 obj\n%s\nendobj\n" % (
        host + 1,
        stream(table, b"/Type /XRef /W [1 4 3] /Size %d /Root %d 0 R" % (size, root), pack=True),
    )
    out += b"startxref\n%d\n%%%%EOF\n" % xref
    return bytes(out)


def save(data):
    """Write to the path given on the command line, or beside the script."""
    name = os.path.splitext(os.path.basename(sys.argv[0]))[0]
    path = sys.argv[1] if len(sys.argv) > 1 else name.replace("make_", "", 1) + ".pdf"
    with open(path, "wb") as f:
        f.write(data if isinstance(data, bytes) else assemble(data))
