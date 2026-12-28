"""A table of 134 million rows that all lead to the same object, in a file of 400 KB, and nodes without a right count.

To find the page every row was looked at as if an object of its own could be there.
"""

import zlib

from pdf import save

ROWS, STEP = 1 << 27, 1 << 18
NODE = b"<< /Type /Pages /Count %d /MediaBox [0 0 100 100] /Kids [%d 0 R %d 0 R] >>"
PAGE = b"<< /Type /Page /Contents 6 0 R >>"
OBJECTS = {
    1: b"<< /Type /Catalog /Pages 2 0 R >>",
    2: NODE % (7, 3, 5),
    3: NODE % (0, 4, 5),
    4: PAGE,
    5: PAGE,
    6: b"<< /Length 16 >>\nstream\n0 0 50 100 re f \nendstream",
}


def document():
    out, places = bytearray(b"%PDF-1.7\n"), {}
    for n, text in OBJECTS.items():
        places[n] = len(out)
        out += b"%d 0 obj\n%s\nendobj\n" % (n, text)
    rows = b"".join(b"\1" + places.get(n, places[1]).to_bytes(2, "big") for n in range(STEP))
    packer, same = zlib.compressobj(9), rows[-3:] * STEP
    table = packer.compress(rows) + b"".join(packer.compress(same) for _ in range(ROWS // STEP - 1)) + packer.flush()
    start, keys = len(out), b"/Type /XRef /W [1 2 0] /Root 1 0 R /Filter /FlateDecode"
    out += b"9 0 obj\n<< %s /Size %d /Length %d >>\nstream\n%s\nendstream\nendobj\n" % (keys, ROWS, len(table), table)
    return bytes(out + b"startxref\n%d\n%%%%EOF\n" % start)


if __name__ == "__main__":
    save(document())
