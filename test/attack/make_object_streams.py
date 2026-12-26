"""80 object streams, each with one small object that is needed and 60 MB of blanks behind it.

For the last object of a stream all of it was unpacked: 4.8 GB of blanks from a file of 5 MB.
"""

import struct
import zlib

from pdf import page, save, stream

COUNT, SIZE = 80, 60 << 20
BLANKS = b" " * SIZE


def packed(end):
    packer = zlib.compressobj(9, zlib.DEFLATED, -15)
    return packer.compress(BLANKS) + packer.flush(end)


# The blanks are packed once for all, with or without an end.
LAST, MIDDLE = packed(zlib.Z_FINISH), packed(zlib.Z_FULL_FLUSH)


def padded(front, back=b""):
    """zlib stream of front, the blanks and back"""

    def stored(end, data):
        return struct.pack("<BHH", end, len(data), len(data) ^ 0xFFFF) + data

    total = zlib.adler32(back, zlib.adler32(BLANKS, zlib.adler32(front)))
    return b"\x78\x01" + stored(0, front) + (MIDDLE + stored(1, back) if back else LAST) + struct.pack(">I", total)


def document(make, count):
    """make(number) gives the front and the back of the stream, its count and the index of the object"""
    objects = page(b"\n".join(b"/G%d gs 0 0 9 9 re f" % k for k in range(count)), b"/ExtGState 6 0 R", pack=True)
    objects[6] = b"<< " + b" ".join(b"/G%d %d 0 R" % (k, 1000 + k) for k in range(count)) + b" >>"
    rows = {}
    for k in range(count):
        head, body, back, n, index = make(1000 + k)
        data = padded(head + body, back)
        objects[2000 + k] = (
            (
                b"<< /Type /ObjStm /N %d /First %d /Filter /FlateDecode /Length %d >>\nstream\n"
                % (n, len(head), len(data))
            )
            + data
            + b"\nendstream"
        )
        rows[1000 + k] = (2, 2000 + k, index)
    out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    for n in sorted(objects):
        rows[n] = (1, len(out), 0)
        out += b"%d 0 obj\n%s\nendobj\n" % (n, objects[n])
    top = max(objects) + 1
    rows[top] = (1, len(out), 0)
    table = b"".join(
        b"%c%s%s" % (a, b.to_bytes(4, "big"), c.to_bytes(3, "big"))
        for a, b, c in (rows.get(n, (0, 0, 0)) for n in range(top + 1))
    )
    out += b"%d 0 obj\n%s\nendobj\nstartxref\n%d\n%%%%EOF\n" % (
        top,
        stream(table, b"/Type /XRef /W [1 4 3] /Size %d /Root 1 0 R" % (top + 1), pack=True),
        len(out),
    )
    return bytes(out)


if __name__ == "__main__":
    save(document(lambda n: (b"%d 0 " % n, b"<< /ca .5 >>\n", b"", 1, 0), COUNT))
