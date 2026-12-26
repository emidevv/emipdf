"""Small writer of JPEG 2000 files (ITU-T T.800, annexes A and I) shared by the make_jpx_NAME.py scripts of this folder."""

import struct


def segment(mark, data):
    return struct.pack(">HH", mark, len(data) + 2) + data


def codestream(area, parts, layers, levels, packets, block=4, more=b""):
    """One tile. area: x0, y0, x1, y1; parts: the distances of the samples of each component, across and down."""
    x0, y0, x1, y1 = area
    size = struct.pack(">HIIIIIIIIH", 0, x1, y1, x0, y0, x1, y1, 0, 0, len(parts)) + b"".join(
        b"\7" + bytes(p) for p in parts
    )
    tile = b"\xff\x93" + packets
    return (
        b"\xff\x4f"
        + segment(0xFF51, size)
        + segment(0xFF52, struct.pack(">BBHBBBBBB", 0, 0, layers, 0, levels, block, block, 0, 1))
        + segment(0xFF5C, b"\x40" + b"\x40" * (3 * levels + 1))
        + more
        + struct.pack(">HHHIBB", 0xFF90, 10, 0, len(tile) + 12, 0, 1)
        + tile
        + b"\xff\xd9"
    )


def box(name, data):
    return struct.pack(">I", len(data) + 8) + name + data


def file(code, part):
    """A palette that nobody uses, for the sake of the map: it shows one component as it is."""
    heads = (
        box(b"ihdr", struct.pack(">IIHBBBB", 40, 40, 2, 7, 7, 0, 0))
        + box(b"colr", b"\1\0\0\0\0\0\x11")
        + box(b"pclr", b"\0\1\1\7\0")
        + box(b"cmap", struct.pack(">HBB", part, 0, 0))
    )
    return box(b"jP  ", b"\r\n\x87\n") + box(b"ftyp", b"jp2 \0\0\0\0jp2 ") + box(b"jp2h", heads) + box(b"jp2c", code)
