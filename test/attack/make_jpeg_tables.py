"""A progressive JPEG of 64 x 64 pixels with 400,000 Huffman tables between its scans. Only the last ones are of use."""

import struct

from pdf import *

SIDE = 64
part = lambda mark, data: b"\xff" + bytes([mark]) + struct.pack(">H", len(data) + 2) + data
table = lambda kind: bytes([kind, 1]) + b"\0" * 16
jpeg = (
    b"\xff\xd8"
    + part(0xDB, b"\0" + b"\1" * 64)
    + part(0xC2, struct.pack(">BHHB", 8, SIDE, SIDE, 1) + b"\1\x11\0")
    + part(0xC4, table(0))
    + part(0xDA, b"\1\1\0\0\0\0")
    + b"\0" * 8
    + part(0xC4, table(3) * 3600) * 111
    + part(0xC4, table(16))
    + part(0xDA, b"\1\1\0\1\x3f\0")
    + b"\0" * 8
    + b"\xff\xd9"
)
o = page(b"500 0 0 500 0 0 cm /I Do", b"/XObject << /I 5 0 R >>")
o[5] = stream(
    zlib.compress(jpeg, 9),
    b"/Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray "
    b"/BitsPerComponent 8 /Filter [/FlateDecode /DCTDecode]" % (SIDE, SIDE),
)
save(o)
