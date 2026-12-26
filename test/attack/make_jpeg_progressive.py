"""The header of a progressive JPEG of 65,500 x 65,500 pixels with 2 KB of data: the library keeps all coefficients."""

import struct

from pdf import *

SIDE = 65500
part = lambda mark, data: b"\xff" + bytes([mark]) + struct.pack(">H", len(data) + 2) + data
jpeg = (
    b"\xff\xd8"
    + part(0xDB, b"\0" + b"\1" * 64)
    + part(0xC2, struct.pack(">BHHB", 8, SIDE, SIDE, 3) + b"\1\x11\0\2\x11\0\3\x11\0")
    + part(0xC4, b"\0\1" + b"\0" * 16)
    + part(0xC4, b"\x10\1" + b"\0" * 16)
    + part(0xDA, b"\3\1\0\2\0\3\0\0\0\0")
    + b"\0" * 2000
    + b"\xff\xd9"
)
o = page(b"500 0 0 500 0 0 cm /I Do", b"/XObject << /I 5 0 R >>")
o[5] = stream(
    jpeg,
    b"/Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB /BitsPerComponent 8 "
    b"/Filter /DCTDecode" % (SIDE, SIDE),
)
save(o)
