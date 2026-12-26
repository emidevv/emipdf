"""A JBIG2 dictionary that announces 262,148 symbols and has three bytes for them."""

import struct

from pdf import *


def segment(number, kind, data):
    return struct.pack(">IBBBI", number, kind, 0, 1, len(data)) + data


SIDE = 400
info = struct.pack(">IIIIBH", SIDE, SIDE, 0, 0, 0, 0)
symbols = b"\0\0" + b"\x03\xff\xfd\xff\x02\xfe\xfe\xfe" + struct.pack(">II", 4, 262148) + b"\x21\x21\x21"
o = page(b"500 0 0 500 0 0 cm /I Do", b"/XObject << /I 5 0 R >>")
o[5] = stream(
    segment(0, 48, info) + segment(1, 0, symbols),
    b"/Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray /BitsPerComponent 1 "
    b"/Filter /JBIG2Decode" % (SIDE, SIDE),
)
save(o)
