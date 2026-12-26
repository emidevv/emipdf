"""A JPEG 2000 picture whose packets have a byte each and go through 7.5 million code blocks."""

from jpx import *
from pdf import *

SIDE = 11000
data = codestream((0, 0, SIDE, SIDE), [(1, 1)], 60000, 0, b"\x80" * 30000, 0)
o = page(b"500 0 0 500 0 0 cm /I Do", b"/XObject << /I 5 0 R >>")
o[5] = stream(
    zlib.compress(data, 9),
    b"/Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray "
    b"/BitsPerComponent 8 /Filter [/FlateDecode /JPXDecode]" % (SIDE, SIDE),
)
save(o)
