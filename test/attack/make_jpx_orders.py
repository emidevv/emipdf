"""A JPEG 2000 picture of one pixel that lists 9,000 progressions of 65,535 layers, all of them for components without
a sample."""

from jpx import *
from pdf import *

orders = b"".join(struct.pack(">BBHBBB", 0, 1, 65535, 33, 32, 0) for _ in range(9000))
code = codestream((1, 1, 2, 2), [(1, 1)] + [(255, 255)] * 31, 65535, 32, bytes(100), 4, segment(0xFF5F, orders))
o = page(b"500 0 0 500 0 0 cm /I Do", b"/XObject << /I 5 0 R >>")
o[5] = stream(
    zlib.compress(file(code, 0), 9),
    b"/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray "
    b"/BitsPerComponent 8 /Filter [/FlateDecode /JPXDecode]",
)
save(o)
