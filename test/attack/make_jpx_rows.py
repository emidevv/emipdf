"""A JPEG 2000 picture that shows the second of its components, which has three times as many rows as the first."""

from jpx import *
from pdf import *

data = file(codestream((0, 300, 40, 340), [(1, 3), (1, 1)], 1, 2, bytes(400)), 1)
o = page(b"500 0 0 500 0 0 cm /I Do", b"/XObject << /I 5 0 R >>")
o[5] = stream(
    data,
    b"/Type /XObject /Subtype /Image /Width 40 /Height 40 /ColorSpace /DeviceGray /BitsPerComponent 8 "
    b"/Filter /JPXDecode",
)
save(o)
