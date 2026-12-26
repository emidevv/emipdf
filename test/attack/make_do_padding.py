"""A form with a megabyte of padding in its dictionary, drawn 100,000 times."""

from pdf import *

FORM = b"/Type /XObject /Subtype /Form /BBox [0 0 500 500] "
o = page(b"/F Do\n" * 100000, b"/XObject << /F 5 0 R >>", pack=True)
o[5] = stream(b"0 0 1 rg 50 50 4 4 re f", FORM + b"/Pad [" + b"0 " * 500000 + b"]")
save(o)
