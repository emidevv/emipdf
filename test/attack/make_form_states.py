"""One small form drawn in 300,000 colours."""

from pdf import *

FORM = b"/Type /XObject /Subtype /Form /BBox [0 0 500 500] "
N = 300000
o = page(b"".join(b"%.6f g /F Do\n" % (k / N) for k in range(N)), b"/XObject << /F 5 0 R >>", pack=True)
o[5] = stream(b"1 1 2 2 re f", FORM)
save(o)
