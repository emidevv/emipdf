"""Forms that call the next one twice, 40 levels deep."""

from pdf import *

FORM = b"/Type /XObject /Subtype /Form /BBox [0 0 500 500] "
N = 40
o = page(b"/F Do", b"/XObject << /F 5 0 R >>")
for k in range(N):
    o[5 + k] = stream(b"/F Do /F Do", FORM + b"/Resources << /XObject << /F %d 0 R >> >> " % (6 + k))
o[5 + N] = stream(b"1 1 2 2 re f", FORM)
save(o)
