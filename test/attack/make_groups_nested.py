"""90 transparency groups inside each other, each at half strength and multiplied."""

from pdf import *

FORM = b"/Type /XObject /Subtype /Form /BBox [0 0 500 500] "
N = 90
o = page(b"/F Do", b"/XObject << /F 5 0 R >>")
for k in range(N):
    o[5 + k] = stream(
        b"/G gs %d 0 500 500 re f /F Do" % k,
        FORM + b"/Group << /S /Transparency >> /Resources "
        b"<< /ExtGState << /G << /ca .5 /BM /Multiply >> >> /XObject << /F %d 0 R >> >> " % (6 + k),
    )
o[5 + N] = stream(b"0 0 9 9 re f", FORM)
save(o)
