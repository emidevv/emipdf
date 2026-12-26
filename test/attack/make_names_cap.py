"""A dictionary of 600,000 forms, 20,000 uses of its last name."""

from pdf import *

FORM = b"/Type /XObject /Subtype /Form /BBox [0 0 500 500] "
N = 600000
o = page(b"/N%d Do\n" % (N - 1) * 20000, pack=True)
o[3] = o[3].replace(b"<<  >>", b"6 0 R")
o[5] = stream(b"0 0 1 rg 50 50 4 4 re f", FORM)
names = b" ".join(b"/N%d 5 0 R" % k for k in range(N))
save(assemble_packed(o, {6: b"<< /XObject << " + names + b" >> >>"}))
