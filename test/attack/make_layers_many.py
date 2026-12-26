"""100,000 layers, all switched off, each used once."""

from pdf import *

N = 100000
o = page(b"".join(b"/OC /M%d BDC 1 1 2 2 re f EMC\n" % k for k in range(N)), b"/Properties 6 0 R", pack=True)
o[1] = b"<< /Type /Catalog /Pages 2 0 R /OCProperties 5 0 R >>"
ids = b" ".join(b"%d 0 R" % (7 + k) for k in range(N))
p = {7 + k: b"<< /Type /OCG /Name (a) >>" for k in range(N)}
p[5] = b"<< /OCGs [" + ids + b"] /D << /BaseState /ON /OFF [" + ids + b"] /Order [" + ids + b"] >> >>"
p[6] = b"<< " + b" ".join(b"/M%d %d 0 R" % (k, 7 + k) for k in range(N)) + b" >>"
save(assemble_packed(o, p))
