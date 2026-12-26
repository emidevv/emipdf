"""A file without its table: 125,000 objects whose string never ends, then 150,000 whose comment never ends.
Who looks for the end of each of them from the start reads the file 137,000 times."""

from pdf import *

o = page(b"1 0 0 rg 50 50 400 400 re f")
out = (
    b"%PDF-1.7\n" + b"".join(b"%d 0 obj\n%s\nendobj\n" % (k, o[k]) for k in sorted(o)) + b"trailer << /Root 1 0 R >>\n"
)
out += b"".join(b"%d 0 obj <4\nendobj\n" % (100 + k) for k in range(125000))
out += b"".join(b"%d 0 obj %% " % (200000 + k) for k in range(150000))
save(out)
