"""A pattern cell of 10 x 10 with steps of 0.001: 200,000 x 200,000 copies on the page, 10,000 x 10,000 on each point."""

from pdf import *

o = page(b"/Pattern cs /P1 scn 0 0 200 200 re f", b"/Pattern << /P1 5 0 R >>", side=200)
o[5] = stream(
    b"0 0 10 10 re f",
    b"/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10 10] /XStep 0.001 /YStep 0.001 /Resources << >>",
)
save(o)
