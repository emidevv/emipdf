"""A pattern whose cells of 5000 x 5000 follow each other every half unit."""

from pdf import *

o = page(b"/Pattern cs /P scn 0 0 500 500 re f", b"/Pattern << /P 5 0 R >>")
o[5] = stream(
    b"1 0 0 rg 0 0 300 300 re f 0 0 1 rg 200 200 m 500 200 l 100 500 l f",
    b"/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 5000 5000] /XStep .5 /YStep .5 /Resources << >> ",
)
save(o)
