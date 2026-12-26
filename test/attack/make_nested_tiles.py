"""A carpet of tiling patterns inside each other, 20 levels deep, each blended: for the library three times the work a level."""

from pdf import *

LEVELS = 20
o = page(b"/Pattern cs /P scn 0 0 500 500 re f", b"/Pattern << /P 5 0 R >>")
for k in range(LEVELS):
    o[5 + k] = stream(
        b"/G gs /Pattern cs /P scn 0 0 50 50 re f 50 0 50 50 re f 0 50 50 50 re f",
        b"/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 100 100] /XStep 100 /YStep 100 "
        b"/Matrix [%f 0 0 %f 0 0] /Resources << /ExtGState << /G << /BM /Multiply >> >> "
        b"/Pattern << /P %d 0 R >> >> " % (0.5**k, 0.5**k, 6 + k),
    )
o[5 + LEVELS] = stream(
    b".5 g 0 0 9 9 re f",
    b"/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 9 9] /XStep 9 /YStep 9 /Resources << >> ",
)
save(o)
