"""One glyph of a Type 3 font in 200,000 colours."""

from pdf import *

N = 200000
text = b"".join(b"%.6f g (a) Tj\n" % (k / N) for k in range(N))
o = page(b"BT /T 10 Tf 10 100 Td\n" + text + b"ET", b"/Font << /T 5 0 R >>", pack=True)
o[5] = (
    b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] /FontMatrix [0.001 0 0 0.001 0 0] /Resources << >> "
    b"/CharProcs << /a 6 0 R >> /Encoding << /Differences [97 /a] >> /FirstChar 97 /LastChar 97 /Widths [0] >>"
)
o[6] = stream(b"1000 0 d0 0 0 1000 1000 re f")
save(o)
