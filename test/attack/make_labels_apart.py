"""320,000 labels in a Type 3 font, each read by itself, twice, because their text holds an operator: a file of 1.3 MB."""

import random
from pdf import *

r = random.Random(3)
label = b"BT /%s 1 Tf 1 0 0 1 %d %d Tm (a ET b) Tj ET\n"
o = page(
    b"".join(label % (b"T" if n > 2000 else b"F", r.randrange(480), r.randrange(480)) for n in range(322000)),
    b"/Font << /T 5 0 R /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>",
    pack=True,
)
o[5] = (
    b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] /FontMatrix [1 0 0 1 0 0] /FirstChar 97 /LastChar 98 "
    b"/Widths [1 1] /Encoding << /Differences [97 /a /b] >> /CharProcs << /a 6 0 R /b 6 0 R >> /Resources << >> >>"
)
o[6] = stream(b"1 0 0 0 1 1 d1 0 0 .8 .8 re f")
save(o)
