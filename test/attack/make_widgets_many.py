"""50,000 form fields without an appearance: the library makes one for each."""

from pdf import *

COUNT = 50000
o = page(b"0 0 9 9 re f", extra=b"/Annots 6 0 R")
o[1] = (
    b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /NeedAppearances true /Fields 6 0 R /DA (/Helv 9 Tf 0 g) "
    b"/DR << /Font << /Helv << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >> >>"
)
p = {6: b"[" + b" ".join(b"%d 0 R" % (10 + k) for k in range(COUNT)) + b"]"}
for k in range(COUNT):
    x, y = k % 400, k % 390
    p[10 + k] = b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (a%d) /V (text) /Rect [%d %d %d %d] >>" % (
        k,
        x,
        y,
        x + 90,
        y + 9,
    )
save(assemble_packed(o, p))
