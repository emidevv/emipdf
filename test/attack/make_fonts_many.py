"""20,000 fonts, each with an encoding of its own, 20 times one letter of each."""

from pdf import *

N = 20000
text = b"".join(b"/F%d 5 Tf (%d) Tj %s" % (k, k, b"0 -6 Td " if k % 40 == 39 else b"") for k in range(N))
o = page(
    b"BT 14 TL 10 490 Td " + text * 20 + b" ET",
    b"/Font << " + b" ".join(b"/F%d %d 0 R" % (k, k + 5) for k in range(N)) + b" >>",
    pack=True,
)
for k in range(N):
    o[k + 5] = b"<< /Type /Font /Subtype /Type1 /BaseFont /%s /Encoding << /Differences [65 /%s] >> >>" % (
        (b"Helvetica", b"Times-Roman", b"Courier")[k % 3],
        (b"B", b"C", b"D")[k // 3 % 3],
    )
save(o)
