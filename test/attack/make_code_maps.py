"""A composite font whose map of codes has a million lines, each for all 65,536 codes."""

from pdf import *

o = page(b"BT /F 20 Tf 50 300 Td <004100420043> Tj ET", b"/Font << /F 5 0 R >>")
o[5] = b"<< /Type /Font /Subtype /Type0 /BaseFont /X /Encoding 6 0 R /DescendantFonts [7 0 R] >>"
o[6] = stream(
    b"/CMapName /X def 1 begincodespacerange <0000> <FFFF> endcodespacerange\n1 begincidrange\n"
    + b"<0000> <FFFF> 0\n" * 1000000
    + b"endcidrange endcmap",
    b"/Type /CMap /CMapName /X",
    pack=True,
)
o[7] = (
    b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /X /FontDescriptor 8 0 R "
    b"/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> >>"
)
o[8] = (
    b"<< /Type /FontDescriptor /FontName /X /Flags 4 /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 >>"
)
save(o)
