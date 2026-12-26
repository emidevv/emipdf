"""Numbers beyond every integer where an integer is expected."""

from pdf import *

ramp = b"/ColorSpace /DeviceRGB /Coords [0 0 9 0] /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> "
mesh = b"/BitsPerCoordinate 1e30 /BitsPerComponent -1 /BitsPerFlag 1e30 /VerticesPerRow 1e30 /Decode [0 1e30 -1e30 1 0 1 0 1 0 1] "
image = b"/Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceGray "
o = page(
    b"/S sh /T sh /U sh /A Do /B Do /C Do /D Do /E Do 1e30 w 1e30 1e30 m 0 1e38 l S [1e30 -1e30] 1e30 d 0 0 m 9 9 l S "
    b"/G gs BT /F 1e30 Tf 1e30 Tz 1e30 TL 1e30 1e30 Td (a) Tj T* (b) Tj ET",
    b"/Shading << /S 5 0 R /T 6 0 R /U 12 0 R >> "
    b"/XObject << /A 7 0 R /B 8 0 R /C 9 0 R /D 10 0 R /E 11 0 R >> /ExtGState << /G << /ca 1e30 /LW 1e30 /ML -1e30 >> >> "
    b"/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 1e30 /LastChar -1e30 /Widths [1e30] >> >>",
)
o[5] = b"<< /ShadingType 3000000000 " + ramp + b" >>"
o[6] = stream(bytes(200), b"/ShadingType 7 " + ramp + mesh)
o[7] = stream(bytes(64), image + b"/BitsPerComponent -1 /Filter /JPXDecode ")
o[8] = stream(
    bytes(64),
    image + b"/BitsPerComponent 1 /Filter /CCITTFaxDecode /DecodeParms << /K 1e30 /Columns 1e30 /Rows -1e30 >> ",
)
o[9] = stream(
    bytes(64),
    image + b"/BitsPerComponent 1e30 /Filter /FlateDecode "
    b"/DecodeParms << /Predictor 1e30 /Colors 1e30 /Columns 1e30 /BitsPerComponent 1e30 >> ",
)
o[10] = stream(
    bytes(64), b"/Type /XObject /Subtype /Image /Width 1e30 /Height 1e30 /ColorSpace /DeviceGray /BitsPerComponent 8 "
)
o[11] = stream(
    bytes(64),
    b"/Type /XObject /Subtype /Image /Width 2147483647 /Height 2147483647 /ImageMask true /Decode [1e30 -1e30] ",
)
o[12] = stream(bytes(200), b"/ShadingType 1e30 " + ramp + mesh)
save(o)
