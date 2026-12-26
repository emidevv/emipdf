"""The same radial shading over the whole page, 5,000 times: a file of 1 KB."""

from pdf import *

o = page(b"/S sh\n" * 5000, b"/Shading << /S 5 0 R >>", pack=True)
o[5] = (
    b"<< /ShadingType 3 /ColorSpace /DeviceRGB /Coords [250 250 0 250 250 250] /Extend [true true] "
    b"/Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1.3 >> >>"
)
save(o)
