"""A colour space, a pattern and a shading, each with a megabyte of padding, 20,000 uses."""

from pdf import *

PAD = b"/Pad [" + b"0 " * 500000 + b"]"
o = page(
    b"/C cs 0.5 scn 1 1 2 2 re f /Pattern cs /P scn 9 9 2 2 re f /S sh\n" * 20000,
    b"/ColorSpace << /C 6 0 R >> /Pattern << /P 7 0 R >> /Shading << /S 8 0 R >>",
    pack=True,
)
o[5] = stream(b"{ dup dup }", b"/FunctionType 4 /Domain [0 1] /Range [0 1 0 1 0 1] ")
ramp = b"/ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 9 0] /BBox [0 0 9 9] /Function 5 0 R "
save(
    assemble_packed(
        o,
        {
            6: b"[ /DeviceN [/A] /DeviceRGB 5 0 R << " + PAD + b" >> ]",
            7: b"<< /PatternType 2 /Shading << " + ramp + b" >> " + PAD + b" >>",
            8: b"<< " + ramp + PAD + b" >>",
        },
    )
)
