"""One colour through a sampled function of 32 inputs: the library visits the 2^32 corners around a point."""

from pdf import *

names = b" ".join(b"/N%d" % k for k in range(32))
o = page(
    b"/CS cs " + b".5 " * 32 + b"scn 0 0 500 500 re f",
    b"/ColorSpace << /CS [/DeviceN [" + names + b"] /DeviceRGB 5 0 R] >>",
)
o[5] = stream(
    b"\0" * 1000,
    b"/FunctionType 0 /Domain [" + b"0 1 " * 32 + b"] /Range [0 1 0 1 0 1] /BitsPerSample 8 "
    b"/Size [" + b"1 " * 32 + b"]",
)
save(o)
