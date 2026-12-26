"""200 colour spaces with a table of 65,536 entries each, taken in turn 100,000 times: only 128 were remembered."""

from pdf import *

SPACES = 200
o = page(
    b"".join(
        b"/C%d cs .3 .6 scn %d %d 40 40 re f\n" % (k * 7 % SPACES, k * 37 % 460, k * 91 % 460) for k in range(100000)
    ),
    b"/ColorSpace << " + b" ".join(b"/C%d %d 0 R" % (k, 10 + k) for k in range(SPACES)) + b" >>",
    pack=True,
)
o[5] = stream(
    bytes(range(256)) * 256 * 3,
    b"/FunctionType 0 /Domain [0 1 0 1] /Range [0 1 0 1 0 1] /BitsPerSample 8 /Size [256 256]",
    pack=True,
)
for k in range(SPACES):
    o[10 + k] = b"[/DeviceN [/A%d /B%d] /DeviceRGB 5 0 R]" % (k, k)
save(o)
