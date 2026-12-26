"""Pictures whose colours come from small functions: stack operators with 1e30 and with what is no number, 2000 procedures
within each other, a function of parts, each of which has a second input, and one that names another 32 times, which
names the next 32 times, seven levels deep. The last one also colours a shading."""

from pdf import *

SIDE, LEVELS, WIDTH = 16, 7, 32
FOUR = b"/Range [0 1 0 1 0 1 0 1]"


def program(code, domain=b"0 1"):
    return stream(code, b"/FunctionType 4 /Domain [%s] %s" % (domain, FOUR), pack=True)


def parts(names):
    n = len(names)
    return b"<< /FunctionType 3 /Domain [0 1] /Functions [%s] /Bounds [%s] /Encode [%s] >>" % (
        b" ".join(b"%d 0 R" % i for i in names),
        b" ".join(b"%.4f" % (i / n) for i in range(1, n)),
        b"0 1 " * n,
    )


deep = b"0 0 0"
for _ in range(2000):
    deep = b"1{" + deep + b"}if"
codes = [
    b"{1" + b"0" * 30 + b" index 0 0 0}",
    b"{-1" + b"0" * 30 + b" copy 0 0 0}",
    b"{0 0 0 4 1" + b"0" * 30 + b" roll}",
    b"{pop -1 .5 exp dup roll 0 0 0 0}",
    b"{" + deep + b"}",
]

objects = page(side=200)
first = 10
leaf = first + LEVELS
for i in range(LEVELS):
    objects[first + i] = parts([first + i + 1] * WIDTH)
objects[leaf] = b"<< /FunctionType 2 /N 1 /Domain [0 1] /C0 [0 0 0 0] /C1 [1 1 0 0] >>"
functions = [program(c) for c in codes] + [parts([leaf, leaf + 1]), b"%d 0 R" % first]
objects[leaf + 1] = program(b"{0 0}", b"0 1 0 1")

names, draw, at = [], [], leaf + 2
for i, f in enumerate(functions):
    if f[-1:] != b"R":
        objects[at] = f
        f, at = b"%d 0 R" % at, at + 1
    objects[at] = stream(
        bytes(k * 5 % 256 for k in range(SIDE * SIDE)),
        b"/Type /XObject /Subtype /Image /Width %d /Height %d /BitsPerComponent 8 "
        b"/ColorSpace [/Separation /X /DeviceCMYK %s]" % (SIDE, SIDE, f),
        pack=True,
    )
    names.append(b"/I%d %d 0 R" % (i, at))
    draw.append(b"q 40 0 0 40 %d %d cm /I%d Do Q" % (10 + i % 4 * 45, 10 + i // 4 * 45, i))
    at += 1
draw.append(b"q 0 110 200 90 re W n /S sh Q")
resources = (
    b"/XObject << %s >> /Shading << /S << /ShadingType 2 /Coords [0 0 200 0] /ColorSpace /DeviceCMYK "
    b"/Function %d 0 R >> >>" % (b" ".join(names), first)
)
objects.update(page(b"\n".join(draw), resources, side=200))
save(assemble(objects))
