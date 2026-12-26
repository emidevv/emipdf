"""Pictures of small files that ask for much memory: the colours of one come from a function of 200 parts that are all
the same table of four million samples, those of ten others from tables of their own that stay for the next page. Two
more have a profile without a byte."""

from pdf import *

SAMPLES, PARTS, SPACES = 1 << 22, 200, 10
FOUR = b"/Range [0 1 0 1 0 1 0 1]"


def table(bits, last):
    data = zlib.compress(zlib.compress(b"\0" * (SAMPLES * bits // 2 - 1) + bytes([last]), 9), 9)
    return stream(
        data,
        b"/Filter [/FlateDecode /FlateDecode] /FunctionType 0 /Domain [0 1] %s /Size [%d] "
        b"/BitsPerSample %d" % (FOUR, SAMPLES, bits),
    )


def picture(space, n):
    return stream(
        bytes(range(0, 16 * n)),
        b"/Type /XObject /Subtype /Image /Width 4 /Height 4 /BitsPerComponent 8 /ColorSpace %s" % space,
    )


objects = page()
objects[5] = table(32, 1)
objects[6] = b"<< /FunctionType 3 /Domain [0 1] /Functions [%s] /Bounds [%s] /Encode [%s] >>" % (
    b"5 0 R " * PARTS,
    b" ".join(b"%.4f" % (i / PARTS) for i in range(1, PARTS)),
    b"0 1 " * PARTS,
)
objects[7] = stream(b"", b"/N 3")
pictures = [picture(b"[/Separation /X /DeviceCMYK 6 0 R]", 1)]
pictures += [picture(b"[/ICCBased 7 0 R]", 3), picture(b"[/ICCBased 7 0 R ]", 3)]
for i in range(SPACES):
    objects[8 + i] = table(8, i)
    pictures.append(picture(b"[/Separation /Y /DeviceCMYK %d 0 R]" % (8 + i), 1))
first = 8 + SPACES
objects.update({first + i: p for i, p in enumerate(pictures)})
draw = b"\n".join(
    b"q 40 0 0 40 %d %d cm /P%d Do Q" % (10 + i % 10 * 48, 10 + i // 10 * 48, i) for i in range(len(pictures))
)
names = b" ".join(b"/P%d %d 0 R" % (i, first + i) for i in range(len(pictures)))
objects.update(page(draw, b"/XObject << %s >>" % names))
save(assemble(objects))
