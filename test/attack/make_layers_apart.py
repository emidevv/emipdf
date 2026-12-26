"""Marks of two layers in turn, a hundred thousand times. Each stands directly in the resources and depends on a thousand
others."""

from pdf import *

LAYERS, TIMES = 1000, 50000
objects = page(
    b"/OC /A BDC 1 1 2 2 re f EMC /OC /B BDC 5 1 2 2 re f EMC\n" * TIMES,
    b"/Properties << %s >>"
    % b" ".join(
        b"/%s << /Type /OCMD /P /%s /OCGs [%s] >>" % (n, p, b" ".join(b"%d 0 R" % (6 + i) for i in range(LAYERS)))
        for n, p in ((b"A", b"AnyOff"), (b"B", b"AllOn"))
    ),
    pack=True,
)
objects[1] = b"<< /Type /Catalog /Pages 2 0 R /OCProperties 5 0 R >>"
objects.update({6 + i: b"<< /Type /OCG /Name (a) >>" for i in range(LAYERS)})
objects[5] = b"<< /OCGs [%s] /D << /BaseState /ON >> >>" % b" ".join(b"%d 0 R" % (6 + i) for i in range(LAYERS))
save(assemble(objects))
