"""1 GB of blanks as contents, packed four times: 1 KB."""

import zlib

from pdf import *

packer = zlib.compressobj(9)
data = (
    packer.compress(b"0 0 9 9 re f\n") + b"".join(packer.compress(b" " * (1 << 24)) for _ in range(64)) + packer.flush()
)
for _ in range(3):
    data = zlib.compress(data, 9)
o = page()
o[4] = stream(data, b"/Filter [" + b"/FlateDecode " * 4 + b"]")
save(o)
