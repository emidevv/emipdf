"""A damaged stream in which 13,000 places after another look like a stored block, and all of them lead to the same nine
blocks with fixed codes, behind which there is no block. Who looks there for a place to begin at proves each of them."""

from pdf import *

PLACES, BLOCKS, LETTERS = 13000, 9, 60000

bits = ("010" + "10000101" * LETTERS + "0000000") * BLOCKS + "011"  # as they are read
blocks = int(bits[::-1], 2).to_bytes(len(bits) // 8 + 8, "little")
sizes = (5 * (PLACES - 1 - i) for i in range(PLACES))
places = b"".join(b"\0" + n.to_bytes(2, "little") + (n ^ 65535).to_bytes(2, "little") for n in sizes)
o = page()
o[4] = stream(b"\x78\x9c\x07" + (places + blocks) * 3, b"/Filter /FlateDecode")
save(o)
