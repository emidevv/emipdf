"""A filled path of a million edges, each over the full height of the page."""

from pdf import *

path = b"".join(b"%d.%d %d l\n" % (k % 500, k % 10, 500 * (k & 1)) for k in range(1000000))
save(page(b"0 0 m\n" + path + b"f*", pack=True))
