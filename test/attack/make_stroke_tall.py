"""300,000 lines from edge to edge of the page in one stroked path."""

from pdf import *

path = b"".join(b"%d.%d %d l\n" % (k % 500, k % 10, 500 * (k & 1)) for k in range(300000))
save(page(b"1 j 5 w 0 0 m\n" + path + b"S", pack=True))
