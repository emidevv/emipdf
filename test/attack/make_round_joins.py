"""One path of 200,000 lines, stroked 300 wide with round joins."""

from pdf import *

path = b"".join(b"%d %d l\n" % (k * 37 % 500, k * 91 % 500) for k in range(200000))
save(page(b"1 j 1 J 300 w 0 0 m\n" + path + b"S", pack=True))
