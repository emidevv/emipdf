"""One path of 100,000 curves, stroked 300 wide with round joins."""

from pdf import *

path = b"".join(
    b"%d %d %d %d %d %d c\n" % (k * 37 % 500, k * 91 % 500, k * 17 % 500, k * 7 % 500, k * 3 % 500, k * 9 % 500)
    for k in range(100000)
)
save(page(b"1 j 1 J 300 w 0 0 m\n" + path + b"S", pack=True))
