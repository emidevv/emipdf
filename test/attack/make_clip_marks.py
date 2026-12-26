"""One clip of 100,000 small contours, 100,000 small marks under it."""

from pdf import *

N, SIDE = 100000, 317
step = 480 / SIDE
clip = b"".join(
    b"%.2f %.2f m %.2f %.2f l %.2f %.2f l h\n" % (x, y, x + 1.5, y, x, y + 1.5)
    for x, y in ((10 + step * (k % SIDE), 10 + step * (k // SIDE)) for k in range(N))
)
marks = b"".join(b"%d %d 3 3 re f\n" % (k * 7 % 490, k * 13 % 487) for k in range(N))
save(page(clip + b"W n\n" + marks, pack=True))
