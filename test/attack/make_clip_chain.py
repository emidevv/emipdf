"""2,000 triangles as clips inside each other, 2,000 marks under all of them."""

from pdf import *

N = 2000
clips = b"".join(b"%.4f 0 m 500 %.4f l 0 500 l h W n\n" % (k % 100 / 100, k % 77 / 77) for k in range(N))
marks = b"".join(b"%d %d m 400 400 l %d 300 l f\n" % (k * 7 % 490, k * 13 % 487, k % 300) for k in range(N))
save(page(clips + marks, pack=True))
