"""A filled path of 1.5 million small squares, each closed: a file of 0.7 MB."""

import random
from pdf import *

r = random.Random(3)
square = b"%.2f %.2f m %.2f %.2f l %.2f %.2f l %.2f %.2f l h\n"
places = [(r.random() * 499, r.random() * 499) for _ in range(400)]
squares = b"".join(square % (x, y, x + 1, y, x + 1, y + 1, x, y + 1) for x, y in places)
save(page(b".2 .5 .7 rg\n" + 3750 * squares + b"f", pack=True))
