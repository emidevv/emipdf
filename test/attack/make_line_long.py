"""12,000 rectangles and then one line of 300 MB, an array of 63 million entries: a file of 0.6 MB."""

import random
from pdf import *

r = random.Random(5)
head = b"".join(
    b"%.3f %.3f %.3f rg %d %d %d %d re f\n"
    % (r.random(), r.random(), r.random(), r.randrange(500), r.randrange(500), r.randrange(40), r.randrange(40))
    for _ in range(12000)
)
save(
    page(
        head + b"/X << /A [" + b" /f 1" * ((300 << 20) // 5) + b"] >> BDC EMC\n1 0 0 rg 100 100 50 50 re f\n", pack=True
    )
)
