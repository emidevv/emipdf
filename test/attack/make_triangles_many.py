"""200,000 triangles of changing colours, each over the whole page: a file of 0.6 MB."""

from pdf import *

save(
    page(
        b"".join(
            b"%.2f %.2f %.2f rg -10 -10 m %d 1200 l 1200 %d l h f\n" % (k % 7 / 7, k % 5 / 5, k % 3 / 3, k % 9, k % 11)
            for k in range(200000)
        ),
        pack=True,
    )
)
