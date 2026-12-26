"""20,000 lines, each with a dash pattern of its own of a thousandth of a unit."""

from pdf import *

save(
    page(
        b"0.4 w\n"
        + b"".join(
            b"[%f .001] 0 d %d 0 m %d 500 l S\n" % (0.001 + k * 1e-6, k % 500, 500 - k % 500) for k in range(20000)
        ),
        pack=True,
    )
)
