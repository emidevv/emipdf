"""60,000 q in each other, each with a matrix. The library alone shows nothing."""

from pdf import *

N = 60000
save(
    page(
        b"0 0 1 rg " + b"q 1 0 0 1 .001 0 cm " * N + b"10 10 100 100 re f " + b"Q " * N + b"200 200 50 50 re f",
        pack=True,
    )
)
