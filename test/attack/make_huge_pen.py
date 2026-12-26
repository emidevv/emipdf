"""Lines 10^24 wide with round joins, caps and dashes, and a dot of that size."""

from pdf import *

PATHS = b"100 100 m 400 100 l 400 400 l S 100 100 m 400 130 l 250 420 l h S 250 250 m 250 250 l S "
save(
    page(
        b"1000000000000000000000000 w 0 0 1 RG 1 j "
        + PATHS
        + b"0 .5 1 RG 1 J 0 j "
        + PATHS
        + b"1 .5 0 RG 1 j "
        + PATHS
        + b"0 .5 0 RG 2 J 2 j "
        + PATHS
        + b"[100 50] 0 d .5 0 .5 RG 1 J 1 j "
        + PATHS
        + b"[] 0 d 1 0 0 RG 1 w "
        + PATHS
    )
)
