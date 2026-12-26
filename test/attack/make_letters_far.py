"""Letters and an outline of 10^25 units that cross the page: a column of -2^31 in the sums over edges."""

from pdf import *

S = 10**25
save(
    page(
        b"0 0 1 rg BT /F 1 Tf %d 0 0 %d %d %d Tm (O) Tj ET 0 .5 0 rg BT /F 1 Tf %d 0 0 %d %d %d Tm (S) Tj ET "
        b"1 0 0 rg -%d -%d m %d %d l %d 300 l h f 0 .6 0 rg 100 0 m -%d 200 l 100 300 l 400 100 l h f"
        % (S, S, -S * 105 // 1000, -S * 36 // 100, S, S, -S * 33 // 100, -S * 36 // 100, S, S, S, S, S, S),
        b"/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>",
    )
)
