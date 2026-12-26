"""An encryption dictionary whose version is beyond every integer."""

from pdf import *

save(
    assemble(
        page(b"0 0 9 9 re f"),
        trailer=b"/Encrypt << /Filter /Standard /V 1e30 /R 1e30 /Length 1e30 /P 1e30 "
        b"/O (12345678901234567890123456789012) /U (12345678901234567890123456789012) >> /ID [(1) (2)]",
    )
)
