"""64 MB of blanks as contents, 300 times in a row: 19 GB to read from a file of 66 KB."""

from pdf import *

o = page()
o[3] = o[3].replace(b"/Contents 4 0 R", b"/Contents [" + b"4 0 R " * 300 + b"]")
o[4] = stream(b"0 0 9 9 re f\n" + b" " * (64 << 20), pack=True)
save(o)
