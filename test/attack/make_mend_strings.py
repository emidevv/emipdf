"""A file without a table, with a megabyte of strings that never end in a dictionary that never ends."""

import sys

from pdf import *

out = b"%PDF-1.7\n"
for n, text in page(b"1 0 0 rg 50 50 200 200 re f").items():
    out += b"%d 0 obj\n%s\nendobj\n" % (n, text)
open(sys.argv[1], "wb").write(out + b"9 0 obj <</A " + b"<a" * 500000)
