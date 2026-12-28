#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Dictionaries with equal keys, odd names and deep nesting, and programs in parts of
which some are missing. A form or a program draws its number as a row of boxes."""

import sys
import tempfile
from pathlib import Path
from trees import BOX, CODE, HIGH, PAGE, draw, drawing, node, tree

FORM = 60
DEEP = 100000


def names(entries, used="X"):
    """A page that draws one of the forms 1 to 3 by its name."""
    forms = {FORM + n: drawing(n).replace("<<", f"<< /Subtype /Form {BOX.replace('Media', 'B')}", 1) for n in (1, 2, 3)}
    page = f"<< /Type /Page /Contents {CODE + 1} 0 R /Resources << /XObject << {entries} >> >> >>"
    code = f"/{used} Do"
    return forms | {PAGE + 1: page, CODE + 1: f"<< /Length {len(code)} >>\nstream\n{code}\nendstream"}


def parts(contents):
    return {PAGE + 1: f"<< /Type /Page /Contents [{contents}] >>", 50: "77"}


def program(text):
    return {CODE + 1: f"<< /Length {len(text)} >>\nstream\n{text}\nendstream"}


def cases():
    """Name, objects and what the page shows."""
    one, two, code = f"{FORM + 1} 0 R", f"{FORM + 2} 0 R", f"{CODE + 5} 0 R"
    other = " ".join(f"/N{i} {FORM + 3} 0 R" for i in range(1000))
    # Of equal keys the last one counts, in a small dictionary and in a large one.
    for text, wanted in (
        (f"/X {one}", 1),
        (f"/X {one} /X {two}", 2),
        (f"/#58 {one} /X {two}", 2),
        (f"/X {one} /#58 {two}", 2),
        (f"/X {one} /Y {two} /X#20 {two} /x {two} /XX {two} /Z /X", 1),
        (f"/X {one} /X null", 0),
        (f"/X {one} /Y << /X {two} >> /Z (/X {two})", 1),
    ):
        for entries in (text, f"{other} {text}", f"{text} {other}", text.replace(" /", f" {other} /", 1)):
            yield f"{len(entries)} bytes with {text}", names(entries), wanted
    for name in ("X#", "X#4", "X#zz", "X#00", "#", "##", "X#23", "", 127 * "X", 4000 * "X", "\xff\xa0"):
        yield f"the name {name[:20]!r}", names(f"/{name} {two}", name), 2
    yield "a # as one and as a number", names(f"/X#23 {two} /Y {one}", "X#"), 2
    for start, end, levels in (("[", "]", 1), ("<</A", ">>", 1), ("[<</A", ">>]", 2)):
        deep = DEEP // levels * start + DEEP // levels * end
        yield f"nested {start}", names(f"/Y {deep} /X {two}"), 2
        yield f"nested {start} in the page", {PAGE + 1: f"<< /Y {deep} /Type /Page /Contents {code} >>"}, 5
        if start[0] == "<":
            yield f"nested {start} in the program", program(f"/T {deep} DP " + drawing(6).split("\n")[2]), 6
    for text in (f"null {code}", f"99 0 R {code}", f"{code} 0 0 R", f"7 {code} (x) /N", f"50 0 R {code}"):
        yield f"the parts {text}", parts(text), 5
    for text, wanted in (("% remark\n", 5), ("% remark", 0)):  # goes on in the next part
        remark = {50: f"<< /Length {len(text)} >>\nstream\n{text}\nendstream"}
        yield f"the part {text!r}", parts(f"50 0 R {code}") | remark, wanted
    yield "no parts", parts(""), 0
    yield "only missing parts", parts("99 0 R null"), 0
    # A minus sign in the middle ends a number.
    yield "numbers with two signs", program("2-1 0-0 1 16.0-35 re 0.00-12 0 1.-2-3 16- re f"), 5
    yield "a box with two signs", {2: node(f"{PAGE + 1} 0 R", "1", "/MediaBox [0-1 0 16-3 4.-5]")}, 1
    yield "two boxes", {2: node(f"{PAGE + 1} 0 R", "1", "/MediaBox [0 0 16 9] " + BOX)}, 1


def main(binary):
    done = 0
    with tempfile.TemporaryDirectory(prefix="emipdf-entries-") as directory:
        for name, changes, wanted in cases():
            _, shown = draw(binary, Path(directory), tree(changes), [1])
            assert shown == {1: (wanted, HIGH)}, f"{name}: {shown}, not {wanted}"
            done += 1
    print(f"{done} pages with odd dictionaries and programs in parts drawn alike")


if __name__ == "__main__":
    main(sys.argv[1])
