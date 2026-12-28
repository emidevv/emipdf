#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Page trees with wrong counts, strange nodes and circles. Every page shows its
number as a row of boxes, and is as high as the MediaBox that it inherits."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

WIDTH, HIGH = 16, 4
BOX = f"/MediaBox [0 0 {WIDTH} {HIGH}]"
# Objects: the catalog, the root of the tree, other nodes from 3 on, the pages 1 to 10, their contents.
PAGE, CODE, SPARE = 10, 30, 50
# In a file with many objects all threads look for the pages.
MANY = {9000: "0"}


def refs(first, last):
    return " ".join(f"{PAGE + n} 0 R" for n in range(first, last + 1))


def page(n, keys="/Type /Page"):
    return f"<< {keys} /Contents {CODE + n} 0 R >>"


def drawing(n):
    code = " ".join(f"{i} 0 1 {WIDTH} re" for i in range(WIDTH) if n >> i & 1) + " f"
    return f"<< /Length {len(code)} >>\nstream\n{code}\nendstream"


def objects(changes):
    """Ten pages below one node, and what is different."""
    plain = {1: "<< /Type /Catalog /Pages 2 0 R >>", 2: node(refs(1, 10), "10")}
    return plain | {PAGE + n: page(n) for n in range(1, 11)} | {CODE + n: drawing(n) for n in range(1, 11)} | changes


def tree(changes):
    pdf, places = b"%PDF-1.7\n", {}
    for i, text in objects(changes).items():
        places[i] = len(pdf)
        pdf += f"{i} 0 obj\n{text}\nendobj\n".encode()
    size = max(places) + 1
    rows = (f"{places[i]:010d} 00000 n \n" if i in places else "0000000000 65535 f \n" for i in range(size))
    end = f"xref\n0 {size}\n{''.join(rows)}trailer << /Size {size} /Root 1 0 R >>\nstartxref\n{len(pdf)}\n%%EOF\n"
    return pdf + end.encode()


def node(kids, count, keys=BOX, kind="/Type /Pages"):
    return f"<< {kind} {f'/Count {count}' if count else ''} {keys} /Kids [{kids}] >>"


def halves(first="5", second="5", total="10", kind="/Type /Pages", one=refs(1, 5), two=refs(6, 10)):
    return {2: node("3 0 R 4 0 R", total), 3: node(one, first, "", kind), 4: node(two, second, "", kind)}


def cases():
    """Name, what differs from the plain tree, the number of pages, and what some of them show."""
    all_ten = {n: n for n in (10, 1, 6, 5)}
    yield "plain", {}, 10, all_ten
    # The number of pages is what the root says, if it can be.
    for count in ("10.0", "51 0 R", "0", "-10", "(10)", "null", "", "99 0 R"):
        yield f"count {count}", {2: node(refs(1, 10), count), 50: "10", 51: "50 0 R"}, 10, all_ten
    yield "too many", {2: node(refs(1, 10), "100")}, 100, all_ten | {11: None}
    yield "more than there can be", {2: node(refs(1, 10), "2000000000")}, 10, all_ten
    yield "too few", {2: node(refs(1, 10), "5")}, 5, {1: 1, 5: 5}
    # Inside, the kids count.
    for counts in (("7", "5"), ("5", "7"), ("3", "5"), ("1", "1"), ("0", "5"), ("-5", ""), ("10", "10"), ("5.0", "(5)")):
        yield f"counts {counts}", halves(*counts), 10, all_ten
    for kind in ("", "/Type /Page", "/Type /pages", "/Type 7"):
        yield f"node of type {kind}", halves(kind=kind), 10, all_ten
        yield f"root of type {kind}", {2: node(refs(1, 10), "10", kind=kind)}, 10, all_ten
    for kind in ("", "/Type /Pag", "/Type /Pages", "/Type (Page)", "/T#79pe /P#61ge", "/Type 50 0 R"):
        yield f"page of type {kind}", {PAGE + n: page(n, kind) for n in range(1, 11)} | {50: "/Page"}, 10, all_ten
    yield "an empty node", halves("0", "5", "5", one=""), 5, {1: 6, 5: 10}
    yield "a full node that is empty", halves("5", "5", "10", one=""), 10, {1: 6, 5: 10, 6: None}
    # What is no page has the place of one.
    for kid in ("null", "99 0 R", "5", "(x)", "/N", "50 0 R", "0 0 R", "-3 0 R", "1 99999 R", "99999999999 0 R"):
        kids = f"{refs(1, 2)} {kid} {refs(3, 10)}"
        yield f"kid {kid}", {2: node(kids, "11"), 50: "77"}, 11, {1: 1, 2: 2, 3: None, 4: 3, 11: 10}
    yield "a direct page", {2: node(f"{refs(1, 2)} {page(3)} {refs(4, 10)}", "10")}, 10, all_ten | {3: 3}
    yield "another generation", {2: node(f"{refs(1, 2)} {PAGE + 3} 7 R {refs(4, 10)}", "10")}, 10, all_ten | {3: 3}
    many = " ".join(3 * [refs(2, 2)])
    yield "one page three times", {2: node(f"{refs(1, 1)} {many} {refs(3, 10)}", "12")}, 12, {1: 1, 2: 2, 4: 2, 5: 3, 12: 10}
    yield "one node twice", {2: node("3 0 R 3 0 R", "6"), 3: node(refs(1, 3), "3", "")}, 6, {1: 1, 3: 3, 4: 1, 6: 3}
    yield "kids behind a reference", {2: f"<< /Type /Pages /Count 10 {BOX} /Kids 50 0 R >>", 50: f"[{refs(1, 10)}]"}, 10, all_ten
    yield "one kid without brackets", {2: f"<< /Type /Pages /Count 1 {BOX} /Kids {PAGE + 7} 0 R >>"}, 1, {1: 7}
    yield "the root itself first", {2: node(f"2 0 R {refs(1, 10)}", "10")}, 10, all_ten
    yield "a circle at the end", halves(two=refs(6, 9) + " 2 0 R"), 10, {1: 1, 9: 9, 10: None}
    yield "a page as the root", {2: page(3, "/Type /Page " + BOX)}, 1, {1: 3}
    yield "a page without a type", {2: page(3, BOX)}, 1, {1: 3}
    # A chain with one page per node, without a right count anywhere.
    chain = {2: node(f"{PAGE + 1} 0 R 100 0 R", "")}
    chain |= {i: node(f"{PAGE + i % 10 + 1} 0 R {i + 1} 0 R", "1", "") for i in range(100, 5100)}
    yield "a wrong chain", chain | {5100: page(4)}, 5002, {1: 1, 2: 1, 3: 2, 5000: 9, 5001: 10, 5002: 4}
    # Names with escapes, and remarks between the kids.
    other = {i: text.replace("/T", "/#54").replace("/Kids", "/Kid#73") for i, text in chain.items()}
    other = {i: text.replace(" 0 R", " %R\n0 %(\nR") for i, text in other.items()} | {5100: page(4)}
    yield "a chain in another spelling", other, 5002, {1: 1, 2: 1, 3: 2, 5000: 9, 5001: 10, 5002: 4}
    # As many kids as pages, but one of them is empty and one has two.
    kids = [f"{PAGE + n % 10 + 1} 0 R" for n in range(20000)]
    yield "a long list", {2: node(" ".join(kids), "20000")}, 20000, {n: (n - 1) % 10 + 1 for n in (1, 9876, 20000)}
    kids[5000:5000], kids[12000:12000] = ["3 0 R"], ["4 0 R"]
    nodes = {3: node("", "0", ""), 4: node(refs(3, 4), "2", "")}
    wanted = {5000: 10, 5001: 1, 11999: 9, 12000: 3, 12001: 4, 12002: 10, 20002: 10}
    for count in ("20002", "0"):
        yield f"a long list, {count}", nodes | {2: node(" ".join(kids), count)}, 20002, wanted


def heights():
    """The MediaBox of the root, of a node and of the page, and which counts."""
    box = "/MediaBox [0 0 16 {}]".format
    for root, middle, own, high in (
        (box(3), "", "", 3),
        (box(3), box(5), "", 5),
        (box(3), box(5), box(7), 7),
        (box(3), "/MediaBox null", "/MediaBox null", 3),
        (box(3), box(5), "/MediaBox 99 0 R", 5),
        (box(3), "/MediaBox 50 0 R", "/MediaBox 0 0 R", 6),
        ("", "/MediaBox [16 9 0 0]", "", 9),
        (box(3), box(5), "/CropBox [0 0 16 2]", 2),
        (box(3) + " /CropBox [0 0 16 2]", box(5), "/CropBox null", 2),
        (box(9), "", "/CropBox [0 20 16 30]", 9),
    ):
        for count in ("1", "0"):  # by the short way and by the long one
            changes = {2: node("3 0 R", "1", root), 3: node(f"{PAGE + 1} 0 R", count, middle), 50: "[0 0 16 6]"}
            yield f"{root}, {middle}, {own}", changes | {PAGE + 1: page(1, "/Type /Page " + own)}, high


def look(path):
    """The number and the height, or None if there is no picture."""
    if not path.exists():
        return None
    head, rgb = path.read_bytes().split(b"\n255\n", 1)
    path.unlink()
    width, high = map(int, head.split()[1:])
    assert width == WIDTH and len(rgb) == 3 * width * high
    return sum((rgb[3 * i] < 128) << i for i in range(width)), high


def draw(binary, work, pdf, pages):
    """How many pages are there, and what do these show?"""
    path = work / "case.pdf"
    path.write_bytes(pdf)
    command = [Path(binary).resolve(), path, str(WIDTH), work / "out", *map(str, pages)]
    result = subprocess.run(command, capture_output=True, timeout=30, check=False)
    assert result.returncode in (0, 1) and not result.stderr
    count = next(v.get("paginas") for v in map(json.loads, result.stdout.splitlines()) if v["paso"] == "abrir")
    return count, {n: look(work / f"out_p{n}.ppm") for n in pages}


def main(binary):
    done = 0
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        for title, changes, count, wanted in cases():
            wanted = {n: v and (v, HIGH) for n, v in wanted.items()}
            for more in ({}, MANY):
                assert draw(binary, work, tree(changes | more), wanted) == (count, wanted), title
                done += 1
        for title, changes, high in heights():
            for more in ({}, MANY):
                assert draw(binary, work, tree(changes | more), [1]) == (1, {1: (1, high)}), title
                done += 1
        # Nine million pages in a small file, as its nodes come again and again. It is not worth counting them.
        kids = {2: node(3000 * "3 0 R ", ""), 3: node(3000 * f"{PAGE + 4} 0 R ", "", "")}
        for more in ({}, MANY):
            count, seen = draw(binary, work, tree(kids | more), [1, 5000])
            assert 5000 <= count < 100000 and seen == {1: (4, HIGH), 5000: (4, HIGH)}, count
            done += 1
    print(done, "page trees read")


if __name__ == "__main__":
    main(sys.argv[1])
