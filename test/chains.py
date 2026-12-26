#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Page trees where every node holds a page and the rest of the tree, in object
streams without order: each page asked for has its own colour, size and turn.
Usage: chains.py ENGINE [PAGES]"""

import random
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

SIZES = [(16, 16), (16, 8), (8, 16)]


class Tree:
    """Nodes 0 ... n-1 from the root down, with where the page stands among the kids."""

    def __init__(self, n, side, rng, odd=0):
        self.n, self.rng = n, rng
        numbers = list(range(10, 10 + 3 * n))
        rng.shuffle(numbers)
        self.node, self.page, self.text = numbers[:n], numbers[n : 2 * n], numbers[2 * n :]
        self.first = [side(k) for k in range(n)]  # the page comes first
        self.box = {k: rng.choice(SIZES) for k in range(0, n, rng.randrange(700, 900))}
        self.turn = {k: rng.choice([0, 90]) for k in range(1, n, rng.randrange(900, 1100))}
        self.odd = odd

    def order(self):
        before, after = [], []
        for k in range(self.n):
            (before if self.first[k] else after).append(k)
        return before + after[::-1]

    def color(self, k):
        return (k % 251, k // 251 % 251, 7 * k % 253)

    def objects(self):
        for k in range(self.n):
            kids = [f"{self.page[k]} 0 R"]
            if k + 1 < self.n:
                kids.insert(1 if self.first[k] else 0, f"{self.node[k + 1]} 0 R")
            pairs = ["/Type /Pages", f"/Count {self.n - k}", "/Kids [" + " ".join(kids) + "]"]
            if k:
                pairs.append(f"/Parent {self.node[k - 1]} 0 R")
            self.rng.shuffle(pairs)
            if k in self.box:
                pairs.append("/MediaBox [0 0 %d %d]" % self.box[k])
            if k in self.turn:
                pairs.append(f"/Rotate {self.turn[k]}")
            if self.odd and k % self.odd == 5:
                pairs.insert(1, "% a note\n/Note (>>)")
            yield self.node[k], "<<" + self.rng.choice(["", " "]).join(pairs) + ">>"
            yield self.page[k], f"<</Type/Page/Parent {self.node[k]} 0 R/Contents {self.text[k]} 0 R>>"

    def expected(self, number, side):
        k = self.order()[number - 1]
        w, h = self.box[max(j for j in self.box if j <= k)]
        if [0, *(self.turn[j] for j in sorted(self.turn) if j <= k)][-1]:
            w, h = h, w
        w, h = w * side // max(w, h), h * side // max(w, h)
        return w, h, self.color(k)


class File:
    def __init__(self, tree):
        self.out, self.rows, self.top, self.prev = bytearray(b"%PDF-1.7\n"), {}, 10 + 3 * tree.n, 0
        self.root = tree.node[0]
        self.put(1, b"<< /Type /Catalog /Pages %d 0 R >>" % self.root)
        for k in range(tree.n):
            self.put(
                tree.text[k],
                stream_of(b"%.5f %.5f %.5f rg 0 0 99 99 re f" % tuple((c + 0.01) / 255 for c in tree.color(k))),
            )

    def put(self, number, body):
        self.rows[number] = (1, len(self.out), 0)
        self.out += b"%d 0 obj\n" % number + body + b"\nendobj\n"

    def pack(self, objects, listed=True, size=500):
        for i in range(0, len(objects), size):
            part, text, head = objects[i : i + size], bytearray(), []
            for number, body in part:
                head.append(f"{number} {len(text)}")
                text += body.encode() + b"\n"
            head = (" ".join(head) + "\n").encode()
            if listed:
                for j, (number, _) in enumerate(part):
                    self.rows[number] = (2, self.top, j)
            self.put(self.top, stream_of(head + text, b"/Type /ObjStm /N %d /First %d " % (len(part), len(head))))
            self.top += 1

    def close(self):
        at, number = len(self.out), self.top
        self.top += 1
        self.rows[number] = (1, at, 0)
        runs, rows = [], bytearray()
        for k in sorted(self.rows):
            if not runs or runs[-1][0] + runs[-1][1] != k:
                runs.append([k, 0])
            runs[-1][1] += 1
            a, b, c = self.rows[k]
            rows += bytes([a]) + b.to_bytes(4, "big") + c.to_bytes(2, "big")
        extra = b"/Type /XRef /Size %d /W [1 4 2] /Root 1 0 R /Index [%s] " % (
            self.top,
            " ".join(f"{a} {b}" for a, b in runs).encode(),
        )
        if self.prev:
            extra += b"/Prev %d " % self.prev
        self.out += b"%d 0 obj\n" % number + stream_of(bytes(rows), extra) + b"\nendobj\nstartxref\n%d\n%%%%EOF\n" % at
        self.prev, self.rows = at, {}
        return bytes(self.out)


def stream_of(data, extra=b""):
    packed = zlib.compress(data, 1)
    return b"<< " + extra + b"/Filter /FlateDecode /Length %d >>\nstream\n" % len(packed) + packed + b"\nendstream"


def files(n, rng):
    for name, side in (
        ("second", lambda k: True),
        ("first", lambda k: False),
        ("mixed", lambda k: rng.random() < 0.5),
        ("few", lambda k: k % 3000 != 2999),
    ):
        t = Tree(n, side, rng)
        f = File(t)
        objects = list(t.objects())
        rng.shuffle(objects)
        f.pack(objects)
        yield name, t, f.close()
    t = Tree(n, lambda k: True, rng, odd=1500)
    f = File(t)
    objects = list(t.objects())
    rng.shuffle(objects)
    f.pack(objects)
    yield "notes", t, f.close()
    # Nodes that nobody refers to any more, or that a newer part of the file replaces.
    for name in "twice", "orphans", "newer":
        t = Tree(n, lambda k: True, rng)
        f = File(t)
        objects = list(t.objects())
        rng.shuffle(objects)
        old = [
            (
                number,
                body.replace("/Kids [", "/Kids [9 0 R ") if rng.random() < 0.5 else body.replace("/Count ", "/Count 1"),
            )
            for number, body in objects
            if "/Pages" in body
        ][:2000]
        if name == "twice":
            f.pack(old, listed=False)
        if name == "orphans":
            f.pack([(f.top + 1000 + i, body) for i, (_, body) in enumerate(old)])
        if name == "orphans":
            f.top += 5000
        if name == "newer":
            f.pack(old + [o for o in objects if o[0] not in dict(old)])
            f.close()
            f.pack([o for o in objects if o[0] in dict(old)])
        else:
            f.pack(objects)
        yield name, t, f.close()


def draw(engine, path, number, side):
    out = path.with_name("out")
    subprocess.run(
        [Path(engine).resolve(), path, str(side), out, str(number)], stdout=subprocess.DEVNULL, timeout=60, check=True
    )
    _, size, _, data = path.with_name(f"out_p{number}.ppm").read_bytes().split(b"\n", 3)
    w, h = map(int, size.split())
    assert data == data[:3] * (w * h)
    return w, h, tuple(data[:3])


if __name__ == "__main__":
    engine, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12000
    rng = random.Random(5)
    done = 0
    with tempfile.TemporaryDirectory() as d:
        for name, tree, pdf in files(n, rng):
            path = Path(d) / "chain.pdf"
            path.write_bytes(pdf)
            for number in (1, 2, n // 3, n // 2, n - 1000, n - 1, n):
                got, want = draw(engine, path, number, 16), tree.expected(number, 16)
                assert got == want, (name, number, got, want)
                done += 1
    print(done, "pages of chains passed")
