# SPDX-License-Identifier: AGPL-3.0-or-later
"""JPEGs whose coefficients come in many scans: any order and depth, scans that end early or go on for too long, and large
pictures shown small. The expected samples are calculated from the coefficients here."""

import math
import random
import sys
import tempfile
from pdfwriter import document, render, stream

ZIGZAG = sorted(range(64), key=lambda k: (k // 8 + k % 8, k % 8 if (k // 8 + k % 8) % 2 == 0 else k // 8))
QUANT = 3
WAVES = [[math.cos((2 * x + 1) * k * math.pi / 16) * (0.5 if k else 0.5 / 2**0.5) for k in range(8)] for x in range(8)]
# The scans of a file: their component or all, the first and last coefficient, and the bits known before and after.
WHOLE = [(None, 0, 0, 0, 0), (0, 1, 63, 0, 0)]
BANDS = [(None, 0, 0, 0, 0), (0, 10, 63, 0, 0), (0, 1, 9, 0, 0)]
STEPS = [(None, 0, 0, 0, 1), (0, 1, 5, 0, 2), (None, 0, 0, 1, 0), (0, 6, 63, 0, 2), (0, 1, 63, 2, 1), (0, 1, 63, 1, 0)]
COLORS = [(None, 0, 0, 0, 1), (2, 1, 63, 0, 1), (0, 1, 63, 0, 0), (1, 1, 63, 0, 0), (1, 0, 0, 1, 0), (2, 1, 63, 1, 0)]
COLORS += [(0, 0, 0, 1, 0), (2, 0, 0, 1, 0)]


def part(mark, data):
    return bytes((0xFF, mark)) + (len(data) + 2).to_bytes(2, "big") + data


def number(v):
    """How many bits a value has, and these bits."""
    size = abs(v).bit_length()
    return size, f"{v if v > 0 else v + (1 << size) - 1:0{size}b}" if size else ""


def symbol(v):
    """Every symbol of the tables for the steps between coefficients has eight bits."""
    return f"{SYMBOLS.index(v):08b}"


SYMBOLS = [0xF0] + [r << 4 | s for r in range(16) for s in range(11) if r << 4 | s != 0xF0]


def means(blocks, scan, before):
    """The first coefficients of blocks that follow each other."""
    _, _, _, high, low = scan
    out = []
    for c, block in blocks:
        value = block[0] >> low
        if high:
            out.append(str(value & 1))
            continue
        size, bits = number(value - before.get(c, 0))
        before[c] = value
        out.append(f"{size:04b}" + bits)
    return out


def steps(block, scan):
    """The other coefficients of a block, those that were nothing before in the order of the scan."""
    _, first, last, high, low = scan
    out, late, run = "", "", 0
    values = [abs(block[k]) >> low for k in range(64)]
    new = [k for k in range(first, last + 1) if (values[k] == 1 if high else values[k])]
    for k in range(first, last + 1):
        old = high and values[k] > 1
        if not old and not values[k]:
            run += 1
            continue
        while run > 15 and new and k <= new[-1]:
            out, late, run = out + symbol(0xF0) + late, "", run - 16
        if old:
            late += str(values[k] & 1)
            continue
        size, bits = number(values[k] if block[k] > 0 else -values[k])
        out, late, run = out + symbol(run << 4 | size) + bits + late, "", 0
    return out + (symbol(0) + late if run or late else "")


def jpeg(planes, wide, high, scans, cut=None, more=None):
    """planes: blocks of coefficients in zigzag order, row by row, all of one size. cut: so many blocks of a scan are
    there, for scans of some numbers; more: bytes that follow the data of a scan."""
    n = len(planes)
    out = b"\xff\xd8" + part(0xDB, b"\0" + bytes([QUANT]) * 64)
    head = (8 * high).to_bytes(2, "big") + (8 * wide).to_bytes(2, "big")
    out += part(0xC2, b"\x08" + head + bytes([n]) + b"".join(bytes((i + 1, 0x11, 0)) for i in range(n)))
    out += part(0xC4, b"\0" + bytes((0, 0, 0, 12)) + bytes(12) + bytes(range(12)))
    out += part(0xC4, b"\x10" + bytes((0, 0, 0, 0, 0, 0, 0, len(SYMBOLS))) + bytes(8) + bytes(SYMBOLS))
    for i, scan in enumerate(scans):
        of, first, last, above, low = scan
        of = range(n) if of is None else [of]
        out += part(0xDA, bytes([len(of)]) + b"".join(bytes((c + 1, 0)) for c in of) + bytes((first, last, above << 4 | low)))
        if first:
            bits = [steps(block, scan) for block in planes[of[0]]]
        else:
            bits = means([(c, planes[c][k]) for k in range(wide * high) for c in of], scan, {})
        bits = "".join(bits[: (cut or {}).get(i)])
        bits += "1" * (-len(bits) % 8)
        out += int("1" + bits, 2).to_bytes(len(bits) // 8 + 1, "big")[1:].replace(b"\xff", b"\xff\0") + (more or {}).get(i, b"")
    return out + b"\xff\xd9"


def after(block, i, c, scans, cut):
    """What the scans tell about block i of a component."""
    known = [0] * 64
    for n, (of, first, last, _, low) in enumerate(scans):
        if of in (None, c) and i < cut.get(n, i + 1):
            for k in range(first, last + 1):
                known[k] = block[k] >> low << low if not k or block[k] > 0 else -(-block[k] >> low << low)
    return known


def samples(block):
    grid = [[0] * 8 for _ in range(8)]
    for k, v in zip(ZIGZAG, block):
        grid[k // 8][k % 8] = QUANT * v
    rows = [[sum(a * b for a, b in zip(r, w)) for w in WAVES] for r in grid]
    return [[128 + sum(rows[k][x] * w[k] for k in range(8)) for x in range(8)] for w in WAVES]


def picture(data, wide, high, colors, side):
    space = "/DeviceGray" if colors == 1 else "/DeviceRGB"
    fields = f"/Type /XObject /Subtype /Image /Width {wide} /Height {high} /BitsPerComponent 8 /ColorSpace {space}"
    fields += " /Filter /DCTDecode /DecodeParms << /ColorTransform 0 >>"
    box = side, round(side * high / wide)
    pdf = document(f"{box[0]} 0 0 {box[1]} 0 0 cm /I Do", [stream(data, fields, False)], "/XObject << /I 4 0 R >>", box)
    size = render(work, sys.argv[1], pdf, side)
    assert size and size[:2] == box, (size and size[:2], box)
    return size[2]


def check(rng, scans, cut=None, more=None, colors=1):
    """Every sample of a small picture."""
    planes = []
    for _ in range(colors):
        planes.append([])
        for _ in range(WIDE * HIGH):
            block = [rng.randint(-250, 250)] + [0] * 63
            for _ in range(rng.randint(0, 9)):
                block[min(63, 1 + int(rng.expovariate(0.12)))] = rng.choice((-1, 1)) * int(1 + rng.expovariate(0.25))
            planes[-1].append(block)
    page = picture(jpeg(planes, WIDE, HIGH, scans, cut, more), 8 * WIDE, 8 * HIGH, colors, 8 * WIDE)
    # The block in which the data end has bits of the filling behind them.
    torn = (cut or {}).values()
    for c, plane in enumerate(planes):
        for i, block in enumerate(plane):
            if i in torn:
                continue
            want = samples(after(block, i, c, scans, cut or {}))
            for y in range(8):
                for x in range(8):
                    at = 3 * ((i // WIDE * 8 + y) * 8 * WIDE + i % WIDE * 8 + x) + c
                    off = abs(page[at] - min(255, max(0, want[y][x])))
                    assert off < 1.01, (scans, cut, more, "component", c, "block", i, (x, y), page[at], want[y][x])


def small(rng, damaged):
    """A picture of which every pixel shows nine blocks. Then only their means count."""
    n = 48
    means = [[rng.randint(-200, 200)] + [rng.randint(-5, 5) for _ in range(5)] + [0] * 58 for _ in range(n * n)]
    data = jpeg([means], n, n, WHOLE)
    if damaged:
        at = data.rindex(b"\xff\xda") + 10
        data = data[:at] + bytes(rng.randrange(255) for _ in range(2000)) + b"\xff\xd9"
    page = picture(data, 8 * n, 8 * n, 1, n // 3)
    for i in range((n // 3) ** 2):
        x, y = i % (n // 3) * 3, i // (n // 3) * 3
        want = 128 + sum(means[(y + k // 3) * n + x + k % 3][0] for k in range(9)) * QUANT / 8 / 9
        assert abs(page[3 * i] - want) < 1.01, ("small", damaged, i, page[3 * i], want)


def narrow(rng, factors):
    """Four pixels across have two samples of colour, and each of these counts for its own two pixels."""
    planes = [[[rng.randint(-90, 90) for _ in range(3)] + [0] * 61] for _ in range(3)]
    data = jpeg(planes, 1, 1, [(c, 0, 0, 0, 0) for c in range(3)] + [(c, 1, 63, 0, 0) for c in range(3)])
    data = data.replace(b"\x08\0\x08\0\x08\x03\x01\x11", b"\x08\0\x04\0\x04\x03\x01" + bytes([factors]))
    page = picture(data, 4, 4, 3, 64)
    for c, (block,) in enumerate(planes):
        want = samples(block)
        for y in range(4):
            for x in range(4):
                v = want[y >> (c and factors & 15 > 1)][x >> (c and factors >> 4 > 1)]
                got = page[3 * ((16 * y + 8) * 64 + 16 * x + 8) + c]
                assert abs(got - min(255, max(0, v))) < 1.01, ("narrow", factors, c, (x, y), got, v)


def vast(wide, high):
    """More than a thousand million samples, in stripes from the left to the right."""
    blocks = [(0, [(200 if x * 16 // wide % 2 else -200) * (x < wide - 1)]) for x in range(wide)]
    rows = 8 * "".join(means(blocks, WHOLE[0], {}))
    data = jpeg([[[0] * 64]], 1, 1, WHOLE[:1])
    size = (8 * high).to_bytes(2, "big") + (8 * wide).to_bytes(2, "big")
    scan = data.index(b"\xff\xda") + 10
    data = data[:scan].replace(b"\x08\x00\x08\x00\x08\x01", b"\x08" + size + b"\x01")
    data += int("1" + rows, 2).to_bytes(len(rows) // 8 + 1, "big")[1:].replace(b"\xff", b"\xff\0") * (high // 8) + b"\xff\xd9"
    page = picture(data, 8 * wide, 8 * high, 1, 64)
    for y in 0, 20, 47:
        for x in range(2, 64, 4):
            want = 128 + (200 if x // 4 % 2 else -200) * QUANT / 8
            assert abs(page[3 * (y * 64 + x)] - want) < 1.01, ("vast", x, y, page[3 * (y * 64 + x)], want)


WIDE, HIGH = 8, 6

if __name__ == "__main__":
    rng = random.Random(20261228)
    with tempfile.TemporaryDirectory() as work:
        for scans in WHOLE, BANDS, STEPS:
            last = len(scans) - 1
            check(rng, scans)
            check(rng, scans, {last: 20})
            check(rng, scans, {last: 0})
            check(rng, scans, more={0: b"\x12\x34\x56", last: b"\x78\xff\0\x9a"})
            check(rng, scans, more={0: b"\xff\xd3\x11\x22"})
        check(rng, WHOLE, {0: 20})
        check(rng, STEPS, {2: 20})
        check(rng, COLORS, colors=3)
        check(rng, COLORS, {2: 7, 7: 30}, colors=3)
        narrow(rng, 0x21)
        narrow(rng, 0x22)
        small(rng, False)
        small(rng, True)
        vast(5008, 3760)
    print("JPEGs with many scans, short and long ones passed", flush=True)
