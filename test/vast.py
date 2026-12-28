# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pictures with more samples than are kept, beside small pictures that look the same: slanted ones, some that are
very long or have very long rows, masks and stencils, and parts of a picture that is larger than the page."""

from itertools import zip_longest
import random
import resource
import struct
import sys
import tempfile
import zlib

from large import CHAIN, KINDS, MIXED, SIDE, differences, filtered, samples
from packings import joined, runs, words
from pdfwriter import document, render, stream


def lzw(data):
    """With an empty table and whole bytes at the end, so that it can be repeated."""
    codes, width = words(data)
    codes.append((256, width))
    return joined(codes + [(256, 9)] * (-sum(size for _, size in codes) % 8))


CODERS = {"LZW": (lzw, joined([(257, 9)])), "RunLength": (lambda data: runs(data)[:-1], b"\x80")}


def repeated(small, bits, across, down, predictor, kinds, coder, behind):
    """The data of all rows and what follows them, encoded if it is not for Flate. Nothing at all if that is None."""
    pack, end = CODERS.get(coder, (bytes, b""))
    times = across if bits >= 8 else across * bits // 8
    data, above = [], [bytes(len(small[0][0]))] * len(small[0])
    for row in small:
        made = {}
        for i in range(min(down, len(kinds) + 1)):
            if predictor == 1:
                made[i] = b"".join(v * times for v in row)
            elif predictor == 2:
                made[i] = differences(row, bits, times)
            else:
                made[i] = filtered(kinds[i - 1] if i else 0, row, row if i else above, times)
        data.append(pack(made[0]))
        part = pack(b"".join(made[i] for i in range(1, len(made))))
        rest = down - 1
        if rest:
            data.append(part * (rest // (len(made) - 1)))
            data += [pack(made[i + 1]) for i in range(rest % (len(made) - 1))]
        above = row
    return b"".join(data) + (b"" if behind is None else pack(behind) + end)


def fax(small, down):
    """Group 4, 2560 samples for each: the runs of a new row, and then one bit for each change in the rows that repeat it."""
    codes = ""
    for row in small:
        colors = [255] + [v[0] for v in row]
        edges = [i for i in range(len(row)) if colors[i] != colors[i + 1]]
        lengths = [b - a for a, b in zip([0] + edges, edges + [len(row)])]
        for white, black in zip_longest(lengths[::2], lengths[1::2], fillvalue=0):
            codes += "001" + white * "000000011111" + "00110101" + black * "000000011111" + "0000110111"
        codes += "1" * (len(edges) + 1) * (down - 1)
    return joined([(int(codes, 2), len(codes))])


def scan(small, down):
    """A page of JBIG2, 2560 samples for each: regions as wide as the page, one below the other, encoded like a fax."""
    width = 2560 * len(small[0])
    parts = [(48, struct.pack(">4IBH", width, len(small) * down, 0, 0, 0, 0))]
    for i in range(0, len(small), 20):
        rows = small[i:i + 20]
        parts.append((38, struct.pack(">4I2B", width, len(rows) * down, 0, i * down, 0, 1) + fax(rows, down)))
    return segments(parts)


def flat(small, across, down, short):
    """A JPEG whose blocks have one colour each: the first of a sample says how it differs from the one before.
    The last blocks may lack a few columns."""
    last, rows = [128] * len(small[0][0]), []

    def step(v):
        codes = ""
        for c, value in enumerate(v):
            gap = 8 * (value - last[c])
            size = abs(gap).bit_length()
            codes += f"{15 + size:05b}{gap if gap > 0 else gap + (1 << size) - 1:0{size}b}0" if gap else "00"
            last[c] = value
        return codes

    for row in small:
        for times in (1, down // 8 - 1):
            rows.append("".join(step(v) + "00" * len(v) * (across // 8 - 1) for v in row) * times)
    bits = "".join(rows)
    bits += "1" * (-len(bits) % 8)
    data = int(bits, 2).to_bytes(len(bits) // 8, "big").replace(b"\xff", b"\xff\0")
    n = len(last)
    size = struct.pack(">B2HB", 8, len(small) * down, len(small[0]) * across - short, n)
    parts = [
        (0xDB, b"\0" + b"\1" * 64),
        (0xC0, size + b"".join(bytes((i, 0x11, 0)) for i in range(n))),
        (0xC4, b"\0\1\0\0\0\x0b" + bytes(11) + bytes(range(12))),
        (0xC4, b"\x10\1" + bytes(16)),
        (0xDA, bytes([n]) + b"".join(bytes((i, 0)) for i in range(n)) + b"\0\x3f\0"),
    ]
    return b"\xff\xd8" + b"".join(struct.pack(">BBH", 255, mark, len(v) + 2) + v for mark, v in parts) + data + b"\xff\xd9"


def segments(parts):
    return b"".join(struct.pack(">I3BI", i, kind, 0, 1, len(data)) + data for i, (kind, data) in enumerate(parts))


def lines(rows):
    """A page of JBIG2 with a region of its own for each row of 1000 samples, all with the same data."""
    data = bytes.fromhex("000003fffdff02fefefe84c73b4012ffac")
    parts = [(48, struct.pack(">4IBH", 1000, rows, 0, 0, 0, 0))]
    parts += [(38, struct.pack(">4I", 1000, 1, 0, i) + data) for i in range(rows)]
    fields = f"/Type /XObject /Subtype /Image /Width 1000 /Height {rows} /BitsPerComponent 1 /ColorSpace /DeviceGray"
    return stream(segments(parts), fields + " /Filter /JBIG2Decode", compress=False)


def picture(small, comps, bits, space, across, down, predictor=1, kinds=(0,), fields="", coder=None, behind=b"", short=0):
    """across by down samples of the large picture for each of the small one."""
    width, height = len(small[0]) * across - short, len(small) * down
    if predictor > 1:
        fields += f" /DecodeParms << /Predictor {predictor} /Colors {comps} /BitsPerComponent {bits} /Columns {width} >>"
    elif coder == "CCITTFax":
        fields += f" /DecodeParms << /K -1 /Columns {width} >>"
    fields += f" /Type /XObject /Subtype /Image /Width {width} /Height {height} /BitsPerComponent {bits}"
    if space:
        fields += f" /ColorSpace {space}"
    if coder in BILEVEL:
        data = BILEVEL[coder](small, down)
    elif coder == "DCT":
        data = flat(small, across, down, short)
    else:
        data = repeated(small, bits, across, down, predictor, kinds, coder, behind)
    return stream(data if coder else zlib.compress(data, 1), fields + f" /Filter /{coder or 'Flate'}Decode", compress=False)


BILEVEL = {"CCITTFax": fax, "JBIG2": scan}


def cut(rows, cols, count):
    return [row[:cols] for row in rows[:count]]


FILL, SLANTED, STEEP = "40 0 0 50 0 0", "28 12 -13 30 14 4", "9 33 -24 -8 28 12"
ZOOMED, SAMPLES, TALL = "400 0 0 500 -200 -240", "4000 0 0 4500 -2000 -2200", "40 0 0 2000 0 -900"
# Three inks under a fourth one.
INKS = stream(
    "{ 1 exch sub 4 1 roll 1 exch sub 3 index mul 4 1 roll 1 exch sub 2 index mul 4 1 roll 1 exch sub mul 3 1 roll }",
    "/FunctionType 4 /Domain [0 1 0 1 0 1 0 1] /Range [0 1 0 1 0 1]",
)
CASES = [  # kind, columns and rows of the small picture, times across and down, more about the picture, its place
    ("rgb8", 60, 75, 100, 80, dict(predictor=15, kinds=MIXED), SLANTED),
    ("gray8", 60, 75, 120, 100, dict(predictor=2), STEEP),
    ("indexed4", 60, 75, 120, 100, {}, SLANTED),
    ("rgb8", 60, 75, 100, 80, dict(fields="/Mask [0 120 40 255 0 200]"), SLANTED),
    ("rgb8", 60, 75, 200, 160, {}, ZOOMED),
    ("rgb8", 60, 75, 96, 80, dict(predictor=15, kinds=MIXED), SAMPLES),
    ("gray8", 60, 75, 800, 10, dict(predictor=15, kinds=CHAIN), TALL),
    ("rgb8", 1, 75, 1, 60000, dict(predictor=15, kinds=MIXED), FILL),
    ("rgb8", 2, 75, 1, 40000, dict(predictor=12, kinds=(2,)), SLANTED),
    ("cmyk8", 3, 75, 4, 20000, dict(predictor=15, kinds=CHAIN), FILL),
    ("gray16", 1, 75, 2, 60000, dict(predictor=2), "-40 0 0 -50 40 50"),
    ("indexed8", 5, 75, 1, 50000, {}, FILL),
    ("gray1", 1, 75, 8, 60000, {}, FILL),
    ("gray8", 1, 75, 1, 120000, dict(predictor=15, kinds=MIXED), FILL),
    ("indexed4", 1, 75, 2, 120000, dict(predictor=2), "-40 0 0 50 40 0"),
    ("rgb8", 60, 1, 60000, 1, dict(predictor=15, kinds=MIXED), FILL),
    ("rgb8", 60, 1, 60000, 5, dict(predictor=15, kinds=(1, 2, 3, 4)), FILL),
    ("rgb8", 60, 3, 60000, 1, dict(predictor=14, kinds=(4,)), SLANTED),
    ("cmyk8", 60, 2, 45000, 1, dict(predictor=2), FILL),
    ("rgb16", 60, 2, 30000, 2, dict(predictor=15, kinds=(3, 4, 2, 1)), FILL),
    ("gray16", 60, 1, 90000, 2, dict(predictor=2), "0 50 -40 0 40 0"),
    ("indexed8", 60, 2, 120000, 1, dict(predictor=15, kinds=CHAIN), FILL),
    ("indexed4", 60, 1, 240000, 2, {}, FILL),
    ("gray4", 60, 1, 300000, 3, dict(predictor=2, fields="/Decode [1 0]"), FILL),
    ("gray1", 60, 2, 600000, 1, dict(predictor=15, kinds=(1, 2)), FILL),
    ("cmyk16", 60, 75, 32, 32, dict(predictor=15, kinds=CHAIN), FILL),
    ("lab8", 60, 75, 40, 40, dict(predictor=2), FILL),
    ("spot16", 60, 75, 100, 80, {}, SLANTED),
    ("inks8", 60, 75, 100, 80, dict(predictor=15, kinds=MIXED), FILL),
    ("inks8", 60, 2, 45000, 1, dict(fields="/Mask [0 200 40 255 0 200 30 255]"), FILL),
    ("indexed4", 60, 75, 128, 100, dict(predictor=2, fields="/Mask [3 9]"), FILL),
    ("gray16", 60, 75, 60, 60, dict(fields="/Mask [9000 40000]"), FILL),
    ("rgb8", 60, 1, 60000, 5, dict(predictor=15, kinds=CHAIN, fields="/Mask [0 160 40 255 0 200]"), FILL),
    ("rgb8", 60, 75, 40, 50, dict(predictor=15, kinds=(4, 1, 2), coder="LZW"), FILL),
    ("gray8", 60, 75, 100, 90, dict(coder="LZW"), SLANTED),
    ("cmyk8", 60, 75, 30, 60, dict(coder="RunLength"), FILL),
    ("indexed4", 60, 1, 240000, 2, dict(coder="RunLength"), FILL),
    ("rgb8", 60, 75, 100, 80, dict(predictor=15, kinds=MIXED, behind=b"\5" * 100000), FILL),
    ("gray8", 60, 75, 120, 100, dict(behind=b"\n"), SLANTED),
    ("rgb8", 60, 1, 60000, 5, dict(predictor=15, kinds=CHAIN, behind=b"\n"), FILL),
    ("gray8", 60, 75, 100, 90, dict(coder="LZW", behind=b"\n"), FILL),
    ("rgb8", 60, 75, 40, 50, dict(predictor=15, kinds=MIXED, coder="LZW", behind=None), FILL),
    ("gray8", 60, 75, 100, 90, dict(coder="RunLength", behind=None), SLANTED),
    ("gray1", 60, 75, 2560, 100, dict(coder="CCITTFax"), FILL),
    ("gray1", 60, 75, 2560, 100, dict(coder="CCITTFax", fields="/Decode [1 0]"), SLANTED),
    ("gray1", 60, 75, 2560, 100, dict(coder="JBIG2"), FILL),
    ("gray1", 60, 75, 2560, 100, dict(coder="JBIG2", fields="/Decode [1 0]"), SLANTED),
    ("gray8", 60, 75, 72, 112, dict(coder="DCT"), SLANTED),
    ("rgb8", 60, 75, 104, 80, dict(coder="DCT", fields="/DecodeParms << /ColorTransform 0 >>"), STEEP),
    ("rgb8", 60, 75, 200, 160, dict(coder="DCT", fields="/DecodeParms << /ColorTransform 0 >>"), FILL),
    ("gray8", 60, 75, 208, 80, dict(coder="DCT", short=1), SLANTED),
]
MASKS = [  # the colours of a picture and its mask: times across and down for each. 0: there are no colours
    ("stencil", 0, 0, 400, 300, FILL),
    ("stencil", 0, 0, 400, 300, SLANTED),
    ("stencil", 0, 0, 5000000, 1, FILL),
    ("SMask", 100, 80, 100, 80, FILL),
    ("SMask", 1, 1, 100, 80, SLANTED),
    ("SMask", 100, 80, 1, 1, SLANTED),
    ("SMask", 1, 1, 1, 600000, FILL),
    ("Mask", 1, 1, 400, 300, FILL),
    ("Mask", 100, 80, 400, 300, SLANTED),
]

AGAIN = [0, 4, 37, len(CASES) + 1, len(CASES) + 3]  # these are drawn through many windows, too


def page(images, matrix, windows):
    """A picture on the page, drawn once or once for each window."""
    code = f"q {matrix} cm /X Do Q"
    if windows:
        code = "\n".join(f"q {x} {y} 10 10 re W n {code} Q" for x in range(0, 40, 10) for y in range(0, 50, 10))
    return document(f"0 .4 .8 rg 0 0 50 50 re f .9 .1 .2 rg {code}", images, "/XObject << /X 4 0 R >>", (40, 50))


def pages(number, windows=False):
    """The page with the large picture and the one with the small picture."""
    rng = random.Random(number)
    if number < len(CASES):
        name, cols, rows, across, down, ways, matrix = CASES[number]
        few, *kind = samples(name, rng)
        few = cut(few, cols, rows)
        least, fields = max(1, 8 // KINDS[name][1]), ways.get("fields", "")
        return [page([p, INKS], matrix, windows) for p in (picture(few, *kind, across, down, **ways),
                                                           picture(few, *kind, least, 1, fields=fields))]
    name, across, down, wide, high, matrix = MASKS[number - len(CASES)]
    colors, *kind = samples("rgb8", rng)
    veil, *depth = samples("gray8" if name == "SMask" else "gray1", rng)
    if max(wide, high) > 1000:
        veil = cut(veil, 60 if wide > 1000 else 1, 75 if high > 1000 else 1)
    result = []
    for large in (True, False):
        fields = "" if name == "SMask" else "/ImageMask true"
        space = "/DeviceGray" if name == "SMask" else None
        size = (wide, high) if large else (1 if name == "SMask" else 8, 1)
        mask = picture(veil, *depth[:2], space, *size, fields=fields)
        if name == "stencil":
            result.append(page([mask], matrix, windows))
        else:
            times = (across, down) if large else (1, 1)
            result.append(page([picture(colors, *kind, *times, fields=f"/{name} 5 0 R"), mask], matrix, windows))
    return result


def compare(work, binary, what, large, small):
    """The processor time for the large picture, which has to look like the small one."""
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    many = render(work, binary, large, SIDE)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    few = render(work, binary, small, SIDE)
    assert few and many, (what, "refused")
    gap = max(abs(a - b) for a, b in zip(few[2], many[2]))
    assert few[:2] == many[:2] and gap <= 1, (what, gap)
    return after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime


def main():
    binary = sys.argv[1]
    only = [int(a) for a in sys.argv[2:]] or range(len(CASES) + len(MASKS))
    with tempfile.TemporaryDirectory(prefix="emipdf-vast-") as work:
        for number in only:
            what = number, (CASES + MASKS)[number]
            once = compare(work, binary, what, *pages(number))
            if number in AGAIN:
                often = compare(work, binary, (what, "windows"), *pages(number, windows=True))
                assert often < 6 * once + 0.5, (what, "drawn 20 times", once, often)
        seconds = compare(work, binary, "lines", *(page([lines(rows)], FILL, False) for rows in (100000, 1)))
        assert seconds < 4, ("100,000 regions", seconds)
    print(f"{len(only)} vast pictures look like small ones")


if __name__ == "__main__":
    main()
