# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pictures with many more samples than the page has pixels, written in many ways, beside the same picture
with few samples. Every sample of the small one stands for a block of equal samples in the large one."""

import random
import sys
import tempfile
import zlib

from pdfwriter import document, render, stream

SIDE = 50  # pixels of the page's longer side
COLS, ROWS = 60, 75  # samples of the small picture, on a page of 40 by 50 pixels
KINDS = {  # components, bits, colour space
    "rgb8": (3, 8, "/DeviceRGB"),
    "gray8": (1, 8, "/DeviceGray"),
    "cmyk8": (4, 8, "/DeviceCMYK"),
    "rgb16": (3, 16, "/DeviceRGB"),
    "gray16": (1, 16, "/DeviceGray"),
    "gray4": (1, 4, "/DeviceGray"),
    "gray1": (1, 1, "/DeviceGray"),
    "indexed8": (1, 8, None),
    "indexed4": (1, 4, None),
    "cmyk16": (4, 16, "/DeviceCMYK"),
    "lab8": (3, 8, "[/Lab << /WhitePoint [.95 1 1.09] /Range [-100 100 -100 100] >>]"),
    "spot16": (1, 16, "[/Separation /Spot /DeviceRGB << /FunctionType 2 /Domain [0 1] /N 2.5 /C0 [1 .9 .2] /C1 [.1 .3 .8] >>]"),
    "inks8": (4, 8, "[/DeviceN [/A /B /C /D] /DeviceRGB 5 0 R]"),
}


def samples(name, rng):
    """The small picture: for each row and sample the bytes of one step of the predictors."""
    comps, bits, space = KINDS[name]
    if space is None:
        colors = bytes(rng.randrange(256) for _ in range(3 << bits)).hex()
        space = f"[/Indexed /DeviceRGB {(1 << bits) - 1} <{colors}>]"
    rows = []
    for y in range(ROWS):
        row = []
        for x in range(COLS):
            values = [(x * 4 + 90 * c + y * (3 - c) + rng.randrange(60)) % 256 for c in range(comps)]
            if bits == 8:
                row.append(bytes(values))
            elif bits == 16:
                row.append(b"".join((v * 257).to_bytes(2, "big") for v in values))
            else:
                v = values[0] >> (8 - bits)
                row.append(bytes([sum(v << at for at in range(0, 8, bits))]))
        rows.append(row)
    return rows, comps, bits, space


def paeth(a, b, c):
    p = a + b - c
    return min((abs(p - a), 0, a), (abs(p - b), 1, b), (abs(p - c), 2, c))[2]


GUESS = (lambda a, b, c: 0, lambda a, b, c: a, lambda a, b, c: b, lambda a, b, c: (a + b) // 2, paeth)


def filtered(kind, row, above, times):
    """A row of the large picture behind PNG's filter. In a block all samples but the first have equal neighbours."""
    guess, out = GUESS[kind], [bytes([kind])]
    left = corner = bytes(len(row[0]))
    for now, up in zip(row, above):
        first = bytes((v - guess(a, b, c)) & 255 for v, a, b, c in zip(now, left, up, corner))
        rest = bytes((v - guess(v, b, b)) & 255 for v, b in zip(now, up))
        out.append(first + rest * (times - 1))
        left, corner = now, up
    return b"".join(out)


def differences(row, bits, times):
    """A row behind the predictor of TIFF."""
    out, size, limit = [], max(1, bits // 8), 1 << bits
    left = bytes(len(row[0]))
    for now in row:
        first = b""
        for i in range(0, len(now), size):
            v, before = (int.from_bytes(p[i : i + size], "big") % limit for p in (now, left))
            first += (((v - before) % limit) << (8 * size - bits)).to_bytes(size, "big")
        out.append(first + bytes(len(now) * (times - 1)))
        left = now
    return b"".join(out)


def picture(small, comps, bits, space, scale, predictor=1, kinds=(0,), level=1, fields=""):
    """scale samples of the large picture, across and down, for each of the small one."""
    times = scale if bits >= 8 else scale * bits // 8
    width, height = COLS * scale, ROWS * scale
    made, data, above = {}, [], [bytes(len(small[0][0]))] * COLS
    for y, row in enumerate(small):
        for i in range(scale):
            kind = kinds[(y * scale + i) % len(kinds)] if y or i else 0
            key = kind, i > 0
            if key not in made:
                if predictor == 1:
                    made[key] = b"".join(v * times for v in row)
                elif predictor == 2:
                    made[key] = differences(row, bits, times)
                else:
                    made[key] = filtered(kind, row, row if i else above, times)
            data.append(made[key])
        made, above = {}, row
    if predictor > 1:
        fields += f" /DecodeParms << /Predictor {predictor} /Colors {comps} /BitsPerComponent {bits} /Columns {width} >>"
    fields += f" /Type /XObject /Subtype /Image /Width {width} /Height {height} /BitsPerComponent {bits} /ColorSpace {space}"
    if level is None:
        return stream(b"".join(data), fields, compress=False)
    return stream(zlib.compress(b"".join(data), level), fields + " /Filter /FlateDecode", compress=False)


def page(image, matrix="40 0 0 50 0 0"):
    code = f"0 .4 .8 rg 0 0 50 50 re f q {matrix} cm /X Do Q"
    size = (40, 50) if matrix.startswith("40") or matrix.startswith("-40") else (50, 40)
    return document(code, [image], "/XObject << /X 4 0 R >>", size)


ALONE, CHAIN, MIXED = (0, 1, 0, 0), (2, 3, 4, 2, 4, 3, 3), (0, 1, 2, 3, 4, 4, 2, 2, 3, 1, 4, 3, 2)
TURNED, MIRRORED = "0 40 -50 0 50 0", "-40 0 0 -50 40 50"
CASES = [
    ("rgb8", {}, {}),
    ("rgb8", dict(level=0), {}),
    ("rgb8", dict(level=None), {}),
    ("rgb8", dict(predictor=15, kinds=ALONE), {}),
    ("rgb8", dict(predictor=12, kinds=(2,)), {}),
    ("rgb8", dict(predictor=15, kinds=CHAIN, level=0), {}),
    ("rgb8", dict(predictor=15, kinds=MIXED, level=0), {}),
    ("rgb8", dict(predictor=15, kinds=MIXED), dict(matrix=TURNED)),
    ("rgb8", dict(predictor=14, kinds=(4,)), dict(matrix=MIRRORED)),
    ("rgb8", dict(predictor=2), {}),
    ("rgb8", dict(fields="/Decode [1 0 0 1 .25 .75]"), {}),
    ("rgb8", dict(fields="/Mask [0 120 40 255 0 200]", predictor=15, kinds=CHAIN), {}),
    ("gray8", dict(level=0), {}),
    ("gray8", dict(predictor=15, kinds=CHAIN, level=0), {}),
    ("gray8", dict(predictor=15, kinds=MIXED), dict(matrix=MIRRORED)),
    ("gray8", dict(fields="/Mask [40 160]"), dict(matrix=TURNED)),
    ("cmyk8", dict(predictor=15, kinds=CHAIN), {}),
    ("cmyk8", dict(level=0), dict(matrix=TURNED)),
    ("cmyk8", dict(predictor=2, fields="/Decode [1 0 1 0 1 0 1 0]"), {}),
    ("rgb16", dict(predictor=15, kinds=MIXED), {}),
    ("rgb16", dict(predictor=2, level=0), {}),
    ("gray16", dict(predictor=15, kinds=CHAIN), {}),
    ("gray16", dict(predictor=2), dict(matrix=MIRRORED)),
    ("gray4", dict(predictor=15, kinds=MIXED, scale=128), {}),
    ("gray4", dict(predictor=2, scale=128, fields="/Decode [1 0]"), {}),
    ("indexed8", dict(predictor=15, kinds=CHAIN, level=0), {}),
    ("indexed8", {}, dict(matrix=TURNED)),
    ("indexed4", dict(predictor=15, kinds=MIXED, scale=128), {}),
    ("gray1", dict(predictor=15, kinds=MIXED, scale=600), {}),
    ("gray1", dict(scale=600, fields="/Decode [1 0]"), dict(matrix=TURNED)),
]


def main():
    binary = sys.argv[1]
    with tempfile.TemporaryDirectory(prefix="emipdf-large-") as work:
        for number, (name, ways, place) in enumerate(CASES):
            small = samples(name, random.Random(number))
            ways = dict(ways)
            scale = ways.pop("scale", 64)
            fields = ways.get("fields", "")
            few = render(work, binary, page(picture(*small, 1 if small[2] >= 8 else 8 // small[2], fields=fields), **place), SIDE)
            many = render(work, binary, page(picture(*small, scale, **ways), **place), SIDE)
            assert few and many, (number, name, ways, "refused")
            gap = max(abs(a - b) for a, b in zip(few[2], many[2]))
            assert few[:2] == many[:2] and gap <= 1, (number, name, ways, place, gap)
    print(f"{len(CASES)} large pictures look like small ones")


if __name__ == "__main__":
    main()
