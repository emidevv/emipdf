#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pictures of every sample format, mask, filter and position against a
reference made here: samples to colours, then 16 by 16 points in each pixel."""

from pdfwriter import document, render, stream
import sys
import tempfile
import zlib

import numpy as np

SIDE = 96
rng = np.random.default_rng(20261223)
PLACES = {
    "upright": (80, 0, 0, 70, 7.3, 11.6),
    "mirrored": (-80, 0, 0, -70, 88.1, 85.2),
    "turned": (0, 70, -80, 0, 88.4, 9.7),
    "back": (0, -70, 80, 0, 8.6, 83.3),
    "tilted": (60, 30, -25, 55, 28.4, 4.7),
    "sheared": (70, 0, 20, 60, 2.2, 13.1),
}
CIRCLE = (
    "82 48 m 82 66.778 66.778 82 48 82 c 29.222 82 14 66.778 14 48 c "
    "14 29.222 29.222 14 48 14 c 66.778 14 82 29.222 82 48 c W n "
)


def pack(v, bits):
    """Rows of samples to bytes, most significant bit first."""
    v = v.reshape(len(v), -1).astype(np.uint32)
    if bits == 8:
        return v.astype(np.uint8)
    if bits == 16:
        return np.stack([v >> 8, v & 255], 2).astype(np.uint8).reshape(len(v), -1)
    b = ((v[:, :, None] >> np.arange(bits - 1, -1, -1)) & 1).astype(np.uint8)
    return np.packbits(b.reshape(len(v), -1), axis=1)


def predict(rows, bits, n, tiff):
    """The rows as differences. The PNG filter changes from row to row."""
    step = (n * bits + 7) // 8
    if tiff and bits == 16:
        v = rows.reshape(len(rows), -1, 2).astype(int) @ [256, 1]
        v[:, n:] -= v[:, :-n].copy()
        return np.stack([v >> 8 & 255, v & 255], 2).astype(np.uint8).tobytes()
    if tiff:
        d = rows.astype(int)
        d[:, n:] -= rows[:, :-n].astype(int)
        return (d & 255).astype(np.uint8).tobytes()
    out, prior = b"", np.zeros(rows.shape[1], int)
    for y, r in enumerate(rows.astype(int)):
        left, corner = (np.concatenate([np.zeros(step, int), q])[: len(r)] for q in (r, prior))
        a, b, c = abs(prior - corner), abs(left - corner), abs(left + prior - 2 * corner)
        paeth = np.where((a <= b) & (a <= c), left, np.where(b <= c, prior, corner))
        guess = [0, left, prior, (left + prior) // 2, paeth][y % 5]
        out += bytes([y % 5]) + ((r - guess) & 255).astype(np.uint8).tobytes()
        prior = r
    return out


def encode(fields, rows, bits, n, w, how):
    raw = rows.tobytes()
    if how == "hex":
        return stream(raw.hex() + ">", fields + "/Filter /ASCIIHexDecode", False)
    if how == "chain":
        return stream(zlib.compress(raw).hex() + ">", fields + "/Filter [/ASCIIHexDecode /FlateDecode]", False)
    if how in ("png", "tiff"):
        fields += (
            f"/DecodeParms << /Predictor {2 if how == 'tiff' else 15} /Colors {n} "
            f"/BitsPerComponent {bits} /Columns {w} >>"
        )
        raw = predict(rows, bits, n, how == "tiff")
    return stream(raw, fields, how != "plain")


def whole(matrix):
    """An upright picture is stretched onto all pixels that it touches."""
    a, b, c, d, e, f = matrix
    if b or c if a or d else not (b and c):
        return matrix

    def reach(origin, size):
        lo, hi = np.floor(min(origin, origin + size)), np.ceil(max(origin, origin + size))
        return (lo, hi - lo) if size > 0 else (hi, lo - hi)

    (e, x), (f, y) = reach(e, a + c), reach(f, b + d)
    return (x, 0, 0, y, e, f) if a else (0, y, x, 0, e, f)


def expected(matrix, rgba, soft=None, circle=False, paper=(1, 1, 1), letter=False):
    """soft is the opacity on a grid of its own."""
    k = 16
    matrix = matrix if letter else whole(matrix)
    t = (np.arange(SIDE * k) + 0.5) / k
    x, y = np.meshgrid(t, SIDE - t)
    a, b, c, d, e, f = matrix
    det = a * d - b * c
    u, v = (d * (x - e) - c * (y - f)) / det, (a * (y - f) - b * (x - e)) / det
    inside = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    if circle:
        inside &= (x - 48) ** 2 + (y - 48) ** 2 < 34**2

    def pick(grid):
        h, w = grid.shape[:2]
        return grid[np.clip(((1 - v) * h).astype(int), 0, h - 1), np.clip((u * w).astype(int), 0, w - 1)]

    q = pick(rgba)
    alpha = q[..., 3] * inside * (1 if soft is None else pick(soft))
    p = np.concatenate([q[..., :3] * alpha[..., None], alpha[..., None]], 2)
    p = p.reshape(SIDE, k, SIDE, k, 4).mean((1, 3))
    return 255 * (p[..., :3] + (1 - p[..., 3:]) * np.array(paper))


def smooth(h, w, n):
    """Values from 0 to 1 that change slowly enough for any sampling."""
    y, x = np.mgrid[0:h, 0:w]
    return np.stack(
        [
            0.5 + 0.5 * np.sin(x * rng.uniform(1, 5) / w + y * rng.uniform(1, 5) / h + rng.uniform(0, 6))
            for _ in range(n)
        ],
        2,
    )


class Check:
    def __init__(self, binary, work):
        self.binary, self.work, self.count = binary, work, 0

    def __call__(self, label, pdf, want, hard):
        page = render(self.work, self.binary, pdf, SIDE)
        assert page, ("refused", label)
        off = abs(np.frombuffer(page[2], np.uint8).reshape(SIDE, SIDE, 3) - want).max(2)
        # Where samples have hard edges the points of the two grids differ.
        worst = np.sort(off, axis=None)[-20]
        assert off.mean() < 1 and worst < (36 if hard else 8), (label, "mean %.2f" % off.mean(), "worst %.0f" % worst)
        self.count += 1


def formats(check):
    kinds = (
        [(1, b, "/DeviceGray") for b in (1, 2, 4, 8, 16)]
        + [(3, b, "/DeviceRGB") for b in (1, 2, 4, 8, 16)]
        + [(1, b, "indexed") for b in (1, 2, 4, 8)]
    )
    for n, bits, space in kinds:
        for turn, (place, m) in enumerate(PLACES.items()):
            for case in range(4):
                # Fewer and more samples than pixels, and every kind of mask.
                w, h = [(23, 17), (330, 270), (61, 200), (150, 40)][(case + turn) % 4]
                top = 2**bits - 1
                raw = np.rint(smooth(h, w, n) * top).astype(int)
                fields = f"/Type /XObject /Subtype /Image /Width {w} /Height {h} /BitsPerComponent {bits} "
                values, extra, soft, kind = raw / top, [], None, (check.count + case) % 5
                if space == "indexed":
                    table = np.rint(smooth(1, top + 1, 3)[0] * 255).astype(np.uint8)
                    fields += f"/ColorSpace [/Indexed /DeviceRGB {top} <{table.tobytes().hex()}>] "
                    values = table[raw[..., 0]] / 255
                else:
                    fields += f"/ColorSpace {space} "
                    if case == 1:
                        fields += f"/Decode [{' 1 0' * n}] "
                        values = 1 - values
                rgba = np.ones((h, w, 4))
                rgba[..., :3] = values
                if kind == 1 and bits < 16:  # a colour key
                    lo, hi = top // 4, top // 2
                    fields += f"/Mask [{f' {lo} {hi}' * n}] "
                    rgba[..., 3] = 1 - ((raw >= lo) & (raw <= hi)).all(2)
                elif kind == 2:  # a soft mask with the same grid
                    a = np.rint(smooth(h, w, 1) * 255).astype(int)
                    extra.append(
                        stream(
                            pack(a, 8).tobytes(),
                            f"/Subtype /Image /Width {w} /Height {h} /BitsPerComponent 8 /ColorSpace /DeviceGray",
                        )
                    )
                    rgba[..., 3] = a[..., 0] / 255
                elif kind == 3:  # and with another one
                    a = np.rint(smooth(77, 31, 1) * 15).astype(int)
                    extra.append(
                        stream(
                            pack(a, 4).tobytes(),
                            "/Subtype /Image /Width 31 /Height 77 /BitsPerComponent 4 /ColorSpace /DeviceGray",
                        )
                    )
                    soft = a[..., 0] / 15
                elif kind == 4:  # a stencil mask, 1 is masked out
                    a = (smooth(40, 50, 1) > 0.5).astype(int)
                    extra.append(stream(pack(a, 1).tobytes(), "/Subtype /Image /Width 50 /Height 40 /ImageMask true"))
                    soft = 1.0 - a[..., 0]
                if extra:
                    fields += "/Mask 5 0 R " if kind == 4 else "/SMask 5 0 R "
                how = ["flate", "plain", "chain", "png", "hex", "tiff" if bits >= 8 else "png"][
                    (check.count + turn) % 6
                ]
                circle = check.count // 3 % 2 == 1
                code = f".3 .6 .9 rg 0 0 96 96 re f q {CIRCLE if circle else ''}{' '.join(map(str, m))} cm /I Do Q"
                pdf = document(
                    code,
                    [encode(fields, pack(raw, bits), bits, n, w, how)] + extra,
                    "/XObject << /I 4 0 R >>",
                    (SIDE, SIDE),
                )
                check(
                    (n, bits, space, place, w, h, kind, how, circle),
                    pdf,
                    expected(m, rgba, soft, circle, (0.3, 0.6, 0.9)),
                    bits < 8 or kind in (1, 4) or w < 60,
                )


def stencils(check):
    for place, m in PLACES.items():
        for w, h in ((9, 7), (300, 260)):
            raw = (smooth(h, w, 1) > 0.6).astype(int)
            for decode in (0, 1):
                image = stream(
                    pack(raw, 1).tobytes(),
                    f"/Subtype /Image /Width {w} /Height {h} /ImageMask true /Decode [{decode} {1 - decode}]",
                )
                rgba = np.zeros((h, w, 4)) + [0.9, 0.2, 0.1, 0]
                rgba[..., 3] = raw[..., 0] == decode
                check(
                    ("stencil", place, w, decode),
                    document(
                        f".9 .2 .1 rg {' '.join(map(str, m))} cm /I Do",
                        [image],
                        "/XObject << /I 4 0 R >>",
                        (SIDE, SIDE),
                    ),
                    expected(m, rgba),
                    True,
                )


def letters(check):
    """The bitmap of a letter stays as it is, also one that is thinner than a pixel."""
    for w, h, wide, high in ((6, 33, 0.55, 5), (21, 5, 4, 0.3), (24, 33, 0.7, 0.9), (24, 33, 7, 9)):
        raw = np.ones((h, w, 1), int)
        raw[:, w // 3 : w // 2] = w < 24
        glyph = b"1 0 0 0 1 1 d1 BI /W %d /H %d /IM true /D [1 0] ID " % (w, h) + pack(raw, 1).tobytes() + b"\nEI"
        font = (
            "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] /FontMatrix [1 0 0 1 0 0] /FirstChar 97 /LastChar 97 "
            "/Widths [1] /Encoding << /Differences [97 /a] >> /CharProcs << /a 5 0 R >> >>"
        )
        rgba = np.zeros((h, w, 4))
        rgba[..., 3] = raw[..., 0]
        code, ink = "/F 1 Tf", 0
        for i in range(40):
            m = (wide, 0, 0, high, 3 + 11.3 * (i % 8), 5 + 18.7 * (i // 8))
            code += f" {' '.join(map(str, m))} Tm (a) Tj"
            ink += 255 - expected(m, rgba, letter=True)
        check(
            ("letter", w, h, wide, high),
            document(f"BT {code} ET", [font, stream(glyph)], "/Font << /F 4 0 R >>", (SIDE, SIDE)),
            255 - ink,
            True,
        )


def inline(check):
    """Short names, filters, a named space, and data that contain EI."""
    gray = np.rint(smooth(20, 24, 1) * 255).astype(int)
    gray[3, 5:9, 0] = list(b" EI ")
    raw, table = pack(gray, 8).tobytes(), bytes(range(256)).hex().encode()
    rgba = np.ones((20, 24, 4))
    rgba[..., :3] = gray / 255
    want = expected(PLACES["upright"], rgba)
    want[-5:, :5] = (0, 0, 255)
    for head, data in (
        (b"/CS/G/BPC 8/F/AHx", raw.hex().encode() + b">"),
        (b"/CS/G/BPC 8/F[/AHx/Fl]", zlib.compress(raw).hex().encode() + b">"),
        (b"/CS/G/BPC 8/F/Fl", zlib.compress(raw, 0)),
        (b"/CS/N/BPC 8/F/Fl", zlib.compress(raw, 0)),
        (b"/CS[/I/G 255<" + table + b">]/BPC 8", raw),
        (b"/CS/N/BPC 8", raw),
    ):
        code = b"q 80 0 0 70 7.3 11.6 cm BI /W 24/H 20" + head + b" ID " + data + b"\nEI Q 0 0 1 rg 0 0 5 5 re f"
        check(
            head[:24],
            document(
                code,
                ["[/Indexed /DeviceGray 255 <" + table.decode() + ">]"],
                "/ColorSpace << /N 4 0 R >>",
                (SIDE, SIDE),
            ),
            want,
            True,
        )


def vast(check):
    """A picture of 8192 samples each way or more is not stretched: a pixel is the mean of what lies in it."""
    n, (a, _, _, d, e, f) = 8192, PLACES["upright"]
    lit = (np.arange(n) % 700 < 90).astype(np.uint8)
    before = np.concatenate([[0], np.cumsum(lit)])

    def shares(origin, size):
        """How much of every pixel is lit, and how much of it is in the picture."""
        at = np.clip((np.arange(SIDE + 1) - origin) / size, 0, 1) * n
        return np.diff(np.interp(at, np.arange(n + 1), before)) * size / n, np.diff(at) * size / n

    (x, wide), (y, high) = shares(e, a), shares(SIDE - f - d, d)
    want = 255 * (1 - np.outer(high, wide) + np.outer(y, x))
    for bits in (1, 8):
        rows = np.outer(lit, lit) * (2**bits - 1)
        image = stream(
            pack(rows, bits).tobytes(),
            f"/Subtype /Image /Width {n} /Height {n} /BitsPerComponent {bits} /ColorSpace /DeviceGray",
        )
        check(
            ("vast", bits),
            document(f"{a} 0 0 {d} {e} {f} cm /I Do", [image], "/XObject << /I 4 0 R >>", (SIDE, SIDE)),
            want[..., None],
            False,
        )


def masked(check):
    """The mask of a picture replaces the soft mask of the graphics state."""
    image = "/Subtype /Image /Width 2 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceGray "
    half = stream(".5 g 0 0 100 100 re f", "/Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /CS /DeviceGray >>")
    masks = [stream(b"\xff\x55", image), stream(b"\x40", "/Subtype /Image /Width 2 /Height 1 /BitsPerComponent 1 /ImageMask true")]
    states = "/M << /SMask << /S /Luminosity /G 4 0 R >> >>"
    for field, shown in (("/SMask 5 0 R", (1, 1 / 3)), ("/Mask 6 0 R", (1, 0)), ("/Mask [80 90]", (.5, 0)), ("", (.5, .5))):
        picture = stream(b"\x00\x55", image + field)
        want = np.full((SIDE, SIDE, 1), 255.0)
        for i, (level, share) in enumerate(zip((0, 85), shown)):
            want[20 : 80, 20 + 30 * i : 50 + 30 * i] = 255 + (level - 255) * share
        body = "/M gs 60 0 0 60 20 %d cm /I Do" % (SIDE - 80)
        resources = f"/ExtGState << {states} >> /XObject << /I 7 0 R >>"
        check(("masked", field), document(body, [half, *masks, picture], resources, (SIDE, SIDE)), want, True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="pictures-") as folder:
        run = Check(sys.argv[1], folder)
        formats(run)
        stencils(run)
        letters(run)
        inline(run)
        vast(run)
        masked(run)
        print(run.count, "pictures passed")
