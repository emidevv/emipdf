# SPDX-License-Identifier: AGPL-3.0-or-later
"""Upright pictures, smoothed or not where samples are larger than pixels, against the mean of what each pixel lies on."""

import random
import resource
import sys
import tempfile
from math import ceil, cos, floor, sin
from pdfwriter import document, render, stream

KINDS = {
    "rgb": ("/ColorSpace /DeviceRGB", 3, 8),
    "deep": ("/ColorSpace /DeviceRGB", 3, 16),
    "grey": ("/ColorSpace /DeviceGray", 1, 8),
    "bits": ("/ColorSpace /DeviceGray", 1, 1),
    "stencil": ("/ImageMask true", 1, 1),
}
MODES = {
    "Normal": lambda old, own: own,
    "Multiply": lambda old, own: old * own,
    "Screen": lambda old, own: old + own - old * own,
}
PAGE, INK = (0.2, 0.4, 0.8), (0.8, 0.6, 0)


def store(objs, kind, rows, more=""):
    fields, parts, bits = KINDS[kind]
    data = b""
    for row in rows:
        digits = "".join(f"{v:0{bits}b}" for sample in row for v in sample)
        digits += "0" * (-len(digits) % 8)
        data += int(digits, 2).to_bytes(len(digits) // 8, "big")
    size = f"/Width {len(rows[0])} /Height {len(rows)} /BitsPerComponent {bits}"
    objs.append(stream(data, f"/Type /XObject /Subtype /Image {size} {fields} {more}"))
    return [[[v / ((1 << bits) - 1) for v in sample] for sample in row] for row in rows]


def picture(r, objs, kind, w, h, more=""):
    fields, parts, bits = KINDS[kind]
    return store(objs, kind, [[[r.randrange(1 << bits) for _ in range(parts)] for _ in range(w)] for _ in range(h)], more)


def side(r, low, high, least):
    """From the first to the last sample. The picture is stretched onto all pixels that it touches."""
    a = r.uniform(low, high - least)
    b = r.uniform(a + least, high)
    ends = [(a, floor(a)), (b, ceil(b))]
    if r.random() < 0.5:
        ends.reverse()
    return zip(*ends)


def axis(pixels, start, end, count, hint):
    """The samples that each pixel lies on, and the share of each. They are smoothed if they are larger than pixels."""
    out, smooth = [], hint and count < abs(end - start)
    for p in pixels:
        u, v = sorted((t - start) / (end - start) * count for t in (p, p + 1))
        if smooth:  # a window as wide as a sample
            u = max(0, min(count - 1, (u + v - 1) / 2))
            v = u + 1
        parts = [(i, min(i + 1, v) - max(i, u)) for i in range(count)]
        out.append([(i, part / (v - u)) for i, part in parts if part > 1e-9])
    return out


def shown(rows, across, down, turned):
    total = [0] * len(rows[0][0])
    for i, share in across:
        for j, other in down:
            for k, v in enumerate(rows[i][j] if turned else rows[j][i]):
                total[k] += share * other * v
    return total


def cell(r, objs, states, left, top, w, h, height, few, least):
    """A picture somewhere in a part of the page: its code, and the pixels that change."""
    (x0, x1), wide = side(r, left, left + w, least)
    (y0, y1), high = side(r, top, top + h, least)
    kind, turned, mask, more = r.choice(list(KINDS)), r.random() < 0.4, None, ""
    hint, veil_hint = r.random() < 0.5, r.random() < 0.5
    count, grid = [[r.randint(1, few) for _ in range(2)] for _ in range(2)]
    if kind != "stencil" and r.random() < 0.5:
        mask = picture(r, objs, r.choice(["grey", "bits"]), *grid, " /Interpolate true" if veil_hint else "")
        more = f"/SMask {len(objs) + 3} 0 R"
    rows = picture(r, objs, kind, *count, more + (" /Interpolate true" if hint else ""))
    alpha, mode = r.choice([1, 1, 0.5]), r.choice(list(MODES))
    state = states.setdefault((alpha, mode), len(states))
    matrix = (0, y0 - y1, x0 - x1, 0, x1, height - y0) if turned else (x1 - x0, 0, 0, y1 - y0, x0, height - y1)

    seen, clip = [left, top, left + w, top + h], ""
    if r.random() < 0.4:  # a clip takes whole pixels, too
        clip = f"{left + 3.3} {height - top - h + 5.2} {w - 7.7} {h - 7.8} re W n"
        seen = [left + 3, top + 2, left + w - 4, top + h - 5]
    across, down = (
        range(max(low, min(ends)), min(limit, max(ends))) for low, limit, ends in ((seen[0], seen[2], wide), (seen[1], seen[3], high))
    )

    def axes(grid, hint):
        a, b = grid[::-1] if turned else grid
        return axis(across, *wide, a, hint), axis(down, *high, b, hint)

    own_axes, veil_axes, changed = axes(count, hint), axes(grid, veil_hint) if mask else None, {}
    for j, y in enumerate(down):
        for i, x in enumerate(across):
            own, part = shown(rows, own_axes[0][i], own_axes[1][j], turned), alpha
            if kind == "stencil":  # zeros are painted
                own, part = INK, alpha * (1 - own[0])
            if mask:
                part *= shown(mask, veil_axes[0][i], veil_axes[1][j], turned)[0]
            own = own if len(own) == 3 else own * 3
            changed[x, y] = [old + part * (MODES[mode](old, c) - old) for old, c in zip(PAGE, own)]
    return f"q /G{state} gs {clip} {' '.join(f'{v:.9f}' for v in matrix)} cm /I{len(objs) + 3} Do Q", changed


def sheet(seed, across, down, w, h, few, least):
    r = random.Random(seed)
    objs, states, wide, high = [], {}, across * w, down * h
    code, rows = ["%g %g %g rg 0 0 999 999 re f %g %g %g rg" % (*PAGE, *INK)], [[PAGE] * wide for _ in range(high)]
    for n in range(across * down):
        text, changed = cell(r, objs, states, n % across * w, n // across * h, w, h, high, few, least)
        code.append(text)
        for (x, y), color in changed.items():
            rows[y][x] = color
    for _ in range(seed % 4):
        rows = [list(row) for row in zip(*rows[::-1])]
    names = " ".join(f"/I{n} {n} 0 R" for n in range(4, len(objs) + 4))
    looks = " ".join(f"/G{n} << /ca {alpha} /BM /{mode} >>" for (alpha, mode), n in states.items())
    resources = f"/XObject << {names} >> /ExtGState << {looks} >>"
    return document("\n".join(code), objs, resources, (wide, high), 90 * (seed % 4)), rows


def windows(seed, side):
    """A picture with single bits on the whole page and beyond, at once or through 400 windows side by side."""
    r, objs = random.Random(seed), []
    hints = ["/Interpolate true" if r.random() < 0.5 else "" for _ in range(2)]
    fields = f"/Type /XObject /Subtype /Image /Width {side} /Height {side} /BitsPerComponent 1"
    more = "/ImageMask true" if seed % 3 == 2 else "/ColorSpace /DeviceGray" + " /Mask 5 0 R" * (seed % 3)
    objs.append(stream(r.randbytes((side + 7) // 8 * side), f"{fields} {more} {hints[0]}", compress=False))
    objs.append(stream(r.randbytes((side + 7) // 8 * side), f"{fields} /ImageMask true {hints[1]}", compress=False))
    size = [r.uniform(4, 6) * side for _ in range(2)]
    x, y = [r.uniform(0, v - 1000) for v in size]
    matrix = f"0 {size[1]} {-size[0]} 0 {size[0] - x} {-y}" if seed % 2 else f"{size[0]} 0 0 {-size[1]} {-x} {size[1] - y}"
    code = f"q {matrix} cm /I4 Do Q"
    often = "\n".join(f"q {i % 20 * 50} {i // 20 * 50} 50 50 re W n {code} Q" for i in range(400))
    names = "/XObject << /I4 4 0 R /I5 5 0 R >>"
    return [document(f"0 .5 1 rg 0 0 1000 1000 re f 1 .3 0 rg {c}", objs, names, (1000, 1000)) for c in (code, often)]


def seconds():
    use = resource.getrusage(resource.RUSAGE_CHILDREN)
    return use.ru_utime + use.ru_stime


def stripes(at, values, hint):
    """What a pixel shows of samples side by side. at: its corners and its middle, in samples."""
    if hint:
        u = max(0, min(len(values) - 1, at[4] - 0.5))
        return values[int(u)] * (1 - u % 1) + values[ceil(u)] * (u % 1)
    return values[int(at[4])] if len({floor(v) for v in at}) == 1 else None


def slanted(seed):
    """Stripes from the top to the bottom of a picture, seen through others across it, all of them on a slant."""
    r, side, objs = random.Random(seed), 90, []
    turn, shear, stencil = r.uniform(0, 7), r.uniform(-0.5, 0.5), seed % 3 == 2
    a, b = 60 * cos(turn), 60 * sin(turn)
    c, d = -50 * sin(turn) + shear * a, 50 * cos(turn) + shear * b
    e, f = side / 2 - (a + c) / 2, side / 2 - (b + d) / 2
    hints = [r.random() < 0.7 for _ in range(2)]
    more = [" /Interpolate true" if hint else "" for hint in hints]
    wide, high = [[r.randrange(top) for _ in range(r.randint(1, 9))] for top in (2 if stencil else 256, 256)]
    times = r.choice((1, 300)), r.choice((1, 300))  # samples in the direction of the stripes
    if not stencil:
        store(objs, "grey", [[[v]] * times[1] for v in high], more[1])
        more[0] += " /SMask 4 0 R"
    store(objs, "stencil" if stencil else "grey", [[[v] for v in wide]] * times[0], more[0])
    page = f"0 0 1 rg {a:.6f} {b:.6f} {c:.6f} {d:.6f} {e:.6f} {f:.6f} cm /I Do"
    pdf = document(page, objs, f"/XObject << /I {3 + len(objs)} 0 R >>", (side, side))
    seen, det = [], a * d - b * c
    for y in range(side):
        for x in range(side):
            points = [(x + i - e, side - y - j - f) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1), (0.5, 0.5))]
            u, v = [(p * d - q * c) / det for p, q in points], [1 - (q * a - p * b) / det for p, q in points]
            if min(u + v) <= 0 or max(u + v) >= 1:
                continue
            own = stripes([len(wide) * w for w in u], wide, hints[0])
            part = 255 if stencil else stripes([len(high) * w for w in v], high, hints[1])
            if own is not None and part is not None:
                seen.append((x, y, (255 * own, 255 * own, 255) if stencil else [255 - (255 - own) * part / 255] * 3))
    return pdf, side, seen


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        total = 0
        for seed in range(28):
            # Many small ones, or a large one: at most so many samples, at least so many pixels each way
            small = seed < 20
            data, rows = sheet(seed, *((4, 3, 48, 36, 1 + seed, 4) if small else (1, 1, 300, 290, 9, 260)))
            wide, high, data = render(work, sys.argv[1], data, max(len(rows), len(rows[0])))
            assert (wide, high) == (len(rows[0]), len(rows)), (seed, wide, high)
            right = [255 * v for row in rows for color in row for v in color]
            # Half a level to round, and a little where colours are mixed in 16 bits. What is made before it is
            # laid on the page has its colours and its opacity rounded, too.
            near = 1.5 if small else 0.52
            for at, (own, v) in enumerate(zip(data, right)):
                assert abs(own - v) < near, (seed, at // 3 % wide, at // 3 // wide, own, v)
            total += 12 if small else 1
        print(total, "enlarged pictures, smoothed or not, on pages turned four ways passed", flush=True)
        total = 0
        for seed in range(30):
            data, side, seen = slanted(seed)
            page = render(work, sys.argv[1], data, side)[2]
            for x, y, want in seen:
                own = page[3 * (y * side + x) :][:3]
                assert all(abs(p - q) < 1.6 for p, q in zip(own, want)), (seed, x, y, list(own), want)
            total += len(seen)
        print(total, "pixels of slanted ones passed", flush=True)
        for seed in range(6):
            before = seconds()
            once, often = (render(work, sys.argv[1], data, 1000)[2] for data in windows(seed, 1500))
            assert max(abs(a - b) for a, b in zip(once, often)) <= 1, seed
            assert seconds() - before < 4, (seed, seconds() - before)
        print("6 pictures look the same through 400 windows")
