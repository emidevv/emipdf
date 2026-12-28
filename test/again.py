#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A large picture that is drawn several times looks like one that is drawn once, and one that is drawn hundreds of times
at one place is not painted anew each time."""

from resource import RUSAGE_CHILDREN, getrusage
import sys
import tempfile
from pdfwriter import document, render, stream

SIDE = 200
IMAGE = "/Type /XObject /Subtype /Image /Width {0} /Height {0} /BitsPerComponent {1}"
PLACES = {
    "upright": "90 0 0 70 31.3 40.7",
    "mirrored": "0 -90 -70 0 151.3 140.7",
    "turned": "80 30 -30 80 70 40",
    "slanted": "99 9 40 70 21 50",
}


def samples(size, row, wide):
    """Slanted bars of so many bytes, black and white if there are eight samples in one."""
    step = 3 if row >= 3 * size else 1
    shades = range(row + 90 * step)
    if row < size:
        line = bytes(x // wide % 2 * 255 for x in shades)
    else:
        line = bytes(x // wide * (89 + x % step * 40) % 256 for x in shades)
    return b"".join(line[y // 30 % 90 * step :][:row] for y in range(size))


def pictures():
    """Name, dictionary and samples, and the same for a soft mask."""
    colours = IMAGE.format(2000, 8) + " /ColorSpace /DeviceRGB", samples(2000, 6000, 150)
    gray = IMAGE.format(3200, 8) + " /ColorSpace /DeviceGray", samples(3200, 3200, 90)
    stencil = IMAGE.format(9000, 1) + " /ImageMask true", samples(9000, 1125, 40)
    small = IMAGE.format(2, 8) + " /ColorSpace /DeviceRGB /SMask 5 0 R", bytes(range(0, 240, 20))
    yield "colours", colours
    yield "gray", gray
    yield "stencil", stencil
    yield "mask", small, gray
    yield "both", (colours[0] + " /SMask 5 0 R", colours[1]), gray


def heaps(count):
    """A slanted picture with a soft mask so many times at one place: by itself, and in a form with a slanted box."""
    picture = IMAGE.format(40, 8) + " /ColorSpace /DeviceRGB /SMask 5 0 R", samples(40, 120, 6)
    mask = IMAGE.format(30, 8) + " /ColorSpace /DeviceGray", bytes(x % 97 for x in range(900))
    form = "/Type /XObject /Subtype /Form /BBox [0 0 1 1] /Resources << /XObject << /X 4 0 R >> >>", "/X Do"
    objects = [stream(data, extra) for extra, data in (picture, mask, form)]
    page = "1 g 0 0 500 500 re f 390 40 -40 390 70 30 cm"
    names = "/XObject << /X 4 0 R /F 6 0 R >>"
    return [document(page + f" /{name} Do" * count, objects, names, (500, 500)) for name in "XF"]


def crowd(count):
    """A slanted picture that has many samples for each of its pixels, so many times at as many places."""
    picture = stream(samples(250, 250, 9), IMAGE.format(250, 8) + " /ColorSpace /DeviceGray")
    page = "1 g 0 0 500 500 re f"
    for i in range(count):
        page += f" q 5 .4 -.4 5 {i * 7.137 % 490:.3f} {i * 3.719 % 480:.3f} cm /X Do Q"
    return document(page, [picture], "/XObject << /X 4 0 R >>", (500, 500))


def seconds():
    use = getrusage(RUSAGE_CHILDREN)
    return use.ru_utime + use.ru_stime


def main(binary):
    with tempfile.TemporaryDirectory() as work:
        used = [seconds()]
        for count in (20, 400):
            own, inside = (render(work, binary, pdf, 500)[2] for pdf in heaps(count))
            used.append(seconds())
            assert max(abs(a - b) for a, b in zip(own, inside)) <= 2, count
        few, many = (after - before for before, after in zip(used, used[1:]))
        assert many < 12 * few + 1, f"{many:.1f} s for 400 pictures at one place, {few:.1f} s for 20"
        used = [seconds()]
        for count in (200, 20000):
            render(work, binary, crowd(count), 500)
            used.append(seconds())
        few, many = (after - before for before, after in zip(used, used[1:]))
        assert many < 4 * few + 1, f"{many:.1f} s for 20,000 small pictures, {few:.1f} s for 200"
        for name, *parts in pictures():
            objects = [stream(data, extra) for extra, data in parts]
            for place, matrix in PLACES.items():
                # An opaque ground each time, so that only the last one is seen.
                one = f"1 g 0 0 {SIDE} {SIDE} re f .2 .4 .8 rg q {matrix} cm /X Do Q "
                pages = [document(one * n, objects, "/XObject << /X 4 0 R >>", (SIDE, SIDE)) for n in (1, 5)]
                once, often = (render(work, binary, pdf, SIDE)[2] for pdf in pages)
                far = [abs(a - b) for a, b in zip(once, often)]
                assert max(far) <= 14 and sum(far) < 0.4 * len(far), (name, place, max(far), sum(far) / len(far))
                assert place in ("turned", "slanted") or max(far) <= 1, (name, place, max(far))
                assert min(once) < 100, (name, place)
    print("Large pictures that are drawn again passed")


if __name__ == "__main__":
    main(sys.argv[1])
