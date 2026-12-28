# SPDX-License-Identifier: AGPL-3.0-or-later
"""JPEG 2000 pictures beside plain samples of the same colours: spaces, channels in any order, opacity, matte.

The code streams have no coefficients, so that every component is 128 everywhere. A palette in the
file makes the wanted channels of that."""

import sys
import tempfile
from pdfwriter import document, render, stream

COLOR, SOFT = (32, 96, 192), 128


def box(kind, data):
    return (len(data) + 8).to_bytes(4, "big") + kind + data


def numbers(size, *values):
    return b"".join(v.to_bytes(size, "big") for v in values)


def flat(side, channels, space, roles=(), profile=None, parts=1, halvings=0):
    """channels: values of 8 bits; roles: type and colour of each of them, by the cdef box."""
    code = b"\xff\x4f\xff\x51" + numbers(2, 38 + 3 * parts, 0) + numbers(4, side, side, 0, 0, side, side, 0, 0)
    code += numbers(2, parts) + b"\7\1\1" * parts + b"\xff\x52\0\x0c\0\0\0\1\0" + bytes([halvings]) + b"\4\4\0\1"
    code += b"\xff\x5c" + numbers(2, 4 + 3 * halvings) + b"\x40" * (2 + 3 * halvings)
    code += b"\xff\x90\0\x0a\0\0\0\0\0\0\0\1" + b"\xff\x93" + bytes(parts * (halvings + 1)) + b"\xff\xd9"
    colr = b"\2\0\0" + bytes(16) + profile + bytes(108) if profile else b"\1\0\0" + numbers(4, space)
    head = box(b"ihdr", numbers(4, side, side) + numbers(2, parts) + b"\7\7\0\0") + box(b"colr", colr)
    if channels:
        n = len(channels)
        head += box(b"pclr", b"\0\x81" + bytes([n]) + bytes([7] * n) + bytes(128 * n) + bytes(channels))
        head += box(b"cmap", b"".join(b"\0\0\1" + bytes([i]) for i in range(n)))
    if roles:
        head += box(b"cdef", numbers(2, len(roles), *(v for i, r in enumerate(roles) for v in (i, *r))))
    return box(b"jP  ", b"\r\n\x87\n") + box(b"ftyp", b"jp2 \0\0\0\0jp2 ") + box(b"jp2h", head) + box(b"jp2c", code)


def page(data, side, fields, extra=(), sizes=(48,)):
    picture = stream(data, f"/Type /XObject /Subtype /Image /Width {side} /Height {side} {fields}", False)
    ops = " ".join(f"1 1 0 rg 0 0 60 60 re f q {n} 0 0 {n} 6 6 cm /I Do Q" for n in sizes)
    return document(ops, [picture, *extra], "/XObject << /I 4 0 R >>", (60, 60))


def plain(side, samples, space, more="", soft=None):
    """The same as it should be: raw samples, and the opacity as a soft mask."""
    kind = f"/Type /XObject /Subtype /Image /Width {side} /Height {side} /BitsPerComponent 8 /ColorSpace"
    mask = [stream(bytes([soft]) * side * side, f"{kind} /DeviceGray", True)] if soft is not None else []
    more += " /SMask 5 0 R" if mask else ""
    return page(bytes(samples) * side * side, side, f"/BitsPerComponent 8 /ColorSpace {space} {more}", mask)


def cases():
    """Name, channels, space of the file, roles, fields of the dictionary, and the picture that it is."""
    rgb, cmyk = "/DeviceRGB", "/DeviceCMYK"
    ink = "[/Separation /Blue /DeviceCMYK << /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [1 .5 0 0] /N 1 >>]"
    index = "[/Indexed /DeviceRGB 128 <" + "000000" * 128 + "2060c0>]"
    lab = "[/Lab << /WhitePoint [.9505 1 1.089] /Range [-128 127 -128 127] >>]"
    known, soft = ((0, 1), (0, 2), (0, 3)), ((0, 1), (0, 2), (0, 3), (1, 0))
    four, two = (*COLOR, SOFT), (64, SOFT)
    yield "gray", (64,), 17, (), "", ((64,), "/DeviceGray")
    yield "rgb", COLOR, 16, (), "", (COLOR, rgb)
    yield "rgb in any order", (192, 32, 96), 16, ((0, 3), (0, 1), (0, 2)), "", (COLOR, rgb)
    yield "cmyk", four, 12, (), "", (four, cmyk)
    yield "ycc", (100, 150, 60), 18, (), "", ((5, 141, 139), rgb)
    yield "a space of the dictionary", COLOR, 16, (), f"/ColorSpace {lab}", (COLOR, lab)
    yield "cielab with a space", COLOR, 14, (), f"/ColorSpace {lab}", (COLOR, lab)
    yield "one ink", (64,), 17, (), f"/ColorSpace {ink}", ((64,), ink)
    yield "one ink the other way round", (64,), 17, (), f"/ColorSpace {ink} /Decode [1 0]", ((191,), ink)
    yield "palette", (), 17, (), f"/ColorSpace {index}", (COLOR, rgb)
    # Opacity counts with /SMaskInData only, whether the file calls it so or has just one channel too many.
    for name, roles, space in ("opacity", soft, 16), ("one more", (), 16), ("one more unknown", known, 0):
        for given in "", f"/ColorSpace {rgb}":
            if space or given:
                yield f"{name} {given} 0", four, space, roles, given, (COLOR, rgb)
                yield f"{name} {given} 1", four, space, roles, given + " /SMaskInData 1", (COLOR, rgb, "", SOFT)
    yield "opacity first", (SOFT, *COLOR), 16, (soft[3], *known), "/SMaskInData 1", (COLOR, rgb, "", SOFT)
    yield "no opacity", COLOR, 16, (), "/SMaskInData 1", (COLOR, rgb)
    yield "gray with opacity", two, 17, ((0, 1), (1, 0)), "/SMaskInData 1", ((64,), "/DeviceGray", "", SOFT)
    yield "gray without it", two, 17, ((0, 1), (1, 0)), "", ((64,), "/DeviceGray")
    yield "cmyk with opacity", (*four, 200), 12, (), "/SMaskInData 1", (four, cmyk, "", 200)
    yield "all is clear", (*COLOR, 0), 16, soft, "/SMaskInData 1", (COLOR, rgb, "", 0)
    # Colours that are multiplied already, or mixed with a matte: 16 = 32 * 128 / 255
    done = tuple(round(v * SOFT / 255) for v in COLOR)
    yield "multiplied", (*done, SOFT), 16, soft, "/SMaskInData 2", (COLOR, rgb, "", SOFT)
    mixed = tuple(round(255 * m + (v - 255 * m) * SOFT / 255) for v, m in zip(COLOR, (0, 1, 0.5)))
    yield "matte", (*mixed, SOFT), 16, soft, "/SMaskInData 2 /Matte [0 1 .5]", (COLOR, rgb, "", SOFT)


def main():
    binary, wrong, count = sys.argv[1], [], 0
    with tempfile.TemporaryDirectory() as work:
        # What is drawn again is decoded in another way.
        for side, halvings, sizes in (40, 0, (48,)), (600, 3, (48,)), (600, 3, (40, 44, 48)):
            for name, channels, space, roles, fields, (samples, colors, *more) in cases():
                want = render(work, binary, plain(side, samples, colors, *more), 60)
                data = flat(side, channels, space, roles, halvings=halvings)
                got = render(work, binary, page(data, side, f"/Filter /JPXDecode {fields}", sizes=sizes), 60)
                worst = 255 if not got else max(abs(a - b) for a, b in zip(want[2], got[2]))
                if worst > 1:
                    at = 3 * (60 * 30 + 30)
                    seen, meant = (tuple(v[2][at : at + 3]) if v else None for v in (got, want))
                    wrong.append(f"{name}, side {side}, drawn {len(sizes)} times: {seen} for {meant}")
                count += 1
    assert not wrong, "\n".join(wrong)
    print(f"{count} pictures in JPEG 2000 look like plain samples")


if __name__ == "__main__":
    main()
