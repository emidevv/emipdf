# SPDX-License-Identifier: AGPL-3.0-or-later
"""Streaming area reduction with an analytically known asymmetric input."""

import random
import sys
import tempfile
import zlib
from pdfwriter import document, render, stream


def fixture(rotate, reflected, reverse, huge=False, interpolate="true"):
    factor = 8192 if huge else 6
    w, h = 8 * factor, 5 * factor
    comp = zlib.compressobj(1)
    payload = bytearray()
    for j in range(5):
        row = b"".join(bytes((8 + 32 * i, 18 + 32 * j, 30 + 8 * i + 16 * j)) * factor for i in range(8))
        # Mix None and Up prediction, including changes of source color.
        payload += comp.compress(b"\0" + row)
        repeated = b"\2" + bytes(3 * w)
        for _ in range(factor - 1):
            payload += comp.compress(repeated)
    payload += comp.flush()
    decode = "1 0 0 1 1 0" if reverse else "0 1 0 1 0 1"
    hint = f"/Interpolate {interpolate}" if interpolate else ""
    desc = (
        f"/Type /XObject /Subtype /Image /ColorSpace /DeviceRGB /Width {w} /Height {h} "
        f"/BitsPerComponent 8 {hint} /Decode [{decode}] /Filter [/FlateDecode] "
        f"/DecodeParms [<< /Predictor 15 /Columns {w} /Colors 3 >>]"
    )
    ctm = "-8 0 0 5 8 0" if reflected else "8 0 0 5 0 0"
    pdf = document(
        ["1 0 6 5 re W n q ", f"{ctm} cm /I Do Q"],
        [stream(payload, desc, False)],
        "/XObject << /I 4 0 R >>",
        (8, 5),
        rotate,
    )
    expected = []
    for j in range(5):
        row = []
        for x in range(8):
            i = 7 - x if reflected else x
            r, g, b = 8 + 32 * i, 18 + 32 * j, 30 + 8 * i + 16 * j
            if reverse:
                r, b = 255 - r, 255 - b
            row.append(bytes((r, g, b)) if 1 <= x < 7 else b"\xff" * 3)
        expected.append(row)
    for _ in range(rotate // 90):
        expected = list(zip(*expected[::-1]))
    return pdf, (len(expected[0]), len(expected), b"".join(b"".join(row) for row in expected))


# JPEG 2000, 16 x 16: the colour (200, 40, 120) everywhere, and a fourth channel for the opacity, 64.
CLEAR = bytes.fromhex(
    "0000000c6a5020200d0a870a00000014667479706a703220000000006a7032200000004f6a70326800000016696864720000"
    "0010000000100004070700000000000f636f6c72010000000000100000002263646566000400000000000100010000000200"
    "0200000003000300010000000000a76a703263ff4fff51003200000000001000000010000000000000000000000010000000"
    "1000000000000000000004070101070101070101070101ff52000c00000001000004040001ff5c00044040ff90000a000000"
    "0000530001ff93cfb46414005caff4c7b0370000000061212fdac4400000c2425fff7fcfb448115054aff49d232400000000"
    "018484bfff7fc1f207115054aff4c87fcfb41c115054aff4c87fffd9"
)


def opacity(inside, space):
    """The channel counts if /SMaskInData is 1. If it is 2 the colours have been multiplied with it."""
    fields = f"/Type /XObject /Subtype /Image /Width 16 /Height 16 /Filter /JPXDecode {space} {inside}"
    page = "0 1 0 rg 0 0 8 8 re f 8 0 0 8 0 0 cm /I Do"
    pdf = document(page, [stream(CLEAR, fields, False)], "/XObject << /I 4 0 R >>", (8, 8))
    colour, share = (200, 40, 120), 64 / 255
    if inside.endswith("2"):
        colour = [min(255, c / share) for c in colour]
    if not inside.endswith(("1", "2")):
        share = 1
    return pdf, [c * share + g * (1 - share) for c, g in zip(colour, (0, 255, 0))]


def unusual():
    """Pictures with entries that few have, and no filter or one for all kinds of data. Each paints the page in one colour."""
    fields = "/Type /XObject /Subtype /Image /Width 2 /Height 2 /BitsPerComponent 8"
    grey, rgb = f"{fields} /ColorSpace /DeviceGray", f"{fields} /ColorSpace /DeviceRGB"
    page, colour, names = "8 0 0 8 0 0 cm /I Do", bytes((200, 40, 120)), "/XObject << /I 4 0 R >>"
    cover, half = stream(b"\xff" * 4, grey), stream(b"\x80" * 4, grey)
    inline = "8 0 0 8 0 0 cm BI /W 2 /H 2 /BPC 8 /CS /Own /F /AHx ID 01010101> EI"
    yield inline, [], "/ColorSpace << /Own [/Indexed /DeviceRGB 1 <000000C82878>] >>", colour
    for packed in False, True:
        other = "/Alternates [<< /Image 6 0 R /DefaultForPrinting false >>]"
        yield page, [stream(colour * 4, f"{rgb} {other}", packed), half, cover], names, colour
        masks = "/SMask 5 0 R /Mask 6 0 R"
        clear, closed = (stream(v * 2, f"{fields[:-1]}1 /ImageMask true", packed) for v in (b"\0", b"\xff"))
        yield page, [stream(colour * 4, f"{rgb} {masks}", packed), half, clear], names, bytes((227, 147, 187))
        for more in "", other:  # a stencil as a soft mask is a stencil
            picture = stream(colour * 4, f"{rgb} /SMask 5 0 R {more}", packed)
            yield page, [picture, clear, cover], names, colour
            yield page, [picture, closed, cover], names, b"\xff" * 3


def between(seed, last, gap, space):
    """A picture in the text, a mark, and the picture again. The last byte of its data can look like white space."""
    r = random.Random(seed)
    pixels = b"".join(bytes([r.randrange(256)]) * 3 for _ in range(4))[:11]
    pixels += bytes([(last - 1 - sum(pixels)) % 256])  # RFC 1950: the data end in one more than the sum
    data = zlib.compress(b"\0" + pixels[:6] + b"\0" + pixels[6:])
    assert data[-1] == last
    fields = f"/W 2 /H 2 /BPC 8 /CS /{space} /F /Fl /DP << /Predictor 15 /Colors 3 /Columns 2 >>"
    picture = f"BI {fields} ID ".encode() + data + gap + b"EI Q "
    page = b"q 4 0 0 4 0 0 cm " + picture + b"0 1 0 rg 0 4 8 4 re f q 4 0 0 4 4 0 cm " + picture
    rows = [(pixels[i : i + 3] * 2 + pixels[i + 3 : i + 6] * 2) * 2 for i in (0, 0, 6, 6)]
    return document(page, [], "/ColorSpace << /Own /DeviceRGB >>", (8, 8)), b"\0\xff\0" * 32 + b"".join(rows)


def check_order(work, binary):
    """An opaque picture covers an earlier mark even when painted with its neighbours."""
    pictures = []
    code = []
    for i in range(8):
        fields = "/Type /XObject /Subtype /Image /Width 31 /Height 31 /BitsPerComponent 8 /ColorSpace /DeviceRGB"
        pictures.append(stream(bytes([32 + 7 * i, 91, 172]) * 31**2, fields))
        code.append(f"q 24 0 0 24 {28 * (i % 4)} {28 * (i // 4)} cm /I{i} Do Q")
    names = "/XObject << " + " ".join(f"/I{i} {i + 4} 0 R" for i in range(8)) + " >>"

    def paint(ops):
        pdf = document(" ".join(ops), pictures, names, size=(112, 112))
        return render(work, binary, pdf, 1300)

    expected = paint(code)
    assert expected
    for x, y in [(32, 4), (88, 32)]:
        mark = f"q 1 0 1 rg {x} {y} 7 8 re f Q"
        assert paint([mark, *code]) == expected
        above = paint([*code, mark])
        assert above and above != expected


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check_order(work, sys.argv[1])
        for i in range(16):
            for hint in ("true", "false", None):
                data, answer = fixture(90 * (i % 4), bool(i & 4), bool(i & 8), interpolate=hint)
                assert render(work, sys.argv[1], data, 8) == answer, (i, hint)
        print("48 RGB reductions with both interpolation hints and no hint passed", flush=True)
        desc = (
            "/Type /XObject /Subtype /Image /ColorSpace /DeviceGray /Width 8 /Height 8 "
            "/BitsPerComponent 1 /Filter /JBIG2Decode"
        )
        # A standalone JBIG2 file is invalid inside PDF. Recovery must
        # preserve the painted backdrop, including near the image edge.
        bad = stream(bytes.fromhex("974A42320D0A1A0A 03 00000001 33 00 00 00000000"), desc, False)
        data = document("0 1 0 rg 0 0 8 8 re f 8 0 0 8 0 0 cm /I Do", [bad], "/XObject << /I 4 0 R >>", size=(8, 8))
        assert render(work, sys.argv[1], data, 8) == (8, 8, bytes([0, 255, 0]) * 64)
        print("Invalid JBIG2 file organization preserved the backdrop")
        for inside in "", "/SMaskInData 0", "/SMaskInData 1", "/SMaskInData 2":
            for space in "", "/ColorSpace /DeviceRGB":
                data, want = opacity(inside, space)
                w, h, got = render(work, sys.argv[1], data, 8)
                assert all(abs(v - want[i % 3]) <= 1 for i, v in enumerate(got)), (inside, space, got[:3], want)
        print("Opacity inside of JPEG 2000 pictures passed")
        for page, objects, names, want in unusual():
            w, h, got = render(work, sys.argv[1], document(page, objects, names, (8, 8)), 8)
            assert all(abs(v - want[i % 3]) <= 1 for i, v in enumerate(got)), (page, names, got[:3], want)
        print("Pictures with a palette of the page, with others beside them and with two masks passed")
        for space in "G", "Own":  # one sample is black, one white, and between their middles it is mixed
            page = f"8 0 0 8 0 0 cm BI /W 2 /H 1 /BPC 8 /CS /{space} /I true /F /AHx ID 00FF> EI"
            w, h, got = render(work, sys.argv[1], document(page, [], "/ColorSpace << /Own /DeviceGray >>", (8, 8)), 8)
            want = [255 * min(1, max(0, (x + 0.5) / 4 - 0.5)) for x in range(8)]
            assert all(abs(v - want[i // 3 % 8]) <= 1 for i, v in enumerate(got)), (space, got[:24:3].hex(" "), want)
        print("Smoothed inline pictures passed")
        # The first two samples decode to the same green. Only the one with
        # raw index 1 is transparent, so it must show the red underneath.
        code = ("1 0 0 rg 0 0 8 8 re f 8 0 0 8 0 0 cm BI /W 4 /H 1 /BPC 2 "
                "/CS [/Indexed /DeviceRGB 3 <0000FFFFFF0000FF0000FF00>] "
                "/D [3 0] /Mask [1 1] /F /AHx ID 1B> EI")
        row = b"".join(bytes.fromhex(rgb) * 2 for rgb in ("00ff00", "ff0000", "ffff00", "0000ff"))
        got = render(work, sys.argv[1], document(code, size=(8, 8)), 8)
        assert got and got[2] == row * 8
        for seed in range(240):
            what = seed, b"\r\n"[seed % 2], (b"\n", b"\r\n", b" ")[seed % 3], ("Own", "RGB")[seed // 6 % 2]
            data, want = between(*what)
            got = render(work, sys.argv[1], data, 8)
            assert got and got[2] == want, (what, got)
        print("240 pages with inline pictures up to EI passed")
        # The first row of this grey swatch contains apparent operators.
        # Two pictures in sequence also check the position after EI.
        raw = bytes(range(128)) + b" EI " * 96
        for level in (0, 1, 9):
            for gap in (b" ", b"\r\n"):
                image = b"BI /W 128 /H 4 /CS /G /BPC 8 /F /Fl ID " + zlib.compress(raw, level) + gap + b"EI Q "
                page = b"q 128 0 0 4 0 4 cm " + image + b"q 128 0 0 4 0 0 cm " + image
                got = render(work, sys.argv[1], document(page, size=(128, 8)), 128)
                assert got and got[2] == bytes(v for v in raw * 2 for _ in range(3)), (level, gap)
        print("Consecutive inline Flate pictures passed")
        if "--huge" in sys.argv:
            for hint in ("true", "false", None):
                data, answer = fixture(270, True, False, True, interpolate=hint)
                assert render(work, sys.argv[1], data, 8, 90) == answer
                print("2,684,354,560-pixel identity Decode passed, interpolation", hint)
