#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A file of a few kilobytes can hold gigabytes behind what is needed of a stream, or hundreds of megabytes
that say nothing before it, in it or among the parts of a picture. Such a page looks like one without them,
and takes neither much time nor much memory.

    python3 test/surplus.py build/native
"""

from pathlib import Path
from pdfwriter import document, jpeg, stream
from resource import RUSAGE_CHILDREN, getrusage
import subprocess
import sys
import tempfile
from wavelets import COLOR, box, flat
import zlib

SIZE = 100


def surplus(data, fields, gigabytes):
    """The data and so many zeros behind them, in a sound stream with two filters."""
    piece = bytes(1 << 24)
    coder = zlib.compressobj(9, zlib.DEFLATED, -15)
    text = coder.compress(data) + coder.flush(zlib.Z_FULL_FLUSH)
    zeros = coder.compress(piece) + coder.flush(zlib.Z_FULL_FLUSH)
    count = gigabytes << 6
    # By RFC 1950 a zero leaves the first sum as it is and adds it to the second one.
    low, high = zlib.adler32(data) & 65535, zlib.adler32(data) >> 16
    check = (high + low * count * len(piece)) % 65521 << 16 | low
    data = zlib.compress(b"\x78\x9c" + text + zeros * count + coder.flush() + check.to_bytes(4, "big"), 9)
    return stream(data, fields + "/Filter [/FlateDecode /FlateDecode]", compress=False)


def hollow(data, fields, megabytes):
    """The data behind so many megabytes of blocks without a byte, packed once more."""
    coder, piece = zlib.compressobj(), b"\0\0\0\377\377" * (1 << 20)
    parts = [b"\x78\x9c", *[piece] * (megabytes // 5), zlib.compress(data)[2:]]
    text = b"".join(coder.compress(part) for part in parts) + coder.flush()
    return stream(text, fields + "/Filter [/FlateDecode /FlateDecode]", compress=False)


def picture(width, height, space="/DeviceRGB", more=""):
    return f"/Type /XObject /Subtype /Image /Width {width} /Height {height} /BitsPerComponent 8 /ColorSpace {space} {more} "


def cases():
    """Each time a stream, what its dictionary says, the other objects, the resources, and what the page draws."""
    waves = bytes((37 * i * i + 11 * i) % 251 for i in range(40 * 30 * 3))
    rows = b"".join(b"\1" + waves[i : i + 120] for i in range(0, len(waves), 120))
    show, one = "q 80 9 -7 70 12 8 cm /I Do Q", "/XObject << /I 4 0 R >> "
    yield "picture", waves, picture(40, 30), [], one, show
    params = "/DecodeParms [null << /Predictor 15 /Colors 3 /Columns 40 >>] "
    yield "predictor", rows, picture(40, 30, more=params), [], one, show
    yield "soft mask", waves[:1200], picture(40, 30, "/DeviceGray"), [stream(waves, picture(40, 30, more="/SMask 4 0 R"))], (
        "/XObject << /I 5 0 R >> "
    ), show
    yield "palette", waves[:768], "", [stream(waves[:1200], picture(40, 30, "[/Indexed /DeviceRGB 255 4 0 R]"))], (
        "/XObject << /I 5 0 R >> "
    ), show
    table = "/FunctionType 0 /Domain [0 1] /Range [0 1 0 1 0 1] /Size [90] /BitsPerSample 8 "
    shading = f"/Shading << /S << /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 {SIZE} 20] /Function 4 0 R >> >> "
    yield "samples", waves[:270], table, [], shading, "/S sh"
    ink = "/ColorSpace << /C [/Separation /Ink /DeviceRGB 4 0 R] >> "
    yield "samples of an ink", waves[:270], table, [], ink, "/C cs .3 scn 10 10 60 60 re f .7 scn 30 30 60 60 re f"
    program = "/FunctionType 4 /Domain [0 1] /Range [0 1 0 1 0 1] "
    yield "calculator", b"{ dup dup mul exch dup 1 exch sub }", program, [], shading, "/S sh"


def late():
    """Pictures for a codec, and the same with tens of megabytes that it has to pass before it comes to the end."""
    notes = (b"\xff\xfe\xff\xff" + bytes(65533)) * 800
    blocks = [(37 * i % 256, (90 + 53 * i) % 256, 11 * i * i % 256) for i in range(20)]
    whole = jpeg(blocks, 5)
    # Cameras write a small picture into a note. It has an end of its own.
    small = b"\xff\xfe" + (2 + len(whole)).to_bytes(2, "big") + whole
    yield "notes before a JPEG", whole, whole[:2] + small + notes + whole[2:], picture(40, 32), "DCT"
    alone = [jpeg([(block[i],) for block in blocks], 5, names=[i + 1]) for i in range(3)]
    scans = [one[one.rindex(b"\xff\xda") : -2] for one in alone]
    apart = whole[: whole.rindex(b"\xff\xda")] + notes.join(scans) + whole[-2:]
    yield "notes between its scans", whole, apart, picture(40, 32), "DCT"
    whole = flat(48, COLOR, 16)
    codes = whole.index(b"jp2c") - 4
    yield "a free box", whole, whole[:codes] + box(b"free", bytes(50 << 20)) + whole[codes:], picture(48, 48), "JPX"


def draw(binary, work, objects, resources, contents):
    (work / "case.pdf").write_bytes(document(contents, objects, resources, (SIZE, SIZE)))
    subprocess.run([binary, work / "case.pdf", str(SIZE), work / "out", "1"], check=True, stdout=subprocess.PIPE)
    seen = (work / "out_p1.ppm").read_bytes()
    (work / "out_p1.ppm").unlink()
    return seen


def main(binary):
    count = 0
    with tempfile.TemporaryDirectory() as work:
        for name, data, fields, others, resources, contents in cases():
            streams = [surplus(data, fields, 0), surplus(data, fields, 3), hollow(data, fields, 200)]
            wanted, *seen = (draw(binary, Path(work), [one, *others], resources, contents) for one in streams[: 3 - (count > 1)])
            assert len(set(wanted)) > 9 and all(picture == wanted for picture in seen), name
            count += 1
        for name, *streams, fields, codec in late():
            fields += f"/Filter [/FlateDecode /{codec}Decode]"
            one, show = "/XObject << /I 4 0 R >> ", "1 1 0 rg 0 0 99 50 re f q 80 9 -7 70 12 8 cm /I Do Q"
            pages = [draw(binary, Path(work), [stream(zlib.compress(v), fields, False)], one, show) for v in streams]
            assert len(set(pages[0])) > 9 and pages[0] == pages[1], name
            count += 1
    memory = getrusage(RUSAGE_CHILDREN).ru_maxrss >> (20 if sys.platform == "darwin" else 10)
    assert memory < 400, f"{memory} MB"
    print(count, "streams with up to gigabytes behind, before or among what is needed")


if __name__ == "__main__":
    main(*sys.argv[1:])
