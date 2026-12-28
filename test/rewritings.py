#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small drawings, each written in many ways: in forms, groups, cells, letters and notes, under clips that cut
nothing, with matrices that cancel out, colours by other names, paths in other pieces, contents in many streams.
Every one has to look like the first, and to be drawn in time. The library may not be asked.
"""

import base64
import re
import subprocess
import sys
import tempfile
from pdfwriter import document, render, stream

SIDE = 200


def form(body, resources, fields=""):
    fields += f" /Type /XObject /Subtype /Form /BBox [0 0 {SIDE} {SIDE}] /Resources << {resources} >>"
    return stream(body, fields)


class Drawing:
    """Marks, each with the state that it is painted in, and what their names stand for."""

    def __init__(self, marks, resources="", objects=()):
        self.marks, self.resources, self.objects = list(marks), resources, list(objects)
        self.options, self.rotate, self.box, self.cut = "", 0, None, lambda code: [stream(code)]

    def add(self, record):
        self.objects.append(record)
        return f"{3 + len(self.objects)} 0 R"

    def name(self, kind, value):
        key = f"/N{len(self.resources)}"
        entry = f"/{kind} << {key} {value} "
        known = f"/{kind} <<" in self.resources
        self.resources = self.resources.replace(f"/{kind} <<", entry, 1) if known else f"{self.resources}{entry}>> "
        return key

    def code(self):
        return "\n".join(f"q {state} {paint} Q" for state, paint in self.marks)

    def only(self, code):
        self.marks = [("", code)]

    def pdf(self):
        streams = self.cut(self.code())
        size = SIDE, SIDE
        as_it_is = {"pack": lambda s: s, "box": self.box}
        return document(streams, self.objects, self.resources, size, self.rotate, self.options, **as_it_is)


def shapes():
    ramp = "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [20 0 90 0] /Extend [true true] /Function "
    ramp += "<< /FunctionType 2 /Domain [0 1] /N 1 /C0 [1 .2 0] /C1 [0 .3 1] >> >>"
    cell = "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 9 9] /XStep 9 /YStep 9 /Resources << >>"
    marks = [
        (".9 .95 1 rg", "0 0 200 200 re f"),
        ("/Pattern cs /Ramp scn", "20 20 m 90 25 l 80 90 l 55 60 l 25 85 l h f"),
        ("1 0 0 1 100 10 cm /Pattern cs /Cells scn", "0 0 m 80 0 l 60 70 90 80 5 75 c h f"),
        (".2 .5 .1 rg .4 0 .4 RG 5 w 1 j", "30 120 m 60 185 l 95 130 l h B"),
        ("/Dim gs 1 0 0 rg", "50 100 90 40 re f*"),
        ("0 0 1 RG 3 w [12 7] 4 d", "110 110 m 190 120 200 190 120 185 c S"),
    ]
    names = "/Pattern << /Ramp << /PatternType 2 /Shading 5 0 R >> /Cells 4 0 R >> /ExtGState << /Dim << /ca .4 >> >> "
    return Drawing(marks, names, [stream("1 .8 0 rg 1 1 5 5 re f 0 .4 .3 rg 5 5 3 3 re f", cell), ramp])


def letters():
    square = stream("700 0 0 0 600 600 d1 0 0 600 600 re 150 150 300 300 re f*")
    face = "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 700 600] /FontMatrix [.001 0 0 .001 0 0] /FirstChar 65 "
    face += "/LastChar 65 /Widths [700] /Encoding << /Differences [65 /A] >> /CharProcs << /A 4 0 R >> >>"
    plain = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"
    marks = [("0 .2 .5 rg", f"BT /F 24 Tf 1 0 .2 1 {3 * i} {8 + 32 * i} Tm (Row.{i},of-text) Tj ET") for i in range(5)]
    marks.append((".7 0 0 rg", "BT /S 30 Tf 20 165 Td (AAAAA) Tj ET"))
    return Drawing(marks, f"/Font << /F {plain} /S 5 0 R >> ", [square, face])


def dashes():
    """Fine lines under a mark that darkens them."""
    marks = [("1 1 1 rg", "0 0 200 200 re f")]
    for i in range(300):
        x, y = i * 37 % 199, i * 83 % 200
        marks.append((f".{i % 7} .3 .{i % 5} RG .4 w [2.5 1.5] 0 d", f"{x} {y} m {y} {200 - x} l S"))
    marks.append(("/Dark gs .6 .9 1 rg", "40 40 120 120 re f"))
    return Drawing(marks, "/ExtGState << /Dark << /BM /Multiply >> >> ")


def mixtures():
    """Lines of ten thousand dashes each below marks whose colours depend on them."""
    marks = [(".95 1 .9 rg", "0 0 200 200 re f")]
    for i in range(300):
        y = i * 53 % 200
        marks.append((f".{i % 7} .2 .{i % 5} RG 3 w [.0{10 + i % 9} .01] 0 d", f"-10 {y} m 210 {y + i % 3} l S"))
    marks.append(("/Unlike gs .9 .6 .1 rg", "30 30 80 120 re f"))
    marks.append(("/Light gs .3 .1 .7 rg", "70 60 m 190 80 l 110 190 l h f"))
    modes = "/ExtGState << /Unlike << /BM /Difference >> /Light << /BM /Screen /ca .7 >> >> "
    return Drawing(marks, modes)


def clips():
    """Clips in clips, each with a mark."""
    code = []
    for i in range(60):
        code.append(f"{i} {i / 2} m {200 - i / 2} {i} l {199 - i} {200 - i} l {i / 3:.3f} {199 - i} l h W n")
        code.append(f".{i % 9} .{i * 5 % 9} .{i * 7 % 9} rg {i * 31 % 150} {i * 47 % 150} 60 60 re f")
    return Drawing([("", " ".join(code))])


def in_forms(depth, fields=""):
    def way(d):
        for _ in range(depth):
            inner = d.add(form(d.code(), d.resources, fields))
            d.resources = f"/XObject << /All {inner} >> "
            d.only("/All Do")

    return way


def each_in_form(fields="", outside=False):
    def way(d):
        names, marks = d.resources, d.marks
        d.marks = []
        for state, paint in marks:
            inner = d.add(form(paint if outside else f"{state} {paint}", names, fields))
            d.marks.append((state if outside else "", f"{d.name('XObject', inner)} Do"))

    return way


def windows(d):
    """All of it four times, each time a quarter is seen."""
    in_forms(1)(d)
    d.only(" ".join(f"q {x} {y} 100 100 re W n {d.code()} Q" for x in (0, 100) for y in (0, 100)))


def veiled(d):
    """A group in a mask without marks on a white ground."""
    in_forms(1, GROUP)(d)
    veil = d.add(form("", "", GROUP.replace("/S", "/CS /DeviceGray /S")))
    mask = f"<< /SMask << /S /Luminosity /BC [1] /G {veil} >> >>"
    d.only(f"{d.name('ExtGState', mask)} gs {d.code()}")


def alone(d):
    """A knockout group with one element."""
    in_forms(1, GROUP)(d)
    in_forms(1, GROUP.replace("/S", "/K true /S"))(d)


def cell(d):
    fields = "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 200 200] /XStep 200 /YStep 200"
    d.resources = f"/Pattern << /All {d.add(stream(d.code(), f'{fields} /Resources << {d.resources} >>'))} >> "
    d.only("/Pattern cs /All scn 0 0 200 200 re f")


def letter(d):
    glyph = d.add(stream("200 0 d0 " + d.code()))
    face = "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 200 200] /FontMatrix [.005 0 0 .005 0 0] /FirstChar 65 "
    face += "/LastChar 65 /Widths [200] /Encoding << /Differences [65 /A] >> "
    d.resources = f"/Font << /Own {d.add(f'{face} /CharProcs << /A {glyph} >> /Resources << {d.resources} >> >>')} >> "
    d.only("BT /Own 200 Tf (A) Tj ET")


def note(d):
    looks = d.add(form(d.code(), d.resources))
    d.options = f"/Annots [ << /Type /Annot /Subtype /Stamp /F 4 /Rect [0 0 200 200] /AP << /N {looks} >> >> ]"
    d.resources = ""
    d.only("")


def around(before, after=""):
    def way(d):
        d.only(f"{before} {d.code()} {after}")

    return way


def framed(d):
    """Each line in a frame that it does not touch, all of them under a clip of two halves."""
    marks = []
    for state, paint in d.marks:
        if re.fullmatch(r"[-\d. ]+ m [-\d. ]+ l S", paint):
            a, b, c, e = (float(x) for x in re.findall(r"-?[\d.]+", paint))
            x, y, r = (a + c) / 2, (b + e) / 2, abs(a - c) + abs(b - e) + 9
            paint = f"{x - r} {y} m {x} {y - r} l {x + r} {y} l {x} {y + r} l h W n {paint}"
        marks.append((state, paint))
    d.marks = marks
    around(HALVES)(d)


def repeated(d):
    """Lists of dashes that say the same twice."""
    d.marks = [(re.sub(r"\[([\d. ]+)\]", r"[\1 \1]", state), paint) for state, paint in d.marks]


def enclosed(d):
    """Shadings in boxes around the page, with functions in others."""
    more = r"/BBox [-9 -9 300 300] /Function << /FunctionType 3 /Domain [0 1] /Bounds [] /Encode [0 1]"
    more += r" /Functions [\1] >>"
    d.objects = [re.sub(r"/Function (<<[^<>]*>>)", more, o) if isinstance(o, str) else o for o in d.objects]


def neutral(d):
    state = d.name("ExtGState", "<< /ca 1 /CA 1 /BM /Normal /SMask /None >>")
    d.only(f"{state} gs q q {d.code()} Q Q")


def turned(d):
    in_forms(1)(d)  # so that patterns turn as well
    d.rotate = 90
    d.only(f"0 1 -1 0 200 0 cm {d.code()}")


def moved(d):
    in_forms(1)(d)
    d.box = (-30, 45, 170, 245)
    d.only(f"1 0 0 1 -30 45 cm {d.code()}")


def middle(a, b):
    return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2


def boxes(operator, n, last):
    x, y, w, h = n
    return f"{x} {y} m {x + w} {y} l {x + w} {y + h} l {x} {y + h} l h"


def halves(operator, n, last):
    a, b, c = middle(last, n[:2]), middle(n[:2], n[2:4]), middle(n[2:4], n[4:])
    p, q = middle(a, b), middle(b, c)
    numbers = [*a, *p, *middle(p, q)], [*q, *c, *n[4:]]
    return " ".join(" ".join(f"{x:.6f}" for x in part) + " c" for part in numbers)


def two(operator, n, last):
    x, y = middle(last, n)
    return f"{x:.6f} {y:.6f} l {n[0]} {n[1]} l"


def bent(operator, n, last):
    (x, y), (a, b) = last, n
    return f"{x + (a - x) / 3:.6f} {y + (b - y) / 3:.6f} {x + (a - x) / 1.5:.6f} {y + (b - y) / 1.5:.6f} {a} {b} c"


def rewritten(**ways):
    """Some operators in other words, told their numbers and the point before."""

    def change(text):
        out, numbers, last = [], [], None
        for word in text.split():
            if re.fullmatch(r"-?[\d.]+", word):
                numbers.append(float(word))
                continue
            plain = " ".join([*(f"{x:g}" for x in numbers), word])
            out.append(ways[word](word, numbers, last) if word in ways else plain)
            last = numbers[-2:] if word in ("m", "l", "c") else last
            numbers = []
        return " ".join(out)

    def way(d):
        d.marks = [(change(state), change(paint)) for state, paint in d.marks]

    return way


def colors(name):
    """Each colour for fills by another name."""

    def way(d):
        known = {}

        def other(operator, n, last):
            rgb = " ".join(f"{x:g}" for x in n)
            if rgb not in known:
                known[rgb] = name(d, rgb)
            return known[rgb]

        rewritten(rg=other)(d)

    return way


def spot(d, rgb):
    tint = f"<< /FunctionType 2 /Domain [0 1] /N 1 /C0 [1 1 1] /C1 [{rgb}] >>"
    return f"{d.name('ColorSpace', f'[/Separation /Spot /DeviceRGB {tint}]')} cs 1 scn"


def listed(d, rgb):
    table = "".join(f"{round(255 * float(x)):02x}" for x in rgb.split())
    return f"{d.name('ColorSpace', f'[/Indexed /DeviceRGB 1 <000000{table}>]')} cs 1 sc"


def flat(rgb):
    ramp = f"<< /FunctionType 2 /Domain [0 1] /N 1 /C0 [{rgb}] /C1 [{rgb}] >>"
    return f"<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] /Extend [true true] /Function {ramp} >>"


def shaded(d, rgb):
    return f"/Pattern cs {d.name('Pattern', f'<< /PatternType 2 /Shading {flat(rgb)} >>')} scn"


def poured(d):
    """Fills as clips with a shading of one colour in them."""
    marks = []
    for state, paint in d.marks:
        color = re.findall(r"([\d. ]+) rg", state)
        path, _, operator = paint.rpartition(" ")
        if color and operator in ("f", "f*"):
            paint = f"{path} W{operator[1:]} n {d.name('Shading', flat(color[-1]))} sh"
        marks.append((state, paint))
    d.marks = marks


def streams(words):
    """The contents in many streams, which can begin between any two words."""

    def way(d):
        def cut(code):
            all_words = code.split()
            return [stream(" ".join(all_words[i : i + words])) for i in range(0, len(all_words), words)]

        d.cut = cut

    return way


def printable(d):
    d.cut = lambda code: [stream(base64.a85encode(code.encode()) + b"~>", "/Filter /ASCII85Decode", False)]


def objects(d):
    """Every member of an array in the resources as an object of its own."""
    share = lambda m: m[0] if " R" in m[0] else "[" + " ".join(d.add(x) for x in m[1].split()) + "]"
    d.resources = re.sub(r"\[([^\]\[<]*)\]", share, d.resources)


GROUP = "/Group << /S /Transparency >>"
ALONE = "/Group << /S /Transparency /I true >>"
OCTAGON = "-90 60 m 60 -90 l 140 -90 l 290 60 l 290 140 l 140 290 l 60 290 l -90 140 l h W n"
HALVES = "0 0 100 200 re 100 0 100 200 re W n"
CIRCLE = "300 100 m 300 211 211 300 100 300 c -11 300 -100 211 -100 100 c -100 -11 -11 -100 100 -100 c "
CIRCLE += "211 -100 300 -11 300 100 c h W n"
WAYS = {
    "a form": in_forms(1),
    "forms in forms": in_forms(4),
    "a group": in_forms(1, GROUP),
    "groups in groups": in_forms(3, GROUP),
    "each mark in a form": each_in_form(),
    "each mark in a form with its state outside": each_in_form(outside=True),
    "each mark in a group": each_in_form(GROUP),
    "a cell": cell,
    "a letter": letter,
    "a note": note,
    "a neutral state": neutral,
    "scales that cancel out": around("8 0 0 8 0 0 cm .125 0 0 .125 0 0 cm"),
    "turns that cancel out": around(".8 .6 -.6 .8 9 -4 cm .8 -.6 .6 .8 -4.8 8.6 cm"),
    "a page on its side": turned,
    "a page that begins elsewhere": moved,
    "clips around the page": around("0 0 200 200 re W n -5 -5 210 210 re W* n " * 20),
    "an octagon around the page": around(OCTAGON),
    "a circle around the page": around(CIRCLE),
    "a ring around the page": around("-60 -60 320 320 re -40 -40 5 5 re W* n"),
    "a clip of two halves": around(HALVES),
    "a frame around each line": framed,
    "four windows": windows,
    "a mask of one colour": veiled,
    "a group alone in another": alone,
    "marked contents": around("/Span << /Lang (en) >> BDC", "EMC"),
    "dashes named twice": repeated,
    "shadings in boxes": enclosed,
    "boxes as lines": rewritten(re=boxes),
    "lines in halves": rewritten(l=two),
    "curves in halves": rewritten(c=halves),
    "lines as curves": rewritten(l=bent),
    "colours by name": colors(lambda d, rgb: f"/DeviceRGB cs {rgb} scn"),
    "spot colours": colors(spot),
    "listed colours": colors(listed),
    "colours as shadings": colors(shaded),
    "fills as clips": poured,
    "many streams": streams(5),
    "a stream for each word": streams(1),
    "ASCII85": printable,
    "numbers as objects": objects,
}


PLAIN = "1 1 .9 rg 0 0 200 200 re f /All Do"


def nested(clip="", paint="/Glow sh", levels=7, page=PLAIN, pen="3 w", glow="/DeviceRGB"):
    """Groups in groups with five in each, one of them in a mask."""
    ball = "190 100 m 160 130 150 190 100 190 c 40 180 20 150 10 100 c 40 70 50 10 100 10 c 160 20 180 50 190 100 c h"
    code = "{ 2 copy mul .02 mul sin 1 add 2 div 3 1 roll exch 3 mul cos 1 add 2 div exch 200 div }"
    fade = "/Function << /FunctionType 2 /Domain [0 1] /N 1 /C0 [1] /C1 [0] >>"
    glow = f"<< /ShadingType 1 /ColorSpace {glow} /Domain [0 200 0 200] /Function 5 0 R >>"
    disc = f"<< /ShadingType 3 /ColorSpace /DeviceGray /Coords [100 100 0 100 100 104] /Extend [true true] {fade} >>"
    names = "/Shading << /Glow 4 0 R >> /Pattern << /Glow << /PatternType 2 /Shading 4 0 R >> >>"
    objects = [glow, stream(code, "/FunctionType 4 /Domain [0 200 0 200] /Range [0 1 0 1 0 1]")]
    objects.append(form(f"{clip} /Disc sh", f"/Shading << /Disc {disc} >>", GROUP))
    objects.append(stream("{ }", "/FunctionType 4 /Domain [0 1 0 1 0 1] /Range [0 1 0 1 0 1]"))
    leaf = f"q {ball} W n {paint} Q 0 0 .4 RG {pen} {ball} S"
    objects.append(form(leaf, f"{names} /ExtGState << /Pen << /LW 3 >> >>"))
    modes = "/ExtGState << /A << /BM /Multiply /ca .75 >> /B << /BM /Screen /ca .9 >> /C << /BM /Luminosity /ca .8 >> "
    modes += "/D << /BM /Difference /SMask << /S /Luminosity /G 6 0 R >> >> >>"
    places = "A 4 -2", "B 104 -2", "D 4 102", "C 104 102", "A 54 50"
    for _ in range(levels):
        parts = (f"q /{m} gs .49 .04 -.04 .49 {x} {y} cm {clip} /In Do Q" for m, x, y in map(str.split, places))
        objects.append(form(" ".join(parts), f"{modes} /XObject << /In {3 + len(objects)} 0 R >>", ALONE))
    names += f" {modes} /XObject << /All {3 + len(objects)} 0 R >>"
    return document(page, objects, names, (SIDE, SIDE))


def differences(a, b):
    """The mean difference, and the share of samples that are far apart."""
    if a[:2] != b[:2]:
        return 255, 1
    apart = [abs(x - y) for x, y in zip(a[2], b[2])]
    return sum(apart) / len(apart), sum(x > 40 for x in apart) / len(apart)


SQUARE = "600 380 m 20 630 l -230 40 l 360 -210 l h W n"
FILL = "/Pattern cs /Glow scn -50 -60 m 260 -50 l 250 260 l -60 250 l h f"
LEAVES = {
    "clips that cut nothing": {"clip": SQUARE},
    "a fill for its shading": {"paint": FILL},
    "a box around its shading": {"glow": "/DeviceRGB /BBox [-5 -5 210 300]"},
    "three inks in its shading": {"glow": "[/DeviceN [/Red /Green /Blue] /DeviceRGB 7 0 R]"},
    "a pen from a dictionary": {"pen": "/Pen gs"},
}
BLENDS = "/All Do q /B gs .2 .5 .9 rg 10 20 50 60 re f Q {} q /A gs .9 .5 .2 rg 40 50 90 30 re f Q"
STAR = "/Pattern cs /Glow scn 30 90 m 170 120 l 60 180 l 90 30 l 150 170 l h"


def enlarged(work, binary, d, times=8):
    """What the drawing looks like if it is painted many times as large and then reduced."""
    w, h, v = render(work, binary, d.pdf(), times * SIDE, 30)
    out = []
    for top in range(0, h, times):
        rows = [v[3 * w * y : 3 * w * (y + 1)] for y in range(top, top + times)]
        for i in range(0, 3 * w, 3 * times):
            out += [sum(sum(row[i + c : i + 3 * times : 3]) for row in rows) / times**2 for c in range(3)]
    return w // times, h // times, out


def narrow(way):
    """The paper ends within the last pixels."""
    d = dashes()
    d.box = (0, 0, 199.7, 200)
    if way:
        way(d)
        d.only(d.code().replace("0 0 200 200 re", "0 0 199.7 200 re"))
    return d.pdf()


def main(binary):
    failed = []
    with tempfile.TemporaryDirectory() as work:
        first, picture = (render(work, binary, narrow(way), SIDE) for way in (None, cell))
        if not picture or differences(first, picture)[0] > 0.5:
            failed.append("a cell as large as the paper")
        first = render(work, binary, nested(), 2 * SIDE)
        for name, way in LEAVES.items():
            picture = render(work, binary, nested(**way), 2 * SIDE, 10)
            if not picture or differences(first, picture)[0] > 0.5:
                failed.append(f"groups in groups with {name}")
        ways = f"{STAR} f", f"q {STAR} W n -90 -90 380 380 re f Q"
        first, picture = (render(work, binary, nested(levels=5, page=BLENDS.format(v)), 2 * SIDE, 10) for v in ways)
        if not first or not picture or differences(first, picture)[0] > 0.5:
            failed.append("a shading beside groups in groups")
        for drawing in (shapes, letters, dashes, mixtures, clips):
            first = render(work, binary, drawing().pdf(), SIDE)
            for name, way in WAYS.items():
                d = drawing()
                way(d)
                try:
                    picture = render(work, binary, d.pdf(), SIDE, 10)
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
                    picture = None
                    print(error)
                mean, far = differences(first, picture) if picture else (255, 1)
                if mean <= 0.5 and far <= 0.004:
                    continue
                # Marks under a clip can be drawn more exactly than without one.
                truth = enlarged(work, binary, drawing()) if picture else first
                if not picture or differences(truth, picture) > min((0.5, 0.004), differences(truth, first)):
                    failed.append(f"{drawing.__name__} as {name}: mean {mean:.3f}, far {100 * far:.2f} %")
    if failed:
        raise SystemExit("\n".join(failed))
    print(f"Five drawings in {len(WAYS)} ways passed")


if __name__ == "__main__":
    main(sys.argv[1])
