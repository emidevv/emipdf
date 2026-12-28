#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Render independently written equivalent pages and require identical RGB.

    make build/native
    python3 test/program_variants.py build/native
    python3 test/program_variants.py build/native --large --trials 3

Use a one-core affinity for timing. No files are kept after the run. The two
spellings are measured in alternating order. Timing is diagnostic only.
"""

import argparse
import json
import resource
import subprocess
import tempfile
import zlib
from fractions import Fraction
from pathlib import Path


def data(x):
    return x if isinstance(x, bytes) else x.encode("ascii")


class Document:
    def __init__(self, width, height):
        self.w, self.h = width, height
        self.objects = [b"", b"", b""]

    def add(self, body):
        self.objects.append(data(body))
        return f"{len(self.objects)} 0 R"

    def stream(self, fields, contents):
        packed = zlib.compress(data(contents), 2)
        return self.add(
            data(f"<< {fields} /Filter /FlateDecode /Length {len(packed)} >>\nstream\n") + packed + b"\nendstream"
        )

    def page(self, resources, streams):
        parts = " ".join(self.stream("", s) for s in streams)
        ref = parts if len(streams) == 1 else f"[{parts}]"
        self.objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
        self.objects[1] = b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>"
        self.objects[2] = data(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w} {self.h}]"
            f" /Resources <<{resources}>> /Contents {ref} >>"
        )
        result = bytearray(b"%PDF-1.7\n%\xd7\xf1\xfa\xda\n")
        offsets = []
        for i, body in enumerate(self.objects, 1):
            offsets.append(len(result))
            result += data(f"{i} 0 obj\n") + body + b"\nendobj\n"
        start = len(result)
        result += data(f"xref\n0 {len(offsets) + 1}\n0000000000 65535 f \n")
        for pos in offsets:
            result += data(f"{pos:010d} 00000 n \n")
        result += data(f"trailer << /Size {len(offsets) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n")
        return bytes(result)


def make_form(d, body, resources="", matrix="1 0 0 1 0 0"):
    return d.stream(
        f"/Type /XObject /Subtype /Form /BBox [-2 -2 6 6] /Matrix [{matrix}] /Resources << {resources} >>", body
    )


def forms(case, alt, large):
    step = 4
    d = Document(1024, 768) if large else Document(216, 160)
    tri = ".25 .25 m 3.75 .25 l 2 3.5 l h f"
    square = ".25 .25 3.5 3.5 re f"
    shape = tri
    matrix = "1 0 0 1 0 0"
    resources = ""
    if case == "local":
        shape = square + (" q /DeviceGray cs .25 sc 1 1 2 2 re f* Q" if alt else " q .25 g 1 1 2 2 re f Q")
    elif case == "nested":
        if alt:
            leaf = make_form(d, tri, matrix="1 0 0 1 .5 -.25")
            mid = make_form(d, "q 1 0 0 1 -.5 .25 cm /K Do Q", f"/XObject << /K {leaf} >>")
            resources = f"/XObject << /K {mid} >>"
            shape = "q /K Do Q"
    elif case == "rotation":
        if alt:
            matrix = "0 1 -1 0 4 0"
            shape = ".25 3.75 m .25 .25 l 3.5 2 l h f*"
    elif case == "clip":
        shape = square
    elif case == "ink":
        inside = make_form(d, ".75 .75 2.5 2.5 re f")
        resources = f"/XObject << /Inset {inside} >>"
        shape = ("q .2 .9 .3 rg /Inset Do Q " if alt else "q .2 .9 .3 rg .75 .75 2.5 2.5 re f Q ") + tri
    elif case == "bounds":
        shape = "0 0 4 4 re W n -4 -3 13 10 re f" if alt else "0 0 4 4 re f"  # Clips to boxes take whole pixels.
    elif case == "childspace":
        if alt:
            leaf = make_form(d, "q /N gs .3 .7 .8 scn " + tri + " Q", "/ExtGState << /N << /BM /Normal /ca 1 >> >>")
            resources = f"/XObject << /K {leaf} >>"
            shape = square + " q /K Do Q"
        else:
            shape = square + " q .3 .7 .8 rg " + tri + " Q"
    elif case == "split":
        shape = ".25 .25 m 3.75 .25 l 3.75 3.75 l .25 3.75 l h f*" if alt else square
    mark = make_form(d, shape, resources, matrix)
    res = f"/XObject << /Mark {mark} >> /ExtGState << /N << /ca 1 /BM /Normal >> >>"
    stream = []
    for j in range(0, d.h, step):
        for i in range(0, d.w, step):
            rgb = f".{1 + i % 9} .{1 + j % 9} .{1 + (i + j) % 9}"
            color = f"/DeviceRGB cs {rgb} scn" if alt and case == "inherited" else f"{rgb} rg"
            m = f"1 0 0 1 {i} {j} cm"
            call = f"{color} q {m} /Mark Do Q"
            if alt and case == "clip":
                call = f"/P <</MCID {len(stream)}>> BDC q {i} {j} 4 4 re W* n /N gs {call} Q EMC"
            if alt and case == "nested":
                call = f"q {m} {color} /Mark Do Q"
            stream.append(call + "\n")
    n = len(stream) // 4 if case == "split" and alt else len(stream)
    return d.page(res, ["".join(stream[i : i + n]) for i in range(0, len(stream), n)]), d.w


def glyphs(case, alt, large):
    # The same small rectangles drawn as paths or as decoded Type 3
    # glyphs with clipped, rotated, independently colored text runs.
    w, h = (384, 128) if large else (96, 16)
    d = Document(w, h)
    square = d.stream("", "1000 0 0 0 500 500 d1 0 0 500 500 re f")
    thin = d.stream("", "1000 0 0 0 250 500 d1 0 0 250 500 re f")
    font = d.add(
        f"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] "
        f"/FontMatrix [.001 0 0 .001 0 0] /FirstChar 65 /LastChar 66 /Widths [1000 1000] "
        f"/CharProcs << /A {square} /B {thin} >> /Resources << >> "
        f"/Encoding << /Type /Encoding /Differences [65 /A /B] >> >>"
    )
    parts = []
    for line in range(0, h, 8):
        parts.append(f"q 2 {line} {w - 4} 8 re W n")
        for j in range(line, line + 8):
            parts.append(".25 0 .5 rg" if j % 3 else "0 .75 .25 rg")
            if alt:
                seq = "4142" * (w // 2)
                text = f"<{seq}> Tj" if j % 2 else f"[<{seq}> 0] TJ"
                matrix = f"1 0 0 1 0 {j}" if j % 2 else f"-1 0 0 -1 {w} {j + 1}"
                parts.append(f"BT /G 1 Tf {matrix} Tm {text} ET")
            else:
                for i in range(w):
                    a = 0.5 if i % 2 == 0 else 0.25
                    x, y = (i, j) if j % 2 else (w - i - a, j + 0.5)
                    parts.append(f"{x} {y} {a} .5 re f")
        parts.append("Q")
    return d.page(f"/Font << /G {font} >>", ["\n".join(parts)]), w


def calculator(d, body, domain, outputs=3):
    return d.stream(f"/FunctionType 4 /Domain [{domain}] /Range [{'0 1 ' * outputs}]", "{ " + body + " }")


def functions(case, alt, large):
    w, h, count = (512, 384, 1600) if large else (128, 96, 80)
    d = Document(w, h)
    dom = "0 1 0 1"
    matrix = f"{w} 0 0 {h} 0 0"
    copy = "1 index 1 index" if alt else "2 copy"
    turn = copy + " .28125 mul exch .71875 mul add 3 1 roll exch .28125 mul exch .71875 mul add "
    if case == "escape":
        guard = "2 index abs 2 lt 2 index abs 2 lt and " if not alt else "1 index abs 2 lt 3 index abs 2 lt and "
        # x y t -> x*x-y*y-.62 2*x*y+.27 t+1
        update = "{ 2 index dup mul 2 index dup mul sub .62 sub 4 1 roll 3 1 roll mul 2 mul .27 add exch 1 add } "
        step = guard + update + ("{ } ifelse " if alt else "if ")
        body = "3 mul 1.5 sub exch 3 mul 1.5 sub exch 0 " + step * count
        body += f"3 1 roll pop pop {count} div dup dup mul 1 index 1 exch sub"
        fn = calculator(d, body, dom)
    elif case == "branches":
        # Affine updates with changing coefficients. Test both outcomes.
        pieces = ["0"]
        for j in range(count):
            angle = f".00{1 + j % 6}"
            update = (
                f"3 1 roll {copy} {angle} mul exch .999 mul add 3 1 roll "
                f".999 mul exch {angle} mul sub exch 3 -1 roll 1 index .{3 + j % 3} gt "
            )
            pieces.append(update + ("{ true { 1 add } if } { } ifelse" if alt else "{ 1 add } if"))
        pieces.append(f"3 1 roll pop pop {count} div dup 1 exch sub 1 index dup mul")
        fn = calculator(d, " ".join(pieces), dom)
    elif case in ("words", "mixed"):
        dom, matrix = f"0 {w} 0 {h}", "1 0 0 1 0 0"
        if case == "words":
            dup = "0 index" if alt else "dup"
            body = "cvi 529 mul exch cvi add "
            body += "".join(
                f"{dup} {2 + j % 7} bitshift 1048575 and xor {dup} -7 bitshift xor {j + 113} add 1048575 and "
                for j in range(count)
            )
            body += "dup 255 and 255 div exch -8 bitshift dup 63 and 63 div exch -6 bitshift 63 div"
        else:
            body = "cvi exch cvi exch "
            for j in range(count):
                begin = "1 index" if alt else "exch"
                end = "3 -1 roll pop" if alt else ""
                body += (
                    f"{begin} {3 + j % 13} mul 1 index add 503 mod {end} exch "
                    f"{5 + j % 7} mul {37 + j} add 509 mod 1 index add 509 mod "
                )
            body += "509 div exch 503 div 2 copy add .5 mul"
        fn = calculator(d, body, dom)
    elif case == "shared":
        if not alt:
            fn = calculator(d, turn * count + "2 copy mul", dom)
        else:
            other = turn.replace("1 index 1 index", "2 copy")
            red = calculator(d, turn * count + "pop", dom, 1)
            green = calculator(d, other * count + "exch pop", dom, 1)
            blue = calculator(d, turn * count + "mul", dom, 1)
            fn = f"[{red} {green} {blue}]"
    elif case == "sampled":
        pre = "exch " + "1 exch sub 1 exch sub " * count + "exch "
        if not alt:
            fn = calculator(d, pre + "2 copy mul", dom)
        else:
            red = calculator(d, pre + "pop", dom, 1)
            fields = f"/FunctionType 0 /Domain [{dom}] /Range [0 1] /Size [2 2] /BitsPerSample 8"
            green = d.stream(fields, bytes([0, 0, 255, 255]))
            blue = d.stream(fields, bytes([0, 0, 0, 255]))
            fn = f"[{red} {green} {blue}]"
    elif case == "stitch":
        seq = ("1 exch sub 1 exch sub " if not alt else "1 exch sub neg 1 add ") * count
        ramp = calculator(d, seq + "dup dup", "0 1")
        sampled = d.stream(
            "/FunctionType 0 /Domain [0 1] /Range [0 1 0 1 0 1] /Size [2] /BitsPerSample 8",
            bytes([0, 0, 0, 255, 255, 255]),
        )
        fn = d.add(
            f"<< /FunctionType 3 /Domain [0 1] /Functions [{ramp} {sampled}] /Bounds [.5] /Encode [0 .5 .5 1] >>"
        )
    else:
        raise ValueError(case)
    if case == "stitch":
        spec = f"/ShadingType 2 /Coords [0 0 {w} 0] /Extend [true true]"
    else:
        spec = f"/ShadingType 1 /Domain [{dom}] /Matrix [{matrix}]"
    shade = d.add(f"<< {spec} /ColorSpace /DeviceRGB /Function {fn} >>")
    return d.page(f"/Shading << /Field {shade} >>", ["/Field sh"]), w


def fields(case, alt, large):
    """Stand-alone calculator examples with equivalent stack programs."""
    w, h = (1024, 768) if large else (128, 96)
    d = Document(w, h)
    dom = "0 1 0 1"
    spec = f"/ShadingType 1 /Domain [{dom}] /Matrix [{w} 0 0 {h} 0 0]"
    body = None
    if case == "plasma":
        square = "2 exp" if alt else "dup mul"
        start = "1 index 1 index" if alt else "2 copy"
        body = (
            f"{start} .5 sub {square} exch .5 sub {square} add sqrt 1080 mul sin "
            "3 1 roll 540 mul sin exch 720 mul sin add add 75 mul "
            "dup sin 1 add .5 mul exch dup 120 add sin 1 add .5 mul "
            "exch 240 add sin 1 add .5 mul"
        )
    elif case == "checks":
        parity = "1 and" if alt else "2 mod"
        body = f"13 mul cvi exch 17 mul cvi add {parity} 0 eq {{ .1 .25 .6 }} {{ .95 .8 .3 }} ifelse"
    elif case == "nested-ramp":
        cool = "{ .375 div .1 exch .45 }"
        mid = "{ .375 sub .375 div 1 .45 }"
        warm = "{ .75 sub 4 mul 1 exch 1 exch sub .45 }"
        body = "add .5 mul dup " + (
            f".75 ge {warm} {{ dup .375 ge {mid} {cool} ifelse }} ifelse"
            if alt
            else f".375 lt {cool} {{ dup .75 lt {mid} {warm} ifelse }} ifelse"
        )
    elif case == "exposure":
        duplicate = "0 index" if alt else "dup"
        body = f"2 mul add 3 div {duplicate} .45 exp exch {duplicate} 7 mul 1 add ln 8 ln div exch 1 exch sub 2.2 exp"
    elif case == "indexed":
        body = "1 index 5 mul cvi 2 mod " + ("0 eq { dup } { 1 index } ifelse" if alt else "index")
    elif case == "copied":
        body = (
            "dup .5 ge { 2 copy mul } { dup } ifelse"
            if alt
            else "dup .5 ge { 2 } { 1 } ifelse copy dup .5 ge { mul } if"
        )
    elif case == "rolled":
        shift = "3 index 6 mul cvi 2 sub roll"
        body = "2 copy mul 1 index .5 lt " + (
            f"{{ 2 {shift} }} {{ 3 {shift} }} ifelse" if alt else f"{{ 2 }} {{ 3 }} ifelse {shift}"
        )
    elif case == "components":
        phase = ".3125 sub dup mul exch .625 sub dup mul add sqrt 720 mul "
        channels = ["cos .5 mul .5 add", "30 add sin .5 mul .5 add", "150 add sin .5 mul .5 add"]
        if alt:
            body = phase + "dup " + " exch dup ".join(channels[:2]) + " exch " + channels[2]
        else:
            fn = "[" + " ".join(calculator(d, phase + c, dom, 1) for c in channels) + "]"
    elif case == "stitched":

        def samples(stops):
            return d.stream(
                f"/FunctionType 0 /Domain [0 1] /Range [0 1 0 1 0 1] /Size [{len(stops)}] /BitsPerSample 8",
                bytes(255 * c for stop in stops for c in stop),
            )

        stops = [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1), (0, 1, 0)]
        if alt:
            fn = samples(stops)
        else:
            first, second = samples(stops[:3]), samples(stops[4:1:-1])
            fn = d.add(
                f"<< /FunctionType 3 /Domain [0 1] /Functions [{first} {second}] /Bounds [.5] /Encode [0 1 1 0] >>"
            )
        spec = f"/ShadingType 2 /Coords [0 0 {w} 0] /Extend [true true]"
    elif case == "uneven":
        body = (
            "dup .375 lt { 1 index add .5 mul } if"
            if alt
            else "dup .375 lt { 1 index exch } if dup .375 lt { add .5 mul } if"
        )
        body += " 2 copy sub abs"
    else:
        raise ValueError(case)
    if body is not None:
        fn = calculator(d, body, dom)
    shade = d.add(f"<< {spec} /ColorSpace /DeviceRGB /Function {fn} >>")
    return d.page(f"/Shading << /Field {shade} >>", ["/Field sh"]), w


def run(binary, folder, pdf, side):
    source, prefix = folder / "in.pdf", folder / "out"
    image = folder / "out_p1.ppm"
    image.unlink(missing_ok=True)
    source.write_bytes(pdf)
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    log = subprocess.check_output([binary, source, str(side), prefix, "1"], timeout=100)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    report = json.loads(log.splitlines()[-1])
    if not image.exists() or "s" not in report:
        raise ValueError(report)
    rgb = image.read_bytes().split(b"\n", 3)[-1]
    if len(rgb) != 3 * report["px"][0] * report["px"][1] or rgb.count(rgb[:3]) * 3 == len(rgb):
        raise ValueError("empty or incomplete picture")
    return after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime, rgb


def check_centers(binary, folder):
    # Without an AntiAlias flag the field samples the center.
    # A low bit of each product reveals whether the two orders agree.
    def inverse(matrix, x, y):
        a, b, c, d, e, f = matrix
        det = a * d - b * c
        return ((x - e) * d - (y - f) * c) / det, ((y - f) * a - (x - e) * b) / det

    w, h = 63, 49
    page = [1, Fraction(1, 8), Fraction(-1, 4), Fraction(7, 8), 8, 3]
    local = [57, 21, -19, 61, 6, -5]
    d = Document(w, h)
    dom = "-2 2 -2 2"
    fn = calculator(d, "2 copy mul 1.7 mul 3 1 roll exch 1.7 mul mul eq { .0078 } { 0 } ifelse dup dup", dom)
    matrix = " ".join(map(str, local))
    field = d.add(f"<< /ShadingType 1 /ColorSpace /DeviceRGB /Function {fn} /Domain [{dom}] /Matrix [{matrix}] >>")
    pdf = d.page(f"/Shading << /L {field} >>", ["1 .125 -.25 .875 8 3 cm /L sh"])
    _, pixels = run(binary, folder, pdf, w)
    expected = bytearray()
    for j in range(h):
        for i in range(w):
            p = inverse(page, Fraction(2 * i + 1, 2), Fraction(2 * (h - j) - 1, 2))
            x, y = map(float, inverse(local, *p))
            value = 2 if (x * y) * 1.7 == (x * 1.7) * y else 0
            expected.extend([value] * 3)
    if pixels != expected:
        raise ValueError("transformed centers or source multiplication order")


def check_contrast(binary, folder):
    # The abscissae are dyadic. Complementing twice preserves them exactly.
    # Independent of the instruction count the edge must have partial cover.
    def render(n):
        d = Document(64, 48)
        dom = "0 1 0 1"
        body = "pop " + "1 exch sub 1 exch sub " * n + ".413 ge {1} {0} ifelse dup dup"
        fn = calculator(d, body, dom)
        field = d.add(
            f"<< /ShadingType 1 /ColorSpace /DeviceRGB /Function {fn}"
            f" /Domain [{dom}] /Matrix [64 0 0 48 0 0] /AntiAlias true >>"
        )
        pdf = d.page(f"/Shading << /L {field} >>", ["/L sh"])
        return run(binary, folder, pdf, 64)[1]

    edge = render(0)
    if edge != render(1024) or not any(0 < v < 255 for v in edge):
        raise ValueError("contrast integration depends on instruction count or is absent")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--trials", type=int, default=1)
    args = parser.parse_args()
    cases = [
        (forms, "inherited local nested rotation clip ink split bounds childspace"),
        (functions, "escape branches words mixed shared sampled stitch"),
        (fields, "plasma checks nested-ramp exposure indexed copied rolled components stitched uneven"),
        (glyphs, "glyphs"),
    ]
    if args.trials < 1:
        parser.error("--trials must be positive")
    checks = {"centers": check_centers, "contrast": check_contrast}
    unknown = set(args.names) - checks.keys() - {n for _, group in cases for n in group.split()}
    if unknown:
        parser.error("unknown cases " + ", ".join(sorted(unknown)))
    failed = []
    with tempfile.TemporaryDirectory() as work:
        for name, check in checks.items():
            if args.names and name not in args.names:
                continue
            try:
                check(args.binary.resolve(), Path(work))
                print(f"{name:12s} passed", flush=True)
            except (ValueError, subprocess.SubprocessError) as error:
                print(name, error, flush=True)
                failed.append(name)
        for generate, names in cases:
            for name in names.split():
                if args.names and name not in args.names:
                    continue
                try:
                    pages = [generate(name, alt, args.large) for alt in (False, True)]
                    best = [float("inf")] * 2
                    ref = None
                    for trial in range(args.trials):
                        for i in (trial % 2, 1 - trial % 2):
                            elapsed, image = run(args.binary.resolve(), Path(work), *pages[i])
                            best[i] = min(best[i], elapsed)
                            if ref is None:
                                ref = image
                            # A tone between two levels may become either.
                            changed = sum(abs(a - b) > 1 for a, b in zip(ref, image))
                            if changed:
                                raise ValueError(f"{changed} changed channels")
                    ratio = best[1] / max(1e-6, best[0])
                    print(f"{name:12s} {best[0]:.5f} -> {best[1]:.5f} CPU s  {ratio:.2f}x", flush=True)
                except (ValueError, subprocess.SubprocessError) as error:
                    print(name, error, flush=True)
                    failed.append(name)
    if failed:
        raise SystemExit("Failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
