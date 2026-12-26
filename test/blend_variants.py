#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise the same nested painting with different transparency semantics."""

import argparse
import math
import tempfile
from pathlib import Path
from pdfwriter import document, render, stream


KINDS = ("copies", "modes", "alpha", "luminosity", "knockout", "open", "turns", "mixed", "single")
FORM = "/Type /XObject /Subtype /Form /BBox [0 0 100 100]"
GROUP = "/Group << /S /Transparency /I true /CS /DeviceRGB >>"


def placement(size, degrees, cx, cy):
    angle = math.radians(degrees)
    a, b = size * math.cos(angle), size * math.sin(angle)
    matrix = (a, b, -b, a, cx - 50 * (a - b), cy - 50 * (a + b))
    return " ".join(f"{x:.8f}" for x in matrix) + " cm"


def tree(kind, levels=10):
    # A white luminosity mask over black is identical to an alpha mask.
    mask = stream(
        "/G gs 1 1 1 rg 0 0 100 100 re f", FORM + " " + GROUP + " /Resources << /ExtGState << /G << /ca .78 >> >> >>"
    )
    leaf = stream(
        ".11 .23 .72 rg 3 8 m 49 95 l 96 10 l h f "
        ".92 .58 .08 rg 29 10 36 58 re f "
        ".08 .55 .28 RG 3 w 2 44 m 38 88 77 6 94 60 c S",
        FORM + " /Resources << >>",
    )
    extra = [mask, leaf]
    for layer in range(1, levels + 1):
        inside = kind == "open" and 1 < layer < levels
        knockout = kind == "knockout" and layer == levels - 2
        group = f"/Group << /S /Transparency /CS /DeviceRGB /K {str(knockout).lower()} /I {str(not inside).lower()} >>"
        modes = ("Normal", "Normal", "Normal", "Normal")
        if kind == "modes":
            modes = ("Darken", "HardLight", "Exclusion", "SoftLight")
        elif kind != "open":
            modes = ("Normal", "Multiply", "Screen", "Difference")
        resources = [f"/XObject << /F {len(extra) + 3} 0 R >> /ExtGState <<"]
        commands = []
        centers = [(25, 26), (73, 24), (28, 72), (72, 74)]
        if kind == "single" and layer == levels:
            centers = [(50, 50)]
        for k, (cx, cy) in enumerate(centers):
            smask = ""
            if kind in ("alpha", "luminosity") and k == 1 and layer >= levels - 2:
                smask = f"/SMask << /S /{kind.title()} /G 4 0 R >>"
            resources.append(f"/P{k} << /ca .94 /CA .88 /BM /{modes[k]} {smask} >>")
            angle = (layer * 7 + 19 * k) % 31 - 15
            size = 0.5
            if kind == "turns":
                size = 0.42 + 0.035 * ((layer + k) % 4)
                angle = 29 * layer - 43 * k
            if len(centers) == 1:
                size, angle = 0.88, 8
            commands.append(f"q /P{k} gs {placement(size, angle, cx, cy)} /F Do Q")
            if kind == "mixed" and k == 2:
                commands.append("q .08 .63 .27 rg 41 45 13 9 re f Q")
        resources.append(">>")
        entry = FORM + " " + group + " /Resources << " + " ".join(resources) + " >>"
        extra.append(stream("\n".join(commands), entry))
    return document("/Root Do", extra, f"/XObject << /Root {len(extra) + 3} 0 R >>", size=(100, 100))


def overlap(kind):
    # The middle region is constant through the rotations. Varying
    # the leaf alpha also exercises the smooth and steep edge filters.
    inner = stream("1 0 0 rg 0 0 100 100 re f", FORM + " " + GROUP + " /Resources << >>")
    if kind == "stack-soft":
        inner = stream(
            "/P gs 1 0 0 rg 0 0 100 100 re f", FORM + " " + GROUP + " /Resources << /ExtGState << /P << /ca .4 >> >> >>"
        )
    extra = [inner]
    root = 4
    if kind.startswith("stack"):
        if kind != "stack":
            # A central square with eight smaller satellites. Each
            # placement covers the centre once, even after nesting.
            for level in range(4):
                points = [(x, y) for x in (17, 50, 83) for y in (17, 50, 83)]
                drawn = [f"q {placement(0.305, level + 1, x, y)} /F Do Q" for x, y in points]
                resources = f"/Resources << /XObject << /F {root} 0 R >> >>"
                extra.append(stream("\n".join(drawn), FORM + " " + GROUP + " " + resources))
                root += 1
        inside = f"q {placement(0.63 if kind != 'stack' else 0.3, 0, 50, 50)} /Inner Do Q"
        group = GROUP
        if kind == "stack-mixed":
            inside += " 0 0 1 rg 12 12 6 6 re f"
        if kind == "stack-open":
            group = group.replace("/I true", "/I false")
        resources = f"/Resources << /XObject << /Inner {root} 0 R >> >>"
        extra.append(stream(inside, FORM + " " + group + " " + resources))
        root += 1
    # A two-mark mask cannot be folded into an affine ramp. Rejection
    # of the last placement must leave the entire backdrop unmodified.
    last = "/ca .5"
    if kind == "reject":
        extra.append(stream("1 g 0 0 50 100 re f 50 0 50 100 re f", FORM + " " + GROUP + " /Resources << >>"))
        last += " /SMask << /S /Alpha /G 5 0 R >>"
    if kind == "stack-mode":
        # Multiplying the existing pink by red also halves green and blue.
        last += " /BM /Multiply"
    if kind == "stack-mask":
        extra.append(stream("1 g 0 0 100 100 re f", FORM + " " + GROUP + " /Resources << >>"))
        last += f" /SMask << /S /Alpha /G {root + 1} 0 R >>"
    resources = f"/XObject << /Root {root} 0 R >> /ExtGState << /Half << /ca .5 >> /Last << {last} >> >>"
    commands = ["1 g 0 0 100 100 re f"]
    for k, angle in enumerate((-16, 23, 8)):
        gs = "/Last" if k == 2 else "/Half"
        matrix = placement(0.6 + 0.04 * k, angle, 50.2, 50.4)
        commands.append(f"q {gs} gs {matrix} /Root Do Q")
    return document("\n".join(commands), extra, resources, size=(100, 100))


def lettering(kind, cols=3, rows=78, size=9):
    # A reusable shading with stops outside the ink. Text patterns use
    # the parent coordinate system even when each glyph is transformed.
    if "title" in kind:
        cols, rows, size = 1, 10, 72
    axial = (
        "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 1000 800]"
        " /Extend [true true] /Function << /FunctionType 2 /Domain [0 1]"
        " /C0 [.04 .1 .52] /C1 [.88 .44 .2] /N 1 >> >>"
    )
    radial = axial.replace("Type 2 /Color", "Type 3 /Color").replace("[0 0 1000 800]", "[520 470 0 520 470 700]")
    objects = [
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>",
        radial if "radial" in kind else axial,
        "<< /Type /Pattern /PatternType 2 /Shading 5 0 R >>",
    ]
    if "stops" in kind:
        objects[1] = objects[1].split("/Function <<")[0] + (
            "/Function << /FunctionType 3 /Domain [0 1] /Bounds [.5] /Encode [0 1 0 1]"
            " /Functions [<< /FunctionType 2 /Domain [0 1] /C0 [.04 .1 .52]"
            " /C1 [.3 .9 .2] /N 1 >> << /FunctionType 2 /Domain [0 1]"
            " /C0 [.3 .9 .2] /C1 [.88 .44 .2] /N 1 >>] >> >>"
        )
    if "limited" in kind:
        objects[1] = objects[1].replace("true true", "false false").replace("0 0 1000 800", "100 100 650 650")
    resources = "/Font << /F 4 0 R >> /Shading << /H 5 0 R >> /Pattern << /P 6 0 R >> /ExtGState << /G << /ca .75 >> >>"
    commands = ["q"]
    if "rotate" in kind:
        commands.append(".94 .13 -.13 .94 96 -20 cm")
    if "alpha" in kind:
        commands.append("/G gs")
    if "clip" not in kind and not kind.startswith("labels-"):
        commands.append("/Pattern cs /P scn")
    if kind.startswith("labels-"):
        # Moving the text and its gradient together changes the ramp
        # coordinates. Compare one shared shading with identical but
        # independently addressed resources.
        resources = resources.replace("/H 5 0 R", "/H 5 0 R /L 7 0 R")
        second = objects[1]
        if kind == "labels-direction":
            second = second.replace("0 0 1000 800", "1000 800 0 0")
        if kind == "labels-endpoints":
            second = second.replace("/C0", "/temp").replace("/C1", "/C0").replace("/temp", "/C1")
        objects.append(second)
        for i in range(240):
            x, y = 12 + (i % 24) * 39, 11 + (i // 24) * 96
            shear = (i % 3) * 0.07
            brush = "L" if kind != "labels-shared" and i % 2 else "H"
            commands.append(f"q 1 {shear} 0 1 {x} {y} cm BT /F 21 Tf 7 Tr (Oi) Tj ET /{brush} sh Q")
        return document("\n".join(commands + ["Q"]), objects, resources, size=(1000, 1000))
    if "path" in kind:
        for i in range(rows):
            for j in range(cols * 40):
                x, y = 10 + 8 * j, 10 + 12 * i
                commands.append(f"{x} {y} m {x + 2} {y + 6} {x + 4} {y + 7} {x + 6} {y} c h")
        commands.append("W* n" if "evenodd" in kind else "W n")
    else:
        lead, top = (1.25 * size, 989 - size) if "title" in kind else (12, 975)
        commands.append(f"BT /F {size} Tf {lead} TL 15 {top} Td")
        if "clip" in kind:
            commands.append("7 Tr")
        for i in range(rows):
            line = f"Cliffs, clouds and fine lights in the valley. Section {i}.  " * cols
            commands.append(f"({line}) Tj T*")
        commands.append("ET")
    if "clip" in kind:
        commands.append("/H sh")
    commands.append("Q")
    return document("\n".join(commands), objects, resources, size=(1000, 1000))


TRANSPARENCY = (
    "reset",
    "stroke",
    "single",
    "open",
    "turned",
    "knockout",
    "gray",
    "cmyk",
    "alpha",
    "light",
    "paper",
    "repeated",
    "boxes",
)


def transparent(kind, columns=50, rows=40):
    """The same lattice of marks through several transparency operations."""
    space = {"gray": "DeviceGray", "cmyk": "DeviceCMYK"}.get(kind, "DeviceRGB")
    tint = {"gray": ".22 g", "cmyk": ".8 .35 .11 .04 k"}.get(kind, ".14 .39 .76 rg")
    form = "/Type /XObject /Subtype /Form /BBox [0 0 32 32]"
    group = (
        f"/Group << /S /Transparency /CS /{space}"
        f" /I {'false' if kind == 'open' else 'true'}"
        f" /K {'true' if kind == 'knockout' else 'false'} >>"
    )
    inner = "/Resources << /ExtGState << /G << /ca .66 /CA .52 >> >> >>"
    body = f"/G gs {tint} 1 4 25 21 re f"
    if kind == "knockout":
        body += " .22 .78 .35 rg 12 11 19 18 re f"
    mask_group = "/Group << /S /Transparency /CS /DeviceGray /I true >>"
    mask = stream("/G gs .78 g 0 0 13 32 re f", f"{form} {mask_group} {inner}")
    extra = [stream(body, f"{form} {group} {inner}"), mask]
    mode = "/BM /Multiply" if kind == "repeated" else ""
    if kind in ("alpha", "light", "paper"):
        sub = "Alpha" if kind == "alpha" else "Luminosity"
        bc = "/BC [.29]" if kind == "paper" else ""
        mode = f"/SMask << /S /{sub} /G 5 0 R {bc} >>"
    resources = f"/XObject << /F 4 0 R >> /ExtGState << /G << /ca .69 /CA .58 {mode} >> >>"
    code = [".96 .9 .81 rg 0 0 1000 1000 re f", ".14 .39 .76 rg .21 .18 .55 RG 2 w"]
    for row in range(rows):
        for col in range(columns):
            x = col * 19 + 10 + (row % 4) * 0.17
            y = row * 24 + 6 + (col % 3) * 0.13
            matrix = "1 .14 -.14 1" if kind == "turned" else "1 0 0 1"
            op = "/F Do"
            if kind in ("reset", "repeated", "alpha", "light", "paper"):
                op = "1 4 25 21 re f"
            if kind == "stroke":
                op = "1 4 25 21 re S"
            if kind == "boxes":
                op = "1 4 25 21 re B"
            code.append(f"q {matrix} {x} {y} cm /G gs {op} Q")
    return document("\n".join(code), extra, resources, size=(1000, 1000))


def soft_tiles(repeat):
    # The first two calls differ only by a translation. The later
    # copies cross different ink or revisit the already-painted image.
    alpha = bytes((x * 13 + y * 3) % 256 for y in range(13) for x in range(17))
    rgb = bytes(c for y in range(13) for x in range(17) for c in (15 * x, 20 * y, 97))
    image = "/Type /XObject /Subtype /Image /Width 17 /Height 13 /BitsPerComponent 8 "
    extra = [stream(alpha, image + "/ColorSpace /DeviceGray")]
    tile = stream(rgb, image + "/ColorSpace /DeviceRGB /SMask 4 0 R")
    positions = [(6, 6), (50, 6), (15, 52), (50, 52), (6.25, 6.5), (50.25, 6.5), (-6, 36), (70, 32), (14, 38), (66, 75)]
    code = [".41 .67 .5 rg 0 42 39 53 re f"]
    names = []
    for i, (x, y) in enumerate(positions):
        if not i or not repeat:
            extra.append(tile)
        names.append(f"/P{i} {len(extra) + 3} 0 R")
        matrix = "33 0 0 27" if i < 8 else "0 27 33 0" if i == 8 else "-33 0 0 -27"
        code.append(f"q {matrix} {x} {y} cm /P{i} Do Q")
    return document("\n".join(code), extra, "/XObject << " + " ".join(names) + " >>", size=(96, 96))


LETTERING = (
    "fill",
    "clip",
    "radial-fill",
    "radial-clip",
    "stops-fill",
    "stops-clip",
    "limited-fill",
    "limited-clip",
    "rotate-fill",
    "rotate-clip",
    "alpha-fill",
    "alpha-clip",
    "clip-path",
    "clip-path-evenodd",
    "title-fill",
    "title-clip",
    "labels-shared",
    "labels-separate",
    "labels-direction",
    "labels-endpoints",
)


def check_more(binary, directory, side):
    # Text outlines used as a pattern and as a 7 Tr clip show the same
    # ink when the pattern matrix and current transform agree. Two
    # disjoint contours can contribute to one pixel in either spelling.
    for name in LETTERING:
        pdf = lettering(name)
        (directory / f"tx-{name}.pdf").write_bytes(pdf)
        if not binary:
            continue
        out = render(directory, binary, pdf, side, timeout=90)
        assert out and out[:2] == (side, side), name
        rgb = out[2]
        assert min(rgb) < 220 and rgb[:3] == b"\xff\xff\xff", name
        if name.endswith("fill") or name in ("clip-path", "labels-shared"):
            previous = rgb
        elif name == "labels-separate":
            assert previous == rgb, name
        elif name == "labels-direction":
            assert sum(abs(a - b) for a, b in zip(previous, rgb)) > side * side, name
            previous = rgb
        elif name == "labels-endpoints":
            # Swapping the ends of the segment and swapping the output
            # colours have the same effect on an extended linear ramp.
            assert max(abs(a - b) for a, b in zip(previous, rgb)) <= 1, name
        elif name != "rotate-clip":
            assert sum(abs(a - b) for a, b in zip(previous, rgb)) < len(rgb) * 0.2, name
        print(name, "passed", flush=True)

    for index in (0, 1):
        pdf = soft_tiles(index)
        (directory / f"masked-{index}.pdf").write_bytes(pdf)
        if not binary:
            continue
        out = render(directory, binary, pdf, 192, timeout=90)
        assert out and out[:2] == (192, 192) and min(out[2]) < 140
        if index:
            assert out[2] == separate
        else:
            separate = out[2]
        print(f"masked-{index}", "passed", flush=True)

    def red(rgb, x):
        return rgb[3 * (int(side * 0.984) * side + int(x * side / 1000))]

    for name in TRANSPARENCY:
        pdf = transparent(name)
        (directory / f"tr-{name}.pdf").write_bytes(pdf)
        if not binary:
            continue
        out = render(directory, binary, pdf, side, timeout=90)
        assert out and out[:2] == (side, side), name
        rgb = out[2]
        assert min(rgb) < 180 and abs(rgb[0] - 245) <= 1, name
        if name in ("alpha", "light"):
            assert red(rgb, 16) < red(rgb, 26) == rgb[0], name
        if name == "paper":
            assert red(rgb, 16) < red(rgb, 26) < rgb[0], name
        if name == "single":
            isolated = rgb
        if name == "open":
            assert sum(abs(a - b) for a, b in zip(isolated, rgb)) < len(rgb) * 0.2, name
        print(name, "passed", flush=True)


def nested(kind, depth, opened=False, index=0):
    # Three kinds of shading plus solid color, all clipped to a curved
    # shape. The group's backdrop, blend, scale and orientation vary.
    modes = (
        "Normal",
        "Multiply",
        "Screen",
        "Overlay",
        "Darken",
        "Lighten",
        "ColorDodge",
        "ColorBurn",
        "HardLight",
        "SoftLight",
        "Difference",
        "Exclusion",
        "Hue",
        "Saturation",
        "Color",
        "Luminosity",
    )
    ramp = "/Function << /FunctionType 2 /Domain [0 1] /N 1.3 /C0 [.13 .82 .45] /C1 [.9 .14 .62] >> /Extend [true true]"
    axial = "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [-8 0 110 75] " + ramp + " >>"
    radial = "<< /ShadingType 3 /ColorSpace /DeviceRGB /Coords [49 44 0 51 46 69] " + ramp + " >>"
    ps = stream(
        "{ 2 copy add 53 mul cos .4 mul .5 add 3 1 roll 11 mul sin .45 mul .5 add exch 23 mul cos .34 mul .5 add }",
        "/FunctionType 4 /Domain [0 100 0 100] /Range [0 1 0 1 0 1]",
    )
    shader = "<< /ShadingType 1 /ColorSpace /DeviceRGB /Domain [0 100 0 100] /Function 4 0 R >>"
    light = (
        "<< /ShadingType 3 /ColorSpace /DeviceGray /Coords [51 46 0 51 46 69]"
        " /Function << /FunctionType 2 /Domain [0 1] /N 2 /C0 [.95] /C1 [.25] >>"
        " /Extend [true true] >>"
    )
    mask = stream(
        "/M sh",
        FORM + " " + GROUP.replace("/DeviceRGB", "/DeviceGray") + " /Resources << /Shading << /M " + light + " >> >>",
    )
    shade = dict(axial=axial, radial=radial, function=shader, solid=axial)[kind]
    shape = "12 22 m 7 96 53 73 73 91 c 79 74 119 23 62 12 c 44 48 32 23 12 22 c h "
    mark = ".14 .72 .31 rg f" if kind == "solid" else "W n /S sh"
    leaf = stream(
        "q " + shape + mark + " Q .9 .2 .43 RG 1.1 w " + shape + " S",
        FORM + " /Resources << /Shading << /S " + shade + " >> >>",
    )
    extra = [ps, mask, leaf]
    for level in range(depth):
        draws = []
        resources = [f"/XObject << /F {len(extra) + 3} 0 R >> /ExtGState <<"]
        for i, (x, y) in enumerate(((26, 34), (75, 35), (47, 68), (48, 47))):
            mode = modes[(4 * level + i + index) % len(modes)]
            opacity = 0.68 + 0.1 * ((level + i) % 4)
            smask = "/SMask << /S /Luminosity /G 5 0 R >>" if i == 3 else ""
            resources.append(f"/P{i} << /ca {opacity:.2f} /CA .8 /BM /{mode} {smask} >>")
            angle = (27 * i + 17 * level) % 79 - 28
            ratio = 0.48 + 0.019 * ((i + level) % 4)
            draws.append(f"q /P{i} gs {placement(ratio, angle, x, y)} /F Do Q")
        resources.append(">>")
        group = GROUP.replace("/I true", "/I false") if opened and level == 0 else GROUP
        extra.append(stream("\n".join(draws), FORM + " " + group + " /Resources << " + " ".join(resources) + " >>"))
    content = f"q {placement(0.84, 16 + index, 51, 50)} /R Do Q"
    return document(content, extra, f"/XObject << /R {len(extra) + 3} 0 R >>", size=(100, 100))


def hierarchies():
    for k, kind in enumerate(("solid", "axial", "radial", "function")):
        for i in range(4):
            depth = i + 3
            opened = (i + k) % 2 == 1
            name = f"nested-{kind}-{depth}" + ("-open" if opened else "")
            yield name, nested(kind, depth, opened, k)


def check_scales(binary, directory):
    # Compare against an independently rendered larger page. Keep
    # fractional colors until after subtracting the low-resolution image.
    side = 416
    for name, pdf in hierarchies():
        (directory / f"{name}.pdf").write_bytes(pdf)
        if not binary:
            continue
        import numpy as np

        a = render(directory, binary, pdf, side, timeout=90)
        b = render(directory, binary, pdf, side * 3, timeout=90)
        assert a and b and min(a[2]) < 220, name
        x = np.frombuffer(a[2], np.uint8).reshape(side, side, 3)
        y = np.frombuffer(b[2], np.uint8).reshape(side, 3, side, 3, 3)
        diff = x - y.mean(axis=(1, 3))
        bias = diff.mean(axis=(0, 1))
        error = abs(diff).mean()
        print(name, f"mean {error:.4f}, bias", bias.round(4), flush=True)
        assert error <= 0.25 and max(abs(bias)) <= 0.05, name


def check(binary, directory, side, more=False, scales=False):
    if scales:
        return check_scales(binary, directory)
    if more:
        check_more(binary, directory, side)
    alpha = None
    for name in KINDS:
        pdf = tree(name)
        (directory / f"v-{name}.pdf").write_bytes(pdf)
        if not binary:
            continue
        out = render(directory, binary, pdf, side, timeout=90)
        assert out and out[:2] == (side, side), name
        rgb = out[2]
        assert min(rgb) < 225 and max(rgb) == 255, name
        if name == "alpha":
            alpha = rgb
        if name == "luminosity":
            assert max(abs(x - y) for x, y in zip(rgb, alpha)) <= 1
        print(name, "passed", flush=True)
    for name in (
        "flat",
        "stack",
        "reject",
        "stack-nested",
        "stack-soft",
        "stack-mixed",
        "stack-open",
        "stack-mode",
        "stack-mask",
    ):
        pdf = overlap(name)
        (directory / f"v-{name}.pdf").write_bytes(pdf)
        if not binary:
            continue
        out = render(directory, binary, pdf, side, timeout=90)
        assert out and out[:2] == (side, side), name
        rgb = out[2]
        i = 3 * (int(0.496 * side) * side + int(0.502 * side))
        assert rgb[:3] == b"\xff\xff\xff", name
        keep = 0.8 if name == "stack-soft" else 0.5
        residual = round(255 * keep**3)
        assert max(abs(x - y) for x, y in zip(rgb[i : i + 3], (255, residual, residual))) <= 1, name
        print(name, "passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", nargs="?")
    parser.add_argument("--keep", type=Path)
    parser.add_argument("--side", type=int, default=992)
    parser.add_argument("--more", action="store_true", help="include patterned text and transparency lattices")
    parser.add_argument("--scales", action="store_true", help="compare nested forms at 1x and 3x (NumPy)")
    args = parser.parse_args()
    if args.keep:
        args.keep.mkdir(parents=True, exist_ok=True)
        check(args.binary, args.keep, args.side, args.more, args.scales)
    elif args.binary:
        with tempfile.TemporaryDirectory() as tmp:
            check(args.binary, Path(tmp), args.side, args.more, args.scales)
    else:
        parser.error("pass a renderer or a directory with --keep")
