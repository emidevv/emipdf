#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Many small translucent marks, fillings with a rim, groups that hold a mark or two, or very many, groups in each
other, and cells over each other."""

import sys
import tempfile
from pdfwriter import document, render, stream

SIDE = 320
GROUP = "/Type /XObject /Subtype /Form /BBox [0 0 320 320] /Group << /S /Transparency /I true >>"
CELLS = [(x, y) for y in range(20) for x in range(20)]


def pixel(result, x, y):
    k = 3 * ((SIDE - 1 - y) * SIDE + x)
    return tuple(result[2][k : k + 3])


def near(got, wanted):
    return all(abs(p - 255 * w) <= 1.5 for p, w in zip(got, wanted))


def over(below, color, alpha, blend=lambda b, s: s):
    return [(1 - alpha) * b + alpha * blend(b, s) for b, s in zip(below, color)]


def faint():
    """An opacity that is less than half a level of 255 paints nothing, but takes its place in a knockout group."""
    lines = "/F gs 300 w " + "0 160 m 320 160 l S " * 3000 + "/N gs 1 0 0 rg 0 0 160 160 re f "
    group = "0 0 1 rg 160 160 160 160 re f /F gs 240 160 80 160 re f"
    group = stream(group, GROUP.replace("/I true", "/K true") + STATES)
    looks = {(80, 80): (1, 0, 0), (200, 80): (1, 1, 1), (200, 240): (0, 0, 1), (280, 240): (1, 1, 1)}
    return document(lines + "/G Do", [group], "/XObject << /G 4 0 R >> " + STATE, size=(SIDE, SIDE)), looks


STATE = (
    "/ExtGState << /F << /ca .0015 /CA .0015 >> /N << /ca 1 /CA 1 >> /H << /ca .5 /CA .5 >> "
    "/M << /SMask << /S /Luminosity /G 6 0 R >> >> >>"
)
STATES = " /Resources << " + STATE + " >>"


def rims(state, inside):
    """B with an opacity is a knockout group of a filling and a line, also if the opacity comes from forms around."""
    marks = "0 1 0 rg 1 0 0 RG 4 w " + "".join(f"{16 * x + 2} {16 * y + 2} 12 12 re B " for x, y in CELLS)
    looks, green, red = {}, over((1, 1, 1), (0, 1, 0), 0.5), over((1, 1, 1), (1, 0, 0), 0.5)
    for x, y in CELLS[:: 7]:
        looks[16 * x + 8, 16 * y + 8] = green
        looks[16 * x + 2, 16 * y + 8] = looks[16 * x + 8, 16 * y + 13] = red
    form = "/Type /XObject /Subtype /Form /BBox [0 0 320 320]"
    inner, outer = stream(marks, form), stream("/A Do", form + " /Resources << /XObject << /A 4 0 R >> >>")
    veil = stream(".5 g 0 0 320 320 re f", GROUP)
    code = f"/{state} gs " + ("/B Do" if inside else marks)
    return document(code, [inner, outer, veil], "/XObject << /B 5 0 R >> " + STATE, size=(SIDE, SIDE)), looks


def apart():
    """Each group is as large as the page, and so holds more pixels than it paints."""
    modes = {
        "Normal": lambda b, s: s,
        "Multiply": lambda b, s: b * s,
        "Screen": lambda b, s: b + s - b * s,
        "Darken": min,
        "Lighten": max,
        "Difference": lambda b, s: abs(b - s),
        "Exclusion": lambda b, s: b + s - 2 * b * s,
    }
    paper, objects, calls, looks, names = (0.2, 0.4, 0.8), [], "", {}, list(modes)
    states = " ".join(f"/{m} << /BM /{m} /ca .5 >>" for m in names)
    for i, (x, y) in enumerate(CELLS):
        color, mode = (x / 20, y / 20, 0.5), names[i % len(names)]
        objects.append(stream(f"{color[0]} {color[1]} .5 rg {16 * x + 4} {16 * y + 4} 8 8 re f", GROUP))
        calls += f"/{mode} gs /G{i} Do "
        looks[16 * x + 8, 16 * y + 8] = over(paper, color, 0.5, modes[mode])
        looks[16 * x + 1, 16 * y + 1] = paper
    names = " ".join(f"/G{i} {4 + i} 0 R" for i in range(len(objects)))
    resources = f"/XObject << {names} >> /ExtGState << {states} >>"
    return document(".2 .4 .8 rg 0 0 320 320 re f " + calls, objects, resources, size=(SIDE, SIDE)), looks


def nested(kind, count=100):
    """Each group has a filling that begins further right and the next group, multiplied at half strength. In knockout
    groups only the innermost filling is left of them."""
    color, looks, forms = [(k % 5 / 10 + 0.5, k % 7 / 14 + 0.5, 0.9) for k in range(count)], {}, []
    state = "/ExtGState << /M << /ca .5 /BM /Multiply >> >>"
    for k, (r, g, b) in enumerate(color):
        after = "/M gs /F Do" if k + 1 < count else ""
        names = f"/Resources << {state} /XObject << /F {5 + k} 0 R >> >>"
        forms.append(stream(f"{r} {g} {b} rg {3 * k} 0 320 320 re f {after}", GROUP.replace("/I true", kind) + names))
    for x in (1, 4, 10, 40, 100, 160, 298, 310):
        last = min(count - 1, x // 3)
        seen = color[last]
        for k in reversed(range(last)):
            seen = [c * (0.5 + 0.5 * v) for c, v in zip(color[k], seen)]
        looks[x, 160] = [1 - (1 - v) / 2**last for v in color[last]] if "/K" in kind else seen
    return document("/F Do", forms, "/XObject << /F 4 0 R >>", size=(SIDE, SIDE)), looks


def ramps():
    """Three shadings in turn, each at many places."""
    colors, looks, calls = ((1, 0, 0), (0, 1, 0), (0, 0, 1)), {}, ""
    shade = "/ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 1 0] /Function << /FunctionType 2 /Domain [0 1] /N 1 "
    names = " ".join(f"/S{i} << {shade} /C0 [0 0 0] /C1 [{r} {g} {b}] >> >>" for i, (r, g, b) in enumerate(colors))
    for i, (x, y) in enumerate(CELLS):
        calls += f"q {16 * x} {16 * y} 16 16 re W n 16 0 0 16 {16 * x} {16 * y} cm /S{i % 3} sh Q "
        looks[16 * x + 12, 16 * y + 8] = [v * 12.5 / 16 for v in colors[i % 3]]
    return document(calls, [], f"/Shading << {names} >>", size=(SIDE, SIDE)), looks


def cells():
    """Copies of a cell that is seven steps wide lie over each other, the last one on top, and so do 200 fillings."""
    shade = (
        "/ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 1120 0] /Extend [true true] "
        "/Function << /FunctionType 2 /Domain [0 1] /N 1 /C0 [1 0 0] /C1 [0 0 1] >>"
    )
    cell = stream(
        "/S sh",
        "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 1120 1120] /XStep 160 /YStep 160 "
        f"/Resources << /Shading << /S << {shade} >> >> >>",
    )
    looks = {}
    for x, y in CELLS:
        t = (16 * x % 160 + 8.5) / 1120
        looks[16 * x + 8, 16 * y + 8] = (1 - t, 0, t)
    code = "/Pattern cs /P scn " + "0 0 320 320 re f " * 200
    return document(code, [cell], "/Pattern << /P 4 0 R >>", size=(SIDE, SIDE)), looks


def onion():
    """A group that is blended with the page, and so are its many marks, with more clips in each other than the
    compositor takes."""
    paper, count = (0.4, 0.8, 0.6), 140
    colors, code = [(k % 5 / 10 + 0.5, k % 7 / 14 + 0.5, 0.9) for k in range(count)], ""
    for k, (r, g, b) in enumerate(colors):
        code += f"{k} {k} {320 - 2 * k} {320 - 2 * k} re W n {r} {g} {b} rg 0 0 320 320 re f "
    looks = {(k, 160): [p * c for p, c in zip(paper, colors[k])] for k in range(0, count, 9)}
    looks[150, 160] = [p * c / 2 for p, c in zip(paper, colors[-1])]
    marks = "/M gs .5 g 140 140 20 40 re f 1 g " + "142 142 1 1 re f " * 70000
    states = "/ExtGState << /M << /BM /Multiply >> >>"
    group = stream(code + marks, GROUP.replace("/I true", "") + f" /Resources << {states} >>")
    code = f"{' '.join(map(str, paper))} rg 0 0 320 320 re f /M gs /F Do"
    return document(code, [group], f"/XObject << /F 4 0 R >> {states}", size=(SIDE, SIDE)), looks


if __name__ == "__main__":
    pages = {"faint": faint(), "apart": apart(), "ramps": ramps(), "cells": cells(), "onion": onion()}
    pages |= {f"rims {state} {inside}": rims(state, inside) for state in "HM" for inside in (False, True)}
    pages |= {f"nested {kind}": nested(kind) for kind in ("/I true", "/I false", "/K true")}
    with tempfile.TemporaryDirectory() as folder:
        for name, (pdf, looks) in pages.items():
            result = render(folder, sys.argv[1], pdf, SIDE)
            assert result, f"{name}: no picture"
            for (x, y), wanted in looks.items():
                got = pixel(result, x, y)
                assert near(got, wanted), f"{name}: {got} at {x} {y} and not {[round(255 * w) for w in wanted]}"
    print("Translucent marks, rims, small and nested groups and cells over each other passed")
