#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Forms, groups, patterns, Type 3 glyphs and soft masks in each other, up to
thousands of them. Every viewer stops somewhere, but the outer ones have to be
there, whether the inner ones are read before them or after them."""

from itertools import permutations
from pdfwriter import document, render, stream
import sys
import tempfile

SIZE, LEVELS = 100, 60
BOX = f"/BBox [0 0 {SIZE} {SIZE}] "
FORM = "/Type /XObject /Subtype /Form " + BOX
TILE = f"/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /XStep {SIZE} /YStep {SIZE} " + BOX
KINDS = {
    "form": ("XObject", "/N%d Do ", FORM),
    "group": ("XObject", "/N%d Do ", FORM + "/Group << /S /Transparency /I true >> "),
    "tile": ("Pattern", f"/Pattern cs /N%d scn 0 0 {SIZE} {SIZE} re f ", TILE),
    "glyph": ("Font", "BT /N%d 1 Tf (a) Tj ET ", ""),
    "mask": ("ExtGState", f"q /N%d gs 0 0 {SIZE} {SIZE} re f Q ", FORM + "/Group << /S /Transparency /CS /DeviceGray >> "),
}


def place(level):
    return 10 * (level % 10) + 2, 10 * (level // 10 % 10) + 2


def chain(kinds, depth, early):
    """Objects from 4: the programs, then what refers to them. Each has a mark of its own."""

    def use(level):
        kind, code, _ = KINDS[kinds[level % len(kinds)]]
        return code % level, f"/{kind} << /N{level} {4 + level + (0 if kind in ('XObject', 'Pattern') else depth)} 0 R >> "

    programs, others, masked = [], [], False
    for level in range(depth):
        kind = kinds[level % len(kinds)]
        code, resources = use(level + 1) if level + 1 < depth else ("", "")
        x, y = place(level)
        masked |= kind == "mask"  # and white is what is seen
        code = f"{'0 0 d0 ' if kind == 'glyph' else ''}{masked:d} g {code}{masked:d} g {x} {y} 6 6 re f"
        programs.append(stream(code, KINDS[kind][2] + f"/Resources << {resources} >>"))
        others.append(
            f"<< /S /Luminosity /G {4 + level} 0 R /Type /Mask >>"
            if kind == "mask"
            else f"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 {SIZE} {SIZE}] /FontMatrix [1 0 0 1 0 0] /FirstChar 97 "
            f"/LastChar 97 /Widths [0] /Encoding << /Differences [97 /a] >> /CharProcs << /a {4 + level} 0 R >> "
            f"/Resources << {resources} >> >>"
        )
    others = [f"<< /SMask {o} >>" if "/Mask" in o else o for o in others]
    # Read the inner programs first, outside of the page. Then they are complete when others use them.
    order = [*range(depth - 1, 0, -1), 0] if early else [0]
    parts = {}
    for level in order:
        for entry in (use(level)[1],):
            kind, value = entry.split(" << ", 1)
            parts.setdefault(kind, []).append(value.rsplit(" >>", 1)[0])
    resources = " ".join(f"{kind} << {' '.join(values)} >>" for kind, values in parts.items())
    hidden = "".join(f"q 1 0 0 1 {2 * SIZE} 0 cm {use(level)[0]}Q " for level in order[:-1])
    return document(hidden + use(0)[0], programs + others, resources, (SIZE, SIZE))


def through_forms(depth):
    """Only the innermost form paints. It must cover the middle of the page."""
    forms = []
    for i in range(depth):
        more = i + 1 < depth
        body = "/Next Do" if more else "0 g 20 20 60 60 re f"
        names = f"/XObject << /Next {5 + i} 0 R >>" if more else ""
        forms.append(stream(body, FORM + f"/Resources << {names} >>"))
    return document("/Start Do", forms, "/XObject << /Start 4 0 R >>", (SIZE, SIZE))


def seen(picture):
    """How many of the outer levels have their mark."""
    level = 0
    while level < LEVELS:
        x, y = place(level)
        if picture[2][3 * ((SIZE - 1 - y - 3) * SIZE + x + 3)] > 128:
            break
        level += 1
    return level


def main(binary):
    mixtures = [[kind] for kind in KINDS] + [["tile"] + 31 * ["form"], ["mask"] + 31 * ["form"]]
    mixtures += map(list, permutations(KINDS, 2))
    mixtures += [["form", "glyph", "tile"], ["group", "mask", "form"], ["glyph", "form", "mask", "group"]]
    with tempfile.TemporaryDirectory() as work:
        simple = render(work, binary, through_forms(1), SIZE)
        assert simple and simple[2][3 * (50 * SIZE + 50)] == 0
        assert render(work, binary, through_forms(512), SIZE) == simple
        for kinds in mixtures:
            for depth, early in ((4, True), (64, False), (65, True), (200, True), (3000, False)):
                picture = render(work, binary, chain(kinds, depth, early), SIZE)
                found = seen(picture) if picture else None
                assert found == min(depth, LEVELS), (kinds, depth, early, found)
    print("Programs in each other passed")


if __name__ == "__main__":
    main(sys.argv[1])
