#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The marks of a group are cut together by the clip around it. If each of them covers all that the clip leaves, the
edge looks as if there was only the last one."""

import sys
import tempfile
from pdfwriter import document, render, stream

SIDE, PAPER, INK = 200, (1, 0.8, 0.6), (0.2, 0.4, 1)
ROUND = "100 12 m 149 12 188 51 188 100 c 188 149 149 188 100 188 c 51 188 12 149 12 100 c 12 51 51 12 100 12 c h"
CLIPS = {
    "a triangle": "100 15 m 188 180 l 12 150 l h W n",
    "a circle": f"{ROUND} W n",
    "a ring": f"{ROUND} 100 50 m 140 90 l 100 130 l 60 90 l h W* n",
    "a turned box": "52.2 29.6 m 157.8 60.4 l 129.8 156.4 l 24.2 125.6 l h W n",
    "a circle and a triangle": f"{ROUND} W n 100 15 m 188 180 l 12 150 l h W n",
    "a circle and a box": f"{ROUND} W n 30 40 100 102 re W n",
}
FILL = "0 0 200 200 re f"
LAST = f"{' '.join(map(str, INK))} rg {' '.join(map(str, INK))} RG"
MARKS = {
    "three": f"1 0 0 rg {FILL} 0 g {FILL} {LAST} {FILL}",
    "with a rim": f"{LAST} 80 w 40 40 120 120 re B 60 60 80 80 re B",
    "of tiles": f"1 0 0 rg {FILL} {LAST} " + " ".join(f"{10 * (k % 20)} {k // 20 * 10} 10 10 re f" for k in range(400)),
    "in groups": f"0 g {FILL} /Y Do /Y Do",
    "cut again": f"0 1 0 rg {FILL} q {CLIPS['a triangle']} 1 0 0 rg {FILL} Q {LAST} {FILL}",
}
KINDS = {
    "open": "/S /Transparency",
    "isolated": "/S /Transparency /I true",
    "knockout": "/S /Transparency /K true",
    "isolated knockout": "/S /Transparency /I true /K true",
}
# Its opacity, and what its colour makes of the one below it
STATES = {
    "/N gs": (1, lambda b, s: s),
    "/H gs": (0.5, lambda b, s: s),
    "/M gs": (0.5, lambda b, s: b * s),
    "/L gs": (0.25, lambda b, s: s),
}
STATE = (
    "/ExtGState << /N << /ca 1 >> /H << /ca .5 /CA .5 >> /M << /ca .5 /CA .5 /BM /Multiply >> "
    "/L << /ca 1 /SMask << /S /Luminosity /G 6 0 R >> >> >>"
)
FORM = "/Type /XObject /Subtype /Form /BBox [0 0 200 200]"


def paint(color):
    return f"{' '.join(f'{c:.6f}' for c in color)} rg"


def main(binary):
    pages, wrong = 0, []
    with tempfile.TemporaryDirectory() as folder:

        def draw(code, extra=(), resources=""):
            out = render(folder, binary, document(code, extra, resources, size=(SIDE, SIDE)), SIDE)
            assert out, code[:80]
            return out[2]

        for state, (alpha, mix) in STATES.items():
            color = [b + alpha * (mix(b, s) - b) for b, s in zip(PAPER, INK)]
            for place, clip in CLIPS.items():
                before = f"{paint(PAPER)} {FILL}"
                wanted = draw(f"{before} {clip} {paint(color)} {FILL}")
                for kind, group in KINDS.items():
                    for title, marks in MARKS.items():
                        inner = stream(f"0 1 0 rg {FILL} {LAST} {FILL}", f"{FORM} /Group << {KINDS['open']} >>")
                        outer = stream(marks, f"{FORM} /Group << {group} >> /Resources << /XObject << /Y 5 0 R >> >>")
                        light = stream(f".25 g {FILL}", f"{FORM} /Group << /S /Transparency /CS /DeviceGray >>")
                        # The mark in the corner cannot be seen, but with it there are two for the compositor.
                        code = f"{before} {paint(PAPER)} {paint(PAPER).upper()} /H gs 1 1 4 4 re B {state} {clip} /X Do"
                        got = draw(code, [outer, inner, light], f"/XObject << /X 4 0 R >> {STATE}")
                        worst = max(abs(a - b) for a, b in zip(got, wanted))
                        pages += 1
                        if worst > 4:
                            wrong.append((worst, f"{kind} group {title}, {state}, within {place}"))
    assert not wrong, (len(wrong), "of", pages, sorted(wrong)[-3:])
    print(pages, "pages with a group within a clip passed")


if __name__ == "__main__":
    main(sys.argv[1])
