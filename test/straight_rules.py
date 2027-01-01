#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Contrast for isolated rules. Parallel stripes still add up to their original shade."""

import sys
import tempfile

from pdfwriter import document, render, stream


def check(binary):
    with tempfile.TemporaryDirectory() as work:

        def draw(code, extra=(), resources=""):
            result = render(work, binary, document(code, list(extra), resources, size=(64, 64)), 64)
            assert result and result[:2] == (64, 64)
            return result[2][::3]

        def coverage(data, length=56):
            return sum(255 - v for v in data) / (255 * length)

        states = "/ExtGState << /A << /SA true >> /B << /SA false >> >>"
        frame = "8 8 40 30 re S"
        natural = draw(".2 w " + frame)
        adjusted = draw("1 w " + frame)
        assert natural != adjusted
        assert draw("/A gs .2 w " + frame, resources=states) == adjusted
        assert draw("/A gs /B gs .2 w " + frame, resources=states) == natural
        assert draw("q /A gs Q .2 w " + frame, resources=states) == natural
        assert draw("q /A gs .1 w 2 0 0 2 0 0 cm 4 4 20 15 re S Q", resources=states) == adjusted
        assert draw("/A gs 2 w " + frame, resources=states) == draw("2 w " + frame)
        dashed = "[2 2] 0 d .2 w " + frame
        assert draw("/A gs " + dashed, resources=states) == draw(dashed)
        form = stream(".2 w " + frame, "/Type /XObject /Subtype /Form /BBox [0 0 64 64]")
        resources = states + " /XObject << /F 4 0 R >>"
        assert draw("/A gs /F Do", [form], resources) == adjusted
        assert draw("/F Do", [form], resources) == natural

        line = "4 20.25 m 60 20.25 l"
        target = draw(".15 w " + line + " S")
        assert abs(coverage(target) - .75) < .01
        for other in ("60 20.25 m 4 20.25 l", "4 20.25 m 25 20.25 l 60 20.25 l"):
            assert draw(".15 w " + other + " S") == target
        assert draw("2 0 0 2 0 0 cm .075 w 2 10.125 m 30 10.125 l S") == target
        assert draw("-1 0 0 1 64 0 cm .15 w " + line + " S") == target
        # Scale along a butt-capped rule without changing its thickness.
        assert draw("4 0 0 .5 0 0 cm .3 w 1 40.5 m 15 40.5 l S") == target
        assert draw("0 .5 4 0 0 0 cm .3 w 40.5 1 m 40.5 15 l S") == target
        vertical = draw(".15 w 20.25 4 m 20.25 60 l S")
        assert abs(coverage(vertical) - .75) < .01
        assert draw(".5 0 0 4 0 0 cm .3 w 40.5 1 m 40.5 15 l S") == vertical
        assert draw("0 4 .5 0 0 0 cm .3 w 1 40.5 m 15 40.5 l S") == vertical
        separated = ".15 w " + line + " S 4 42.25 m 60 42.25 l S"
        together = separated.replace(" S 4", " 4")
        assert draw(separated) == draw(together)
        assert abs(coverage(draw(separated), 112) - .75) < .01

        # Printer drivers can build a solid bar from adjacent butt strokes.
        # AA along an internal seam would let the paper show through.
        def strips(start, widths, vertical=False, step=None, reverse=False, apart=False, paint=None):
            marks = []
            for i, w in enumerate(widths):
                x = start + .5 * w
                a, b = (x, 4) if vertical else (4, x)
                c, d = (x, 60) if vertical else (60, x)
                # A change of coordinates prevents the strokes being joined.
                shift = i % 2 if apart else 0
                ink = paint(i) if paint else ""
                marks.append(f"q 1 0 0 1 {shift} 0 cm {ink} {w:.8f} w "
                             f"{a-shift:.8f} {b:.8f} m {c-shift:.8f} {d:.8f} l S Q")
                start += w if step is None else step
            return " ".join(marks[::-1] if reverse else marks)

        for vertical, reverse in ((True, False), (False, True)):
            for widths in ([.125] * 24, [.125, .375, .5, 1, 1]):
                bar = strips(20.25, widths, vertical, reverse=reverse)
                single = strips(20.25, [3], vertical)
                for prefix in ("", "7 7 37 37 re W n .4 G ", "0 -1 1 0 0 64 cm "):
                    assert draw(prefix + bar) == draw(prefix + single)
        # Butt caps permit the return pass in either direction.
        assert draw(".25 w 4 30.125 m 60 30.125 l S 60 30.375 m 4 30.375 l S") == draw(".5 w 4 30.25 m 60 30.25 l S")
        assert draw(".25 w 30.125 4 m 30.125 60 l S 30.375 60 m 30.375 4 l S") == draw(".5 w 30.25 4 m 30.25 60 l S")
        # A visible hairline can be wider than its nominal pen. Those
        # display widths may overlap even though the paths leave real gaps.
        for prefix, step, paint in (("", .15625, None), ("", .09375, None),
                                    ("", .125, lambda i: f"{i % 2} G"), ("1 J ", .125, None),
                                    ("/T gs ", .125, None), ("[2 2] 0 d ", .125, None)):
            def pattern(apart):
                code = strips(20, [.125] * 24, step=step, paint=paint, apart=apart)
                return draw(prefix + code, resources="/ExtGState << /T << /CA .6 >> >>")
            assert pattern(False) == pattern(True)

        # A filled field needs a visible border even without a shared corner.
        # Painting its fill and stroke separately has the same effect as B.
        frame = "6 24 52 15 re "
        target = draw(".75 w .9 g " + frame + "f " + frame + "S")
        for op in ("B", "B*", "f " + frame + "S"):
            assert draw(".1 w .9 g " + frame + op) == target
        for outline in (frame + "S", "6 24 52 5 re B", "6 24 52 15 re f 7 24 52 15 re S",
                        "6 24 52 15 re f 1 0 0 1 1 0 cm 6 24 52 15 re S"):
            assert draw(".1 w .9 g " + outline) != draw(".75 w .9 g " + outline)

        # Separate columns may have nearly aligned baselines. Only lines
        # with overlapping spans should protect a nearby hatch.
        columns = "4 20 m 28 20 l S 36 20.5 m 60 20.5 l S"
        verticals = "20 4 m 20 28 l S 20.5 36 m 20.5 60 l S"
        for pair in (columns, verticals):
            assert draw(".15 w " + pair) == draw(".75 w " + pair)
        # A chart may stroke a grid as a single path. Both axes must pass
        # the spacing test, even when only the last line has a neighbour.
        chart = "4 10 m 60 10 l 4 35 m 60 35 l 10 5 m 10 42 l 12.125 5 m 12.125 42 l S"
        for cap in ("0 J ", "1 J ", "2 J "):
            for turn in ("", "0 1 -1 0 64 0 cm "):
                prefix = cap + turn
                assert draw(prefix + ".12 w " + chart) == draw(prefix + ".75 w " + chart)
        for grid in (chart.replace("12.125", "10.5"), chart + " 12.5 20 m 12.5 27 l S"):
            assert draw(".12 w " + grid) != draw(".75 w " + grid)
        # A single crossing, a frame and disconnected axes are not grids.
        single = "4 10 m 55 10 l 13 5 m 13 55 l S"
        frame = "6 6 m 58 6 l 6 58 m 58 58 l 6 6 m 6 58 l 58 6 m 58 58 l S"
        for marks in (single, frame, chart.replace("42 l", "22 l")):
            assert draw(".12 w " + marks) != draw(".75 w " + marks)
        narrow = "2 0 0 1 0 0 cm "
        assert draw(narrow + ".12 w " + chart) != draw(narrow + ".75 w " + chart)
        assert draw(narrow + "2 J .12 w " + chart) == draw(narrow + "2 J .375 w " + chart)
        hatch = "4 20 m 32 20 l S 16 20.5 m 48 20.5 l S"
        assert draw(".2 w " + hatch) != draw(".75 w " + hatch)
        separate = "40 21 m 60 21 l S"
        near = "4 20 m 28 20 l S 4 20.5 m 28 20.5 l S"
        assert draw(".2 w " + near + " " + separate) == draw(".2 w " + near + " .75 w " + separate)
        outline = "4 20 56 1 re S"
        assert draw(".2 w " + outline) == draw("1 w " + outline)
        assert draw(".8 w " + outline) == draw("1 w " + outline)
        assert draw(".2 w 4 20 m 60 20 l 60 21 l 4 21 l h S") == draw("1 w " + outline)
        assert draw(".2 w 4 20 1 36 re S") == draw("1 w 4 20 1 36 re S")
        for pair in ("4 20 56 1 re S 4 22 56 1 re S", "4 20 56 3 re S", "4 20 5 1 re S"):
            assert draw(".2 w " + pair) != draw("1 w " + pair)
        # Cells that share a border and segments that meet at an angle
        # have corners. Crossing, parallel and repeated marks do not.
        cell = "4 16 22 20 re S"
        next_cell = "26 16 22 20 re S"
        elbow = "8 8 m 24 24 l S 24 24 m 40 8 l S"
        for path in (cell + " " + next_cell, next_cell + " " + cell, elbow,
                     "8 8 m 24 24 l S 24.001 24.001 m 40 8 l S",
                     "q 0 1 -1 0 64 0 cm " + elbow + " Q"):
            assert draw(".2 w " + path) == draw(".75 w " + path), path
        for path in (cell, cell + " " + cell, cell + " 26.2 16 22 20 re S",
                     "8 8 m 24 24 l S 24 24 m 40 40 l S",
                     "8 8 m 40 40 l S 40 8 m 8 40 l S",
                     "8 8 m 24 24 l S 24 24 m 24.25 24 l S",
                     "[3 1] 0 d " + elbow,
                     "0 12 m 56 12 l 24 35 l h W n " + elbow):
            assert draw(".2 w " + path) != draw(".75 w " + path), path
        # Off-clip vertices cannot make a visible part of a line wider.
        clipped = "0 0 64 16 re W n " + elbow
        assert draw(".2 w " + clipped) != draw(".75 w " + clipped)
        # All these small elbows share a form, but each placement is a
        # distinct pair of strokes. They exhaust the small-copy allowance.
        part = stream("0 0 m 1 1 l S 1 1 m 2 0 l S", "/Type /XObject /Subtype /Form /BBox [0 0 2 1]")
        mesh = " ".join(f"q 1 0 0 1 {2 + i * .25} {2 + j * .25} cm /A Do Q"
                        for i in range(66) for j in range(66))
        mark = "34 33 m 47 52 l S 47 52 m 60 33 l S"
        expected = draw(".75 w " + mark)[:30 * 64]
        for code in (mesh + " " + mark, mark + " " + mesh):
            actual = draw(".2 w " + code, (part,), "/XObject << /A 4 0 R >>")
            assert actual[:30 * 64] == expected

        # A short run may be packed, but the longer strokes after it still
        # join at the same corner as they would before the run.
        chain = " ".join(f"2 {i / 4} m 3 {1 + i / 4} l S" for i in range(1, 65))
        for code in (chain + " " + mark, mark + " " + chain):
            assert draw(".2 w " + code)[:30 * 64] == expected

        # A single high-degree join is left alone, in either order.
        spokes = [f"32 32 m {x} 5 l S" for x in range(68) if x != 32]
        for seq in (spokes, spokes[::-1]):
            fan = " ".join(seq)
            assert draw(".2 w " + fan) != draw(".75 w " + fan)

        # Small cells make a screen tint. Widening both sides of each
        # shared border would darken the whole square.
        for step in (2, 3, 4):
            cells = " ".join(f"{x} {y} {step} {step} re S"
                             for x in range(8, 44, step) for y in range(8, 44, step))
            shade = draw(".15 w " + cells)
            mean = sum(255 - shade[y * 64 + x] for x in range(11, 41) for y in range(23, 53))
            assert .66 < step * mean / (30 * 30 * 255) < .84

        # A crowded neighbourhood must bound the amount of work, regardless of order.
        row = "4 20 m 22 20 l S"
        far = " ".join("36 20.5 m 60 20.5 l S" for _ in range(66))
        assert draw(".2 w " + row + " " + far) == draw(".2 w " + far + " " + row)

        # A dense set of independent marks, even out of order with either
        # orientation, must not become a solid black square.
        for across in (True, False):
            rows = ["2 {0} m 62 {0} l S".format(10 + i * .5) if across else
                    "{0} 2 m {0} 62 l S".format(10 + i * .5) for i in range(80)]
            stripe = draw(".1 w " + " ".join(rows))
            scrambled = draw(".1 w " + " ".join(rows[::2] + rows[1::2]))
            # The compositing path may cover each row continuously (.4)
            # or composite two passes (.36). Neither may become solid.
            for image in (stripe, scrambled):
                inside = [image[y * 64 + x] for y in range(18, 46) for x in range(18, 46)]
                assert .35 < coverage(inside, len(inside)) < .41
            if across:
                calls = " ".join(f"q 1 0 0 1 0 {9.5 + i * .5} cm /F Do Q" for i in range(80))
                attrs = "/Type /XObject /Subtype /Form /BBox [0 0 64 1]"
                for group in ("", " /Group << /S /Transparency /I true >>"):
                    part = stream(".1 w 2 .5 m 62 .5 l S", attrs + group)
                    assert draw(calls, (part,), "/XObject << /F 4 0 R >>") == stripe

        # The same form may be used on both sides of the width threshold.
        attrs = "/Type /XObject /Subtype /Form /BBox [0 0 30 10]"
        calls = "q 1 0 0 1 2 5 cm /F Do Q q 2 0 0 2 2 28 cm /F Do Q"
        code = ".6 w 1 4 m 29 4 l S"
        actual = draw(calls, (stream(code, attrs),), "/XObject << /F 4 0 R >>")
        assert actual == draw(calls.replace("/F Do", code))
        assert abs(coverage(actual, 1) - (28 * .75 + 56 * 1.2)) < .7

        # A grey pen cannot provide full contrast on either light or dark
        # paper. Its adjusted width is bounded even at middle grey. Leave
        # tightly packed shading, saturated colours and wider pens alone.
        def rulings(pitch):
            return " ".join(f"4 {8 + i * pitch} m 60 {8 + i * pitch} l S" for i in range(24))

        grey = rulings(1.25)
        for tone in (".25 G ", ".75 G ", ".5 .25 .75 RG "):
            assert draw(tone + ".1 w " + grey) == draw(tone + ".2666666667 w " + grey)
        assert draw(".5 G .1 w " + grey) == draw(".5 G .4 w " + grey)
        assert draw(".5 G .1 w " + grey) != draw(".5 G .5 w " + grey)
        assert draw("1 0 .5 RG .1 w " + grey) == draw("1 0 .5 RG .2 w " + grey)
        dense = rulings(.5)
        assert draw(".5 G .1 w " + dense) != draw(".5 G .4 w " + dense)

        # A dotted rule can lose contrast along both axes. Only its
        # thickness may grow. Keep the same length, pitch and phase.
        for transform in ("", "0 1 -1 0 64 0 cm ", "-1 0 0 1 64 0 cm "):
            for phase in (0, .375, 2.5):
                d = f"[.875 2.5] {phase} d " + line + " S"
                assert draw(transform + ".2 w " + d) == draw(transform + ".75 w " + d)
        # A stretch along the line has no effect on its width.
        wide = draw("2 0 0 .5 0 0 cm .4 w [.4375 1.25] 0 d 2 40.5 m 30 40.5 l S")
        assert wide == draw(".75 w [.875 2.5] 0 d " + line + " S")
        # The width is limited by the length of a dot.
        dots = "[.375 3] 0 d " + line + " S"
        assert draw(".2 w " + dots) == draw(".375 w " + dots)
        for pattern in ("[4 4]", "[1 .25]", "[.8 3 4 3]"):
            d = f"{pattern} 0 d " + line + " S"
            assert draw(".2 w " + d) != draw(".75 w " + d)
        at = "4 21.25 m 60 21.25 l S"
        pair = "[1 3] 0 d " + line + " S " + at
        assert abs(coverage(draw(".2 w " + pair)) - .1) < .01
        assert draw(".2 w 1 J [1 3] 0 d " + line + " S") != draw(".75 w 1 J [1 3] 0 d " + line + " S")


        # Adding decimal places can push a chart over the size threshold
        # for small marks. Its strokes must keep the same width and joins.
        def chart(fmt):
            code = [".18 w"]
            for x in range(10, 580, 34):
                for y in range(14, 780, 35):
                    for dx, dy in ((32, 0), (0, 32)):
                        for j in range(2, 31, 3):
                            a, b = (x, y + j) if dx else (x + j, y)
                            code.append(fmt.format(a, b, a + dx, b + dy))
                            code.append(fmt.format(a + dx, b + dy, a, b))
                        code.append("S")
            page = document("\n".join(code), size=(600, 800))
            result = render(work, binary, page, 800)
            assert result and result[:2] == (600, 800)
            return result[2]

        assert chart("{} {} m {} {} l") == chart("{:.12f} {:.12f} m {:.12f} {:.12f} l")

        # Leave thicker lines, long dashes, short marks and oblique strokes alone.
        assert abs(coverage(draw("1.2 w " + line + " S")) - 1.2) < .01
        assert coverage(draw(".15 w [4 4] 0 d " + line + " S")) < .14
        assert coverage(draw(".15 w 4 20 m 4.25 20 l S"), 1) < .07
        assert coverage(draw(".15 w 4 5 m 60 35 l S")) < .25
    print("Isolated, repeated, scaled and dense rules passed")


if __name__ == "__main__":
    check(sys.argv[1])
