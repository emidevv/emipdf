#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Analytic antialiasing fixtures for adjacent and overlapping filled polygons."""
import sys
import tempfile

from pdfwriter import document, render


def pixel(image, x, y):
    width, height, data = image
    at = 3 * ((height - 1 - y) * width + x)
    return tuple(data[at : at + 3])


def signed_area(points):
    return 0.5 * sum(
        points[i][0] * points[(i + 1) % len(points)][1]
        - points[(i + 1) % len(points)][0] * points[i][1]
        for i in range(len(points))
    ) if points else 0.0


def clip_half_plane(subject, a, b):
    out = []
    if not subject:
        return out

    def side(p):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

    prior = subject[-1]
    ps = side(prior)
    for current in subject:
        cs = side(current)
        if (ps >= 0) != (cs >= 0):
            t = ps / (ps - cs)
            out.append((prior[0] + t * (current[0] - prior[0]), prior[1] + t * (current[1] - prior[1])))
        if cs >= 0:
            out.append(current)
        prior, ps = current, cs
    return out


def cell_polygon(points):
    clipped = points
    for a, b in (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 0))):
        clipped = clip_half_plane(clipped, a, b)
    return clipped


def triangle_code(points):
    return " ".join(f"{3 + x:.12g} {3 + y:.12g}" for x, y in points[:1]) + " m " + " ".join(
        f"{3 + x:.12g} {3 + y:.12g} l" for x, y in points[1:]
    ) + " h f "


def overlapping_pair_expected(a, b, ca, cb, alpha_a=1.0, alpha_b=1.0):
    a = cell_polygon(a)
    b = cell_polygon(b)
    if signed_area(b) < 0:
        b.reverse()
    intersection = a
    for i in range(len(b)):
        intersection = clip_half_plane(intersection, b[i], b[(i + 1) % len(b)])
    area_a, area_b, area_i = abs(signed_area(a)), abs(signed_area(b)), abs(signed_area(intersection))
    outside, only_a, only_b = 1 - area_a - area_b + area_i, area_a - area_i, area_b - area_i
    result = []
    for k in range(3):
        under_a = alpha_a * ca[k] + (1 - alpha_a) * 255
        under_b = alpha_b * cb[k] + (1 - alpha_b) * 255
        both = alpha_b * cb[k] + (1 - alpha_b) * under_a
        result.append(int(outside * 255 + only_a * under_a + only_b * under_b + area_i * both + 0.5))
    return tuple(result)


def check(binary):
    with tempfile.TemporaryDirectory() as work:
        def draw_image(code, resources=""):
            return render(work, binary, document(code, resources=resources, size=(8, 8)), 8)

        def draw(code, resources=""):
            return pixel(draw_image(code, resources), 3, 3)

        ink = "0 g "
        tri_a = "3 3 m 4 3 l 4 4 l h f "
        tri_b = "3 3 m 4 4 l 3 4 l h f "
        adjacent = draw(ink + tri_a + tri_b)
        repeated = draw(ink + tri_a + tri_a)
        repeated_many = draw(ink + tri_a * 30)
        overlaid_colors = draw("1 0 0 rg " + tri_a + "0 0 1 rg " + tri_a)
        tiny = draw("0 g 3.1 3.1 m 3.5 3.1 l 3.1 3.4 l h f")
        tiled = draw_image(
            "0 g 3 3 m 5 3 l 5 5 l h f 3 3 m 5 5 l 3 5 l h f"
        )
        tiled_pixels = tuple(pixel(tiled, x, y) for y in (3, 4) for x in (3, 4))
        half_state = "/ExtGState << /H << /ca .5 >> >>"
        repeated_transparent = draw("/H gs 0 g " + tri_a + "/H gs " + tri_a, half_state)
        expected_adjacent = (0, 0, 0)
        expected_repeated = (128, 128, 128)
        expected_overlaid_colors = (128, 128, 255)
        expected_tiny = (240, 240, 240)
        expected_repeated_transparent = (159, 159, 159)
        hole = draw(
            "1 0 0 rg 3 3 m 4 3 l 4 4 l 3 4 l h "
            "3.25 3.25 m 3.75 3.25 l 3.75 3.75 l 3.25 3.75 l h f* "
            "0 0 1 rg 3.25 3.25 m 3.75 3.25 l 3.25 3.75 l h f"
        )
        expected_hole = (223, 32, 64)
        triangles = [
            ((0.05, 0.08), (0.92, 0.12), (0.14, 0.91)),
            ((0.16, 0.10), (0.95, 0.33), (0.24, 0.96)),
            ((0.09, 0.22), (0.82, 0.04), (0.88, 0.91)),
            ((0.24, 0.07), (0.98, 0.57), (0.08, 0.88)),
            ((0.02, 0.46), (0.80, 0.02), (0.94, 0.86)),
            ((0.11, 0.04), (0.73, 0.28), (0.43, 0.98)),
        ]
        colors = (220, 20, 40), (10, 40, 240)
        analytic = []
        for i, (a, b) in enumerate(zip(triangles, triangles[1:] + triangles[:1])):
            ca = colors[i % 2]
            cb = colors[(i + 1) % 2]
            code = f"{ca[0]/255:g} {ca[1]/255:g} {ca[2]/255:g} rg " + triangle_code(a)
            code += f"{cb[0]/255:g} {cb[1]/255:g} {cb[2]/255:g} rg " + triangle_code(b)
            actual = draw(code)
            expected = overlapping_pair_expected(a, b, ca, cb)
            analytic.append((actual, expected))
        translucent = []
        state = "/ExtGState << /A << /ca .45 >> /B << /ca .65 >> >>"
        for i, (a, b) in enumerate(zip(triangles, triangles[1:] + triangles[:1])):
            ca = colors[i % 2]
            cb = colors[(i + 1) % 2]
            code = f"/A gs {ca[0]/255:g} {ca[1]/255:g} {ca[2]/255:g} rg " + triangle_code(a)
            code += f"/B gs {cb[0]/255:g} {cb[1]/255:g} {cb[2]/255:g} rg " + triangle_code(b)
            actual = draw(code, state)
            expected = overlapping_pair_expected(a, b, ca, cb, .45, .65)
            translucent.append((actual, expected))
        for side in (8, 64):
            # The two triangles cover one pixel. A fractional clip leaves
            # 3/8 of it black. A large backdrop must not change the answer.
            code = f"0 0 1 rg 0 0 {side} {side} re f " + "3.25 3.125 .5 .75 re W n " + ink + tri_a + tri_b
            image = render(work, binary, document(code, size=(side, side)), side)
            assert pixel(image, 3, 3) == (0, 0, 159)
            assert pixel(image, 4, 3) == (0, 0, 255)


        assert adjacent == expected_adjacent, (adjacent, expected_adjacent)
        assert repeated == expected_repeated, (repeated, expected_repeated)
        assert repeated_many == expected_repeated, (repeated_many, expected_repeated)
        assert overlaid_colors == expected_overlaid_colors, (overlaid_colors, expected_overlaid_colors)
        assert tiny == expected_tiny, (tiny, expected_tiny)
        assert tiled_pixels == ((0, 0, 0),) * 4, tiled_pixels
        assert repeated_transparent == expected_repeated_transparent, (repeated_transparent, expected_repeated_transparent)
        assert hole == expected_hole, (hole, expected_hole)
        assert all(max(abs(x - y) for x, y in zip(actual, expected)) <= 1 for actual, expected in analytic), analytic
        assert all(max(abs(x - y) for x, y in zip(actual, expected)) <= 1 for actual, expected in translucent), translucent
    print("Adjacent, overlapping and clipped polygons passed")


if __name__ == "__main__":
    check(sys.argv[1])
