#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Overlapping glyphs of one text object either replace one another or accumulate opacity."""
from pdfwriter import document, render, stream
import sys
import tempfile


def check(work, binary):
    font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    res = (
        "/Font << /F 4 0 R >> /ExtGState << /Opaque << /ca 1 /CA 1 >> /Default << /ca .5 /CA .5 >> "
        "/On << /ca .5 /CA .5 /TK true >> /Off << /ca .5 /CA .5 /TK false >> >>"
    )

    def glyph(red, x=18, mode=0):
        color = "1 0 0" if red else "0 0 1"
        return f"{color} rg {color} RG {mode} Tr /F 60 Tf 1 0 0 1 {x} 14 Tm (H) Tj"

    def draw(code):
        page = document("4 w " + code, [font], res, size=(96, 72))
        result = render(work, binary, page, 192)
        assert result
        w, h, rgb = result
        return list(zip(rgb[::3], rgb[1::3], rgb[2::3]))

    for mode in (0, 1, 2):
        red, blue = glyph(True, mode=mode), glyph(False, mode=mode)
        pair = f"BT {red} {blue} ET"
        single = draw(f"/Default gs BT {blue} ET")
        on = draw("/On gs " + pair)
        off = draw("/Off gs " + pair)
        assert on == draw("/Default gs " + pair)
        assert on == draw("q /Off gs Q /Default gs " + pair)
        assert off == draw("/Off gs q /On gs Q " + pair)
        # The first glyph leaves no ink under the second, except at antialiased edges.
        core = [k for k, (r, g, b) in enumerate(single) if 126 <= r <= 129 and g == r and b == 255]
        assert len(core) > 300
        for k in core:
            r, g, b = on[k]
            assert 125 <= g <= 130 and abs(r - g) <= 1 and b >= 253, (mode, on[k])
            r, g, b = off[k]
            assert 125 <= r <= 130 and 62 <= g <= 66 and 189 <= b <= 194, (mode, off[k])
        two = draw(f"/On gs BT {red} ET BT {blue} ET")
        assert all(abs(x - y) <= 1 for k in core for x, y in zip(two[k], off[k]))
        # Two different positions must keep their non-overlapping parts.
        moved = draw(f"/On gs BT {red} {glyph(False, 32, mode)} ET")
        assert any(r > 250 and g < 140 and b < 140 for r, g, b in moved)
        assert any(r < 140 and g < 140 and b > 250 for r, g, b in moved)
    # A fully opaque letter between two translucent ones need not terminate
    # the text object. Where the last glyph lands it still replaces the first.
    red, blue = glyph(True), glyph(False)
    gap = "q /Opaque gs 0 1 0 rg /F 52 Tf 1 0 0 1 78 14 Tm (I) Tj Q"
    expected = draw("/On gs BT " + blue + " ET")
    actual = draw(f"/On gs BT {red} {gap} {blue} ET")
    assert actual != expected
    assert all(abs(x - y) <= 1 for i, p in enumerate(expected) if p[0] < 130
               for x, y in zip(p, actual[i]))
    # A cached form may establish just the fill or just the stroke opacity.
    # On subsequent calls the other opacity still comes from the caller.
    def twice(set_here, from_caller, force):
        def form(code, resources, group=""):
            return stream(code, "/Type /XObject /Subtype /Form /BBox [0 0 140 140] "
                          + group + " /Resources << " + resources + " >>")

        text = "BT /Ink gs 2 Tr 2 w 1 0 0 rg 0 0 1 RG /F 40 Tf 1 0 0 1 10 10 Tm (AB) Tj ET"
        def letters(extra):
            return form(text, "/Font << /F 4 0 R >> /ExtGState << /Ink << " + set_here + extra + " >> >>")
        mask = form("1 1 1 rg 0 0 140 140 re f", "", "/Group << /S /Transparency /CS /DeviceRGB >>")
        call = "/Other" if force else "/Same"
        parent = form("q /Same Do Q q 1 0 0 1 0 70 cm /SM gs " + call + " Do Q",
                      "/XObject << /Same 5 0 R /Other 6 0 R >> /ExtGState << /SM << " + from_caller +
                      " /SMask << /Type /Mask /S /Luminosity /G 7 0 R >> >> >>",
                      "/Group << /S /Transparency /CS /DeviceRGB /I true >>")
        contents = [font, letters(""), letters(" " + from_caller), mask, parent]
        pdf = document("/Group Do", contents, "/XObject << /Group 8 0 R >>", size=(140, 140))
        frame = render(work, binary, pdf, 280)
        assert frame and frame[:2] == (280, 280)
        return frame[2][: 140 * 280 * 3]

    for here, outer in [("/CA .5", "/ca .5"), ("/ca .5", "/CA .25")]:
        inherited = twice(here, outer, False)
        explicit = twice(here, outer, True)
        assert any(x < 210 for x in explicit)
        assert max(abs(x - y) for x, y in zip(inherited, explicit)) <= 1
    print("text knockout, separate glyphs, saved state and BT/ET boundaries in three paint modes")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        check(d, sys.argv[1])
