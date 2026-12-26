#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Direct resources keep a document-local identity across nested scoping."""

from pdfwriter import document, render, stream
import sys
import tempfile


def fixture(direct, indexed, repeat):
    helvetica = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    courier = "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>"
    page_font, form_font = (helvetica, courier) if direct else ("4 0 R", "5 0 R")
    padding = " ".join(f"/F{n} 4 0 R" for n in range(120)) if indexed else ""
    form = stream(
        "BT /F 19 Tf 6 23 Td (Mix) Tj ET",
        f"/Type /XObject /Subtype /Form /BBox [0 0 96 74] /Resources << /Font << {padding} /F {form_font} >> >>",
    )
    resources = f"/Font << {padding} /F {page_font} >> /XObject << /S 6 0 R >>"
    code = "BT /F 19 Tf 6 47 Td (Mix) Tj ET /S Do "
    if repeat:
        code += "BT /#46 17 Tf 40 4 Td (Mix) Tj ET"
    return document(code, [helvetica, courier, form], resources)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        for indexed in (False, True):
            for repeat in (False, True):
                wanted = render(work, sys.argv[1], fixture(False, indexed, repeat), 192)
                assert wanted
                assert render(work, sys.argv[1], fixture(True, indexed, repeat), 192) == wanted
        bad = document("BT /F 12 Tf (Hi) Tj ET", resources="/Font << /F << /Subtype /Bad >> >>")
        assert render(work, sys.argv[1], bad, 96) is None
        print("Four direct and indirect nested resources identical, invalid direct font declined")
