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
        pages = (
            document("BT /F 12 Tf 8 30 Td (Hi) Tj ET", resources=f"/Font << {font} >>")
            for font in ("/F << /Subtype /Bad >>", "/Other << /Subtype /Type1 /BaseFont /Courier >>")
        )
        bad, missing = (render(work, sys.argv[1], page, 96) for page in pages)
        assert bad == missing is not None
        print("Four direct and indirect nested resources identical, an invalid direct font like a missing one")
