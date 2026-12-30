#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Minimal valid PDF regression tests for 4-byte CMaps, surrogate pairs,
variable-width codespaces, UseCMap inheritance, embedded CIDFont mapping,
and full-repertoire Unicode TrueType cmap selection."""

from fontwriter import *
import sys
import tempfile

FAILED = []


def cmap(body, name="TestCMap", extra="", ctype=1):
    text = (
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap "
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> def "
        f"/CMapName /{name} def /CMapType {ctype} def {body} "
        "endcmap CMapName currentdict /CMap defineresource pop end end"
    )
    return stream(
        text,
        f"/Type /CMap /CMapName /{name} /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> {extra}",
    )


def check(directory, binary, title, objects, codes, expected):
    found = shown(directory, binary, objects, codes)
    if found != expected:
        FAILED.append((title, found, expected))
        print(f"FAIL {title}: got {found}, expected {expected}")
    else:
        print(f"OK   {title}: {found}")


def run(binary):
    tt = truetype(20)
    with tempfile.TemporaryDirectory() as d:
        # 1. Ordinary 4-byte UTF-32 CMap (hieroglyph U+13000, CJK Ext B U+2000B, emoji U+1F600, music U+1D11E, math U+1D400)
        cm_u32 = cmap(
            "1 begincodespacerange <00000000> <0010FFFF> endcodespacerange "
            "5 begincidchar <00013000> 1 <0002000B> 2 <0001F600> 3 <0001D11E> 4 <0001D400> 5 endcidchar"
        )
        check(
            d, binary, "utf32_4byte",
            composite(tt, 2, encoding="8 0 R", others=[cm_u32]),
            [b"\x00\x01\x30\x00", b"\x00\x02\x00\x0b", b"\x00\x01\xf6\x00", b"\x00\x01\xd1\x1e", b"\x00\x01\xd4\x00"],
            [1, 2, 3, 4, 5],
        )

        # 2. Variable-width UTF-16BE CMap with surrogate pairs
        cm_u16 = cmap(
            "3 begincodespacerange <0000> <D7FF> <E000> <FFFF> <D800DC00> <DBFFDFFF> endcodespacerange "
            "4 begincidchar <0041> 1 <D80CDC00> 2 <D83DDE00> 3 <D835DC00> 4 endcidchar "
            "1 begincidrange <D834DD1E> <D834DD20> 5 endcidrange"
        )
        check(
            d, binary, "utf16be_surrogates",
            composite(tt, 2, encoding="8 0 R", others=[cm_u16]),
            [b"\x00\x41", b"\xd8\x0c\xdc\x00", b"\xd8\x3d\xde\x00", b"\xd8\x35\xdc\x00", b"\xd8\x34\xdd\x1e", b"\xd8\x34\xdd\x20"],
            [1, 2, 3, 4, 5, 7],
        )

        # 3. Variable-width prefix-free codespace with distinct byte lengths sharing numeric values (<41> vs <0041>, <0141> vs <00000141>)
        cm_len12 = cmap(
            "2 begincodespacerange <01> <7F> <0000> <00FF> endcodespacerange "
            "2 begincidchar <41> 1 <0041> 2 endcidchar"
        )
        check(
            d, binary, "varwidth_1b_2b_distinct_len",
            composite(tt, 2, encoding="8 0 R", others=[cm_len12]),
            [b"\x41", b"\x00\x41"],
            [1, 2],
        )
        cm_len24 = cmap(
            "2 begincodespacerange <0100> <FFFF> <00000000> <00FFFFFF> endcodespacerange "
            "3 begincidchar <0141> 1 <00000141> 2 <00013000> 3 endcidchar"
        )
        check(
            d, binary, "varwidth_2b_4b_distinct_len",
            composite(tt, 2, encoding="8 0 R", others=[cm_len24]),
            [b"\x01\x41", b"\x00\x00\x01\x41", b"\x00\x01\x30\x00"],
            [1, 2, 3],
        )

        # 4. UseCMap inheritance of 4-byte / variable-width codespace (dict /UseCMap AND stream usecmap)
        cm_par4 = cmap(
            "1 begincodespacerange <00000000> <0010FFFF> endcodespacerange 1 begincidchar <00000041> 1 endcidchar",
            name="Par4",
        )
        cm_ch4 = cmap("1 begincidchar <00013000> 2 endcidchar", name="Ch4", extra="/UseCMap 9 0 R")
        check(
            d, binary, "usecmap_4byte_dict_inherit",
            composite(tt, 2, encoding="8 0 R", others=[cm_ch4, cm_par4]),
            [b"\x00\x00\x00\x41", b"\x00\x01\x30\x00"],
            [1, 2],
        )
        cm_ch_sys = cmap("/UniJIS-UTF16-H usecmap 2 begincidchar <0042> 2 <D80CDC00> 3 endcidchar", name="ChSys")
        check(
            d, binary, "usecmap_builtin_utf16_surrogate",
            composite(tt, 2, encoding="8 0 R", others=[cm_ch_sys]),
            [b"\x00\x42", b"\xd8\x0c\xdc\x00"],
            [2, 3],
        )
        # Child adds 4-byte surrogate codespace on top of 2-byte BMP parent
        cm_par2 = cmap(
            "2 begincodespacerange <0000> <D7FF> <E000> <FFFF> endcodespacerange 1 begincidchar <0041> 1 endcidchar",
            name="Par2",
        )
        cm_ch_add4 = cmap(
            "1 begincodespacerange <D800DC00> <DBFFDFFF> endcodespacerange 1 begincidchar <D80CDC00> 4 endcidchar",
            name="ChAdd4", extra="/UseCMap 9 0 R",
        )
        check(
            d, binary, "usecmap_child_adds_4byte_cs",
            composite(tt, 2, encoding="8 0 R", others=[cm_ch_add4, cm_par2]),
            [b"\x00\x41", b"\xd8\x0c\xdc\x00"],
            [1, 4],
        )

        # 5. >40 codespace ranges (45 ranges)
        cs45 = " ".join(f"<{i:04X}0000> <{i:04X}00FF>" for i in range(1, 46))
        cm45 = cmap(f"45 begincodespacerange {cs45} endcodespacerange 2 begincidchar <00010001> 1 <002D0001> 2 endcidchar")
        check(
            d, binary, "45_codespace_ranges",
            composite(tt, 2, encoding="8 0 R", others=[cm45]),
            [b"\x00\x01\x00\x01", b"\x00\x2d\x00\x01"],
            [1, 2],
        )

        # 6. Overlapping ranges (last wins) & unsorted ranges & invalid codespace bytes
        cm_ov = cmap(
            "2 begincodespacerange <0000> <D7FF> <D800DC00> <DBFFDFFF> endcodespacerange "
            "1 begincidrange <D80CDC00> <D80CDC05> 1 endcidrange "
            "1 begincidchar <D80CDC02> 9 endcidchar "
            "1 begincidchar <0041> 8 endcidchar"
        )
        check(
            d, binary, "overlap_last_wins_and_invalid_bytes",
            composite(tt, 2, encoding="8 0 R", others=[cm_ov]),
            [b"\xd8\x0c\xdc\x00", b"\xd8\x0c\xdc\x02", b"\xd8\x0c\xdc\x03", b"\xd8\x0c\x00\x00", b"\x00\x41"],
            [1, 9, 4, None, 8],
        )

        # 7. Embedded CIDFontType2 honors CIDToGIDMap even when cmap and ToUnicode point elsewhere
        tt_decoy = truetype(20, [(3, 10, chart(12, {0x13000: 15, 0x1F600: 16}))])
        cidmap = stream(shorts(0, 7, 8, 9))
        tu_decoy = cmap(
            "1 begincodespacerange <00000000> <0010FFFF> endcodespacerange "
            "2 beginbfchar <00013000> <D80CDC00> <0001F600> <D83DDE00> endbfchar",
            name="TUDecoy", ctype=2,
        )
        objs_emb = composite(tt_decoy, 2, encoding="8 0 R", extra="/CIDToGIDMap 9 0 R", others=[cm_u32, cidmap, tu_decoy])
        objs_emb[0] = objs_emb[0][:-2] + " /ToUnicode 10 0 R >>"
        check(
            d, binary, "embedded_cidtogid_honored",
            objs_emb,
            [b"\x00\x01\x30\x00", b"\x00\x02\x00\x0b", b"\x00\x01\xf6\x00"],
            [7, 8, 9],
        )

        # 8. TrueType cmap (0, 4) format 12 (full Unicode) preferred over (3, 1) format 4 (BMP only)
        tt_04_31 = truetype(
            10,
            [
                (0, 4, chart(12, {0x41: 1, 0x13000: 2, 0x1F600: 3, 0x1D11E: 4, 0x1D400: 5})),
                (3, 1, chart(4, {0x41: 1})),
            ],
        )
        check(
            d, binary, "cmap_0_4_over_3_1_astral",
            simple(tt_04_31, "/Encoding << /Differences [1 /A /u13000 /u1F600 /u1D11E /u1D400] >>"),
            [b"\x01", b"\x02", b"\x03", b"\x04", b"\x05"],
            [1, 2, 3, 4, 5],
        )

        # 9. Force map_load fallback (>64 CMaps in one PDF) with UseCMap 4-byte inheritance!
        extra_objs = [
            f"<< /Type /Font /Subtype /Type0 /BaseFont /F /Encoding 8 0 R /DescendantFonts [7 0 R] >>",
            "<< /Type /FontDescriptor /FontName /F /Flags 4 /FontFile2 6 0 R >>",
            stream(tt),
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /F /DW 1000 /FontDescriptor 5 0 R /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> >>",
            cm_par4,  # 8 0 R
            cm_ch4.replace(b"/UseCMap 9 0 R", b"/UseCMap 8 0 R"),  # 9 0 R (unused yet)
        ]
        # Build 66 dummy Type0 fonts sharing tt with unique CMap streams so the 66th triggers map_load!
        font_entries = []
        base_obj = 10
        for i in range(66):
            cm_obj = base_obj + 2 * i
            f_obj = base_obj + 2 * i + 1
            if i < 65:
                extra_objs.append(cmap(f"1 begincodespacerange <0000> <FFFF> endcodespacerange 1 begincidchar <0001> 1 endcidchar", name=f"D{i}"))
            else:
                extra_objs.append(cmap("1 begincidchar <00013000> 6 endcidchar", name="FallbackCh", extra="/UseCMap 8 0 R"))
            extra_objs.append(f"<< /Type /Font /Subtype /Type0 /BaseFont /F{i} /Encoding {cm_obj} 0 R /DescendantFonts [7 0 R] >>")
            font_entries.append(f"/F{i} {f_obj} 0 R")
        ops = ["BT"]
        for i in range(65):
            ops.append(f"/F{i} 1 Tf 1 0 0 1 -50 -50 Tm <0001> Tj")
        x0, y0 = place(0)
        x1, y1 = place(1)
        ops.append(f"/F65 {SIZE} Tf 1 0 0 1 {x0} {SIDE - y0} Tm <00000041> Tj 1 0 0 1 {x1} {SIDE - y1} Tm <00013000> Tj ET")
        pdf66 = document(" ".join(ops), extra_objs, "/Font << " + " ".join(font_entries) + " >>", size=(SIDE, SIDE))
        dr66 = render(d, binary, pdf66, SIDE)
        got66 = None if dr66 is None else [read(dr66[2], *place(0)), read(dr66[2], *place(1))]
        if got66 != [1, 6]:
            FAILED.append(("map_load_usecmap_4byte", got66, [1, 6]))
            print(f"FAIL map_load_usecmap_4byte: got {got66}, expected [1, 6]")
        else:
            print(f"OK   map_load_usecmap_4byte: {got66}")


if __name__ == "__main__":
    run(sys.argv[1])
    if FAILED:
        sys.exit(f"{len(FAILED)} failed")
    print("ALL ASTRAL CMAP TESTS PASSED")
