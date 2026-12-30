#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read the drawn glyph numbers from embedded fonts with CMap replacements."""
from astral_cmaps import cmap
from fontwriter import composite, shown, truetype
import sys
import tempfile


def check(work, binary):
    font = truetype(24)
    def draw(maps, codes, expected):
        objects = composite(font, 2, encoding="8 0 R", others=maps)
        found = shown(work, binary, objects, [bytes.fromhex(s) for s in codes.split()])
        assert found == expected, (codes, found, expected)

    # A range of regular mappings increments the CID. The default is constant,
    # including the two endpoints and even when it is declared last.
    base = "1 begincodespacerange <00> <ff> endcodespacerange "
    ordinary = "1 begincidrange <41> <43> 1 endcidrange "
    fallback = "1 beginnotdefrange <40> <5f> 8 endnotdefrange "
    for body in (ordinary + fallback, fallback + ordinary):
        draw([cmap(base + body)], "40 41 42 43 44 50 5f", [8, 1, 2, 3, 8, 8, 8])
    # The outer definition replaces the parent's default but not its regular map.
    parent = cmap(base + ordinary + fallback, name="Outer")
    child = cmap("2 beginnotdefchar <41> 7 <50> 9 endnotdefchar", name="Inner", extra="/UseCMap 9 0 R")
    draw([child, parent], "40 41 42 50 51", [8, 1, 2, 9, 8])
    # Equal numbers with different encoded lengths occupy different buckets.
    mixed = cmap("4 begincodespacerange <01> <7F> <0000> <00FF> <800000> <80FFFF> "
                 "<FE000000> <FFFFFFFF> endcodespacerange "
                 "3 beginnotdefrange <FE000000> <FFFFFFFF> 11 <0041> <0043> 6 <800000> <80FFFF> 13 endnotdefrange "
                 "1 beginnotdefchar <41> 5 endnotdefchar 1 begincidchar <FFFFFFFE> 17 endcidchar")
    draw([mixed], "41 0041 0043 800001 80ffff fe0010aa fffffffe ffffffff", [5, 6, 6, 13, 13, 11, 17, 11])
    # A later replacement may refine a wider range without changing adjacent codes.
    nested = cmap(base + fallback + "2 beginnotdefrange <51> <55> 10 <52> <53> 12 endnotdefrange")
    draw([nested], "50 51 52 53 54 55 56", [8, 10, 12, 12, 10, 10, 8])
    print("CMap replacements, inherited mappings and one to four byte codes passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(work, sys.argv[1])
