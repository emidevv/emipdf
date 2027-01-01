# emiPDF

A PDF renderer in C11, written for [PDF Arena](https://pdf-arena.com). It reads files, interprets pages and paints them with its own code. It uses [MuPDF](https://mupdf.com) 1.28.7 as a fallback for pages it cannot draw.

## Build

You need GCC or Clang, GNU `make` and MuPDF 1.28.7 with its static libraries built. It runs on macOS with Apple silicon and on Linux (x86-64 with AVX2).

    git clone https://github.com/emidevv/emipdf
    cd emipdf
    make MUPDF=/path/to/mupdf-1.28.7-source LIBDIR=/path/to/mupdf-1.28.7-source/build/release

With the same two paths, `make asan` builds it with AddressSanitizer and UndefinedBehaviorSanitizer, `make build/native` without MuPDF's pages, and `make check-all check-render` runs the tests (Python 3).

## Use

    ./emipdf file.pdf 1000 out 1 3

draws pages 1 and 3 with a long side of 1000 pixels into `out_p1.ppm` and `out_p3.ppm`, and prints one line of JSON per step, in the arena's format. A step that fails has `error` in its line, a page that MuPDF has drawn `"mupdf":true`, and one on which something is left out since it lies too deep in forms or patterns `"incompleta":true`.

## Good to know

- When an editor shortens a JPEG metadata packet without fixing its length, the decoder can recover the next marker at the packet trailer. If decoding fails and there is only metadata followed by invalid bytes with no remaining frame, the damaged picture leaves the artwork behind it visible.
- At screen resolution, solid strokes with round caps and joins can grow to half a pixel across. The extra width is limited to a quarter of the stroke span. The renderer checks the spacing of subpaths in the same stroke. Closely spaced hatching drawn as separate strokes can appear darker.
- At screen resolution the renderer can increase the contrast of isolated horizontal and vertical rules. It uses a minimum width of 0.75 pixels for open rules and one pixel for the outline of a long, narrow strip. The spacing check distinguishes adjoining columns from closely spaced hatching. Thin outlines that meet at a vertex, such as adjacent table cells, can also gain contrast. The same contrast adjustment applies when a thin border repeats the rectangle just filled. Small cells retain their original coverage. On isolated dotted rules, dots can grow across the rule up to their own length, preserving their spacing and phase. Opaque parallel strokes that share a full edge can form one band, so antialiasing leaves no seams between them.
- Small overlapping polygons can share one coverage calculation, including their common rectangular clip. Larger sets and more complex clips use the ordinary painter.
- Knockout text respects the shape of earlier glyphs within a text object, including changes in opacity. A change of clip, very small glyphs drawn in batches or a page painted in parts can split the object into separate runs.
- Pages with extreme contents, such as millions of dots or thousands of nested clips, have shorter ways. Each one checks what is on the page, never the name or the metadata of the file, and nothing about a particular file is stored in the program. If the check fails, the page is drawn the general way or by MuPDF.
- Where many shapes far thinner than a pixel cross, their ink is an estimate: right on average, not for every pixel.
- A font that a document names but does not bring is taken from the machine if a TrueType font of this name is installed: in `/System/Library/Fonts` or `/Library/Fonts`, on Linux in `/usr/share/fonts` or `/usr/local/share/fonts`. If the name specifies a synthesized style after a comma and the installed family has only a regular face, the renderer can use that face. For missing Japanese Gothic fonts, it can use a local Hiragino Sans or Noto Sans CJK Japanese face. For horizontal Adobe-GB1 text missing SimSun, it can use the first Simplified Chinese face of the macOS Songti collection. That face may be heavier than SimSun. These files are only read. When no suitable face is available, a font of MuPDF stands in.
- A page that needs more than 28 seconds or 1.75 GB ends with an error.

## Licence

AGPL-3.0-or-later, see [LICENSE](LICENSE). [NOTICE](NOTICE) says what comes from MuPDF and from other projects.
