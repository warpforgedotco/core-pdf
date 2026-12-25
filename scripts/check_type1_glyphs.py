# SPDX-License-Identifier: AGPL-3.0-only

"""Check the Type 1 glyphs that are placed by an operator other than hsbw.

Each font is built here, of triangles 100 units wide and high, and shown at 1000 points from
the page's origin, so a unit of the font is a point of the page and a pixel of the drawing.

- seac (Adobe Type 1 Font Format 6.2) draws the glyphs StandardEncoding has at bchar and
  achar: the base where it is, and the accent moved by adx - asb + the composite's side
  bearing, and by ady. The contours of such a glyph must be the two triangles there, and
  the page must paint both, whether hsbw or sbw gave the composite its side bearing.
- sbw (6.4) sets the current point to (sbx, sby), as hsbw sets it to (sbx, 0). The glyph's
  contour must start there in Python and in the kernel, and the page must paint it there.
- An accent or base that is itself a seac is not followed: its own outline is drawn, and a
  diagnostic of glyph says that the rest was left out.
- A glyph's second seac is not drawn, with a diagnostic of glyph: a charstring of thousands
  would otherwise draw two glyphs for each.

uv run --all-packages python scripts/check_type1_glyphs.py
"""

from __future__ import annotations

import struct
import sys
from collections.abc import Iterable, Sequence

from core_pdf import PdfDocument
from core_pdf.impl.fonts.program_type1 import Type1FontProgram
from core_pdf_cythonized._type1 import type1_glyph_contours

HSBW, RMOVETO, RLINETO, CLOSEPATH, ENDCHAR = b"\x0d", b"\x15", b"\x05", b"\x09", b"\x0e"
SEAC, SBW = b"\x0c\x06", b"\x0c\x07"
CHARSTRING_KEY, EEXEC_KEY = 4330, 55665
# StandardEncoding's codes of A, grave and acute, which seac names its glyphs by, and
# WinAnsiEncoding's codes of the glyphs the pages show.
A, GRAVE, ACUTE = 65, 193, 194
SHOWN = {"Aacute": b"\\301", "B": b"B"}
Box = tuple[int, int, int, int]
# A case's name, its glyphs, the glyph shown, where its triangles are, the diagnostics
# expected, and whether the kernel takes the glyph.
Case = tuple[str, dict[str, bytes], str, list[tuple[int, int]], set[tuple[str, str]], bool]


def encrypted(data: bytes, key: int) -> bytes:
    """data behind four bytes of lead-in, under the Type 1 cipher (7.1)."""
    out = bytearray()
    for plain in bytes(4) + data:
        cipher = plain ^ (key >> 8)
        out.append(cipher)
        key = ((cipher + key) * 52845 + 22719) & 0xFFFF
    return bytes(out)


def number(value: int) -> bytes:
    if -107 <= value <= 107:
        return bytes([value + 139])
    if 108 <= value <= 1131:
        value -= 108
        return bytes([247 + (value >> 8), value & 255])
    if -1131 <= value <= -108:
        value = -value - 108
        return bytes([251 + (value >> 8), value & 255])
    return b"\xff" + struct.pack(">l", value)


def charstring(*items: int | bytes) -> bytes:
    return b"".join(item if isinstance(item, bytes) else number(item) for item in items)


def triangle(*bearing: int | bytes) -> bytes:
    """A glyph that draws (0, 0) (100, 0) (100, 100) from where its bearing leaves it."""
    return charstring(*bearing, 0, 0, RMOVETO, 100, 0, RLINETO, 0, 100, RLINETO, CLOSEPATH, ENDCHAR)


def type1(glyphs: dict[str, bytes]) -> tuple[bytes, int]:
    """A Type 1 program of the glyphs, and the length of its clear text."""
    clear = (
        b"%!PS-AdobeFont-1.0: Test 001.000\n/FontName /Test def\n"
        b"/FontMatrix [0.001 0 0 0.001 0 0] readonly def\n/Encoding StandardEncoding def\n"
        b"currentdict end\ncurrentfile eexec\n"
    )
    private = (
        b"dup /Private 8 dict dup begin\n"
        b"/RD {string currentfile exch readstring pop} executeonly def\n"
        b"/ND {noaccess def} executeonly def\n/NP {noaccess put} executeonly def\n"
        b"/lenIV 4 def\n/Subrs 0 array\nND\n"
        b"2 index /CharStrings %d dict dup begin\n" % len(glyphs)
    )
    for name, code in glyphs.items():
        sealed = encrypted(code, CHARSTRING_KEY)
        private += b"/%b %d RD %b ND\n" % (name.encode(), len(sealed), sealed)
    private += (
        b"end\nend\nreadonly put\nnoaccess put\ndup /FontName get exch definefont pop\n"
        b"mark currentfile closefile\n"
    )
    program = clear + encrypted(private, EEXEC_KEY) + b"\n" + b"0" * 64 + b"\ncleartomark\n"
    return program, len(clear)


def document(program: bytes, clear: int, shown: bytes) -> bytes:
    """A page 600 by 400 that shows one glyph of the font at 1000 points from its origin."""
    content = b"BT /F 1000 Tf 0 0 Td (%b) Tj ET" % shown
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 600 400]/Contents 4 0 R"
        b"/Resources<</Font<</F 5 0 R>>>>>>",
        b"<</Length %d>>\nstream\n%b\nendstream" % (len(content), content),
        b"<</Type/Font/Subtype/Type1/BaseFont/Test/Encoding/WinAnsiEncoding/FirstChar 0"
        b"/LastChar 255/Widths[%b]/FontDescriptor 6 0 R>>" % (b"500 " * 256),
        b"<</Type/FontDescriptor/FontName/Test/Flags 32/FontBBox[0 0 1000 1000]/ItalicAngle 0"
        b"/Ascent 800/Descent -200/CapHeight 700/StemV 80/FontFile 7 0 R>>",
        b"<</Length1 %d/Length2 %d/Length3 0/Length %d>>\nstream\n%b\nendstream"
        % (clear, len(program) - clear, len(program), program),
    ]
    data = b"%PDF-1.7\n"
    offsets = []
    for index, body in enumerate(objects, 1):
        offsets.append(len(data))
        data += b"%d 0 obj\n%b\nendobj\n" % (index, body)
    table = b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return (
        data
        + b"xref\n0 %d\n0000000000 65535 f \n%b" % (len(objects) + 1, table)
        + b"trailer\n<</Root 1 0 R/Size %d>>\nstartxref\n%d\n%%%%EOF\n"
        % (len(objects) + 1, len(data))
    )


def painted(data: bytes) -> tuple[dict[Box, int], int, set[tuple[str, str]]]:
    """The dark pixels of the page in each cell of 100 that has any, by the cell's page
    box; all of them; and the kind and context of the document's diagnostics."""
    with PdfDocument.open(data) as opened:
        image = opened.pages[0].render().rasterize(background=(255, 255, 255, 255))
        pixels = bytes(image.pixels)
        cells: dict[Box, int] = {}
        total = 0
        for row in range(image.height):
            start = row * image.width * image.channels
            for column in range(image.width):
                if pixels[start + column * image.channels] < 128:
                    total += 1
                    left = column // 10 * 10
                    bottom = (image.height - 1 - row) // 10 * 10
                    cell = (left, bottom, left + 10, bottom + 10)
                    cells[cell] = cells.get(cell, 0) + 1
        return cells, total, {(entry.kind, entry.context) for entry in opened.diagnostics}


def within(cells: dict[Box, int], boxes: list[Box]) -> int:
    """The dark pixels that are in none of the boxes, each taken a cell wider."""
    return sum(
        count
        for (left, bottom, right, top), count in cells.items()
        if not any(
            left >= box[0] - 10
            and right <= box[2] + 10
            and bottom >= box[1] - 10
            and top <= box[3] + 10
            for box in boxes
        )
    )


def units(contours: Iterable[Iterable[Sequence[float]]]) -> list[list[tuple[int, int]]]:
    """Contours in whole units of the font, without their closing points."""
    found = []
    for contour in contours:
        points = [(round(point[0]), round(point[1])) for point in contour]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        found.append(points)
    return found


def at(x: int, y: int) -> list[tuple[int, int]]:
    return [(x, y), (x + 100, y), (x + 100, y + 100)]


def box(x: int, y: int) -> Box:
    return (x, y, x + 100, y + 100)


def check(
    name: str,
    glyphs: dict[str, bytes],
    glyph: str,
    places: list[tuple[int, int]],
    diagnostics: set[tuple[str, str]],
    *,
    kernel: bool,
) -> list[str]:
    """glyph must be a triangle at each of places, in its contours and on its page; the
    kernel must give the same contours, or decline the glyph when kernel is False."""
    failures = []
    program, clear = type1({".notdef": charstring(0, 500, HSBW, ENDCHAR), **glyphs})
    font = Type1FontProgram(program, length1=clear)
    expected = [at(x, y) for x, y in places]
    found = units(font.glyph_contours(glyph))
    if found != expected:
        failures.append(f"{name}: contours {found}, not {expected}")
    compiled = type1_glyph_contours(font.charstring_data[glyph], font.subr_data, font.font_matrix)
    if kernel and (compiled is None or units(compiled) != expected):
        failures.append(f"{name}: the kernel's contours {compiled}, not {expected}")
    if not kernel and compiled is not None:
        failures.append(f"{name}: the kernel took a composite")
    cells, total, recorded = painted(document(program, clear, SHOWN[glyph]))
    # Half of each 100 by 100 square, less what an edge's pixels round to.
    if not 4700 * len(places) <= total <= 5300 * len(places):
        failures.append(f"{name}: {total} pixels painted for {len(places)} triangles")
    outside = within(cells, [box(x, y) for x, y in places])
    if outside:
        failures.append(f"{name}: {outside} pixels painted away from {places}")
    if recorded != diagnostics:
        failures.append(f"{name}: diagnostics {sorted(recorded)}, not {sorted(diagnostics)}")
    return failures


def main() -> int:
    base = {"A": triangle(20, 500, HSBW), "acute": triangle(30, 500, HSBW)}
    composite = (30, 320, 250, A, ACUTE, SEAC)
    cases: list[Case] = [
        # The accent is moved by adx - asb + sbx: 320 - 30 + 70, and by ady.
        (
            "seac after hsbw",
            {**base, "Aacute": charstring(70, 500, HSBW, *composite)},
            "Aacute",
            [(20, 0), (30 + 360, 250)],
            set(),
            False,
        ),
        (
            "seac with another asb",
            {**base, "Aacute": charstring(70, 500, HSBW, 10, 320, 250, A, ACUTE, SEAC)},
            "Aacute",
            [(20, 0), (30 + 380, 250)],
            set(),
            False,
        ),
        # sbw's sbx is the composite's side bearing as hsbw's is.
        (
            "seac after sbw",
            {**base, "Aacute": charstring(70, 40, 500, 0, SBW, *composite)},
            "Aacute",
            [(20, 0), (30 + 360, 250)],
            set(),
            False,
        ),
        ("sbw", {"B": triangle(60, 40, 500, 0, SBW)}, "B", [(60, 40)], set(), True),
        ("hsbw", {"B": triangle(60, 500, HSBW)}, "B", [(60, 0)], set(), True),
        # The accent is a seac of its own: what it draws itself is nothing, so the base alone.
        (
            "seac of a seac",
            {
                **base,
                "grave": triangle(30, 500, HSBW),
                "acute": charstring(30, 500, HSBW, 30, 100, 100, A, GRAVE, SEAC),
                "Aacute": charstring(70, 500, HSBW, *composite),
            },
            "Aacute",
            [(20, 0)],
            {("malformed", "glyph")},
            False,
        ),
        # Only the first seac of a glyph: the grave of the second would be at (190, 150).
        (
            "two seacs",
            {
                **base,
                "grave": triangle(30, 500, HSBW),
                "Aacute": charstring(70, 500, HSBW, *composite, 30, 120, 150, A, GRAVE, SEAC),
            },
            "Aacute",
            [(20, 0), (30 + 360, 250)],
            {("malformed", "glyph")},
            False,
        ),
    ]
    failures = []
    for name, glyphs, glyph, places, diagnostics, kernel in cases:
        failures += check(name, glyphs, glyph, places, diagnostics, kernel=kernel)
    for failure in failures:
        print(failure)
    print(f"{len(cases)} Type 1 glyphs: {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
