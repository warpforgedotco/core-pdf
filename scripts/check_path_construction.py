# SPDX-License-Identifier: AGPL-3.0-only

"""Check that a path is the subpaths its operators build, down to the ones of no size.

After h the current point is the first point of the subpath it closed, and re leaves it at
the rectangle's first corner: an l, c, v or y that follows without an m begins a new subpath
from there (ISO 32000-2 8.5.2.1). Each case here paints such a path, stroked, filled and as
a clip, and the same path with the m written out: the two must be the same pixels, and
more of them than the closed subpath alone. The flattening kernel and CapturedPath, which
builds the same subpaths in Python, must give the same spans.

A segment too short to have a direction is passed over when a stroke's joins and caps are
worked out, as one of no length is, and a subpath of nothing but such segments is a
subpath of one point: a dot with round caps, nothing with the others (8.5.3.2). The
coordinates of a content stream can be as small as a real can hold, so a segment's squared
length can be zero while its length is not. Each case strokes a path with such a segment,
at its start, at its end, closing it and alone, with every cap and join, opaque, at a
constant alpha, in Multiply, under a triangular clip, under a skewing CTM, with a shading
pattern and as a hairline: none may raise, and each must paint the pixels the path without
the segment paints. A subpath that is all such segments must paint the pixels a subpath of
one point does, to within DOT_SLACK of their alpha: core has more than one route to a dot,
and they antialias its edge a little differently.

A clip path encloses what a fill of it would paint (8.5.4), so one of lone points, or one
that goes out and back along a line, leaves nothing to paint in, until a Q restores the
clip before it. W with no current path at all changes nothing, as in Ghostscript and
poppler (MuPDF clips everything there too). Text shown under an empty clip is not
extracted.

uv run --all-packages python scripts/check_path_construction.py
"""

from __future__ import annotations

import itertools
import sys
from array import array
from math import hypot
from typing import Any

import numpy

from core_pdf import PdfDocument
from core_pdf.impl.capture.records import CapturedPath
from core_pdf_cythonized._paths import flatten_path_commands

type Alpha = numpy.ndarray[Any, numpy.dtype[numpy.int64]]

RESOURCES = (
    b"/ExtGState<</Half<</CA 0.5/ca 0.5>>/Multiply<</BM/Multiply/CA 0.7/ca 0.7>>>>"
    b"/Pattern<</Axial<</PatternType 2/Shading<</ShadingType 2/ColorSpace/DeviceRGB"
    b"/Coords[0 0 100 100]/Function<</FunctionType 2/Domain[0 1]/C0[1 0 0]/C1[0 0 1]/N 1>>>>>>>>"
    b"/Font<</F1<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>>>"
)


def document(content: bytes, box: bytes = b"0 0 100 100") -> bytes:
    """A page whose MediaBox is box, drawing content."""
    bodies = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[%b]/Contents 4 0 R/Resources<<%b>>>>"
        % (box, RESOURCES),
        b"<</Length %d>>\nstream\n%b\nendstream" % (len(content), content),
    ]
    data = b"%PDF-1.7\n"
    offsets = []
    for number, body in enumerate(bodies, 1):
        offsets.append(len(data))
        data += b"%d 0 obj\n%b\nendobj\n" % (number, body)
    table = b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return (
        data
        + b"xref\n0 %d\n0000000000 65535 f \n%b" % (len(bodies) + 1, table)
        + b"trailer\n<</Root 1 0 R/Size %d>>\nstartxref\n%d\n%%%%EOF\n"
        % (len(bodies) + 1, len(data))
    )


def page_alpha(content: bytes, box: bytes = b"0 0 100 100") -> tuple[bytes, Alpha]:
    """The page's pixels, and their alpha: 0 where nothing was painted."""
    with PdfDocument.open(document(content, box)) as opened:
        raster = opened.pages[0].render().rasterize()
        pixels = bytes(raster.pixels)
    planes = numpy.frombuffer(pixels, dtype=numpy.uint8).reshape(raster.height, raster.width, -1)
    return pixels, planes[:, :, 3].astype(numpy.int64)


def rendered(content: bytes, box: bytes = b"0 0 100 100") -> tuple[bytes, int]:
    """The page's pixels, and how many of them something was painted on."""
    pixels, alpha = page_alpha(content, box)
    return pixels, int(numpy.count_nonzero(alpha))


TRIANGLE = b"10 10 m 50 10 l 50 50 l h "
SQUARE = b"10 10 30 30 re "
# Each: what paints before the path, the closed subpath, what follows it with no m, the
# point an m would name there, and the painting operator.
CONTINUED: dict[str, tuple[bytes, bytes, bytes, bytes, bytes]] = {
    "a line after h, stroked": (b"0 0 1 RG 4 w ", TRIANGLE, b"90 90 l ", b"10 10", b"S"),
    "a line after re, stroked": (b"0 0 1 RG 4 w ", SQUARE, b"90 90 l ", b"10 10", b"S"),
    "lines after h, filled": (b"1 0 0 rg ", TRIANGLE, b"90 10 l 90 90 l ", b"10 10", b"f"),
    "lines after re, filled even-odd": (
        b"1 0 0 rg ",
        b"10 10 60 60 re ",
        b"90 2 l 40 2 l ",
        b"10 10",
        b"f*",
    ),
    "a curve after h, stroked": (
        b"0 0 1 RG 4 w ",
        TRIANGLE,
        b"10 90 90 90 90 10 c ",
        b"10 10",
        b"S",
    ),
    "a v curve after re, stroked": (b"0 0 1 RG 4 w ", SQUARE, b"90 10 90 90 v ", b"10 10", b"S"),
    "a y curve after h, stroked": (b"0 0 1 RG 4 w ", TRIANGLE, b"10 90 90 90 y ", b"10 10", b"S"),
    "a line after h, dashed": (b"0 0 1 RG 3 w [6 4] 0 d ", TRIANGLE, b"90 90 l ", b"10 10", b"S"),
    "a line after h, closed and stroked": (
        b"0 0 1 RG 4 w 1 j ",
        TRIANGLE,
        b"90 90 l 10 90 l ",
        b"10 10",
        b"s",
    ),
    "lines after h, twice over": (
        b"0 0 1 RG 2 w ",
        TRIANGLE,
        b"90 30 l 90 60 l h 30 90 l ",
        b"10 10",
        b"S",
    ),
    "a line after re under a CTM": (
        b"0 0 1 RG 2 w 1.5 0.5 -0.5 1.5 20 0 cm ",
        b"10 10 20 20 re ",
        b"50 40 l ",
        b"10 10",
        b"S",
    ),
    "lines after re, as a clip": (
        b"0 g ",
        SQUARE,
        b"90 10 l 90 90 l ",
        b"10 10",
        b"W n 0 0 100 100 re f",
    ),
}


def check_continued() -> list[str]:
    failures = []
    for name, (before, closed, more, start, paint) in CONTINUED.items():
        if name == "lines after h, twice over":
            # The second h closes the subpath the first l began, at the first one's start.
            written = before + closed + b"10 10 m 90 30 l 90 60 l h 10 10 m 30 90 l " + paint
        else:
            written = before + closed + start + b" m " + more + paint
        implicit, painted = rendered(before + closed + more + paint)
        explicit, _ = rendered(written)
        _, alone = rendered(before + closed + paint)
        if implicit != explicit:
            failures.append(f"{name}: not the pixels of the path with its m written out")
        if paint.startswith(b"W"):
            if painted <= alone:
                failures.append(f"{name}: the clip lets through {painted} pixels, {alone} alone")
        elif painted <= alone:
            failures.append(f"{name}: {painted} pixels painted, {alone} by the closed subpath")
    return failures


def check_spans() -> list[str]:
    """The subpaths the kernel and CapturedPath build of a segment after a closed one."""
    failures = []
    coords = array("d", [10, 10, 50, 10, 50, 50, 90, 90])
    xs, ys, spans, _, _ = flatten_path_commands(b"mllhl", coords, None, hypot, None, 0.0)
    points = list(zip(xs.tolist(), ys.tolist(), strict=True))
    if spans != [(0, 3, True), (3, 5, False)] or points[3:] != [(10.0, 10.0), (90.0, 90.0)]:
        failures.append(f"m l l h l flattens to {points} in {spans}")
    coords = array("d", [10, 10, 30, 30, 90, 90])
    xs, ys, spans, _, _ = flatten_path_commands(b"rl", coords, None, hypot, None, 0.0)
    points = list(zip(xs.tolist(), ys.tolist(), strict=True))
    if spans != [(0, 4, True), (4, 6, False)] or points[4:] != [(10.0, 10.0), (90.0, 90.0)]:
        failures.append(f"re l flattens to {points} in {spans}")
    path = CapturedPath()
    path.move_to(10.0, 10.0)
    path.line_to(50.0, 10.0)
    path.line_to(50.0, 50.0)
    path.close()
    path.line_to(90.0, 90.0)
    built = [(subpath.points, subpath.closed) for subpath in path.subpaths]
    wanted = [
        ([(10.0, 10.0), (50.0, 10.0), (50.0, 50.0)], True),
        ([(10.0, 10.0), (90.0, 90.0)], False),
    ]
    if built != wanted:
        failures.append(f"CapturedPath builds {built} of a line after a closed subpath")
    return failures


# A length whose square is no number above zero, written as a content stream writes it.
TINY = b"0." + b"0" * 200 + b"1"
# Each: a path with such a segment, and the path it must paint as. The last four are all
# such segments, and paint as a subpath of one point.
SHORT: dict[str, tuple[bytes, bytes]] = {
    "at the start, along an axis": (b"0 0 m %b 0 l 50 50 l" % TINY, b"0 0 m 50 50 l"),
    "at the start": (b"0 0 m %b %b l 50 50 l" % (TINY, TINY), b"0 0 m 50 50 l"),
    "at the end": (b"50 50 m %b %b l 0 0 l" % (TINY, TINY), b"50 50 m 0 0 l"),
    "between two segments": (
        b"-20 40 m 0 0 l %b %b l 50 50 l" % (TINY, TINY),
        b"-20 40 m 0 0 l 50 50 l",
    ),
    "closing the subpath": (
        b"0 0 m 50 0 l 50 50 l %b %b l h" % (TINY, TINY),
        b"0 0 m 50 0 l 50 50 l h",
    ),
    "closing the subpath, along an axis": (
        b"0 0 m 50 0 l 50 50 l 0 %b l h" % TINY,
        b"0 0 m 50 0 l 50 50 l h",
    ),
    "alone": (b"0 0 m %b %b l" % (TINY, TINY), b"0 0 m 0 0 l"),
    "alone, along an axis": (b"0 0 m %b 0 l" % TINY, b"0 0 m 0 0 l"),
    "alone, closed": (b"0 0 m %b %b l h" % (TINY, TINY), b"0 0 m 0 0 l h"),
    "a triangle of them": (b"0 0 m %b 0 l 0 %b l h" % (TINY, TINY), b"0 0 m 0 0 l 0 0 l h"),
}
DOTS = 4
# How far the alpha two routes give a dot may be apart, as a share of the dot's.
DOT_SLACK = 0.1
STATES = {
    "opaque": b"",
    "at alpha 0.5": b"/Half gs ",
    "in Multiply": b"/Multiply gs ",
    "under a triangular clip": b"-30 -30 m 70 -30 l -30 70 l h W n ",
    "under a skewing CTM": b"1 0 0.5 2 0 0 cm ",
    "with a shading pattern": b"/Pattern CS /Axial SCN ",
    "a hairline": b"0 w ",
}
SHORT_BOX = b"-30 -30 70 70"


def check_short() -> tuple[int, list[str]]:
    failures = []
    count = 0
    dots = list(SHORT)[-DOTS:]
    cases = itertools.product(SHORT.items(), STATES.items(), range(3), range(3))
    for (place, (short, plain)), (state, setup), cap, join in cases:
        count += 1
        name = f"a segment too short to square {place}, {state}, cap {cap}, join {join}"
        start = b"0 0 1 RG 4 w %d J %d j " % (cap, join) + setup
        wanted, wanted_alpha = page_alpha(start + plain + b" S", SHORT_BOX)
        try:
            pixels, alpha = page_alpha(start + short + b" S", SHORT_BOX)
        except Exception as error:  # noqa: BLE001
            failures.append(f"{name}: {type(error).__name__}: {error}")
            continue
        if place not in dots:
            if pixels != wanted:
                failures.append(f"{name}: not the pixels of the path without it")
        elif not numpy.array_equal(alpha > 0, wanted_alpha > 0):
            failures.append(f"{name}: not the pixels of a subpath of one point")
        elif abs(int(alpha.sum()) - int(wanted_alpha.sum())) > DOT_SLACK * int(wanted_alpha.sum()):
            failures.append(f"{name}: alpha {alpha.sum()}, {wanted_alpha.sum()} for one point")
    return count, failures


EVERYTHING = b" 0 g 0 0 100 100 re f"
# Each clip, and how many of the page's 10000 pixels a fill of the page paints under it.
CLIPS: dict[str, tuple[bytes, int]] = {
    "a lone point": (b"5 5 m W n" + EVERYTHING, 0),
    "a lone point, closed": (b"5 5 m h W n" + EVERYTHING, 0),
    "a lone point, even-odd": (b"5 5 m W* n" + EVERYTHING, 0),
    "two lone points": (b"5 5 m 90 90 m W n" + EVERYTHING, 0),
    "a lone point, then a stroke": (b"5 5 m W n 4 w 10 10 m 90 90 l S", 0),
    "a lone point, then a rectangle": (b"5 5 m W n 20 20 30 30 re W n" + EVERYTHING, 0),
    "a line out and back": (b"5 5 m 95 95 l W n" + EVERYTHING, 0),
    "a line out and back, closed": (b"5 5 m 95 95 l h W n" + EVERYTHING, 0),
    "a line off the pixels' centres": (b"5.3 5 m 94.1 95 l W n" + EVERYTHING, 0),
    "a rectangle of no width": (b"5 5 0 30 re W n" + EVERYTHING, 0),
    "a lone point between q and Q": (b"q 5 5 m W n Q" + EVERYTHING, 10000),
    "W with no path": (b"W n" + EVERYTHING, 10000),
    "a rectangle": (b"10 10 20 20 re W n" + EVERYTHING, 400),
    "a lone point and a rectangle": (b"5 5 m 10 10 20 20 re W n" + EVERYTHING, 400),
    "a line out and back and a rectangle": (b"5 5 m 30 30 l 10 10 20 20 re W n" + EVERYTHING, 400),
}
SHOWN = b" BT /F1 12 Tf 20 50 Td (Hello) Tj ET"
# Each clip, and the text extracted of what is shown after it.
CLIPPED_TEXT = {
    "no clip": (b"", "Hello"),
    "a lone point": (b"5 5 m W n", ""),
    "two lone points": (b"5 5 m 90 90 m W n", ""),
    "a lone point between q and Q": (b"q 5 5 m W n Q", "Hello"),
    "W with no path": (b"W n", "Hello"),
}


def check_clips() -> list[str]:
    failures = []
    for name, (content, wanted) in CLIPS.items():
        _, painted = rendered(content)
        if painted != wanted:
            failures.append(f"clip of {name}: {painted} pixels painted, {wanted} wanted")
    for name, (clip, wanted) in CLIPPED_TEXT.items():
        with PdfDocument.open(document(clip + SHOWN)) as opened:
            text = "".join(run.text for run in opened.pages[0].chars)
        if text != wanted:
            failures.append(f"text after a clip of {name}: {text!r} extracted, {wanted!r} wanted")
    return failures


def main() -> int:
    strokes, short = check_short()
    failures = check_continued() + check_spans() + short + check_clips()
    for failure in failures:
        print(failure)
    cases = len(CONTINUED) + 3 + strokes + len(CLIPS) + len(CLIPPED_TEXT)
    print(f"path construction: {cases} cases, {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
