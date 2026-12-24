# SPDX-License-Identifier: AGPL-3.0-only

"""Check that a path is the subpaths its operators build.

After h the current point is the first point of the subpath it closed, and re leaves it at
the rectangle's first corner: an l, c, v or y that follows without an m begins a new subpath
from there (ISO 32000-2 8.5.2.1). Each case here paints such a path, stroked, filled and as
a clip, and the same path with the m written out: the two must be the same pixels, and
more of them than the closed subpath alone. The flattening kernel and CapturedPath, which
builds the same subpaths in Python, must give the same spans.

uv run --all-packages python scripts/check_path_construction.py
"""

from __future__ import annotations

import sys
from array import array
from math import hypot
from typing import Any

import numpy

from core_pdf import PdfDocument
from core_pdf.impl.capture.records import CapturedPath
from core_pdf_cythonized._paths import flatten_path_commands

type Alpha = numpy.ndarray[Any, numpy.dtype[numpy.int64]]

RESOURCES = b""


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


def main() -> int:
    failures = check_continued() + check_spans()
    for failure in failures:
        print(failure)
    cases = len(CONTINUED) + 3
    print(f"path construction: {cases} cases, {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
