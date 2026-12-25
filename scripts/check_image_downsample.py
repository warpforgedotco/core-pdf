# SPDX-License-Identifier: AGPL-3.0-only

"""Check the box downsampling of images against block means worked out with numpy.

An image drawn smaller than its samples is reduced first: each device pixel takes the mean
of the block of samples that falls on it (raster_support.box_downsample, by the compiled
box_downsample_blocks). The kernel has three routes to a block's sum, chosen by the grid's
layout, its channels and how wide its blocks are, and each must give the floor of the
block's mean whatever the block's size: 16 843 010 samples of 255 sum to more than 32 bits
hold, and an image may have 2**31 samples (Limits.max_image_samples), all of which fall in
one block when it is drawn into one pixel.

This reduces random grids of 1 to 4 channels, packed and not, to targets that take each
route, and grids of 255 and random grids of more than 2**32 / 255 samples a block, of more
rows and of more columns than that, and of exactly as many as fit and a column more, and
compares each with the sums numpy makes in 64 bits. It draws a 4200 x 4200 white image
into one pixel of a black page, which must be white. And it gives the kernel block edges
it cannot honour, out of order, before the grid and past it, which it must refuse, and a
block of no rows or columns, which is zero and reads nothing.

uv run --all-packages python scripts/check_image_downsample.py
"""

from __future__ import annotations

import sys
import zlib
from typing import Any

import numpy

from core_pdf import PdfDocument
from core_pdf_cythonized._downsample import box_downsample_blocks

type Bytes = numpy.ndarray[Any, numpy.dtype[numpy.uint8]]
type Edges = numpy.ndarray[Any, numpy.dtype[numpy.int64]]

# The most samples of 255 whose sum 32 bits hold.
FITS = (2**32 - 1) // 255


def edges(source: int, target: int) -> Edges:
    """The block edges box_downsample gives the kernel."""
    return (numpy.arange(target + 1, dtype=numpy.int64) * source) // target


def means(grid: Bytes, rows: Edges, columns: Edges) -> Bytes:
    """The floor of each block's mean, summed in 64 bits; an empty block's is 0."""
    out = numpy.zeros((len(rows) - 1, len(columns) - 1, grid.shape[2]), dtype=numpy.uint8)
    for r in range(len(rows) - 1):
        for c in range(len(columns) - 1):
            block = grid[rows[r] : rows[r + 1], columns[c] : columns[c + 1]]
            count = block.shape[0] * block.shape[1]
            if count:
                out[r, c] = block.sum(axis=(0, 1), dtype=numpy.uint64) // count
    return out


def differs(name: str, grid: Bytes, rows: Edges, columns: Edges) -> list[str]:
    got = box_downsample_blocks(grid, rows, columns)
    wanted = means(grid, rows, columns)
    if numpy.array_equal(got, wanted):
        return []
    r, c, k = (int(index[0]) for index in numpy.nonzero(got != wanted))
    return [f"{name}: block ({r}, {c}) channel {k} is {got[r, c, k]}, its mean {wanted[r, c, k]}"]


def check_routes() -> tuple[int, list[str]]:
    """Small grids by each route: rows first, block by block, and sample by sample."""
    random = numpy.random.default_rng(7)
    failures = []
    count = 0
    targets = ((5, 7), (1, 1), (37, 1), (1, 53), (36, 52), (3, 2))
    for channels in (1, 2, 3, 4):
        grid = random.integers(0, 256, (37, 53, channels), dtype=numpy.uint8)
        wide = random.integers(0, 256, (37, 106, 2 * channels), dtype=numpy.uint8)
        layouts = {
            "packed": grid,
            "every other column": wide[:, ::2, :channels],
            "columns reversed": grid[:, ::-1],
            "channels reversed": grid[:, :, ::-1],
        }
        for (layout, view), (height, width) in ((a, b) for a in layouts.items() for b in targets):
            count += 1
            name = f"{channels} channels, {layout}, to {height} x {width}"
            failures += differs(name, view, edges(37, height), edges(53, width))
    return count, failures


def check_large() -> tuple[int, list[str]]:
    """Blocks, rows and columns of more samples than a 32-bit sum of them holds."""
    random = numpy.random.default_rng(11)
    one = numpy.array([0, 1], dtype=numpy.int64)
    cases: dict[str, tuple[Bytes, Edges, Edges]] = {}
    white = numpy.full((4200, 4200, 1), 255, dtype=numpy.uint8)
    cases["4200 x 4200 of 255 to one pixel"] = (white, edges(4200, 1), edges(4200, 1))
    cases["4200 x 4200 of 255, columns reversed"] = (white[:, ::-1], edges(4200, 1), edges(4200, 1))
    colour = numpy.full((4200, 4200, 3), 255, dtype=numpy.uint8)
    cases["4200 x 4200 x 3 of 255 to one pixel"] = (colour, edges(4200, 1), edges(4200, 1))
    cases["4200 x 4200 x 3 of 255 to 1 x 400"] = (colour, edges(4200, 1), edges(4200, 400))
    bright = random.integers(200, 256, (5000, 5000, 1), dtype=numpy.uint8)
    cases["5000 x 5000 of 200 to 255 to one pixel"] = (bright, edges(5000, 1), edges(5000, 1))
    cases["5000 x 5000 of 200 to 255 to 2 x 1"] = (bright, edges(5000, 2), edges(5000, 1))
    cases["300 x 60000 of 255 to one pixel"] = (
        numpy.full((300, 60000, 1), 255, dtype=numpy.uint8),
        edges(300, 1),
        edges(60000, 1),
    )
    tall = numpy.full((FITS + 1, 1, 1), 255, dtype=numpy.uint8)
    cases[f"{FITS + 1} rows of 255 to one pixel"] = (tall, edges(FITS + 1, 1), one)
    cases[f"{FITS + 1} columns of 255 to one pixel"] = (
        tall.reshape(1, FITS + 1, 1),
        one,
        edges(FITS + 1, 1),
    )
    # FITS is 65537 x 257: the largest block the rows are summed first for, whose sum is
    # the largest 32 bits hold, and one of a column more, which goes block by block.
    most = numpy.full((65537, 258, 1), 255, dtype=numpy.uint8)
    cases["65537 x 257 of 255 to one pixel"] = (most[:, :257], edges(65537, 1), edges(257, 1))
    cases["65537 x 258 of 255 to one pixel"] = (most, edges(65537, 1), edges(258, 1))
    cases["65537 x 258 of 255 to 1 x 2"] = (most, edges(65537, 1), edges(258, 2))
    failures = []
    for name, (grid, rows, columns) in cases.items():
        failures += differs(name, grid, rows, columns)
    return len(cases), failures


def stream(dictionary: bytes, data: bytes) -> bytes:
    return b"<<%b/Length %d>>\nstream\n%b\nendstream" % (dictionary, len(data), data)


def check_drawn() -> list[str]:
    """A white image of more samples than a 32-bit sum holds, drawn into one pixel."""
    side = 4200
    image = stream(
        b"/Type/XObject/Subtype/Image/Width %d/Height %d/BitsPerComponent 8"
        b"/ColorSpace/DeviceGray/Filter/FlateDecode" % (side, side),
        zlib.compress(b"\xff" * (side * side), 1),
    )
    bodies = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 20 20]/Contents 4 0 R"
        b"/Resources<</XObject<</X 5 0 R>>>>>>",
        stream(b"", b"0 g 0 0 20 20 re f q 1 0 0 1 10 10 cm /X Do Q"),
        image,
    ]
    data = b"%PDF-1.7\n"
    offsets = []
    for number, body in enumerate(bodies, 1):
        offsets.append(len(data))
        data += b"%d 0 obj\n%b\nendobj\n" % (number, body)
    table = b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    data = (
        data
        + b"xref\n0 %d\n0000000000 65535 f \n%b" % (len(bodies) + 1, table)
        + b"trailer\n<</Root 1 0 R/Size %d>>\nstartxref\n%d\n%%%%EOF\n"
        % (len(bodies) + 1, len(data))
    )
    with PdfDocument.open(data) as opened:
        raster = opened.pages[0].render().rasterize()
        pixels = numpy.frombuffer(bytes(raster.pixels), dtype=numpy.uint8)
        notes = len(opened.diagnostics)
    pixels = pixels.reshape(raster.height, raster.width, -1)
    drawn = tuple(int(value) for value in pixels[9, 10, :3])
    beside = tuple(int(value) for value in pixels[9, 9, :3])
    failures = []
    if drawn != (255, 255, 255):
        failures.append(f"a {side} x {side} white image drawn into one pixel is {drawn}")
    if beside != (0, 0, 0):
        failures.append(f"the pixel beside the image is {beside}")
    if notes:
        failures.append(f"drawing the image made {notes} diagnostics")
    return failures


def check_edges() -> tuple[int, list[str]]:
    """Edges the kernel cannot honour, and blocks that hold nothing."""
    # The grid is rows 1 to 4 of a larger one, so that a read before or past it would land
    # in memory this process owns, and show.
    whole = numpy.zeros((6, 4, 1), dtype=numpy.uint8)
    whole[0] = 90
    whole[1:5] = 10
    whole[5] = 50
    grid = whole[1:5]
    full = numpy.array([0, 4], dtype=numpy.int64)
    refused = {
        "row edges out of order": (numpy.array([2, 0], dtype=numpy.int64), full),
        "column edges out of order": (full, numpy.array([0, 3, 1, 4], dtype=numpy.int64)),
        "a row edge before the grid": (numpy.array([-1, 4], dtype=numpy.int64), full),
        "a column edge before the grid": (full, numpy.array([-1, 4], dtype=numpy.int64)),
        "a row edge past the grid": (numpy.array([0, 5], dtype=numpy.int64), full),
        "a column edge past the grid": (full, numpy.array([0, 5], dtype=numpy.int64)),
        "no row block": (numpy.array([0], dtype=numpy.int64), full),
    }
    failures = []
    for name, (rows, columns) in refused.items():
        try:
            got = box_downsample_blocks(grid, rows, columns)
        except ValueError:
            continue
        failures.append(f"{name}: not refused, gave {got.reshape(-1).tolist()}")
    empty = {
        "a last row block of no rows": (numpy.array([0, 4, 4], dtype=numpy.int64), full, [10, 0]),
        "a first row block of no rows": (numpy.array([0, 0, 4], dtype=numpy.int64), full, [0, 10]),
        "a column block of no columns": (
            full,
            numpy.array([0, 2, 2, 4], dtype=numpy.int64),
            [10, 0, 10],
        ),
    }
    for name, (rows, columns, wanted) in empty.items():
        for layout, view in (("packed", grid), ("columns reversed", grid[:, ::-1])):
            got = box_downsample_blocks(view, rows, columns).reshape(-1).tolist()
            if got != wanted:
                failures.append(f"{name}, {layout}: {got}, {wanted} wanted")
    return len(refused) + 2 * len(empty), failures


def main() -> int:
    routes, failures = check_routes()
    large, more = check_large()
    failures += more
    failures += check_drawn()
    bounds, more = check_edges()
    failures += more
    for failure in failures:
        print(failure)
    print(f"image downsampling: {routes + large + 1 + bounds} cases, {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
