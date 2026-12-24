# SPDX-License-Identifier: AGPL-3.0-only

"""Check that the raster kernels refuse arrays they would read or write outside of.

The compiled kernels index their arrays without bounds checks, so what they are given must
fit: each checks its arguments once at entry and raises ValueError for what it cannot
honour. The rasterizer never sends such arguments, so nothing but a direct call shows a
check that is missing, and then as memory read or written outside an array.

This calls each kernel with arguments of the wrong shape:

- composite_knockout_group with planes smaller than its destination, and a destination of
  one channel;
- composite_elementary_knockout with rendered pixels whose channels are not side by side
  in memory, which it reads through one pointer a pixel;
- blend_coverage_counts, shading_blend and stroke_segment_samples with pixels of three
  channels and of one;
- fill_glyph_run from a glyph before its run and from one past its end.

Each must raise ValueError and leave every array as it was. Each small array is the corner
of a larger one this process owns, so that a kernel without its check writes where it
shows rather than where it crashes. (box_downsample_blocks's edges are checked in
check_image_downsample.py.)

uv run --all-packages python scripts/check_kernel_arguments.py
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import numpy

from core_pdf_cythonized._coverage import fill_glyph_run
from core_pdf_cythonized._coverage_blend import blend_coverage_counts
from core_pdf_cythonized._knockout import composite_elementary_knockout, composite_knockout_group
from core_pdf_cythonized._shading import shading_blend
from core_pdf_cythonized._stroke_segment import stroke_segment_samples

type Array = numpy.ndarray[Any, Any]

SIDE = 8


def refused(name: str, call: Callable[[], object], arrays: dict[str, Array]) -> list[str]:
    """call must raise ValueError and change none of arrays."""
    before = {key: array.copy() for key, array in arrays.items()}
    try:
        result = call()
    except ValueError:
        failure = None
    except Exception as error:  # noqa: BLE001
        failure = f"{name}: {type(error).__name__}: {error}, not ValueError"
    else:
        failure = f"{name}: not refused, returned {result!r}"
    failures = [] if failure is None else [failure]
    failures += [
        f"{name}: {key} was written to"
        for key, array in arrays.items()
        if not numpy.array_equal(array, before[key])
    ]
    return failures


def knockout_group_planes() -> dict[str, Array]:
    """What composite_knockout_group takes, each SIDE x SIDE: an opaque red element over a
    white backdrop, fully covered, so that every pixel it reaches is written."""
    element = numpy.zeros((SIDE, SIDE, 4), dtype=numpy.uint8)
    element[..., 0] = 200
    element[..., 3] = 255
    return {
        "destination": numpy.zeros((SIDE, SIDE, 4), dtype=numpy.uint8),
        "backdrop": numpy.full((SIDE, SIDE, 4), 255, dtype=numpy.uint8),
        "element": element,
        "group_alpha": numpy.zeros((SIDE, SIDE), dtype=numpy.float32),
        "element_alpha": numpy.full((SIDE, SIDE), 255, dtype=numpy.uint8),
        "shape": numpy.ones((SIDE, SIDE), dtype=numpy.float32),
    }


def check_knockout_group() -> list[str]:
    failures = []
    for small in ("backdrop", "element", "group_alpha", "element_alpha", "shape"):
        planes = knockout_group_planes()
        arguments = dict(planes)
        arguments[small] = planes[small][:1, :1]
        failures += refused(
            f"composite_knockout_group, {small} of one pixel under a destination of {SIDE * SIDE}",
            lambda arguments=arguments: composite_knockout_group(*arguments.values()),
            planes,
        )
    planes = knockout_group_planes()
    arguments = dict(planes)
    arguments["destination"] = planes["destination"][:, :, :1]
    failures += refused(
        "composite_knockout_group, a destination of one channel",
        lambda: composite_knockout_group(*arguments.values()),
        planes,
    )
    planes = knockout_group_planes()
    composite_knockout_group(*planes.values())
    if planes["destination"][SIDE // 2, SIDE // 2].tolist() != [200, 0, 0, 255]:
        failures.append("composite_knockout_group does not paint planes that fit")
    return failures


def check_elementary_knockout() -> list[str]:
    def planes(rendered: Array) -> dict[str, Array]:
        return {
            "destination": numpy.zeros((SIDE, SIDE, 4), dtype=numpy.uint8),
            "backdrop": numpy.zeros((SIDE, SIDE, 4), dtype=numpy.uint8),
            "rendered": rendered,
            "source_alpha": numpy.ones((SIDE, SIDE), dtype=numpy.float32),
            "group_alpha": numpy.zeros((SIDE, SIDE), dtype=numpy.float32),
            "shape": numpy.ones((SIDE, SIDE), dtype=numpy.float32),
        }

    # (200, 100, 50, 255) in every other byte of eight, with other values between them.
    wide = numpy.zeros((SIDE, SIDE, 8), dtype=numpy.uint8)
    wide[..., 0::2] = (200, 100, 50, 255)
    wide[..., 1::2] = (7, 0, 9, 11)
    failures = []
    for name, key in (("rendered", "rendered"), ("a backdrop", "backdrop")):
        given = planes(numpy.ascontiguousarray(wide[:, :, ::2]))
        given[key] = wide[:, :, ::2]
        failures += refused(
            f"composite_elementary_knockout, {name} of every other byte",
            lambda given=given: composite_elementary_knockout(*given.values(), None),
            given,
        )
    given = planes(numpy.ascontiguousarray(wide[:, :, ::2]))
    composite_elementary_knockout(*given.values(), None)
    if given["destination"][0, 0].tolist() != [200, 100, 50, 255]:
        failures.append("composite_elementary_knockout does not paint pixels held side by side")
    return failures


def check_channels() -> list[str]:
    """Kernels that write RGBA, given pixels of fewer channels: the start of a buffer whose
    rest must stay zero."""
    failures = []
    for channels in (3, 1):
        size = SIDE * SIDE * channels

        def buffers(size: int = size, channels: int = channels) -> tuple[Array, Array]:
            base = numpy.zeros(SIDE * SIDE * 4 + 64, dtype=numpy.uint8)
            return base, base[:size].reshape(SIDE, SIDE, channels)

        base, pixels = buffers()
        counts = numpy.full((SIDE, SIDE), 16, dtype=numpy.uint8)
        failures += refused(
            f"blend_coverage_counts, pixels of {channels} channels",
            lambda pixels=pixels, counts=counts: blend_coverage_counts(
                pixels, counts, 0, 0, None, 255, 255, 255, 255, None, None, False, 1.0
            ),
            {"pixels": base},
        )
        base, pixels = buffers()
        painted = numpy.ones((SIDE, SIDE), dtype=numpy.uint8)
        index = numpy.zeros(SIDE * SIDE, dtype=numpy.int64)
        colors = numpy.array([[255, 255, 255, 255]], dtype=numpy.int32)
        failures += refused(
            f"shading_blend, pixels of {channels} channels",
            lambda pixels=pixels, painted=painted, index=index, colors=colors: shading_blend(
                pixels, 0, 0, painted, index, colors, 0, True, None, None, 1.0, False
            ),
            {"pixels": base},
        )
        base, pixels = buffers()
        failures += refused(
            f"stroke_segment_samples, pixels of {channels} channels",
            lambda pixels=pixels: stroke_segment_samples(
                pixels,
                0,
                0,
                0,
                0,
                SIDE,
                SIDE,
                0.0,
                float(SIDE),
                1.0,
                0.0,
                SIDE / 2,
                float(SIDE),
                0.0,
                float(SIDE * SIDE),
                float(SIDE * SIDE),
                0.0,
                255,
                255,
                255,
                255,
            ),
            {"pixels": base},
        )
    return failures


def check_glyph_run() -> list[str]:
    # One glyph's four values, of which only the count is read before start is checked.
    glyphs: list[Any] = [None, (0.0, 0.0, 10.0, 10.0), None, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)]
    pixels = numpy.zeros((20, 20, 4), dtype=numpy.uint8)

    def run(start: int) -> object:
        return fill_glyph_run(
            glyphs,
            start,
            0.0,
            20.0,
            1.0,
            20,
            20,
            None,
            (0, 0, 0, 255),
            1.0,
            pixels,
            None,
            None,
            False,
            None,
            0,
            pixels,
            None,
            None,
            None,
        )

    failures = []
    for start in (-1, -2, 2, 5, -1_000_000, -(10**11)):
        failures += refused(
            f"fill_glyph_run from glyph {start} of a run of one",
            lambda start=start: run(start),
            {"pixels": pixels},
        )
    if run(1) != (1, None):
        failures.append(f"fill_glyph_run from the end of its run gives {run(1)!r}")
    return failures


def main() -> int:
    checks = (check_knockout_group, check_elementary_knockout, check_channels, check_glyph_run)
    failures = [failure for check in checks for failure in check()]
    for failure in failures:
        print(failure)
    print(f"kernel arguments: {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
