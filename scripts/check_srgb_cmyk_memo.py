# SPDX-License-Identifier: AGPL-3.0-only

"""Check that converting sRGB to CMYK through the memo gives the bytes converting afresh does.

Converting an sRGB colour to a CMYK group's colour builds a littlecms transform, which costs
milliseconds; device_profiles.srgb_colors_to_cmyk, which converts the colours painted one
by one, keeps the colours it converted in SRGB_CMYK_MEMO, per destination profile (by its
SHA-256), intent and flags, and a shading in a CMYK group converts its colours together
(raster_shading.device_palette, and where it gives none, raster_spaces.shading_space_colors).
Neither may change a byte. Five parts:

- Conversions: random sRGB colours, the corners of the cube, and the bytes color_rgba gives
  components of 0, 1 and out of range (NaN and infinity have none), converted through
  srgb_colors_to_cmyk and through srgb_bytes_to_cmyk, which converts afresh, through several
  CMYK profiles (the built-in DeviceCMYK one, two built here that differ only in their
  numbers, an equal copy of one in another bytes object, one littlecms cannot convert to, an
  RGB profile and malformed bytes, which the built-in one stands in for), every intent, and
  black point compensation by default, on and off; one colour, a few with repeats, more than
  SRGB_CMYK_MEMO_BATCH, each twice and interleaved, so that the second pass takes them from
  the memo.
- Mutations: the same conversions with srgb_cmyk_memo_key dropping each of its fields, each
  of which must make some conversion differ: the check would see a key that lets two
  profiles, intents or flags share colours.
- Pages: shadings in DeviceCMYK, ICCBased CMYK and DeviceGray page groups -- RGB ones with
  more distinct colours than the target's cache holds (shrunk here to SMALL_CACHE, so that
  a shading converts several batches and the cache empties between them), and a DeviceCMYK
  one -- rendered as they are and with each colour converted alone, without the memo, the
  way srgb_cmyk converted every colour before: the same pixels.
- Failures: the RGB shading pages again, with one of the shading's colours made to raise,
  once in its sRGB conversion (which fails the whole batch it is in) and once in
  shading_space_color, which takes the colours to the space where device_palette gives
  none: the pixels the target holds when the shading stops there, and the error it
  stops on, must be those of converting each colour alone, which paints the colours
  before it.

- Distinct colours: device_profiles.distinct_srgb, which both conversions find their
  colours with, sorts the rows of a small image and marks those of a large one in a set of
  every colour (the kernel distinct_srgb_rows): around DISTINCT_KERNEL_ROWS rows, of one
  colour, of a few, of random ones, of black and white alone, of colours a word of the
  set apart and of colours beside an alpha channel (rows that are not packed), the
  colours, their order and each row's index must be numpy.unique's, both as uint32.

uv run --all-packages python scripts/check_srgb_cmyk_memo.py
"""

from __future__ import annotations

import itertools
import math
import sys
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core_pdf import PdfDocument  # noqa: E402
from core_pdf.impl.graphics import device_profiles  # noqa: E402
from core_pdf.impl.graphics.device_profiles import (  # noqa: E402
    SRGB_CMYK_MEMO,
    SRGB_CMYK_MEMO_BATCH,
    srgb_bytes_to_cmyk,
    srgb_colors_to_cmyk,
)
from core_pdf.impl.render import raster_shading, raster_spaces  # noqa: E402
from core_pdf.impl.render.blend import convert_color_rgba  # noqa: E402
from core_pdf.impl.render.target import RasterTarget  # noqa: E402
from core_pdf.impl.spec.s_08_graphics.color_rendering import ColorRendering  # noqa: E402
from scripts.check_group_profiles import (  # noqa: E402
    flat_cmyk_profile,
    naive_cmyk_profile,
    rgb_profile,
    swop_profile,
)
from scripts.check_patterns import document, stream  # noqa: E402

RENDERINGS = [
    ColorRendering(intent, compensation)
    for intent in ("RelativeColorimetric", "AbsoluteColorimetric", "Perceptual", "Saturation")
    for compensation in ("Default", "ON", "OFF")
]
# The target's cache of converted colours while the pages render, and the shading colours
# converted at a time, small so that a page of a few hundred colours overflows both.
SMALL_CACHE = 128
SMALL_PREFETCH = 32
EDGES = (0.0, 1.0, -0.5, 1.5, math.nan, math.inf, -math.inf, 0.5)

type Convert = Callable[..., numpy.ndarray]


def profiles() -> list[tuple[str, bytes | None]]:
    swop = swop_profile()
    return [
        ("built-in DeviceCMYK", None),
        ("naive CMYK, strength 0.8", naive_cmyk_profile(0.8)),
        ("naive CMYK, strength 0.6", naive_cmyk_profile(0.6)),
        ("SWOP, its own bytes object", bytes(bytearray(swop))),
        ("CMYK without B2A0", flat_cmyk_profile()),
        ("RGB profile", rgb_profile(1.8)),
        ("malformed", b"not a profile"),
    ]


def edge_colors() -> numpy.ndarray:
    """The cube's corners, and the sRGB bytes of RGB colours of edge components."""
    corners = list(itertools.product((0, 255), repeat=3))
    painted = []
    for components in itertools.product(EDGES, repeat=3):
        try:
            painted.append(convert_color_rgba(components, 1.0)[:3])
        except ValueError, OverflowError:
            continue  # NaN and infinity have no sRGB bytes, so never reach the conversion
    return numpy.array(corners + painted, dtype=numpy.uint8)


def batches(random: numpy.random.Generator) -> list[numpy.ndarray]:
    """The colours of each conversion: one, a few with repeats, the edges, and more distinct
    colours than the memo takes at a time."""
    single = random.integers(0, 256, (1, 3), dtype=numpy.uint8)
    few = random.integers(0, 256, (9, 3), dtype=numpy.uint8)
    few = numpy.concatenate((few, few[::2], few[:1]))
    many = random.integers(0, 256, (SRGB_CMYK_MEMO_BATCH * 2, 3), dtype=numpy.uint8)
    return [single, few, edge_colors(), many, few[3:5], edge_colors()[::3]]


def conversions(
    seed: int, *, few: bool = False
) -> Iterator[tuple[str, numpy.ndarray, numpy.ndarray]]:
    """(label, through the memo, afresh) for every profile, rendering and batch, the whole
    run twice, interleaving the keys; with few, only the first two batches, the first three
    profiles and renderings that differ in their intent alone and in their flags alone."""
    random = numpy.random.default_rng(seed)
    colour_batches = batches(random)
    named_profiles = profiles()
    renderings = RENDERINGS
    if few:
        colour_batches = colour_batches[:2]
        named_profiles = named_profiles[:3]
        renderings = [RENDERINGS[0], RENDERINGS[2], RENDERINGS[6]]
    cases = [
        (name, profile, rendering, colors)
        for colors in colour_batches
        for name, profile in named_profiles
        for rendering in renderings
    ]
    expected = [
        srgb_bytes_to_cmyk(colors, profile, rendering=rendering)
        for name, profile, rendering, colors in cases
    ]
    for round_number in range(2):
        for (name, profile, rendering, colors), fresh in zip(cases, expected, strict=True):
            label = (
                f"round {round_number}, {name}, {rendering.intent}/"
                f"{rendering.black_point_compensation}, {len(colors)} colours"
            )
            yield label, srgb_colors_to_cmyk(colors, profile, rendering=rendering), fresh


def compare_conversions(seed: int, *, few: bool = False) -> list[str]:
    SRGB_CMYK_MEMO.clear()
    failures = []
    for label, found, expected in conversions(seed, few=few):
        if found.shape != expected.shape:
            failures.append(f"{label}: shape {found.shape}, afresh {expected.shape}")
        elif not numpy.array_equal(found, expected):
            differ = int((found != expected).any(axis=1).sum())
            failures.append(f"{label}: {differ} colours differ")
    return failures


def check_mutations() -> list[str]:
    """Each field srgb_cmyk_memo_key drops must make compare_conversions fail."""
    original = device_profiles.srgb_cmyk_memo_key
    mutants: dict[str, Callable[[bytes | None, int, int], tuple[object, ...]]] = {
        "destination profile": lambda destination, intent, flags: (None, intent, flags),
        "intent": lambda destination, intent, flags: (destination, 0, flags),
        "flags": lambda destination, intent, flags: (destination, intent, 0),
    }
    failures = []
    try:
        for field, mutant in mutants.items():
            device_profiles.srgb_cmyk_memo_key = mutant  # ty: ignore[invalid-assignment]
            if not compare_conversions(seed=1, few=True):
                failures.append(f"a memo key without its {field} went unnoticed")
    finally:
        device_profiles.srgb_cmyk_memo_key = original
        SRGB_CMYK_MEMO.clear()
    return failures


def sampled_shading(samples: int, seed: int) -> bytes:
    """A Type 2 RGB shading across the page through a sampled function of random colours,
    which gives nearly every pixel column its own colour."""
    data = numpy.random.default_rng(seed).integers(0, 256, samples * 3, dtype=numpy.uint8)
    function = stream(
        b"/FunctionType 0 /Domain [0 1] /Range [0 1 0 1 0 1] /Size [%d] /BitsPerSample 8" % samples,
        data.tobytes(),
    )
    return b"<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 600 0] /Function %s >>" % (
        function
    )


def page(group: bytes, shading: bytes, extra: list[bytes]) -> bytes:
    """A 600 x 8 page in a group of colour space group painting shading with sh."""
    content = b"/Sh0 sh"
    return document(
        [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 8] /Contents 4 0 R "
            b"/Group << /S /Transparency /CS %s >> /Resources << /Shading << /Sh0 5 0 R >> >> >>"
            % group,
            stream(b"", content),
            shading,
            *extra,
        ]
    )


def page_cases() -> list[tuple[str, bytes]]:
    naive = stream(b"/N 4", naive_cmyk_profile(0.7))
    rgb_shading = sampled_shading(1024, seed=2)
    cmyk_shading = (
        b"<< /ShadingType 2 /ColorSpace /DeviceCMYK /Coords [0 0 600 0] /Function "
        b"<< /FunctionType 2 /Domain [0 1] /C0 [0 0.2 0.9 0] /C1 [1 0.7 0 0.4] /N 1 >> >>"
    )
    return [
        ("RGB shading, DeviceCMYK group", page(b"/DeviceCMYK", rgb_shading, [])),
        ("RGB shading, ICCBased CMYK group", page(b"[/ICCBased 6 0 R]", rgb_shading, [naive])),
        ("RGB shading, DeviceGray group", page(b"/DeviceGray", rgb_shading, [])),
        ("CMYK shading, DeviceCMYK group", page(b"/DeviceCMYK", cmyk_shading, [])),
        ("RGB shading, few colours", page(b"/DeviceCMYK", sampled_shading(16, seed=3), [])),
    ]


def render(data: bytes) -> bytes:
    with PdfDocument(data) as pdf:
        image = pdf.pages[0].render().rasterize(background=(255, 255, 255, 255))
    return bytes(image.pixels)


@contextmanager
def converting(convert: Convert, *, alone: bool, palette: bool = True) -> Generator[None]:
    """Colours painted one by one converted through convert in place of
    srgb_colors_to_cmyk; with alone, a shading's colours each on their own too, as
    srgb_cmyk converted every colour before the memo and batches. Without palette, or
    alone, device_palette gives none, as where a colour fails."""
    prefetch = RasterTarget.prefetch_srgb_cmyk
    original = raster_spaces.srgb_colors_to_cmyk
    device_palette = raster_shading.device_palette
    if alone:
        RasterTarget.prefetch_srgb_cmyk = lambda self, colors: None
    if alone or not palette:
        raster_shading.device_palette = lambda *args: None  # ty: ignore[invalid-assignment]
    raster_spaces.srgb_colors_to_cmyk = convert  # ty: ignore[invalid-assignment]
    try:
        yield
    finally:
        RasterTarget.prefetch_srgb_cmyk = prefetch
        raster_spaces.srgb_colors_to_cmyk = original
        raster_shading.device_palette = device_palette


@contextmanager
def small_limits() -> Generator[None]:
    """The target's cache and the shading batches shrunk to SMALL_CACHE and SMALL_PREFETCH."""
    limits = raster_spaces.SRGB_CMYK_CACHE_LIMIT, raster_spaces.SHADING_PREFETCH
    raster_spaces.SRGB_CMYK_CACHE_LIMIT = SMALL_CACHE
    raster_spaces.SHADING_PREFETCH = SMALL_PREFETCH
    try:
        yield
    finally:
        raster_spaces.SRGB_CMYK_CACHE_LIMIT, raster_spaces.SHADING_PREFETCH = limits
        SRGB_CMYK_MEMO.clear()


def compare_pages() -> list[str]:
    failures = []
    with small_limits():
        cases = page_cases()
        pixels = numpy.frombuffer(render(cases[0][1]), numpy.uint8).reshape(-1, 4)
        distinct = len(numpy.unique(pixels.view(numpy.uint32)))
        if distinct <= 2 * SMALL_CACHE:
            failures.append(f"the RGB shading page has only {distinct} distinct colours")
        for name, data in cases:
            SRGB_CMYK_MEMO.clear()
            found = render(data)
            again = render(data)
            with converting(srgb_bytes_to_cmyk, alone=True):
                expected = render(data)
            if found != expected or again != expected:
                failures.append(f"{name}: the pixels differ from converting each colour alone")
    return failures


class ColourFailure(Exception):
    pass


def shading_colors(data: bytes) -> list[tuple[int, int, int]]:
    """The sRGB colours, in the order converted, that the page's shading takes to CMYK."""
    seen: list[tuple[int, int, int]] = []

    def recording(samples: numpy.ndarray, profile: bytes | None = None) -> numpy.ndarray:
        seen.extend(tuple(row) for row in numpy.asarray(samples).reshape(-1, 3).tolist())
        return srgb_bytes_to_cmyk(samples, profile)

    with converting(recording, alone=True):
        render(data)
    return seen


def render_failing(data: bytes) -> tuple[bytes, str]:
    """The pixels the target holds when painting the shading stops at a colour that fails,
    and the error that colour raised. paint_shading records the error and the page goes
    on, so both are taken where the shading stops."""
    stopped: list[tuple[bytes, str]] = []
    paint = raster_shading.paint_shading_area

    def watched(self: RasterTarget, item: Any, blend_mode: str | None) -> None:
        try:
            paint(self, item, blend_mode)
        except raster_shading.ShadingColorError as error:
            stopped.append((bytes(self.pixel_array), repr(error.__cause__)))
            raise

    raster_shading.paint_shading_area = watched  # ty: ignore[invalid-assignment]
    try:
        render(data)
    finally:
        raster_shading.paint_shading_area = paint
    return stopped[0] if stopped else (b"", "no error")


def failing_render(
    data: bytes, bad: tuple[int, int, int], kind: str, *, alone: bool
) -> tuple[bytes, str]:
    """render_failing with bad's sRGB conversion, or its shading_space_color, raising."""

    def failing_conversion(samples: numpy.ndarray, profile: bytes | None = None) -> numpy.ndarray:
        rows = numpy.asarray(samples).reshape(-1, 3)
        if (rows == numpy.array(bad, dtype=numpy.uint8)).all(axis=1).any():
            raise ColourFailure("sRGB conversion", bad)
        return srgb_bytes_to_cmyk(samples, profile)

    space_color = RasterTarget.shading_space_color

    def failing_space_color(
        self: RasterTarget, model: str, components: Any, rgba: tuple[int, int, int, int]
    ) -> tuple[int, int, int, int]:
        if tuple(rgba[:3]) == bad:
            raise ColourFailure("space colour", bad)
        return space_color(self, model, components, rgba)

    convert = failing_conversion if kind == "sRGB conversion" else srgb_colors_to_cmyk
    SRGB_CMYK_MEMO.clear()
    if kind == "space colour":
        RasterTarget.shading_space_color = failing_space_color  # ty: ignore[invalid-assignment]
    try:
        with converting(convert, alone=alone, palette=kind == "sRGB conversion"):
            return render_failing(data)
    finally:
        RasterTarget.shading_space_color = space_color


def compare_failures() -> list[str]:
    """A colour whose conversion raises stops the shading where converting alone stops it."""
    failures = []
    with small_limits():
        for name, data in page_cases()[:2]:
            colors = shading_colors(data)
            # Halfway through the first pass: both passes convert the same colours.
            bad = colors[len(colors) // 4]
            for kind in ("sRGB conversion", "space colour"):
                found, found_error = failing_render(data, bad, kind, alone=False)
                expected, expected_error = failing_render(data, bad, kind, alone=True)
                if expected_error == "no error" or not expected:
                    failures.append(f"{name}, failing {kind}: converting alone did not fail")
                elif found_error != expected_error or found != expected:
                    failures.append(
                        f"{name}, failing {kind}: {found_error} and its pixels, against "
                        f"{expected_error} converting alone"
                    )
    return failures


def compare_distinct() -> list[str]:
    random = numpy.random.default_rng(1)
    rows = device_profiles.DISTINCT_KERNEL_ROWS
    failures = []
    for count in (rows - 1, rows, rows + 1, rows * 3):
        cases = {
            "one colour": numpy.full((count, 3), 7, dtype=numpy.uint8),
            "a few colours": random.integers(0, 4, (count, 3), dtype=numpy.uint8) * 85,
            "random colours": random.integers(0, 256, (count, 3), dtype=numpy.uint8),
            "black and white": random.integers(0, 2, (count, 1), dtype=numpy.uint8).repeat(3, 1)
            * 255,
            # Not packed: the kernel reads packed rows, which distinct_srgb must give it.
            "colours beside an alpha channel": random.integers(
                0, 256, (count, 4), dtype=numpy.uint8
            )[:, :3],
            # Blues 62 to 65 lie either side of the end of a 64-colour word of the set.
            "colours a word apart": numpy.column_stack(
                (
                    random.integers(0, 2, count, dtype=numpy.uint8) * 255,
                    numpy.zeros(count, dtype=numpy.uint8),
                    random.integers(62, 66, count, dtype=numpy.uint8),
                )
            ),
        }
        for name, colors in cases.items():
            packed = (
                colors[:, 0].astype(numpy.uint32) << 16
                | colors[:, 1].astype(numpy.uint32) << 8
                | colors[:, 2].astype(numpy.uint32)
            )
            for found, expected in zip(
                device_profiles.distinct_srgb(colors),
                numpy.unique(packed, return_inverse=True),
                strict=True,
            ):
                if (
                    found.dtype != numpy.uint32
                    or found.shape != expected.reshape(-1).shape
                    or not numpy.array_equal(found, expected.reshape(-1))
                ):
                    failures.append(f"distinct colours of {count} rows of {name} differ")
    return failures


def main() -> int:
    failures = compare_conversions(seed=0)
    failures += compare_distinct()
    failures += check_mutations()
    failures += compare_pages()
    failures += compare_failures()
    for failure in failures:
        print(failure)
    if failures:
        print(f"{len(failures)} failures")
        return 1
    print("sRGB to CMYK through the memo matches converting afresh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
