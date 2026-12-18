# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

lazy import numpy

from core_pdf.impl.base.types import Rectangle
from core_pdf.impl.fonts.encoding import FontEncoding
from core_pdf.impl.fonts.fallback import fallback_glyph_outline
from core_pdf.impl.fonts.metrics import FontMetricsModel
from core_pdf.impl.fonts.program_base import NULL_PROGRAM, GlyphProgram
from core_pdf.impl.spec.s_09_fonts.descriptor_flags import NO_DESCRIPTOR_STYLE, FontDescriptorStyle
lazy from core_pdf.impl.fonts.raster_kernel import Contours
lazy from core_pdf_cythonized._outline import outline_coordinate_arrays, outline_simple

if TYPE_CHECKING:
    from core_pdf.impl.fonts.fallback import RasterFontProviderLike


class GlyphOutlineArrays:
    """A glyph outline's point columns and each contour's span in them, which
    core_pdf_cythonized.glyph_outline_edges places under a glyph's matrix."""

    __slots__ = ("simple", "spans", "xs", "ys")

    def __init__(
        self,
        xs: numpy.ndarray[Any, Any],
        ys: numpy.ndarray[Any, Any],
        spans: tuple[tuple[int, int], ...],
    ) -> None:
        self.xs = xs
        self.ys = ys
        self.spans = spans
        # Whether the outline's windings are 0 or one sign of 1 everywhere, which no
        # invertible placement changes: its fills need not look for rows where they mix.
        self.simple = cached_outline_simple(xs, ys, spans)


# outline_simple's answers by an outline's point columns and spans, least recently used
# first: a font's glyph cache keeps one outline per code, and the same glyph programs recur
# across codes, fonts and documents. Looking one up (0.6 us for a text glyph) costs a third
# of the check. Held to SIMPLE_OUTLINE_LIMIT entries and SIMPLE_OUTLINE_BYTES of keys, under
# SIMPLE_OUTLINES_LOCK as threads may render at once; an outline past SIMPLE_OUTLINE_LARGEST
# bytes is checked each time instead.
SIMPLE_OUTLINES: OrderedDict[tuple[bytes, bytes, tuple[tuple[int, int], ...]], bool] = OrderedDict()
SIMPLE_OUTLINES_LOCK = threading.Lock()
SIMPLE_OUTLINE_LIMIT = 4096
SIMPLE_OUTLINE_BYTES = 16 * 2**20
SIMPLE_OUTLINE_LARGEST = 64 * 2**10
simple_outline_bytes = 0


def cached_outline_simple(
    xs: numpy.ndarray[Any, Any], ys: numpy.ndarray[Any, Any], spans: tuple[tuple[int, int], ...]
) -> bool:
    global simple_outline_bytes
    size = xs.nbytes + ys.nbytes
    if size > SIMPLE_OUTLINE_LARGEST:
        return outline_simple(xs, ys, spans)
    key = (xs.tobytes(), ys.tobytes(), spans)
    with SIMPLE_OUTLINES_LOCK:
        cached = SIMPLE_OUTLINES.get(key)
        if cached is not None:
            SIMPLE_OUTLINES.move_to_end(key)
            return cached
    simple = outline_simple(xs, ys, spans)
    with SIMPLE_OUTLINES_LOCK:
        if key in SIMPLE_OUTLINES:
            SIMPLE_OUTLINES.move_to_end(key)
            return SIMPLE_OUTLINES[key]
        while SIMPLE_OUTLINES and (
            len(SIMPLE_OUTLINES) >= SIMPLE_OUTLINE_LIMIT
            or simple_outline_bytes + size > SIMPLE_OUTLINE_BYTES
        ):
            (oldest_xs, oldest_ys, _), _ = SIMPLE_OUTLINES.popitem(last=False)
            simple_outline_bytes -= len(oldest_xs) + len(oldest_ys)
        SIMPLE_OUTLINES[key] = simple
        simple_outline_bytes += size
    return simple


def outline_arrays(
    contours: tuple[tuple[tuple[float, float], ...], ...],
) -> GlyphOutlineArrays | None:
    arrays = outline_coordinate_arrays(contours)
    return GlyphOutlineArrays(*arrays) if arrays is not None else None


class GlyphGeometry:
    __slots__ = (
        "program",
        "encoding",
        "metrics",
        "font_name",
        "descriptor_style",
        "raster_font_provider",
        "glyph_id_cache",
        "glyph_bbox_cache",
        "glyph_outline_array_cache",
    )

    program: GlyphProgram
    encoding: FontEncoding
    metrics: FontMetricsModel
    font_name: str | None
    descriptor_style: FontDescriptorStyle
    raster_font_provider: RasterFontProviderLike | None
    glyph_id_cache: dict[int, int | None]
    glyph_bbox_cache: dict[int, Rectangle | None]
    glyph_outline_array_cache: dict[tuple[int, int | None, str], GlyphOutlineArrays | None]

    def __init__(
        self,
        program: GlyphProgram,
        encoding: FontEncoding,
        metrics: FontMetricsModel,
        *,
        font_name: str | None,
        raster_font_provider: RasterFontProviderLike | None,
        descriptor_style: FontDescriptorStyle = NO_DESCRIPTOR_STYLE,
    ) -> None:
        self.program = program
        self.encoding = encoding
        self.metrics = metrics
        self.font_name = font_name
        self.descriptor_style = descriptor_style
        self.raster_font_provider = raster_font_provider
        self.glyph_id_cache = {}
        self.glyph_bbox_cache = {}
        self.glyph_outline_array_cache = {}

    def glyph_exists(self, gid: int) -> bool:
        return self.program.has_glyph_id(gid)

    def glyph_id_for_code(self, code: int) -> int | None:
        cache = self.glyph_id_cache
        try:
            return cache[code]
        except KeyError:
            gid = cache[code] = self.resolve_glyph_id_for_code(code)
            return gid

    def resolve_glyph_id_for_code(self, code: int) -> int | None:
        return self.program.glyph_id_for_code(code, self.encoding)

    def glyph_bbox(self, code: int) -> Rectangle | None:
        cache = self.glyph_bbox_cache
        try:
            return cache[code]
        except KeyError:
            box = cache[code] = self.glyph_bbox_uncached(code)
            return box

    def glyph_bbox_uncached(self, code: int) -> Rectangle | None:
        if code < 0:
            return None
        program = self.program
        if program is NULL_PROGRAM:
            metrics = self.metrics
            width = metrics.glyph_width(code)
            return None if width <= 0 else (0.0, metrics.descent, width, metrics.ascent)
        glyph_id = self.glyph_id_for_code(code)
        return program.glyph_bbox_for_gid(glyph_id) if glyph_id is not None else None

    def glyph_bitmap(self, code: int, *, width: int = 24, height: int = 32) -> tuple[int, ...]:
        if code < 0:
            return ()
        glyph_id = self.glyph_id_for_code(code)
        return (
            self.program.glyph_bitmap_for_gid(glyph_id, width=width, height=height)
            if glyph_id is not None
            else ()
        )

    def glyph_outline_arrays(
        self, code: int, gid: int | None = None, text: str = ""
    ) -> GlyphOutlineArrays | None:
        if code < 0:
            return None
        cache = self.glyph_outline_array_cache
        key = (code, gid, text)
        try:
            return cache[key]
        except KeyError:
            arrays = cache[key] = outline_arrays(self.glyph_outline_uncached(code, gid, text))
            return arrays

    def glyph_outline_uncached(self, code: int, gid: int | None, text: str) -> Contours:
        glyph_id = gid if gid is not None else self.glyph_id_for_code(code)
        if glyph_id is None:
            return ()
        program = self.program
        if program is NULL_PROGRAM:
            return self.fallback_glyph_outline(text)
        return program.normalized_glyph_contours(glyph_id)

    def fallback_glyph_outline(self, text: str) -> Contours:
        encoding = self.encoding
        return fallback_glyph_outline(
            self.font_name,
            text,
            is_cid_font=encoding.is_cid_font,
            is_vertical=self.metrics.is_vertical,
            cid_registry=encoding.cid_registry,
            cid_ordering=encoding.cid_ordering,
            provider=self.raster_font_provider,
            style=self.descriptor_style,
        )
