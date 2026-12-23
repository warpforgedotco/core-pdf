# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from copy import replace
from dataclasses import KW_ONLY, dataclass, field, fields
from enum import IntEnum
from functools import cache
from operator import attrgetter
from typing import Any, Self, TypeIs, final

lazy import numpy

from core_pdf.impl.base.arrays import UInt8Array, uint8_image_view
from core_pdf.impl.base.geometry import clamp01, rect_tuple
from core_pdf.impl.capture.records import (
    CapturedPath,
    CapturedSoftMask,
    PatternPaint,
    ShadingPattern,
    StrokeMatrix,
    TilingPattern,
)
from core_pdf.impl.render.blend import declared_blend
from core_pdf.impl.render.paths import stroke_reach, translate_rect
from core_pdf.impl.spec.s_07_syntax_primitives.coercion import is_pdf_number
from core_pdf.impl.spec.s_08_graphics.color_rendering import DEFAULT_COLOR_RENDERING, ColorRendering
from core_pdf.impl.spec.s_08_graphics.image_spec import ImageSource
from core_pdf.impl.spec.s_08_graphics.matrix import IDENTITY_MATRIX, Matrix
from core_pdf.impl.spec.s_11_transparency.blending_space import (
    BlendingSpace,
    blending_profile,
    blending_space_of,
)
lazy from core_pdf_cythonized._outline import glyph_outline_edges

OVERPRINT_MODES = frozenset({"groups", "simulate", "auto", "ignore"})


@dataclass(slots=True)
class RenderOptions:
    page_number: int | None = None
    rotate: int = 0
    crop: tuple[float, float, float, float] | None = None
    include_annotations: bool = True
    include_layers: bool = True
    include_text: bool = True
    # How overprinting paint renders (ISO 32000-2 8.6.7, 11.7.4). "groups": process
    # colorants overprint where paint composites in a DeviceCMYK blending space -- a
    # transparency group or page group whose colour space is CMYK -- and an RGB page ignores
    # the overprint parameters, as a composite RGB device may (8.6.7) and as MuPDF,
    # Ghostscript and Poppler render by default; a Separation or DeviceN space naming
    # process colorants takes them as such only in a DeviceCMYK group, the device's native
    # space, and is its alternate in an ICCBased CMYK one (11.7.3). "simulate": a page
    # without a group colour space that overprints also composites in DeviceCMYK, as the
    # overprint simulation of mutool draw, Ghostscript, pdftoppm and Acrobat's overprint
    # preview do. "auto", the default: "simulate" for a PDF/X document (PdfDocument.is_pdfx),
    # made for print, whose overprinting is part of its appearance -- "the overprint settings
    # applied to objects within a PDF/X file reflect the intent of the PDF/X file's creator"
    # (ISO 15930 application notes) -- and "groups" for any other, as Acrobat's default
    # overprint preview, "Only for PDF/X files", chooses; a page that does not overprint
    # renders the same in every mode. "ignore": nothing overprints.
    overprint: str = "auto"

    __hash__ = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.rotate % 90:
            raise ValueError("render rotation must be a multiple of 90 degrees")
        if self.overprint not in OVERPRINT_MODES:
            raise ValueError(f"overprint must be one of {sorted(OVERPRINT_MODES)}")
        self.rotate %= 360


@dataclass(slots=True)
class DisplayListItem:
    kind: str
    seqno: int
    data: dict[str, Any] = field(default_factory=dict)

    __hash__ = None  # type: ignore[assignment]

    def page_box(self, scale: float = 1.0) -> tuple[float, float, float, float] | None:  # noqa: ARG002
        data = self.data
        kind = self.kind
        if kind in {"text", "glyph"}:
            value = data.get("bbox")
        elif kind in {"annotation", "widget"}:
            value = data.get("rect")
        elif kind == "shading":
            value = data.get("bbox") or data.get("rect")
        else:
            return None
        return rect_tuple(value)

    def translated(
        self, tx: float, ty: float, parent_blend_mode: str | None = None
    ) -> DisplayListItem:
        data = dict(self.data)
        if (mask := data.get("graphics_soft_mask")) is not None:
            data["graphics_soft_mask"] = translated_soft_mask(mask, tx, ty)
        for key in ("bbox", "rect"):
            if key in data:
                data[key] = translate_rect(data[key], tx, ty)
        if "path" in data:
            data["path"] = translated_path(data["path"], tx, ty)
        data["blend_mode"] = data.get("blend_mode") or parent_blend_mode
        return DisplayListItem(self.kind, self.seqno, data)

    def to_data(self) -> dict[str, Any]:
        return dict(self.data)


class PathPaintKind(IntEnum):
    FILL = 0
    STROKE = 1
    FILL_STROKE = 2


class LineCap(IntEnum):
    BUTT = 0
    ROUND = 1
    PROJECTING_SQUARE = 2


class LineJoin(IntEnum):
    MITER = 0
    ROUND = 1
    BEVEL = 2


# The graphics state's initial miter limit (ISO 32000-2 8.4.3.5, Table 51).
DEFAULT_MITER_LIMIT = 10.0


PATH_PAINT_NAMES = ("fill", "stroke", "fillstroke")


class SpaceMode(IntEnum):
    """What a raster's three colour components hold. RGB: sRGB, for a DeviceRGB blending
    space. GRAY: a DeviceGray group's gray level, in all three. CMY and BLACK: the two passes
    of a DeviceCMYK group, each one plane of the colour's additive form -- the complements of
    cyan, magenta and yellow, or the complement of black in all three."""

    RGB = 0
    GRAY = 1
    CMY = 2
    BLACK = 3


@cache
def unit_mask_table() -> numpy.ndarray[Any, numpy.dtype[numpy.float32]]:
    """Each byte value as a mask alpha in [0, 1]."""
    table = numpy.arange(256, dtype=numpy.float32) / 255.0
    table.setflags(write=False)
    return table


@final
class SoftMaskPlane:
    __slots__ = ("alpha", "table")

    def __init__(
        self, alpha: UInt8Array, table: numpy.ndarray[Any, numpy.dtype[numpy.float32]] | None
    ) -> None:
        self.alpha = alpha
        self.table = table

    def __getitem__(self, index: Any) -> numpy.ndarray[Any, numpy.dtype[numpy.float32]]:
        window = self.alpha[index]
        if self.table is None:
            return window.astype(numpy.float32) / 255.0
        return self.table[window]

    def values(self) -> numpy.ndarray[Any, numpy.dtype[numpy.float32]]:
        return unit_mask_table() if self.table is None else self.table

    @property
    def nbytes(self) -> int:
        return self.alpha.nbytes


PATH_PAINT_FIELDS = (
    "fill",
    "fill_opacity",
    "stroke_color",
    "stroke_opacity",
    "line_width",
    "line_cap",
    "line_join",
    "dash_pattern",
    "fill_rule",
    "blend_mode",
    "soft_mask_alpha",
    "alpha_is_shape",
    "graphics_soft_mask",
    "fill_pattern",
    "stroke_pattern",
    "miter_limit",
    "stroke_matrix",
    "fill_overprint",
    "stroke_overprint",
)
path_paint_values = attrgetter(*PATH_PAINT_FIELDS)


def path_paint_fields(source: object) -> dict[str, Any]:
    return dict(zip(PATH_PAINT_FIELDS, path_paint_values(source), strict=True))


class PaintItemBase:
    __slots__ = (
        "seqno",
        "bbox",
        "fill",
        "fill_opacity",
        "blend_mode",
        "soft_mask_alpha",
        "alpha_is_shape",
        "graphics_soft_mask",
    )

    seqno: int
    bbox: Any
    fill: Any
    fill_opacity: float | None
    blend_mode: str | None
    soft_mask_alpha: float | None
    alpha_is_shape: bool
    graphics_soft_mask: CapturedSoftMask | None

    def page_box(self, scale: float = 1.0) -> tuple[float, float, float, float] | None:  # noqa: ARG002
        return rect_tuple(self.bbox)


@final
@dataclass(eq=False, slots=True)
class PathPaintItem(PaintItemBase):
    paint_kind: PathPaintKind
    seqno: int
    bbox: Any
    path: Any
    fill: Any
    fill_opacity: float | None
    stroke_color: Any
    stroke_opacity: float | None
    line_width: float
    line_cap: int
    line_join: int
    dash_pattern: tuple[list[float], float] | None
    fill_rule: str
    blend_mode: str | None
    soft_mask_alpha: float | None
    coalesced_path: bool = False
    fill_pattern: PatternPaint | None = None
    stroke_pattern: PatternPaint | None = None
    alpha_is_shape: bool = False
    graphics_soft_mask: CapturedSoftMask | None = None
    edge_array: Any = None
    miter_limit: float = DEFAULT_MITER_LIMIT
    stroke_matrix: StrokeMatrix | None = None
    # The process components the fill and the stroke mark while overprinting
    # (graphics.overprint), or None for all four.
    fill_overprint: int | None = None
    stroke_overprint: int | None = None

    @property
    def kind(self) -> str:
        return PATH_PAINT_NAMES[int(self.paint_kind)]

    def page_box(self, scale: float = 1.0) -> tuple[float, float, float, float] | None:
        value = self.bbox
        if value is None and type(self.path) is CapturedPath:
            value = self.path.bbox()
        box = rect_tuple(value)
        if box is None:
            return None
        if self.paint_kind in {PathPaintKind.STROKE, PathPaintKind.FILL_STROKE}:
            pad = stroke_reach(
                scale, self.line_width, self.line_join, self.miter_limit, self.stroke_matrix
            )
            box = (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad)
        return box

    def translated(
        self, tx: float, ty: float, parent_blend_mode: str | None = None
    ) -> PathPaintItem:
        return replace(
            self,
            bbox=translate_rect(self.bbox, tx, ty),
            path=self.path.translated(tx, ty) if isinstance(self.path, CapturedPath) else self.path,
            edge_array=(
                self.edge_array + numpy.array((tx, ty, tx, ty))
                if self.edge_array is not None
                else None
            ),
            blend_mode=self.blend_mode or parent_blend_mode,
            graphics_soft_mask=translated_soft_mask(self.graphics_soft_mask, tx, ty),
            fill_pattern=translated_pattern(self.fill_pattern, tx, ty),
            stroke_pattern=translated_pattern(self.stroke_pattern, tx, ty),
        )

    def to_data(self) -> dict[str, Any]:
        return {"bbox": self.bbox, "path": self.path, **path_paint_fields(self)}


def is_plain_fill(item: object) -> TypeIs[PathPaintItem]:
    return (
        type(item) is PathPaintItem
        and item.paint_kind is PathPaintKind.FILL
        and item.edge_array is not None
        and item.bbox is not None
        and item.fill_pattern is None
        and declared_blend(item.blend_mode) is None
    )


@final
class GlyphRunItem:
    """Consecutive glyph outlines of one style, each a plain fill (is_plain_fill) of a
    finite box whose path is no axis-aligned rectangle: what one PathPaintItem for each
    would be, held once. first is the first glyph's item, whose every field but seqno,
    bbox, path and edge_array the others share. glyphs holds four values for each glyph,
    one after another in one list, first's at its start: its seqno, its bbox, its
    outline's arrays as its font gives them (xs, ys, spans and simple, shared by every
    showing of the glyph) and the matrix that places them. A glyph's path and edge array
    are that outline under that matrix (glyph_outline_edges): member makes them, and so
    does the rasterizer for each glyph it fills, so a run holds no placed outline but its
    first's. A display list holds a run where it would hold its glyphs' items; the item of
    a text run that came between two of them follows the run."""

    __slots__ = ("first", "glyphs")

    kind = "glyph-run"

    def __init__(self, first: PathPaintItem, arrays: Any, matrix: Any) -> None:
        self.first = first
        self.glyphs: list[Any] = [first.seqno, first.bbox, arrays, matrix]

    def __len__(self) -> int:
        return len(self.glyphs) >> 2

    @property
    def seqno(self) -> int:
        return self.first.seqno

    @property
    def bboxes(self) -> list[tuple[float, float, float, float]]:
        return self.glyphs[1::4]

    def member(self, index: int) -> PathPaintItem:
        """The PathPaintItem of the glyph at index."""
        if index == 0:
            return self.first
        seqno, bbox, arrays, matrix = self.glyphs[4 * index : 4 * index + 4]
        a, b, c, d, e, f = matrix
        column_x, column_y, edge_array, kept, _, _ = glyph_outline_edges(
            arrays.xs, arrays.ys, a, b, c, d, e, f, arrays.spans, arrays.simple
        )
        path = CapturedPath.deferred_outline(column_x, column_y, kept)
        return replace(self.first, seqno=seqno, bbox=bbox, path=path, edge_array=edge_array)

    def members(self) -> Iterator[PathPaintItem]:
        return map(self.member, range(len(self.glyphs) >> 2))

    def chosen(self, indexes: list[int]) -> GlyphRunItem:
        """The run of the glyphs at indexes, which are in order and not empty."""
        first = indexes[0]
        run = GlyphRunItem(self.member(first), *self.glyphs[4 * first + 2 : 4 * first + 4])
        for index in indexes[1:]:
            run.glyphs.extend(self.glyphs[4 * index : 4 * index + 4])
        return run


def flat_items(items: Iterable[Any]) -> Iterator[Any]:
    """items, with each glyph run as its glyphs' items."""
    for item in items:
        if type(item) is GlyphRunItem:
            yield from item.members()
        else:
            yield item


@final
@dataclass(slots=True)
class ImagePaintItem(PaintItemBase):
    paint_kind: str
    seqno: int
    bbox: Any
    source: ImageSource | None
    quad: tuple[tuple[float, float], ...] | None
    fill: Any
    fill_opacity: float | None
    blend_mode: str | None
    soft_mask_alpha: float | None
    image_clip: Any
    source_metadata: dict[str, Any]
    ctm: Any = None
    xobject_depth: Any = None
    alpha_is_shape: bool = False
    graphics_soft_mask: CapturedSoftMask | None = None
    fill_overprint: int | None = None

    __hash__ = None  # type: ignore[assignment]

    @property
    def kind(self) -> str:
        return self.paint_kind

    def translated(
        self, tx: float, ty: float, parent_blend_mode: str | None = None
    ) -> ImagePaintItem:
        return replace(
            self,
            bbox=translate_rect(self.bbox, tx, ty),
            quad=tuple((x + tx, y + ty) for x, y in self.quad) if self.quad else None,
            image_clip=translate_rect(self.image_clip, tx, ty),
            blend_mode=self.blend_mode or parent_blend_mode,
            graphics_soft_mask=translated_soft_mask(self.graphics_soft_mask, tx, ty),
        )

    def to_data(self) -> dict[str, Any]:
        source = self.source
        return {
            "bbox": self.bbox,
            "raw_data": source.raw if source is not None else None,
            "dictionary": source.dictionary if source is not None else None,
            "soft_mask": source.soft_mask if source is not None else None,
            "image_source": source,
            "items": [("quad", self.quad)] if self.quad is not None else [],
            "fill": self.fill,
            "fill_opacity": self.fill_opacity,
            "blend_mode": self.blend_mode,
            "soft_mask_alpha": self.soft_mask_alpha,
            "alpha_is_shape": self.alpha_is_shape,
            "graphics_soft_mask": self.graphics_soft_mask,
            "image_clip": self.image_clip,
            "source_metadata": self.source_metadata,
            "ctm": self.ctm,
            "xobject_depth": self.xobject_depth,
            "fill_overprint": self.fill_overprint,
        }


def translated_soft_mask(
    mask: CapturedSoftMask | None, tx: float, ty: float
) -> CapturedSoftMask | None:
    if mask is None or (tx == 0 and ty == 0):
        return mask
    return replace(mask, offset=(mask.offset[0] + tx, mask.offset[1] + ty))


def translated_pattern(pattern: PatternPaint | None, tx: float, ty: float) -> PatternPaint | None:
    """A pattern moved with the path it paints: a path in a tiling cell takes its pattern
    space along to each cell (8.7.2)."""
    if pattern is None or (tx == 0 and ty == 0):
        return pattern
    a, b, c, d, e, f = pattern.matrix if pattern.matrix is not None else IDENTITY_MATRIX
    moved = Matrix(a, b, c, d, e + tx, f + ty)
    if isinstance(pattern, ShadingPattern):
        return ShadingPattern(
            pattern.dictionary, color_rendering=pattern.color_rendering, matrix=moved
        )
    return TilingPattern(
        pattern.bbox, pattern.x_step, pattern.y_step, pattern.program, matrix=moved
    )


def translated_path(path: Any, tx: float, ty: float) -> Any:
    return path.translated(tx, ty) if isinstance(path, CapturedPath) else path


def item_fields(item: Any) -> dict[str, Any]:
    """The to_data of an item that is its fields: all of them but its kind and seqno."""
    return {
        spec.name: getattr(item, spec.name)
        for spec in fields(item)
        if spec.name not in {"kind", "seqno"}
    }


@final
@dataclass(slots=True)
class GlyphBitmapItem(PaintItemBase):
    kind = "glyph"
    seqno: int
    bbox: Any
    fill: Any
    fill_opacity: float | None
    blend_mode: str | None
    soft_mask_alpha: float | None
    alpha_is_shape: bool
    graphics_soft_mask: CapturedSoftMask | None
    visible: object
    bitmap: Any
    bitmap_width: Any
    bitmap_height: Any
    # The process components the glyph marks while overprinting (graphics.overprint), or
    # None for all four.
    fill_overprint: int | None

    __match_args__ = ("seqno", "bbox", "bitmap")

    @classmethod
    def from_data(cls, seqno: int, data: dict[str, Any]) -> Self:
        return cls(
            seqno,
            data.get("bbox"),
            data.get("fill_color"),
            data.get("fill_opacity"),
            data.get("blend_mode"),
            data.get("soft_mask_alpha"),
            data.get("alpha_is_shape") is True,
            data.get("graphics_soft_mask"),
            data.get("visible"),
            data.get("bitmap"),
            data.get("bitmap_width"),
            data.get("bitmap_height"),
            data.get("fill_overprint"),
        )

    def translated(self, tx: float, ty: float, parent_blend_mode: str | None = None) -> Self:
        return replace(
            self,
            bbox=translate_rect(self.bbox, tx, ty),
            blend_mode=self.blend_mode or parent_blend_mode,
            graphics_soft_mask=translated_soft_mask(self.graphics_soft_mask, tx, ty),
        )

    def to_data(self) -> dict[str, Any]:
        return item_fields(self)


@final
@dataclass(slots=True)
class ShadingItem(PaintItemBase):
    kind = "shading"
    seqno: int
    bbox: Any
    fill: Any
    fill_opacity: float | None
    blend_mode: str | None
    soft_mask_alpha: float | None
    alpha_is_shape: bool
    graphics_soft_mask: CapturedSoftMask | None
    rect: Any
    dictionary: Any
    color_rendering: ColorRendering
    # The map from shading space to default user space, or None for the identity.
    matrix: tuple[float, float, float, float, float, float] | None
    # Whether it paints as a pattern, whose /Background fills the painted area (8.7.4.3).
    background: bool
    # The process components the fill or stroke it paints marks while overprinting
    # (graphics.overprint), or None for all four.
    fill_overprint: int | None

    __match_args__ = ("seqno", "bbox", "dictionary")

    @classmethod
    def from_data(cls, seqno: int, data: dict[str, Any]) -> Self:
        return cls(
            seqno,
            data.get("bbox"),
            data.get("fill"),
            data.get("fill_opacity"),
            data.get("blend_mode"),
            data.get("soft_mask_alpha"),
            data.get("alpha_is_shape") is True,
            data.get("graphics_soft_mask"),
            data.get("rect"),
            data.get("dictionary"),
            data.get("color_rendering", DEFAULT_COLOR_RENDERING),
            data.get("matrix"),
            data.get("background") is True,
            data.get("fill_overprint"),
        )

    def page_box(self, scale: float = 1.0) -> tuple[float, float, float, float] | None:  # noqa: ARG002
        return rect_tuple(self.bbox or self.rect)

    def translated(self, tx: float, ty: float, parent_blend_mode: str | None = None) -> Self:
        matrix = self.matrix
        dictionary = self.dictionary
        if matrix is not None:
            # A shading with its own space moves by moving that space onto the page.
            a, b, c, d, e, f = matrix
            matrix = (a, b, c, d, e + tx, f + ty)
        elif isinstance(dictionary, dict):
            if dictionary.get("ShadingType") not in {2, 3}:
                # Other shadings move by giving them a space: the translation.
                matrix = (1.0, 0.0, 0.0, 1.0, tx, ty)
            else:
                dictionary = dict(dictionary)
                coords = dictionary.get("Coords")
                if isinstance(coords, (list, tuple)):
                    coords = list(coords)
                    indexes = (0, 2) if dictionary.get("ShadingType") == 2 else (0, 3)
                    for index in indexes:
                        if len(coords) > index + 1:
                            coords[index] += tx
                            coords[index + 1] += ty
                    dictionary["Coords"] = coords
                if "BBox" in dictionary:
                    dictionary["BBox"] = translate_rect(dictionary["BBox"], tx, ty)
        return replace(
            self,
            bbox=translate_rect(self.bbox, tx, ty),
            rect=translate_rect(self.rect, tx, ty),
            blend_mode=self.blend_mode or parent_blend_mode,
            graphics_soft_mask=translated_soft_mask(self.graphics_soft_mask, tx, ty),
            dictionary=dictionary,
            matrix=matrix,
        )

    def to_data(self) -> dict[str, Any]:
        return item_fields(self)


class ControlItemBase:
    __slots__ = ()

    def page_box(self, scale: float = 1.0) -> tuple[float, float, float, float] | None:  # noqa: ARG002
        return None

    def to_data(self) -> dict[str, Any]:
        return item_fields(self)


@final
@dataclass(slots=True)
class ControlItem(ControlItemBase):
    kind: str
    seqno: int

    def translated(self, tx: float, ty: float, parent_blend_mode: str | None = None) -> Self:  # noqa: ARG002
        return replace(self)


@final
@dataclass(slots=True)
class ClipItem(ControlItemBase):
    kind = "clip"
    seqno: int
    path: Any
    fill_rule: Any

    @classmethod
    def from_data(cls, seqno: int, data: dict[str, Any]) -> Self:
        return cls(seqno, data.get("path"), data.get("fill_rule"))

    def translated(self, tx: float, ty: float, parent_blend_mode: str | None = None) -> Self:  # noqa: ARG002
        return replace(self, path=translated_path(self.path, tx, ty))


@final
@dataclass(slots=True)
class ScopeBeginItem(ControlItemBase):
    kind = "scope-begin"
    seqno: int
    path: Any

    @classmethod
    def from_data(cls, seqno: int, data: dict[str, Any]) -> Self:
        return cls(seqno, data.get("path"))

    def translated(self, tx: float, ty: float, parent_blend_mode: str | None = None) -> Self:  # noqa: ARG002
        return replace(self, path=translated_path(self.path, tx, ty))


@final
@dataclass(slots=True)
class GroupBeginItem(ControlItemBase):
    kind = "group-begin"
    seqno: int
    fill_opacity: Any
    soft_mask_alpha: Any
    blend_mode: str | None
    isolated: Any
    knockout: Any
    track_shape: Any
    alpha_is_shape: Any
    graphics_soft_mask: CapturedSoftMask | None
    # An isolated group's own colour space (11.6.6), as the blending space it names, or None
    # for a group that blends in its parent's; and an ICCBased CMYK space's profile.
    blending_space: BlendingSpace | None
    blending_profile: bytes | None

    __match_args__ = ("seqno", "isolated", "knockout")

    @classmethod
    def from_data(cls, seqno: int, data: dict[str, Any]) -> Self:
        space = data.get("group_color_space")
        return cls(
            seqno,
            data.get("fill_opacity"),
            data.get("soft_mask_alpha"),
            data.get("blend_mode"),
            data.get("group_isolated", True),
            data.get("group_knockout", False),
            data.get("group_track_shape", False),
            data.get("alpha_is_shape", False),
            data.get("graphics_soft_mask"),
            blending_space_of(space),
            blending_profile(space),
        )

    def translated(self, tx: float, ty: float, parent_blend_mode: str | None = None) -> Self:
        return replace(
            self,
            blend_mode=self.blend_mode or parent_blend_mode,
            graphics_soft_mask=translated_soft_mask(self.graphics_soft_mask, tx, ty),
        )

    def opacity(self) -> Any:
        opacity = self.fill_opacity
        mask = self.soft_mask_alpha
        if is_pdf_number(mask):
            opacity = (float(opacity) if is_pdf_number(opacity) else 1.0) * float(mask)
        return opacity


DisplayItem = (
    DisplayListItem
    | ImagePaintItem
    | PathPaintItem
    | GlyphRunItem
    | GlyphBitmapItem
    | ShadingItem
    | ClipItem
    | ScopeBeginItem
    | GroupBeginItem
    | ControlItem
)
CONTROL_KINDS = frozenset({"state-push", "state-pop", "group-end", "scope-end"})
DISPLAY_ITEM_PARSERS: dict[str, Callable[[int, dict[str, Any]], DisplayItem]] = {
    "clip": ClipItem.from_data,
    "scope-begin": ScopeBeginItem.from_data,
    "group-begin": GroupBeginItem.from_data,
    "glyph": GlyphBitmapItem.from_data,
    "shading": ShadingItem.from_data,
}


def display_item(kind: str, seqno: int, data: dict[str, Any] | None = None) -> DisplayItem:
    if data is None:
        data = {}
    parse = DISPLAY_ITEM_PARSERS.get(kind)
    if parse is not None:
        return parse(seqno, data)
    if kind in CONTROL_KINDS:
        return ControlItem(kind, seqno)
    return DisplayListItem(kind, seqno, data)


class PixelWindow:
    __slots__ = ("empty", "y0", "y1", "x0", "x1")

    def __init__(self) -> None:
        self.empty = True
        self.y0 = 0
        self.y1 = 0
        self.x0 = 0
        self.x1 = 0

    def __repr__(self) -> str:
        return f"{self.__class__.__qualname__}{self.bounds()!r}"

    def extend(self, y0: int, y1: int, x0: int, x1: int) -> None:
        if self.empty:
            self.empty = False
            self.y0 = y0
            self.y1 = y1
            self.x0 = x0
            self.x1 = x1
            return
        if y0 < self.y0:
            self.y0 = y0
        if y1 > self.y1:
            self.y1 = y1
        if x0 < self.x0:
            self.x0 = x0
        if x1 > self.x1:
            self.x1 = x1

    def extend_box(self, box: tuple[int, int, int, int]) -> None:
        x0, y0, x1, y1 = box
        self.extend(y0, y1, x0, x1)

    def bounds(self) -> tuple[int, ...]:
        return () if self.empty else (self.y0, self.y1, self.x0, self.x1)

    def within(self, box: tuple[int, int, int, int]) -> bool:
        """Whether the window lies inside box, as (x0, y0, x1, y1); an empty one does."""
        if self.empty:
            return True
        x0, y0, x1, y1 = box
        return x0 <= self.x0 and y0 <= self.y0 and self.x1 <= x1 and self.y1 <= y1

    def slices(self) -> tuple[slice, slice] | None:
        if self.empty:
            return None
        return slice(self.y0, self.y1), slice(self.x0, self.x1)


@dataclass(frozen=True, eq=False, slots=True)
class RasterGroup:
    pixels: bytearray
    view: UInt8Array = field(kw_only=True)
    composite_alpha: float | None = None
    blend_mode: str | None = None
    _: KW_ONLY
    backdrop: bytearray | None = None
    source_alpha: numpy.ndarray[Any, numpy.dtype[numpy.float32]] | None = None
    source_shape: numpy.ndarray[Any, numpy.dtype[numpy.float32]] | None = None
    knockout: bool = False
    alpha_is_shape: bool = False
    mask_alpha: SoftMaskPlane | None = None
    paint_window: PixelWindow = field(default_factory=PixelWindow)
    painted_boxes: list[tuple[int, int, int, int]] | None = None
    # For a layer holding one overprinting paint (raster_overprint), which of the pass's
    # three components the paint marks, the plate its spot colorants stand on (0 for none),
    # and whether it erases the components it does not mark, as a paint naming a spot that
    # does not overprint does; it composites them by the special blend mode of ISO 32000-2
    # 11.7.4.3.
    overprint: tuple[bool, bool, bool, int, bool] | None = None
    # The group's spot plates in a CMYK pass (raster_spots.SpotPlates), or None for none.
    spots: Any = None

    @property
    def source_scale(self) -> float:
        return clamp01(float(self.composite_alpha)) if is_pdf_number(self.composite_alpha) else 1.0


@dataclass(frozen=True, slots=True)
class RasterImage:
    pixels: bytes | bytearray | memoryview | numpy.ndarray[Any, Any]
    width: int
    height: int
    channels: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0 or self.channels <= 0:
            raise ValueError("raster dimensions and channel count must be positive")
        try:
            pixels = memoryview(self.pixels)
            if not pixels.c_contiguous or pixels.itemsize != 1:
                raise ValueError
            pixels = pixels.cast("B").toreadonly()
        except (TypeError, ValueError) as exc:
            raise ValueError("raster pixels must be a contiguous byte buffer") from exc
        if pixels.nbytes != self.width * self.height * self.channels:
            raise ValueError("raster byte length does not match its dimensions")
        object.__setattr__(self, "pixels", pixels)

    @property
    def stride(self) -> int:
        return self.width * self.channels

    @property
    def nbytes(self) -> int:
        return memoryview(self.pixels).nbytes

    def array(self) -> numpy.ndarray[Any, numpy.dtype[numpy.uint8]]:
        return uint8_image_view(self.pixels, (self.height, self.width, self.channels))


__all__ = (
    "DEFAULT_MITER_LIMIT",
    "ClipItem",
    "ControlItem",
    "DisplayItem",
    "DisplayListItem",
    "GlyphBitmapItem",
    "GlyphRunItem",
    "GroupBeginItem",
    "ImagePaintItem",
    "PaintItemBase",
    "ScopeBeginItem",
    "ShadingItem",
    "SpaceMode",
    "display_item",
    "flat_items",
    "LineCap",
    "LineJoin",
    "PathPaintItem",
    "PathPaintKind",
    "RasterImage",
    "RenderOptions",
    "is_plain_fill",
)
