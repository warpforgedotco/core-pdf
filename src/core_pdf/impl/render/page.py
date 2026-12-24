# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import sys
from collections.abc import Iterable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING, Any

lazy import numpy

from core_pdf.impl.base.arrays import uint8_image_view
from core_pdf.impl.base.diagnostics import Diagnostics, records
from core_pdf.impl.base.exceptions import PdfRasterTooLargeError
from core_pdf.impl.base.geometry import rect_tuple
from core_pdf.impl.capture.program import PageProgram
from core_pdf.impl.capture.records import CapturedPath
from core_pdf.impl.render.clipping import ClipState, DeviceGrid
from core_pdf.impl.render.commands import append_captured_program
from core_pdf.impl.render.display import DisplayList
from core_pdf.impl.render.model import (
    DisplayItem,
    DisplayListItem,
    GlyphRunItem,
    GroupBeginItem,
    PathPaintItem,
    PathPaintKind,
    RasterImage,
    RenderOptions,
    flat_items,
)
from core_pdf.impl.render.target import RasterTarget
from core_pdf.impl.spec.limits import current_limits
from core_pdf.impl.spec.s_07_syntax_primitives.coercion import is_pdf_number
from core_pdf.impl.spec.s_08_graphics.color_spec import DEVICE_CMYK
from core_pdf.impl.spec.s_11_transparency.blending_space import (
    OUTPUT_BLENDING_SPACE,
    blending_profile,
    blending_space_of,
    page_blending_space,
)
from core_pdf.impl.spec.standards import SemanticContext

if TYPE_CHECKING:
    from core_pdf.impl.document.pdf_page import PdfPage
    from core_pdf.impl.spec.s_08_graphics.color_spec import ColorSpace


def diagnostics_of(page: object) -> Diagnostics | None:
    """The diagnostics of the document page is of, if it is of one that keeps them."""
    recording = getattr(page, "recording", None)
    return None if recording is None else getattr(recording(), "diagnostics", None)


def raster_scale(value: float) -> float:
    scale = float(value)
    if not isfinite(scale) or scale <= 0.0:
        raise ValueError("raster scale must be a positive finite number")
    return scale


def pixel_dimension(length: float, scale: float) -> int:
    pixels = length * scale
    if not isfinite(pixels):
        raise PdfRasterTooLargeError(
            "PDF page raster dimensions exceed the supported numeric range"
        )
    return max(1, int(round(pixels)))


@dataclass(slots=True)
class RenderedPage:
    page_number: int
    width: float
    height: float
    rotate: int
    display_list: DisplayList
    metadata: dict[str, Any] = field(default_factory=dict)
    semantic_context: SemanticContext | None = field(default=None, kw_only=True)
    user_unit: float = field(default=1.0, kw_only=True)
    # The diagnostics of the document the page is of, which drawing it records in.
    diagnostics: Diagnostics | None = field(default=None, kw_only=True, repr=False, compare=False)

    __match_args__ = ("page_number", "width", "height", "rotate", "display_list", "metadata")

    __hash__ = None  # type: ignore[assignment]

    def recording(self) -> AbstractContextManager[object]:
        diagnostics = self.diagnostics
        return nullcontext() if diagnostics is None else diagnostics.recording(self.page_number)

    def render_items(
        self, crop: tuple[float, float, float, float] | None, *, scale: float = 1.0
    ) -> list[DisplayItem] | tuple[DisplayItem, ...]:
        if crop is None:
            return self.display_list.items
        selected: list[DisplayItem] = []
        for item in self.display_list.items:
            if type(item) is DisplayListItem and item.kind == "text":
                continue
            if type(item) is GlyphRunItem:
                # Each glyph is a fill with a box, kept as its own item would be.
                kept = [
                    index
                    for index, box in enumerate(map(rect_tuple, item.bboxes))
                    if box is None
                    or not (
                        box[2] <= crop[0]
                        or box[0] >= crop[2]
                        or box[3] <= crop[1]
                        or box[1] >= crop[3]
                    )
                ]
                if kept:
                    selected.append(item if len(kept) == len(item) else item.chosen(kept))
                continue
            if (
                type(item) is PathPaintItem
                and item.paint_kind is PathPaintKind.FILL
                and item.bbox is not None
            ):
                # PathPaintItem.page_box of a fill with a box: the box, unpadded.
                box = rect_tuple(item.bbox)
            else:
                box = item.page_box(scale)
            always_render = box is None
            outside_crop = box is not None and (
                box[2] <= crop[0] or box[0] >= crop[2] or box[3] <= crop[1] or box[1] >= crop[3]
            )
            if always_render or not outside_crop:
                selected.append(item)
        return selected

    def resolve_effective_crop(
        self, crop: tuple[float, float, float, float] | None = None
    ) -> tuple[float, float, float, float] | None:
        value: object = crop if crop is not None else self.metadata.get("crop")
        if value is None:
            value = self.metadata.get("media_box")
        parsed = rect_tuple(value)
        if parsed is not None:
            x0, y0, x1, y1 = parsed
            if x1 > x0 and y1 > y0:
                return x0, y0, x1, y1
        return None

    def unrotated_raster_size(
        self, scale: float = 1.0, *, crop: tuple[float, float, float, float] | None = None
    ) -> tuple[int, int]:
        scale = raster_scale(scale)
        effective_crop = self.resolve_effective_crop(crop)
        if effective_crop is not None:
            device_scale = scale * self.user_unit
            width = pixel_dimension(effective_crop[2] - effective_crop[0], device_scale)
            height = pixel_dimension(effective_crop[3] - effective_crop[1], device_scale)
            return width, height
        return (pixel_dimension(self.width, scale), pixel_dimension(self.height, scale))

    def validate_raster_size(
        self,
        scale: float = 1.0,
        max_pixels: int | None = None,
        *,
        crop: tuple[float, float, float, float] | None = None,
    ) -> None:
        width, height = self.unrotated_raster_size(scale, crop=crop)
        pixels = width * height
        # More than a buffer can index, whatever the caller allows.
        if pixels * 4 > sys.maxsize:
            raise PdfRasterTooLargeError(
                "PDF page raster dimensions exceed the supported numeric range"
            )
        if max_pixels is None or max_pixels <= 0:
            # What the document is read under, for a caller that names no maximum.
            max_pixels = current_limits().max_raster_pixels
        if pixels > max_pixels:
            raise PdfRasterTooLargeError(
                "PDF page would render to too many pixels for safe processing: "
                f"page={self.page_number}, pixels={pixels}, maximum={max_pixels}. "
                "Try splitting the PDF, reducing the page dimensions, or using a lower render DPI."
            )

    @records
    def rasterize(
        self,
        *,
        background: tuple[int, int, int, int] = (255, 255, 255, 0),
        scale: float = 1.0,
        max_pixels: int | None = None,
        crop: tuple[float, float, float, float] | None = None,
    ) -> RasterImage:
        scale = raster_scale(scale)
        self.validate_raster_size(scale, max_pixels, crop=crop)
        crop = self.resolve_effective_crop(crop)
        if crop is not None:
            crop_x0, crop_y0, crop_x1, crop_y1 = crop
        else:
            crop_x0 = 0.0
            crop_y0 = 0.0
            crop_y1 = self.height / self.user_unit
        width, height = self.unrotated_raster_size(scale, crop=crop)
        device_scale = scale * self.user_unit
        background_bytes = bytes(background)
        pixels = bytearray(background_bytes) * (width * height)
        page_pixels = uint8_image_view(pixels, (height, width, 4))

        page_group_alpha = self.metadata.get("group_alpha")
        if not is_pdf_number(page_group_alpha):
            page_group_alpha = None
        raster_target = RasterTarget(
            pixels,
            page_group_alpha,
            clip=ClipState(DeviceGrid(crop_x0, crop_y0, crop_y1, device_scale, width, height)),
            page_view=page_pixels,
            semantic_context=self.semantic_context,
        )
        rotate = self.rotate % 360
        raster_target.group_member_boxes = self.display_list.group_member_boxes
        raster_target.overprint_enabled = self.metadata.get("overprint") != "ignore"
        raster_target.overprints = self.metadata.get("overprints", True) is not False
        items = self.render_items(crop, scale=device_scale)
        page_group = page_space_group(self.metadata.get("group_color_space"))
        if page_group is not None and raster_target.switches_space(page_group):
            raster_target.paint_space_group(page_group, items)
        else:
            raster_target.paint_items(items)
        while len(raster_target.buffer_stack) > 1:
            raster_target.composite_group(raster_target.pop_group())
        # The pattern fills' zeroed pages are kept only while the page paints.
        raster_target.pattern_scratch.clear()
        if rotate in {90, 180, 270}:
            quarter_turns = {90: -1, 180: 2, 270: 1}[rotate]
            source_view = uint8_image_view(raster_target.pixels, (height, width, 4))
            rotated = bytearray(numpy.ascontiguousarray(numpy.rot90(source_view, k=quarter_turns)))
            result = RasterImage(
                rotated,
                height if rotate in {90, 270} else width,
                width if rotate in {90, 270} else height,
                4,
            )
        else:
            result = RasterImage(raster_target.pixels, width, height, 4)
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "width": self.width,
            "height": self.height,
            "user_unit": self.user_unit,
            "rotate": self.rotate,
            "display_list": [
                {"kind": item.kind, "seqno": item.seqno, "data": item.to_data()}
                for item in flat_items(self.display_list.items)
            ],
            "metadata": dict(self.metadata),
        }


def page_space_group(color_space: ColorSpace | None) -> GroupBeginItem | None:
    """The page group as an isolated group of its blending space (11.4.7), for a page whose
    Group entry names a space other than DeviceRGB; the page's paint goes into it, and its
    colour is converted to sRGB when it composites onto the page."""
    space = page_blending_space(blending_space_of(color_space))
    if space == OUTPUT_BLENDING_SPACE:
        return None
    profile = blending_profile(color_space)
    return GroupBeginItem(-1, None, None, None, True, False, False, False, None, space, profile)


def simulates_overprint(color_space: ColorSpace | None) -> bool:
    """Whether overprint simulation changes the space a page whose group has color_space
    composites in to DeviceCMYK: a page with no group colour space, which composites in the
    output device's. A CMYK page group composites in CMYK already, and in an RGB or gray one
    overprinting changes nothing (ISO 32000-2 11.7.4.5, Table 146), so such a page renders
    as it is."""
    return blending_space_of(color_space) is None


def overprint_simulated(page: Any, options: RenderOptions, program: PageProgram) -> bool:
    """Whether page, whose program is program, composites in DeviceCMYK for its overprinting
    under options.overprint: "simulate", or "auto" in a PDF/X document, on a page that
    overprints and has no group colour space (simulates_overprint). Whether the document is
    PDF/X, which may parse its XMP, is asked only of a page that overprints."""
    mode = options.overprint
    if not program.overprints or mode not in {"simulate", "auto"}:
        return False
    if mode == "auto":
        document = getattr(page, "document", None)
        if document is None or not document.is_pdfx:
            return False
    return simulates_overprint(page.resolve_transparency_group_space())


def simulation_program(page: Any, program: PageProgram) -> PageProgram | None:
    """program captured for a DeviceCMYK page group, as overprint simulation composites the
    page in: program itself if it was, or the page captured again with what program was
    captured with -- its hidden layers, options, fields and annotations
    (PageProgram.capture_settings) -- never others;
    None for a program built otherwise, which then renders without simulation. Capturing
    for the CMYK page is needed, not a choice: there a paint keeps its CMYK, a Separation or
    DeviceN naming process colorants paints its tints, and a spot that does not overprint
    erases the plates it does not name (graphics.overprint), none of which a capture for
    sRGB records."""
    if program.cmyk_page:
        return program
    settings = program.capture_settings
    if settings is None:
        return None
    return page.get_page_program(
        hidden_layers=settings.hidden_layers,
        options=settings.options,
        fields=settings.fields,
        annotations=settings.annotations,
        cmyk_page=True,
    )


@records
def compose_page(
    page: PdfPage,
    options: RenderOptions | None = None,
    *,
    page_program: PageProgram | None = None,
    fields: Iterable[Any] | None = None,
    annotations: Iterable[Any] | None = None,
    semantic_context: SemanticContext | None = None,
    simulate_overprint: bool | None = None,
) -> RenderedPage:
    """The page's display list. simulate_overprint: composite the page in DeviceCMYK, unless
    its group already does; None, the default, decides it from options.overprint
    (overprint_simulated), so every caller renders a mode the same. A page that simulates
    paints page_program as simulation_program captures it for its DeviceCMYK page."""
    options = options or RenderOptions()
    fields = tuple(fields) if fields is not None else None
    annotations = tuple(annotations) if annotations is not None else None
    capture_inputs: dict[str, Any] = {}
    if fields is not None:
        capture_inputs["fields"] = fields
    if annotations is not None:
        capture_inputs["annotations"] = annotations
    if page_program is None:
        page_program = page.get_page_program(**capture_inputs)
    if simulate_overprint is None:
        simulate_overprint = overprint_simulated(page, options, page_program)
    media_box = getattr(page, "media_box", None) or (0.0, 0.0, page.width, page.height)
    x0, y0, x1, y1 = media_box
    width = max(0.0, x1 - x0)
    height = max(0.0, y1 - y0)
    user_unit = float(getattr(page, "user_unit", 1.0))
    display_list = DisplayList(width=width, height=height)
    group_space = page.resolve_transparency_group_space()
    cmyk_page = simulate_overprint and simulates_overprint(group_space)
    if cmyk_page:
        simulated = simulation_program(page, page_program)
        if simulated is None:
            cmyk_page = False
        else:
            page_program = simulated
            group_space = DEVICE_CMYK

    if page_program is None:
        raise ValueError("compose_page requires the canonical page program")
    selected_appearances = tuple(
        appearance
        for appearance in page_program.appearances
        if (options.include_layers if appearance.kind == "widget" else options.include_annotations)
    )
    if selected_appearances:
        display_list.append("scope-begin", -1)
    append_captured_program(display_list, page_program.body, include_text=options.include_text)
    if selected_appearances:
        display_list.append("scope-end", -1)
    rendered_appearances: set[int] = set()
    for appearance_group in selected_appearances:
        clip_path = CapturedPath()
        ax0, ay0, ax1, ay1 = appearance_group.clip_bbox
        clip_path.rect(ax0, ay0, ax1 - ax0, ay1 - ay0)
        display_list.append("scope-begin", -1, path=clip_path)
        append_captured_program(
            display_list, appearance_group.program, include_text=options.include_text
        )
        display_list.append("scope-end", -1)
        rendered_appearances.add(id(appearance_group.source))

    if options.include_layers:
        field_records = fields
        if field_records is None:
            try:
                field_records = tuple(page.get_fields())
            except ValueError:
                field_records = ()
        for field in field_records:
            widget = field.widget or field.dict
            rect = field.rect
            appearance = None
            if isinstance(widget, dict):
                appearance = widget.get("AP")
            if rect is None:
                continue
            display_list.append(
                "widget",
                -1,
                name=field.name,
                field_type=field.type,
                value=field.value_text,
                rect=rect,
                widget=dict(widget) if isinstance(widget, dict) else {},
                appearance=appearance,
                appearance_rendered=id(widget) in rendered_appearances,
            )
    if options.include_annotations:
        annotation_records = annotations
        if annotation_records is None:
            annotation_records = tuple(page.get_annotations())
        for annot in annotation_records:
            appearance = annot.dict.get("AP") if isinstance(annot.dict, dict) else None
            display_list.append(
                "annotation",
                -1,
                subtype=annot.subtype,
                rect=annot.rect,
                contents=annot.contents,
                appearance=appearance,
                appearance_rendered=id(annot.dict) in rendered_appearances,
            )
    return RenderedPage(
        semantic_context=semantic_context,
        diagnostics=diagnostics_of(page),
        page_number=getattr(page, "page_number", 0),
        width=width * user_unit,
        height=height * user_unit,
        user_unit=user_unit,
        rotate=(getattr(page, "rotation", 0) + options.rotate) % 360,
        display_list=display_list,
        metadata={
            "crop": options.crop,
            "media_box": media_box,
            "group_alpha": (page.resolve_transparency_group_alpha()),
            "group_color_space": group_space,
            "overprint": options.overprint,
            "overprints": page_program.overprint_on,
        },
    )


__all__ = ("RenderedPage", "compose_page", "simulates_overprint")
