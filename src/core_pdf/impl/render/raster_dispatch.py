# SPDX-License-Identifier: AGPL-3.0-only

"""RasterTarget methods: painting a display list: each item goes to the handler for its type.

Each function takes the target as self; RasterTarget lists them as its methods.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import replace
from typing import TYPE_CHECKING, Any

from core_pdf.impl.capture.records import CapturedPath
from core_pdf.impl.render.blend import declared_blend, resolve_constant_alpha, scale_rgba_alpha
from core_pdf.impl.render.model import (
    ClipItem,
    ControlItem,
    DisplayItem,
    GlyphBitmapItem,
    GlyphRunItem,
    GroupBeginItem,
    ImagePaintItem,
    PaintItemBase,
    PathPaintItem,
    PathPaintKind,
    ScopeBeginItem,
    ShadingItem,
    SpaceMode,
    flat_items,
    is_plain_fill,
)
from core_pdf.impl.render.raster_coverage import paint_glyph_run
from core_pdf.impl.render.raster_images import blit_image
from core_pdf.impl.render.raster_spaces import group_members
from core_pdf.impl.render.raster_support import EMPTY_PIXEL_BOX, PixelBox, resolve_soft_mask
from core_pdf.impl.spec.citations import cites
from core_pdf.impl.spec.s_07_syntax_primitives.coercion import is_pdf_number

if TYPE_CHECKING:
    from core_pdf.impl.render.target import RasterTarget


def paint_items(
    self: RasterTarget,
    items: Sequence[DisplayItem],
    *,
    translation: tuple[float, float] | None = None,
    parent_blend_mode: str | None = None,
    clip_path: CapturedPath | None = None,
) -> None:
    lookahead = self.resources.lookahead
    lookahead.begin_list(items)
    try:
        if translation is None:
            iterator = iter(items)
            for item in iterator:
                if type(item) is GlyphRunItem:
                    self.paint_glyph_run(item)
                    continue
                if type(item) is GroupBeginItem and self.switches_space(item):
                    self.paint_space_group(item, group_members(iterator))
                    continue
                self.paint_item(item)
            return
        self.push_scope(clip_path.translated(*translation) if clip_path is not None else None)
        try:
            # A glyph run is moved as its glyphs' items.
            translated = (
                item.translated(*translation, parent_blend_mode) for item in flat_items(items)
            )
            for item in translated:
                if type(item) is GroupBeginItem and self.switches_space(item):
                    self.paint_space_group(item, group_members(translated))
                    continue
                self.paint_item(item)
        finally:
            self.pop_scope()
    finally:
        lookahead.end_list()


def paint_item(self: RasterTarget, item: DisplayItem) -> None:
    overprint = None
    apart: tuple[Any, Any] | None = None
    # In a DeviceCMYK group, a paint may overprint components (raster_overprint).
    if (
        self.space_mode is not SpaceMode.RGB
        and self.space_mode is not SpaceMode.GRAY
        and self.overprint_enabled
        and isinstance(item, PaintItemBase)
    ):
        if type(item) is PathPaintItem and item.paint_kind is PathPaintKind.FILL_STROKE:
            # A fill and stroke whose fill or stroke overprints in this pass paints them one
            # after the other, inside its elementary group if it has one; where shape is
            # tracked, paint_typed_path's knockout group paints them, and each overprints.
            channels = self.fill_stroke_channels(item)
            if self.group_source_shape is None and (
                channels != (None, None) or self.paints_apart(item)
            ):
                apart = channels
        else:
            overprint = self.overprint_channels(item)
    # A glyph erasing the spot plates of a knockout group composites them with the group's
    # initial ones, in its elementary group (raster_spots): it takes no fast path there.
    erases = self.buffer_stack[-1].spots is not None and self.erases_plates(item)
    if (
        overprint is None
        and apart is None
        and type(item) is PathPaintItem
        and item.edge_array is not None
        and not (erases and self.buffer_stack[-1].knockout)
        and self.paint_glyph_fill(item)
    ):
        if erases:
            self.erase_under(item)
        return
    if isinstance(item, PaintItemBase):
        previous_shape_state = self.paint_alpha_is_shape, self.shape_alpha
        self.paint_alpha_is_shape = item.alpha_is_shape
        self.shape_alpha = 1.0
        try:
            knockout = self.buffer_stack[-1].knockout
            mask = item.graphics_soft_mask
            mask_alpha = resolve_soft_mask(self, mask) if mask is not None else None
            fillstroke = (
                isinstance(item, PathPaintItem) and item.paint_kind is PathPaintKind.FILL_STROKE
            )
            elementary_group = knockout or mask_alpha is not None
            boxes = self.buffer_stack[-1].painted_boxes
            skip_box = None
            if knockout and boxes is not None and mask_alpha is None and is_plain_fill(item):
                # A plain fill painting pixels no earlier member touched needs no
                # elementary group.
                clipped = self.clip.clipped_pixel_box(item.bbox)
                if clipped is None:
                    skip_box = EMPTY_PIXEL_BOX
                else:
                    skip_box = clipped[1]
                    if skip_box != EMPTY_PIXEL_BOX:
                        x0, y0, x1, y1 = skip_box
                        for bx0, by0, bx1, by1 in boxes:
                            if x0 < bx1 and bx0 < x1 and y0 < by1 and by0 < y1:
                                skip_box = None
                                break
                if skip_box is not None:
                    elementary_group = False
            if (
                elementary_group
                and knockout
                and mask_alpha is None
                and overprint is None
                and not erases
                and self.knockout_glyph_fill(item)
            ):
                return
            if not elementary_group:
                try:
                    self.paint_member(item, apart, overprint)
                finally:
                    if skip_box is not None:
                        self.record_knockout_paint(skip_box)
                return
            # The group may copy the backdrop only where the item paints; one that paints
            # outside the box its copy holds is painted again on a copy of the whole
            # backdrop, so the pixels are the same either way.
            sync_box = self.elementary_sync_box(item)
            # A fill and stroke painted by paint_typed_path takes the mask in each part's
            # own paint_item; painted apart here, in this group.
            group_mask = None if fillstroke and apart is None else mask_alpha
            limit = self.push_scratch_group(
                None,
                None,
                track_shape=mask_alpha is not None,
                mask_alpha=group_mask,
                alpha_is_shape=self.paint_alpha_is_shape,
                sync_box=sync_box,
            )
            try:
                self.paint_member(item, apart, overprint)
            except BaseException:
                self.composite_group(self.pop_group())
                raise
            group = self.pop_group()
            if limit is None or group.paint_window.within(limit):
                self.composite_group(group)
            else:
                self.paint_alpha_is_shape = item.alpha_is_shape
                self.shape_alpha = 1.0
                self.push_scratch_group(
                    None,
                    None,
                    track_shape=mask_alpha is not None,
                    mask_alpha=group_mask,
                    alpha_is_shape=self.paint_alpha_is_shape,
                )
                try:
                    self.paint_member(item, apart, overprint)
                finally:
                    self.composite_group(self.pop_group())
        finally:
            self.paint_alpha_is_shape, self.shape_alpha = previous_shape_state
        return
    self.paint_display_item(item)


def elementary_sync_box(self: RasterTarget, item: PaintItemBase) -> PixelBox | None:
    """The pixel box a fill or a stroke paints inside, its clipped box, for paint_item to
    copy only that much of the backdrop into its elementary group, EMPTY_PIXEL_BOX for one
    clipped away; None, for a copy of the whole backdrop, for any other item. A stroke's
    box is its path's and as far as its pen reaches from it (PathPaintItem.page_box)."""
    if type(item) is not PathPaintItem:
        return None
    bbox = item.bbox
    if type(bbox) is not tuple or len(bbox) != 4:
        return None
    if item.paint_kind is not PathPaintKind.FILL:
        bbox = item.page_box(self.scale)
        if bbox is None:
            return None
    clipped = self.clip.clipped_pixel_box(bbox)
    return clipped[1] if clipped is not None else EMPTY_PIXEL_BOX


def paint_member(
    self: RasterTarget, item: DisplayItem, apart: tuple[Any, Any] | None, overprint: Any
) -> None:
    """Paint item as paint_item does once any group for it is open: its fill and stroke
    apart, overprinting, or by its type's handler, erasing the spot plates under it when it
    does not overprint (raster_spots)."""
    if apart is not None:
        assert type(item) is PathPaintItem
        self.paint_fill_stroke_apart(item, *apart)
    elif overprint is None:
        self.paint_display_item(item)
        if self.buffer_stack[-1].spots is not None and self.erases_plates(item):
            self.erase_under(item)
    else:
        assert isinstance(item, PaintItemBase)
        self.paint_overprinting(item, overprint)


def paint_display_item(self: RasterTarget, item: DisplayItem) -> None:
    handler = PAINT_HANDLERS.get(type(item))
    if handler is not None:
        handler(self, item)


def paint_scope_begin(self: RasterTarget, item: ScopeBeginItem) -> None:
    path = item.path
    self.push_scope(path if isinstance(path, CapturedPath) else None)


def paint_clip(self: RasterTarget, item: ClipItem) -> None:
    path = item.path
    if isinstance(path, CapturedPath):
        self.clip.push(path, item.fill_rule or "nonzero")


def paint_control(self: RasterTarget, item: ControlItem) -> None:
    match item.kind:
        case "scope-end":
            self.pop_scope()
        case "state-push":
            self.clip_stack.append(self.clip.depth)
        case "state-pop":
            if self.clip_stack:
                self.clip.restore(self.clip_stack.pop())
            else:
                self.clip.restore(self.clip_floor)
        case "group-end" if len(self.buffer_stack) > self.group_floor:
            self.composite_group(self.pop_group())


def paint_group_begin(self: RasterTarget, item: GroupBeginItem) -> None:
    opacity = item.opacity()
    isolated = item.isolated
    knockout = item.knockout
    graphics_mask = item.graphics_soft_mask
    group_mask_alpha = resolve_soft_mask(self, graphics_mask) if graphics_mask is not None else None
    region = self.knockout_group_region(item) if not isolated and knockout else None
    if not isolated and (not knockout or region is not None):
        self.push_scratch_group(
            opacity,
            item.blend_mode,
            track_shape=item.track_shape,
            mask_alpha=group_mask_alpha,
            alpha_is_shape=item.alpha_is_shape,
            region=region,
        )
    else:
        self.push_group(
            bytearray(self.width * self.height * 4),
            opacity,
            item.blend_mode,
            isolated=isolated,
            knockout=knockout,
            alpha_is_shape=item.alpha_is_shape,
            track_shape=item.track_shape,
            mask_alpha=group_mask_alpha,
        )


def paint_glyph_bitmap(self: RasterTarget, item: GlyphBitmapItem) -> None:
    if item.visible is False:
        return
    rgba = self.item_fill_rgba(item)
    self.set_shape_alpha(rgba[3] / 255.0)
    self.draw_glyph_bitmap(
        item.bbox,
        item.bitmap,
        rgba,
        declared_blend(item.blend_mode),
        item.bitmap_width,
        item.bitmap_height,
    )


def paint_shading_item(self: RasterTarget, item: ShadingItem) -> None:
    self.set_shape_alpha(resolve_constant_alpha(item.fill_opacity, item.soft_mask_alpha))
    self.paint_shading(item, declared_blend(item.blend_mode))


def stroke_shows_fill(item: PathPaintItem, blend_mode: str | None) -> bool:
    """Whether the stroke of a fill and stroke, painted after its fill, would show the fill
    under it: it blends with what it covers, or is neither opaque nor absent. An opaque
    stroke in the Normal mode hides the fill whichever way the two are painted, and one of
    no opacity is left out, as MuPDF leaves it."""
    if blend_mode is not None:
        return True
    return 0.0 < resolve_constant_alpha(item.stroke_opacity, item.soft_mask_alpha) < 1.0


@cites(
    "ISO 32000-2",
    "11.7.4.4",
    introduced="1.4",
    rule="a fill and stroke is a non-isolated knockout group: its stroke replaces its fill",
)
def paint_fill_stroke_group(self: RasterTarget, item: PathPaintItem) -> None:
    """Paint a fill and stroke as the knockout group it is: the fill, then the stroke over
    the group's backdrop where it reaches, each with its own opacity and blend mode.

    Where no shape is tracked, the group is a copy of the backdrop only in the box the fill
    and stroke reach, on the scratch planes of its depth, and the fill, the group's first
    paint, is painted on that copy itself, as paint_item paints a plain fill no earlier
    member is under; a paint found outside the box is painted again in a group of the whole
    page."""
    fill = replace(item, paint_kind=PathPaintKind.FILL)
    stroke = replace(item, paint_kind=PathPaintKind.STROKE)
    parts = (fill, stroke)
    box = item.page_box(self.scale) if self.group_source_shape is None else None
    if box is not None:
        clipped = self.clip.clipped_pixel_box(box)
        if clipped is None:
            return
        region = clipped[1]
        self.push_scratch_group(
            None, None, track_shape=False, mask_alpha=None, alpha_is_shape=False, region=region
        )
        try:
            if item.fill_pattern is None:
                self.paint_member(fill, None, None)
                self.record_knockout_paint(region)
            else:
                self.paint_item(fill)
            self.paint_item(stroke)
        except BaseException:
            self.composite_group(self.pop_group())
            raise
        group = self.pop_group()
        if group.paint_window.within(region):
            self.composite_group(group)
            return
    self.push_group(bytearray(len(self.pixels)), None, None, isolated=False, knockout=True)
    try:
        for part in parts:
            self.paint_item(part)
    finally:
        self.composite_group(self.pop_group())


def paint_typed_path(self: RasterTarget, item: PathPaintItem) -> None:
    path = item.path
    if type(path) is not CapturedPath:
        return
    blend_mode = declared_blend(item.blend_mode)
    soft_mask_alpha = item.soft_mask_alpha
    paint_kind = item.paint_kind
    if paint_kind is PathPaintKind.FILL_STROKE and (
        self.group_source_shape is not None or stroke_shows_fill(item, blend_mode)
    ):
        paint_fill_stroke_group(self, item)
        return
    if paint_kind is not PathPaintKind.STROKE:
        rgba = self.item_fill_rgba(item)
        self.set_shape_alpha(rgba[3] / 255.0)
        if item.fill_pattern is None or not self.paint_fill_pattern(item, blend_mode):
            edge_array = item.edge_array
            self.fill_path(
                path,
                rgba,
                blend_mode,
                item.fill_rule,
                bbox=item.bbox if edge_array is not None else None,
                edge_array=edge_array,
            )
    if paint_kind is not PathPaintKind.FILL:
        stroke_rgba = self.paint_rgba(item.stroke_color, item.stroke_opacity)
        if is_pdf_number(soft_mask_alpha):
            stroke_rgba = scale_rgba_alpha(stroke_rgba, soft_mask_alpha)
        self.set_shape_alpha(stroke_rgba[3] / 255.0)
        if item.stroke_pattern is not None and self.paint_stroke_pattern(item, blend_mode):
            return
        self.stroke_path(
            path,
            item.line_width,
            stroke_rgba,
            item.dash_pattern,
            blend_mode,
            item.line_cap,
            item.line_join,
            item.miter_limit,
            item.stroke_matrix,
        )


PAINT_HANDLERS: dict[type, Callable[[RasterTarget, Any], None]] = {
    PathPaintItem: paint_typed_path,
    ImagePaintItem: blit_image,
    GlyphBitmapItem: paint_glyph_bitmap,
    GlyphRunItem: paint_glyph_run,
    ShadingItem: paint_shading_item,
    ScopeBeginItem: paint_scope_begin,
    ClipItem: paint_clip,
    GroupBeginItem: paint_group_begin,
    ControlItem: paint_control,
}
