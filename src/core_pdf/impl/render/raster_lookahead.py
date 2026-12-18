# SPDX-License-Identifier: AGPL-3.0-only

"""The DeviceCMYK colours and small images the display lists being painted are yet to
convert to sRGB, found ahead of their paint so that they are converted together.

Each conversion builds a littlecms transform, which costs about 2 ms whether it converts one
colour or thousands, so converting a page's colours as they are painted costs it once for
each. What is converted ahead is only found sooner: each paint still looks its colour or
image up, and converts it itself when it is not there.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import chain
from typing import TYPE_CHECKING, Any

from core_pdf.impl.base.geometry import clamp01
from core_pdf.impl.graphics.device_profiles import (
    CMYK_SRGB_MEMO_BATCH,
    cmyk_srgb_memo,
    component_byte,
    convert_cmyk_colors,
    pack_cmyk,
)
from core_pdf.impl.graphics.images import small_cmyk_image
from core_pdf.impl.render.model import (
    DisplayItem,
    GlyphBitmapItem,
    GlyphRunItem,
    ImagePaintItem,
    PathPaintItem,
    PathPaintKind,
)
from core_pdf.impl.spec.s_08_graphics.color_rendering import DEFAULT_COLOR_RENDERING
from core_pdf.impl.spec.s_08_graphics.image_spec import ImageSource

if TYPE_CHECKING:
    from core_pdf.impl.render.raster_support import PreparedImageCache

# The pixels of small images converted at a time (192 KiB of sRGB), so that the prepared
# images, held by a cache of far more, are there when they are painted.
IMAGE_BATCH_PIXELS = 1 << 16


def list_colors(items: Sequence[DisplayItem]) -> Iterator[int]:
    """The DeviceCMYK colours, packed, that painting items converts by blend.color_rgba: of
    what each item paints, not of every colour it carries, a filled path holding the
    stroking colour too."""
    seen: set[tuple[object, ...]] = set()
    last: object = None
    fills, strokes = PathPaintKind.FILL, PathPaintKind.STROKE
    colors: tuple[Any, ...]
    for item in items:
        if type(item) is GlyphRunItem:
            # Its glyphs share one colour.
            item = item.first  # noqa: PLW2901
        if type(item) is PathPaintItem:
            paint = item.paint_kind
            if paint is fills:
                # Runs of items share their style's colour object.
                if item.fill is last:
                    continue
                last = item.fill
                colors = (item.fill,)
            elif paint is strokes:
                colors = (item.stroke_color,)
            else:
                colors = (item.fill, item.stroke_color)
        elif type(item) is ImagePaintItem or type(item) is GlyphBitmapItem:
            colors = (item.fill,)
        else:
            continue
        for color in colors:
            if type(color) is not tuple or len(color) != 4:
                continue
            try:
                if color in seen:
                    continue
                seen.add(color)
                cyan, magenta, yellow, black = (component_byte(clamp01(float(c))) for c in color)
            except TypeError, ValueError, ArithmeticError:
                continue
            yield pack_cmyk(cyan, magenta, yellow, black)


def list_images(items: Sequence[DisplayItem]) -> Iterator[ImageSource]:
    """The small DeviceCMYK images items paint."""
    for item in items:
        if type(item) is ImagePaintItem:
            source = item.source
            if source is not None and small_cmyk_image(source):
                yield source


class Lookahead:
    """One raster's lists being painted, outermost first: the page's, and those of the groups,
    soft masks and tiling cells within it. Each list is read once, only as far as a batch
    needs, the next batch reading on from there. A raster's first colour, and its first small
    image, that needs a conversion is converted alone, as most pages with CMYK paint have
    black alone, and reading their lists would cost time and find nothing."""

    __slots__ = ("lists", "converted_color", "prepared_image")

    def __init__(self) -> None:
        self.lists: list[tuple[Iterator[int], Iterator[ImageSource]]] = []
        self.converted_color = False
        self.prepared_image = False

    def begin_list(self, items: Sequence[DisplayItem]) -> None:
        self.lists.append((list_colors(items), list_images(items)))

    def end_list(self) -> None:
        self.lists.pop()

    def convert_color(self, cyan: float, magenta: float, yellow: float, black: float) -> None:
        """Before a paint converts this colour by the default rendering: if it is not
        converted yet, convert it with those to come."""
        color = pack_cmyk(
            component_byte(cyan),
            component_byte(magenta),
            component_byte(yellow),
            component_byte(black),
        )
        known = cmyk_srgb_memo(DEFAULT_COLOR_RENDERING)
        if color in known:
            return
        if not self.converted_color:
            self.converted_color = True
            return
        batch = {color: None}
        # The innermost list paints first.
        for found in chain.from_iterable(colors for colors, _ in reversed(self.lists)):
            if found not in known:
                batch[found] = None
                if len(batch) == CMYK_SRGB_MEMO_BATCH:
                    break
        convert_cmyk_colors(list(batch))

    def image_batch(self, source: ImageSource, prepared: PreparedImageCache) -> list[ImageSource]:
        """Before source, which is not in prepared, is prepared: the small DeviceCMYK images
        to prepare together with it, itself first, or none."""
        if not small_cmyk_image(source):
            return []
        if not self.prepared_image:
            self.prepared_image = True
            return []
        batch = {id(source): source}
        pixels = 0
        for image in chain.from_iterable(images for _, images in reversed(self.lists)):
            if id(image) not in batch and prepared.get(id(image)) is None:
                batch[id(image)] = image
                pixels += image.dictionary["Width"] * image.dictionary["Height"]
                if pixels >= IMAGE_BATCH_PIXELS:
                    break
        return list(batch.values())
