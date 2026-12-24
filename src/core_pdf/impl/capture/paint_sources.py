# SPDX-License-Identifier: AGPL-3.0-only

"""TextState methods: the colors and patterns paint takes.

Each function takes the state as self; TextState lists them as its methods.
"""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING

from core_pdf.impl.base.diagnostics import LIMIT, MALFORMED, report
from core_pdf.impl.base.types import MISSING, MissingObject
from core_pdf.impl.capture.records import PatternPaint, ShadingPattern, TilingPattern
from core_pdf.impl.graphics.color import color_operands_to_cmyk, color_operands_to_srgb
from core_pdf.impl.graphics.color_spec import GRAY_RGB_KINDS
from core_pdf.impl.graphics.overprint import (
    ALL_PROCESS,
    SPOT,
    knockout_marks,
    names_spot,
    overprint_marks,
    paints_tints,
    process_color,
    raw_overprint_marks,
    shading_space,
)
from core_pdf.impl.spec.citations import cites
from core_pdf.impl.spec.s_07_content import model
from core_pdf.impl.spec.s_07_content.interpreter import ContentInterpreter
from core_pdf.impl.spec.s_08_graphics.color import color_space_paints
from core_pdf.impl.spec.s_08_graphics.color_rendering import override_color_rendering
from core_pdf.impl.spec.s_08_graphics.default_spaces import (
    DEFAULT_SPACE_KEYS,
    clip_to_ranges,
    remap_color_space,
)
from core_pdf.impl.spec.s_08_graphics.matrix import IDENTITY_MATRIX

if TYPE_CHECKING:
    from core_pdf.impl.capture.recording import TextState
    from core_pdf.impl.spec.s_07_content.interpreter import ContentOperands


def initial_pattern(self: TextState, *, stroke: bool) -> bool:
    space = self.graphics.stroke_space if stroke else self.graphics.fill_space
    pattern = self.graphics.stroke_pattern if stroke else self.graphics.fill_pattern
    return space.kind == "Pattern" and pattern is None


def capture_color(self: TextState, *, stroke: bool) -> tuple[float, ...] | None:
    graphics = self.graphics
    if stroke:
        color = graphics.stroke_color
        spec = graphics.stroke_space
    else:
        color = graphics.fill_color
        spec = graphics.fill_space
    if color is None or spec is None:
        return color
    intent = graphics.render_intent
    black_point = graphics.black_point_compensation
    # Consecutive paints usually reuse the very same color and space objects.
    last = self.last_stroke_color if stroke else self.last_fill_color
    if (
        last is not None
        and last[0] is spec
        and last[1] is color
        and last[2] == intent
        and last[3] == black_point
    ):
        return last[4]
    original_spec, original_color = spec, color
    if self.paint_ancestors is not None:
        # A device colour, or a special space's device base, is the nearest CIE-based
        # ancestor group's where it is painted, wherever it was set (11.7.2).
        remapped = self.paint_space(spec)
        if remapped is not spec:
            if spec.kind in DEFAULT_SPACE_KEYS:
                color = clip_to_ranges(remapped, color)
            spec = remapped
    if not color_space_paints(spec):
        return color
    cmyk = self.capture_cmyk
    profile = self.capture_cmyk_profile
    key = (id(spec), color, intent, black_point, cmyk, profile)
    caches = self.caches
    previous = caches.capture_colors.get(key)
    if previous is not None:
        result = previous[1]
    else:
        converted: tuple[float, ...] | None = None
        if cmyk and spec.kind not in GRAY_RGB_KINDS:
            # A CMYK blending space takes a colour that comes down to CMYK as that CMYK, of
            # its own profile.
            converted = color_operands_to_cmyk(
                spec, color, profile, rendering=graphics.color_rendering
            )
        if converted is None:
            converted = color_operands_to_srgb(
                spec, list(color), rendering=graphics.color_rendering
            )
        result = converted if converted is not None else color
        caches.capture_colors.put(key, (spec, result))
    memo = (original_spec, original_color, intent, black_point, result)
    if stroke:
        self.last_stroke_color = memo
    else:
        self.last_fill_color = memo
    return result


def set_color_space(self: TextState, operands: ContentOperands, *, stroke: bool) -> None:
    """cs and CS, noting a space that names a spot colorant, or a Pattern space whose
    underlying space does (uses_spot); the colour operators themselves stay native."""
    ContentInterpreter.set_color_space(self, operands, stroke=stroke)
    if self.uses_spot:
        return
    graphics = self.graphics
    space = graphics.stroke_space if stroke else graphics.fill_space
    if names_spot(space.base if space is not None and space.kind == "Pattern" else space):
        self.uses_spot = True


def note_raw_spot(self: TextState, space: object) -> None:
    """Note an image's or a shading's ColorSpace entry, a resolved PDF object, that names a
    spot colorant (uses_spot)."""
    marks = raw_overprint_marks(space, device=True)
    if marks is not None and marks & SPOT:
        self.uses_spot = True


def capture_overprint(self: TextState, *, stroke: bool) -> int | None:
    """The process components a paint with the current stroking or nonstroking colour
    marks while that overprint parameter is on (graphics.overprint.overprint_marks), or
    ALL_PROCESS for all four. With it off, None, or in a CMYK blending space, where its
    spots have plates, knockout_marks of a space naming a spot colorant."""
    graphics = self.graphics
    on = graphics.stroke_overprint if stroke else graphics.fill_overprint
    if not on and not self.capture_cmyk:
        return None
    space = graphics.stroke_space if stroke else graphics.fill_space
    pattern = graphics.stroke_pattern if stroke else graphics.fill_pattern
    if space is not None and space.kind == "Pattern":
        # A shading pattern paints as its shading would with sh (11.6.7): it marks what
        # the shading's colour space, remapped where it paints, names.
        if not isinstance(pattern, model.ShadingPattern):
            return self.overprint_result(None, on=bool(on))
        marks = raw_overprint_marks(
            shading_space(self.capture_shading_dictionary(pattern.dictionary)),
            device=self.capture_device,
        )
    else:
        marks = overprint_marks(
            space,
            graphics.stroke_color if stroke else graphics.fill_color,
            graphics.overprint_mode,
            current_color=True,
            device=self.capture_device,
        )
    return self.overprint_result(marks, on=bool(on))


def overprint_result(self: TextState, marks: int | None, *, on: bool) -> int | None:
    """A paint's marks, given those of its space, marks: with its overprint parameter on,
    them, or ALL_PROCESS for all four; off, knockout_marks."""
    if not on:
        return knockout_marks(marks)
    self.overprint_on = True
    if marks is None:
        return ALL_PROCESS
    self.uses_overprint = True
    return marks


def overprint_color(
    self: TextState, captured: tuple[float, ...] | None, marks: int | None, *, stroke: bool
) -> tuple[float, ...] | None:
    """The colour an overprinting paint with marks takes: in a CMYK blending space, a
    Separation or DeviceN colour naming process colorants alone paints their tints directly
    (graphics.overprint.process_color), not its alternate's conversion; any other paint keeps
    captured."""
    if not paints_tints(marks) or not self.capture_cmyk:
        return captured
    graphics = self.graphics
    space = graphics.stroke_space if stroke else graphics.fill_space
    color = graphics.stroke_color if stroke else graphics.fill_color
    if space is None or color is None:
        return captured
    direct = process_color(space, color)
    return captured if direct is None else direct


def capture_space_overprint(self: TextState, space: object) -> int | None:
    """capture_overprint for an image or a shading painted in space, a resolved ColorSpace
    entry, which the nonstroking overprint parameter governs."""
    if not self.uses_spot:
        self.note_raw_spot(space)
    on = self.graphics.fill_overprint
    if not on and not self.capture_cmyk:
        return None
    return self.overprint_result(
        raw_overprint_marks(space, device=self.capture_device), on=bool(on)
    )


# The entries of a shading dictionary the renderer reads, resolved when it is captured.
SHADING_RESOLVED_KEYS = frozenset(
    {
        "ShadingType",
        "ColorSpace",
        "Function",
        "Coords",
        "Domain",
        "Extend",
        "BBox",
        "Matrix",
        "Background",
        "Decode",
        "BitsPerCoordinate",
        "BitsPerComponent",
        "BitsPerFlag",
        "VerticesPerRow",
    }
)


@cites(
    "ISO 32000-2",
    "8.6.5.6",
    introduced="1.1",
    rule="a shading's device ColorSpace remaps through the current default spaces",
)
def capture_shading_dictionary(self: TextState, dictionary: dict) -> dict:
    """A shading dictionary with the entries the renderer reads resolved, and its ColorSpace
    remapped through the default spaces of the current resource dictionary."""
    shadings = self.caches.capture_shadings
    defaults = self.paint_default_spaces()
    pins = () if defaults is None else (defaults,)
    cached = shadings.get(dictionary, pins=pins)
    if cached is not None:
        return cached
    captured = {
        key: self.resolver.deep_resolve(value) if str(key) in SHADING_RESOLVED_KEYS else value
        for key, value in dictionary.items()
    }
    if defaults is not None:
        for key, value in captured.items():
            if str(key) == "ColorSpace":
                captured[key] = remap_color_space(value, defaults.values)
                break
    return shadings.put(dictionary, captured, pins=pins)


# How deep tiling cells may be painted with other tiling patterns, as for the groups of soft
# masks.
MAX_NESTED_CELLS = 10


def capture_pattern(self: TextState, pattern: object) -> PatternPaint | None:
    if pattern is None:
        return None
    rendering = self.graphics.color_rendering
    initial_alpha_is_shape = (
        pattern.alpha_is_shape if isinstance(pattern, model.TilingPattern) else False
    )
    initial_text_knockout = (
        pattern.text_knockout if isinstance(pattern, model.TilingPattern) else True
    )
    # A shading pattern's colour space remaps through the default spaces where it paints.
    defaults = self.paint_default_spaces() if isinstance(pattern, model.ShadingPattern) else None
    cache_key = (
        id(pattern),
        rendering,
        initial_alpha_is_shape,
        initial_text_knockout,
        id(defaults),
        # A tiling cell's colours are captured for the blending space it paints into, and
        # the groups it paints in (11.7.2); a shading pattern's do not depend on them.
        (
            self.capture_cmyk,
            self.capture_cmyk_profile,
            id(self.ancestor_spaces),
            self.capture_device,
        )
        if isinstance(pattern, model.TilingPattern)
        else None,
    )
    cached = self.capture_patterns.get_key(pattern, cache_key, MISSING)
    if not isinstance(cached, MissingObject):
        if isinstance(cached, TilingPattern):
            self.uses_overprint |= cached.overprints
            self.overprint_on |= cached.overprint_on
            self.uses_spot |= cached.uses_spot
        return cached
    result: PatternPaint | None = None
    if isinstance(pattern, model.ShadingPattern):
        if pattern.extgstate is not None:
            values = {
                str(key): self.resolver.resolve(value)
                for key, value in pattern.extgstate.items()
                if str(key) in {"RI", "UseBlackPtComp"}
            }
            with suppress(ValueError):
                rendering = override_color_rendering(values, rendering)
        matrix = pattern.matrix
        if not self.uses_spot:
            self.note_raw_spot(shading_space(self.capture_shading_dictionary(pattern.dictionary)))
        result = ShadingPattern(
            self.capture_shading_dictionary(pattern.dictionary),
            color_rendering=rendering,
            matrix=None if matrix == IDENTITY_MATRIX else matrix,
        )
    elif isinstance(pattern, model.TilingPattern):
        # A cell painted with its own pattern, or nested past MAX_NESTED_CELLS, paints
        # nothing there. Without this each cell's state would capture the pattern again
        # until the interpreter's stack ran out, and twice at every level where the cell
        # names it twice.
        active = self.caches.capture_active_cells
        cell_key = id(pattern.stream)
        if cell_key in active:
            report(MALFORMED, "pattern", "a tiling pattern's cell is painted with the pattern")
            return None
        if len(active) >= MAX_NESTED_CELLS:
            report(
                LIMIT,
                "pattern",
                f"a pattern nested more than {MAX_NESTED_CELLS} cells deep was not painted",
            )
            return None
        active.add(cell_key)
        nested = self.nested_capture_state()
        nested.set_ancestor_spaces(self.ancestor_spaces)
        nested.set_capture_cmyk(self.capture_cmyk, self.capture_cmyk_profile)
        nested.set_capture_device(self.capture_device)
        try:
            result = self.capture_tiling_pattern(
                nested, pattern, rendering, initial_alpha_is_shape, initial_text_knockout
            )
        finally:
            active.discard(cell_key)
            nested.release()
        if result is not None:
            # Overprinting in a cell is the page's too, for simulation to see.
            self.uses_overprint |= result.overprints
            self.overprint_on |= result.overprint_on
            self.uses_spot |= result.uses_spot
    pins = tuple(spaces for spaces in (defaults, self.ancestor_spaces) if spaces is not None)
    return self.capture_patterns.put_key(pattern, cache_key, result, pins)
