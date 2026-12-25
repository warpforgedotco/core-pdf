# SPDX-License-Identifier: AGPL-3.0-only

"""TextState methods: showing text: glyph runs, text layouts and styles, and ActualText spans.

Each function takes the state as self; TextState lists them as its methods.
"""

from __future__ import annotations

from collections.abc import Callable
from math import hypot
from typing import TYPE_CHECKING

from core_pdf.impl.base.glyphs import (
    CONFIDENCE_CACHE,
    GlyphObservation,
    GlyphStyle,
    glyph_unicode_confidence,
)
from core_pdf.impl.base.runs import TextRun
from core_pdf.impl.base.text import normalize_extracted_text
from core_pdf.impl.capture.glyphs import (
    DECODED_GLYPH_LAYOUT,
    GLYPH_BITMAP_LABELS,
    OBSERVATION_LAYOUT,
    GlyphPaint,
    capture_glyph_run,
    capture_glyphs,
    glyph_style,
    glyph_width_source,
    should_capture_suspicious_multi_glyph_bitmap,
)
from core_pdf.impl.capture.recording_support import (
    FAR_TEXT,
    MarkedContentEntry,
    TextLayout,
    detect_rotation_from_linear,
    same_floats,
)
from core_pdf.impl.capture.records import CapturedTextBoundary
from core_pdf.impl.fonts.decoder import DecodedGlyph, FontDecoder
from core_pdf.impl.spec.citations import cites
from core_pdf.impl.spec.s_07_content.model import NON_PAINTING_RENDER_MODES
from core_pdf.impl.spec.s_08_graphics.color import color_space_paints
from core_pdf.impl.spec.s_08_graphics.matrix import IDENTITY_MATRIX
from core_pdf.impl.spec.s_09_fonts.service import DecodedFontGlyph, FontService
lazy from core_pdf_cythonized._text_array import run_origins, run_visibility
lazy from core_pdf_cythonized._text_array import show_text as compiled_show_text

if TYPE_CHECKING:
    from core_pdf.impl.capture.recording import TextState


# The size on the page, in points, under which text is not painted.
MIN_PAINTED_TEXT_SIZE = 0.1


def update_pending_run(self: TextState, new_run: TextRun) -> None:
    if not (
        -FAR_TEXT <= new_run.x0 <= FAR_TEXT
        and -FAR_TEXT <= new_run.y0 <= FAR_TEXT
        and -FAR_TEXT <= new_run.x1 <= FAR_TEXT
        and -FAR_TEXT <= new_run.y1 <= FAR_TEXT
    ):
        # As the text kernel tells the state of such a run: captured_program moves it.
        self.far_text = True
    if not self.is_clipped_away(new_run.x0, new_run.y0, new_run.x1, new_run.y1):
        if not new_run.font_style:
            # The run's font descriptor style, from the decoder of the font showing it.
            new_run.font_style = getattr(self.graphics.current_decoder, "font_style", 0)
        self.run_accumulator.append(new_run)


@cites(
    "ISO 32000-2",
    "9.3.6",
    introduced="1.2",
    rule="text painted with a pattern colour shows the pattern through the glyphs",
)
@cites(
    "ISO 32000-2",
    "9.3.6",
    introduced="1.0",
    rule="stroked text takes the line width and the other stroke parameters in user space",
)
def glyph_paint(self: TextState, fill_color: tuple[float, ...] | None) -> GlyphPaint:
    """The paint of glyphs shown in the current state. A stroked glyph is stroked as a path
    is, with the line width, caps, joins, miter limit and dashes of the graphics state, all
    in user space, not text space (ISO 32000-2 9.3.6): its pen is a circle in user space,
    which the CTM alone maps to the page, whatever the text matrix and horizontal scaling
    do to the glyph."""
    graphics = self.graphics
    render_mode = self.text_paint_mode()
    # The CTM's scale and its stroke matrix, as paint_path strokes a path with.
    self.graphics_scale()
    scale_cache = self.scale_cache
    assert scale_cache is not None
    # A pattern is captured only for a render, and only for the paint the mode uses.
    fill_pattern = stroke_pattern = None
    if self.options.render_details:
        fill_pattern = graphics.fill_pattern
        stroke_pattern = graphics.stroke_pattern
    # A paint that does not overprint has marks only for a spot plate (capture_overprint).
    fill_overprint = (
        self.capture_overprint(stroke=False)
        if (graphics.fill_overprint or self.capture_cmyk) and render_mode in {0, 2, 4, 6}
        else None
    )
    stroke_overprint = (
        self.capture_overprint(stroke=True)
        if (graphics.stroke_overprint or self.capture_cmyk) and render_mode in {1, 2, 5, 6}
        else None
    )
    stroke_color = self.capture_color(stroke=True)
    if fill_overprint is not None:
        fill_color = self.overprint_color(fill_color, fill_overprint, stroke=False)
    if stroke_overprint is not None:
        stroke_color = self.overprint_color(stroke_color, stroke_overprint, stroke=True)
    return GlyphPaint(
        clip_bbox=self.clip_bbox,
        page_clip=self.page_clip,
        fill=fill_color,
        render_mode=render_mode,
        fill_pattern=(
            self.capture_pattern(fill_pattern)
            if fill_pattern is not None and render_mode in {0, 2, 4, 6}
            else None
        ),
        stroke_pattern=(
            self.capture_pattern(stroke_pattern)
            if stroke_pattern is not None and render_mode in {1, 2, 5, 6}
            else None
        ),
        fill_opacity=self.graphics.fill_opacity,
        stroke_color=stroke_color,
        stroke_opacity=self.graphics.stroke_opacity,
        line_width=self.transformed_line_width(),
        line_cap=self.graphics.line_cap,
        line_join=self.graphics.line_join,
        dash_pattern=self.transformed_dash_pattern(),
        blend_mode=self.graphics.blend_mode,
        group_alpha=self.group_alpha,
        alpha_is_shape=self.graphics.alpha_is_shape,
        graphics_soft_mask=self.capture_graphics_soft_mask(),
        clip_glyph=4 <= self.graphics.render_mode <= 7 and self.is_graphics_visible(),
        miter_limit=graphics.miter_limit,
        stroke_matrix=scale_cache[2],
        fill_overprint=fill_overprint,
        stroke_overprint=stroke_overprint,
    )


def emit_actual_text_span(self: TextState, entry: MarkedContentEntry) -> None:
    actual_text = entry.actual_text
    captured = entry.run
    if actual_text is None or captured is None:
        return
    self.update_pending_run(
        captured.replace(
            text=normalize_extracted_text(actual_text),
            ink_bbox=captured.advance_bbox,
            provenance=(*captured.provenance, ("unicode_source", "actual_text")),
        )
    )
    if self.options.glyphs:
        self.glyphs.append(
            GlyphObservation(
                text=actual_text,
                ink_bbox=captured.advance_bbox,
                advance_bbox=captured.advance_bbox,
                seqno=captured.seqno,
                font_name=captured.font_name,
                font_size=captured.font_size,
                baseline=captured.baseline,
                rotation_angle=captured.rotation_angle,
                fill=captured.fill_color,
                visible=captured.visible,
                confidence=captured.confidence,
                unicode_source="actual_text",
                font_decoder=entry.font_decoder,
                effective_font_size=captured.font_size,
                effective_font_height=entry.effective_font_height,
                provenance=captured.provenance,
            )
        )


def shared_paint(self: TextState) -> GlyphPaint:
    """The paint of the current fill color and state, made once until it changes.

    The dispatcher drops it, with the text layout, whenever an operator changes what it
    depends on, so a layout made for it serves every string until then.
    """
    paint = self.shared_glyph_paint
    if paint is None:
        paint = self.shared_glyph_paint = self.glyph_paint(self.capture_color(stroke=False))
    return paint


def new_text_layout(
    self: TextState,
    font_decoder: FontDecoder,
    glyph_paint: GlyphPaint | None,
    A: float,
    B: float,
    C: float,
    D: float,
) -> TextLayout:
    graphics = self.graphics
    layout = TextLayout()
    layout.decoder = font_decoder
    layout.given_paint = glyph_paint
    if glyph_paint is None and not font_decoder.is_type3 and graphics.soft_mask is None:
        glyph_paint = self.shared_paint()
    layout.glyph_paint = glyph_paint
    graphics_visible = self.is_graphics_visible()
    fs = graphics.font_size
    layout.pushes_clip_scope = 4 <= graphics.render_mode <= 7 and graphics_visible
    rise = graphics.rise
    font_scale = fs / 1000.0
    metrics_decoder: FontDecoder | None = graphics.current_decoder  # type: ignore[assignment]  # ty: ignore[invalid-assignment]
    layout.font_size = fs
    layout.rise = rise
    layout.font_scale = font_scale
    layout.ascent = metrics_decoder.ascent * font_scale if metrics_decoder is not None else 0.0
    layout.descent = metrics_decoder.descent * font_scale if metrics_decoder is not None else 0.0
    layout.advance_scale = fs * graphics.horizontal_scale / 100000.0
    # The space width and run provenance are read only for text runs.
    text_runs = self.options.text_runs
    layout.space_width = (
        metrics_decoder.glyph_width(32) * fs * 0.001
        if text_runs and metrics_decoder is not None
        else 0.0
    )
    layout.rotation = detect_rotation_from_linear(A, B, C, D)
    if font_decoder.is_vertical:
        layout.scale_factor = hypot(C, D)
        layout.effective_font_height = fs * hypot(A, B)
    else:
        layout.scale_factor = hypot(A, B)
        layout.effective_font_height = fs * hypot(C, D)
    layout.effective_font_size = fs * layout.scale_factor
    # Text too small to see is the invisible text a scanned page carries, and is not
    # painted. Its size is the one its glyphs have on the page, along and across the
    # line, under the text matrix and the CTM: the operand of Tf alone says nothing, and
    # may be negative under a matrix that turns the text back.
    layout.paints_text = (
        self.text_paint_mode(check_colorants=False) not in NON_PAINTING_RENDER_MODES
        and not (
            abs(layout.effective_font_size) < MIN_PAINTED_TEXT_SIZE
            and abs(layout.effective_font_height) < MIN_PAINTED_TEXT_SIZE
        )
        and graphics_visible
    )
    layout.fill_color = (
        self.capture_color(stroke=False) if glyph_paint is None else glyph_paint.fill
    )
    layout.actual_text_span = self.current_capture_actual_text_span()
    layout.style = None
    layout.width_source = glyph_width_source(font_decoder.glyph_width)
    if not text_runs:
        layout.run_provenance = ()
        return layout
    mcid = self.current_marked_content_mcid()
    expansion = None
    for entry in reversed(self.marked_content_stack):
        if entry.expansion is not None:
            expansion = entry.expansion
            break
    layout.run_provenance = (
        ("font_name", graphics.current_font),
        ("stream_order", self.stream_order),
        ("xobject_depth", self.xobject_depth),
        ("text_render_mode", graphics.render_mode),
        ("font_size", fs),
        ("clip_bbox", self.clip_bbox),
        ("layout_form_bbox", self.layout_form_bbox),
        ("layout_form_id", self.layout_form_id),
        *((("mcid", mcid),) if mcid is not None else ()),
        *((("expansion", expansion),) if expansion is not None else ()),
    )
    return layout


def current_text_layout(
    self: TextState,
    font_decoder: FontDecoder,
    glyph_paint: GlyphPaint | None,
    A: float,
    B: float,
    C: float,
    D: float,
    identity_text_matrix: bool,
) -> TextLayout:
    layout = self.text_layout
    if (
        layout is None
        or layout.given_paint is not glyph_paint
        or layout.decoder is not font_decoder
        or layout.identity_text_matrix is not identity_text_matrix
    ):
        layout = self.new_text_layout(font_decoder, glyph_paint, A, B, C, D)
        layout.identity_text_matrix = identity_text_matrix
        self.text_layout = layout
    return layout


def new_layout_style(
    self: TextState, layout: TextLayout, A: float, B: float, C: float, D: float
) -> GlyphStyle:
    graphics = self.graphics
    style = layout.style = glyph_style(
        self.glyph_paint(layout.fill_color) if layout.glyph_paint is None else layout.glyph_paint,
        layout.decoder,
        layout.font_size,
        layout.rotation,
        layout.effective_font_size,
        layout.effective_font_height,
        (
            ("source", self.capture_source),
            ("stream_order", self.stream_order),
            ("xobject_depth", self.xobject_depth),
            ("clip_bbox", self.clip_bbox),
            ("layout_form_bbox", self.layout_form_bbox),
            ("layout_form_id", self.layout_form_id),
            ("text_matrix", (A, B, C, D)),
            ("text_render_mode", graphics.render_mode),
            ("horizontal_scale", graphics.horizontal_scale),
            ("char_space", graphics.char_space),
            ("text_rise", layout.rise),
        ),
        self.text_object_id,
    )
    return style


def show_glyph_run(
    self: TextState,
    glyphs: tuple[DecodedGlyph, ...],
    texts: list[str],
    origins: list[float],
    decoder: FontService,
    *,
    glyph_paint: GlyphPaint | None = None,
    sink: Callable[..., bool] | None = None,
) -> tuple[tuple[float, float, float, float], list[float]] | None:
    """Show each horizontal glyph as show_text would show it alone, in one call.

    Glyph i is shown with the text it is given, texts[i] -- its unicode, or one character
    when that is empty, else the run is declined -- and the text matrix moved to
    the origin (origins[2 * i], origins[2 * i + 1]); the text matrix itself is left as
    it was. Returns the linear part of the text matrix times the ctm and each glyph's
    origin under it, or None, having shown nothing, when the capture records runs or
    the glyphs need show_text one at a time: vertical text, an ActualText span, a
    glyph whose text splits, texts other than those.

    With sink, a run that would be captured is first offered to
    sink(glyphs, texts, style, seqno, linear, origins): when it returns true it has
    taken the run, and no GlyphObservation is made of it; the sequence and cluster counts
    move as if each glyph had been captured.
    """
    font_decoder: FontDecoder = decoder  # type: ignore[assignment]  # ty: ignore[invalid-assignment]
    options = self.options
    if not glyphs or font_decoder.is_vertical or options.text_runs or not options.glyphs:
        return None
    text_matrix = self.text_matrix
    ctm = self.graphics.ctm
    ta, tb, tc, td = text_matrix.a, text_matrix.b, text_matrix.c, text_matrix.d
    identity_linear = ta == 1.0 and tb == 0.0 and tc == 0.0 and td == 1.0
    first_identity = identity_linear and origins[0] == 0.0 and origins[1] == 0.0
    # The text matrix times the ctm, as Matrix.multiply computes it for each glyph.
    if ctm == IDENTITY_MATRIX:
        A, B, C, D = ta, tb, tc, td
        combined = origins
    else:
        ca, cb, cc, cd = ctm[:4]
        A = ta * ca + tb * cc
        B = ta * cb + tb * cd
        C = tc * ca + td * cc
        D = tc * cb + td * cd
        # multiply returns the ctm itself for a glyph at the identity text matrix, whose
        # linear part can differ from the product's in the sign of a zero.
        ctm_linear_differs = identity_linear and not same_floats((A, B, C, D), (ca, cb, cc, cd))
        placed = run_origins(origins, ctm, identity_linear, ctm_linear_differs)
        if placed is None:
            return None
        combined = placed
    layout = self.current_text_layout(font_decoder, glyph_paint, A, B, C, D, first_identity)
    if layout.actual_text_span is not None:
        return None
    # The capture takes a glyph's text from the joined texts only when its unicode is
    # empty, so each text must be its unicode, or one character without one.
    visibility = run_visibility(glyphs, texts, layout.paints_text)
    if visibility is None:
        return None
    if layout.pushes_clip_scope:
        self.emit_clip_scope_push()
    style = layout.style
    if style is None:
        style = self.new_layout_style(layout, A, B, C, D)
    graphics = self.graphics
    seqno = self.sequence
    linear = (A, B, C, D)
    count: int | None
    if sink is not None and sink(glyphs, texts, style, seqno, linear, combined):
        count = len(glyphs)
    else:
        count = capture_glyph_run(
            "".join(texts),
            glyphs,
            font_decoder,
            linear,
            combined,
            visibility,
            layout.font_size,
            layout.font_scale,
            layout.ascent,
            layout.descent,
            layout.advance_scale,
            graphics.char_space,
            graphics.word_space,
            graphics.horizontal_scale,
            layout.rise,
            style,
            self.clip_bbox,
            self.page_clip,
            graphics.current_font,
            seqno,
            self.glyph_cluster_count,
            options,
            layout.width_source,
            self.glyphs,
        )
    if count is None:
        return None
    self.glyph_cluster_count += count
    self.sequence = seqno + len(glyphs)
    return linear, combined


def show_text(
    self: TextState,
    state: object,
    text: str,
    data: bytes | memoryview,
    glyphs: tuple[DecodedFontGlyph, ...],
    decoder: FontService,
    adv_x: float,
    adv_y: float,
    *,
    glyph_paint: GlyphPaint | None = None,
) -> None:
    """The sink's show_text: core-pdf-cythonized's, which captures the string's glyphs and
    merges its run into the pending one or starts one, at the text matrix."""
    compiled_show_text(self, text, glyphs, decoder, adv_x, adv_y, glyph_paint)


STOCK_TEXT_METHODS: dict[type, bool] = {}


def has_stock_text_methods(kind: type) -> bool:
    """Whether a state class shows text with the methods core-pdf-cythonized inlines."""
    known = STOCK_TEXT_METHODS.get(kind)
    if known is None:
        known = STOCK_TEXT_METHODS[kind] = (
            getattr(kind, "show_text", None) is show_text
            and getattr(kind, "text_boundary", None) is text_boundary
            and getattr(kind, "current_text_layout", None) is current_text_layout
            and getattr(kind, "update_pending_run", None) is update_pending_run
        )
    return known


def text_boundary(self: TextState, state: object, kind: str) -> None:
    if kind == "shown":
        # After every shown string, so first.
        self.pending_line_break = False
        return
    if kind in {"type3-glyph-begin", "type3-glyph-end"}:
        self.text_boundaries.append(
            CapturedTextBoundary(
                self.sequence, "glyph-begin" if kind == "type3-glyph-begin" else "glyph-end"
            )
        )
        return
    match kind:
        case "begin":
            if self.capture_text_open:
                self.text_boundaries.append(CapturedTextBoundary(self.sequence, "end"))
            self.text_boundaries.append(
                CapturedTextBoundary(self.sequence, "begin", self.graphics.text_knockout)
            )
            self.capture_text_open = True
            self.text_object_id += 1
            self.run_accumulator.flush()
        case "end":
            if self.capture_text_open:
                self.text_boundaries.append(CapturedTextBoundary(self.sequence, "end"))
            self.capture_text_open = False
            self.run_accumulator.flush()
        case "quoted":
            self.pending_line_break = True
        case _:
            self.run_accumulator.flush()


def current_capture_actual_text_span(self: TextState) -> MarkedContentEntry | None:
    entry = self.current_actual_text_span()
    if entry is None:
        return None
    key = id(entry)
    captured = self.capture_marked_entries.get(key)
    if captured is None:
        captured = MarkedContentEntry(entry.actual_text, entry.mcid)
        self.capture_marked_entries[key] = captured
    return captured


def text_paint_mode(self: TextState, *, check_colorants: bool = True) -> int:
    mode = self.graphics.render_mode
    if mode not in range(8):
        return mode
    fills = mode in {0, 2, 4, 6} and not self.initial_pattern(stroke=False)
    strokes = mode in {1, 2, 5, 6} and not self.initial_pattern(stroke=True)
    if check_colorants:
        fills = fills and color_space_paints(self.graphics.fill_space)
        strokes = strokes and color_space_paints(self.graphics.stroke_space)
    paint = 2 if fills and strokes else 0 if fills else 1 if strokes else 3
    return paint + (4 if mode >= 4 else 0)


# What core-pdf-cythonized's text showing needs from a capture state, in the order it takes
# them; TextState hands it over as its text_capture_context.
TEXT_CAPTURE_CONTEXT = (
    has_stock_text_methods,
    current_text_layout,
    update_pending_run,
    FontDecoder.text_advance_vector,
    TextRun,
    normalize_extracted_text,
    DECODED_GLYPH_LAYOUT,
    OBSERVATION_LAYOUT,
    (CONFIDENCE_CACHE, glyph_unicode_confidence),
    should_capture_suspicious_multi_glyph_bitmap,
    GLYPH_BITMAP_LABELS,
    capture_glyphs,
)
