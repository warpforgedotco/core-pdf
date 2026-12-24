# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from core_pdf.impl.base.collector import pauses_collector
from core_pdf.impl.base.diagnostics import records
from core_pdf.impl.base.exceptions import PdfParseError
from core_pdf.impl.base.geometry import normalize_rect, transform_bbox
from core_pdf.impl.base.raw_records import RawAnnotation, RawFormField
from core_pdf.impl.capture.program import (
    DEFAULT_CAPTURE,
    AppearanceProgram,
    CaptureOptions,
    CaptureSettings,
    PageProgram,
)
from core_pdf.impl.capture.recording import TextState
from core_pdf.impl.recovery.resolver import ObjectResolver, resolve_resource_dict
from core_pdf.impl.spec.s_07_document.annotation_appearance import (
    ANNOTATION_FLAG_HIDDEN,
    ANNOTATION_FLAG_NO_VIEW,
    appearance_matrix,
    normal_appearance_stream,
)
from core_pdf.impl.spec.s_07_syntax.stream import PdfStream
from core_pdf.impl.spec.s_08_graphics.default_spaces import ancestor_spaces
from core_pdf.impl.spec.s_08_graphics.matrix import IDENTITY_MATRIX, Matrix
lazy from core_pdf.impl.spec.s_11_transparency.blending_space import (
    blending_profile,
    blending_space_of,
)

if TYPE_CHECKING:
    from core_pdf.impl.document.pdf_document import PdfDocument
    from core_pdf.impl.document.pdf_page import PdfPage
    from core_pdf.impl.spec.s_08_graphics.optional_content import LayerKey

SKIPPED_SUBTYPES = frozenset({"Popup", "Link"})


def inheritable(document: PdfDocument[Any], node: object, key: str) -> object:
    for _ in range(50):
        if not isinstance(node, dict):
            return None
        value = node.get(key)
        if value is not None:
            return value
        parent = document.resolver.resolve(node.get("Parent"))
        if parent is node:
            return None
        node = parent
    return None


def select_appearance_stream(
    resolver: ObjectResolver, appearance: object, appearance_state: object
) -> PdfStream | None:
    try:
        return normal_appearance_stream(resolver, appearance, appearance_state)
    except ValueError:
        if resolver.resolve_name(appearance_state) is not None:
            return None
        appearances = resolver.as_dict(appearance)
        if appearances is None:
            return None
        normal = resolver.dict_at(appearances, "N")
        if normal is not None and len(normal) == 1:
            only = resolver.resolve(next(iter(normal.values())))
            return only if isinstance(only, PdfStream) else None
        return None


def should_render(document: PdfDocument[Any], annot: dict) -> bool:
    subtype = document.resolver.name_at(annot, "Subtype") or ""
    if subtype in SKIPPED_SUBTYPES:
        return False
    flags = document.resolver.int_at(annot, "F", 0)
    if flags & (ANNOTATION_FLAG_HIDDEN | ANNOTATION_FLAG_NO_VIEW):
        return False
    if subtype == "Widget":
        if inheritable(document, annot, "FT") is None:
            return False
        if inheritable(document, annot, "T") is None:
            return False
    return True


def capture_annotation_appearances(
    page: PdfPage,
    state: TextState,
    *,
    fields: Iterable[RawFormField] | None = None,
    annotations: Iterable[RawAnnotation] | None = None,
    to_page: Matrix = IDENTITY_MATRIX,
) -> tuple[AppearanceProgram, ...]:
    """The appearance streams of the page's annotations and widgets, each placed in its
    Rect. to_page: what takes the page's default user space to the space captured in."""
    document = page.document
    try:
        candidates = (
            list(page.annotation_dicts())
            if annotations is None
            else [annotation.dict for annotation in annotations]
        )
    except PdfParseError, ValueError:
        candidates = []
    candidates = list({id(annot): annot for annot in candidates}.values())
    if fields is None:
        try:
            fields = page.get_fields()
        except PdfParseError, ValueError:
            fields = ()
    seen = {id(annot) for annot in candidates}
    for field in fields:
        widget = field.widget or field.dict
        if (
            isinstance(widget, dict)
            and document.resolver.name_at(widget, "Subtype") == "Widget"
            and id(widget) not in seen
        ):
            seen.add(id(widget))
            candidates.append(widget)

    appearances: list[AppearanceProgram] = []
    for annot in candidates:
        try:
            if not should_render(document, annot):
                continue
            # An annotation whose optional content is off is not drawn (8.11.3.3).
            if state.optional_content_hidden(annot.get("OC")):
                continue
            stream = select_appearance_stream(document.resolver, annot.get("AP"), annot.get("AS"))
            if stream is None:
                continue
            rect = document.resolver.resolve_box(annot.get("Rect"))
            if rect is None:
                continue
            rect = normalize_rect(rect)

            raw_matrix = document.resolver.deep_resolve(stream.dictionary.get("Matrix"))
            if isinstance(raw_matrix, (list, tuple)) and len(raw_matrix) > 6:
                raw_matrix = raw_matrix[:6]
            matrix = Matrix.from_operand(raw_matrix) if raw_matrix is not None else IDENTITY_MATRIX
            bbox = document.resolver.resolve_box(stream.dictionary.get("BBox"))

            placement = (
                appearance_matrix(rect, bbox, matrix) if bbox is not None else IDENTITY_MATRIX
            )
            nested_ctm = matrix.multiply(placement)
            if to_page is not IDENTITY_MATRIX:
                nested_ctm = nested_ctm.multiply(to_page)
                rect = transform_bbox(rect, to_page)
            clip = transform_bbox(bbox, nested_ctm) if bbox is not None else rect

            resolved_resources = resolve_resource_dict(
                stream.dictionary.get("Resources"), document.resolver
            )
            resources = resolved_resources or page.resources

            previous_source = state.capture_source
            state.run_accumulator.flush()
            marks = state.capture_marks()
            state.capture_source = "annotation_appearance"
            try:
                state.stream_executor.consume(
                    document.resolver.resolve_stream(stream),
                    resources,
                    nested_ctm,
                    1,
                    clip_bbox=clip,
                )
            finally:
                state.run_accumulator.flush()
                state.capture_source = previous_source
                appearances.append(
                    AppearanceProgram(
                        kind=(
                            "widget"
                            if document.resolver.name_at(annot, "Subtype") == "Widget"
                            else "annotation"
                        ),
                        source=annot,
                        clip_bbox=clip,
                        program=state.captured_program(marks),
                    )
                )
        except PdfParseError, ValueError:
            continue
    return tuple(appearances)


@pauses_collector
@records
def capture_page_program(
    page: PdfPage,
    *,
    hidden_layers: frozenset[LayerKey] | None = None,
    fields: Iterable[RawFormField] | None = None,
    annotations: Iterable[RawAnnotation] | None = None,
    options: CaptureOptions = DEFAULT_CAPTURE,
    cmyk_page: bool = False,
    in_page_space: bool = False,
) -> PageProgram:
    """The page's program. cmyk_page: capture its paint for a DeviceCMYK page group, as
    overprint simulation composites the page in, whatever group the page has. in_page_space:
    capture it in the space whose origin is the lower-left corner of the page's MediaBox,
    which is where extraction lays a page out, rather than in the page's default user
    space, where the renderer finds its crop. The two differ for a page whose MediaBox
    does not start at (0, 0), and the program's origin says by how much."""
    if hidden_layers is None:
        hidden_layers = page.document.oc_hidden_layers()
    fields = tuple(fields) if fields is not None else None
    annotations = tuple(annotations) if annotations is not None else None
    page_clip = page.effective_page_clip()
    origin = (0.0, 0.0)
    to_page = IDENTITY_MATRIX
    if in_page_space:
        media = page.media_box
        if media[0] or media[1]:
            origin = (media[0], media[1])
            to_page = Matrix(1.0, 0.0, 0.0, 1.0, -media[0], -media[1])
            if page_clip is not None:
                page_clip = transform_bbox(page_clip, to_page)
    state = TextState(
        page.document, hidden_layers=hidden_layers, page_clip=page_clip, options=options
    )
    if to_page is not IDENTITY_MATRIX:
        # The matrix the page's content starts with, and its patterns are placed by.
        state.graphics.ctm = to_page
    try:
        page_entry = page.resolve_transparency_group_entry()
        page_space = None if page_entry is None else page_entry[0]
        if page_entry is not None:
            # The page group is every group's ancestor, an annotation's included (11.6.6).
            state.set_ancestor_spaces(ancestor_spaces(None, *page_entry))
        cmyk = blending_space_of(page_space) == "DeviceCMYK"
        state.set_capture_cmyk(cmyk or cmyk_page, blending_profile(page_space) if cmyk else None)
        # A page group naming no colour space, or DeviceCMYK itself, composites in the
        # device's (11.7.3).
        state.set_capture_device(page_space is None or state.device_cmyk_group(page_space))
        page.consume_contents(state)
        state.run_accumulator.flush()
        body = state.captured_program()
        appearances = capture_annotation_appearances(
            page, state, fields=fields, annotations=annotations, to_page=to_page
        )
        return PageProgram(
            body=body,
            appearances=appearances,
            # A paint overprinting with every process colorant marked changes nothing but
            # the spot plates it keeps, so it overprints where a spot is painted.
            overprints=state.uses_overprint or (state.overprint_on and state.uses_spot),
            overprint_on=state.overprint_on,
            cmyk_page=cmyk_page,
            capture_settings=CaptureSettings(hidden_layers, options, fields, annotations),
            origin=origin,
        )
    finally:
        state.release()
