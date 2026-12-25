# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from contextlib import suppress
from copy import replace
from typing import TYPE_CHECKING, Any, cast

from core_pdf.impl.base.collector import pauses_collector
from core_pdf.impl.base.diagnostics import Recording, records
from core_pdf.impl.base.exceptions import ExtractionScope, PdfParseError
from core_pdf.impl.base.geometry import clamp01, normalize_rect, rect_tuple
from core_pdf.impl.base.raw_records import RawAnnotation, RawLink
from core_pdf.impl.base.values import parse_text_string
from core_pdf.impl.capture.program import (
    DEFAULT_CAPTURE,
    RENDER_CAPTURE,
    CaptureOptions,
    PageProgram,
)
from core_pdf.impl.capture.recording import TextState
from core_pdf.impl.recovery.resolver import resolve_resource_dict
from core_pdf.impl.spec.s_07_content.streams import ContentStreamFrame
from core_pdf.impl.spec.s_07_document.page import page_clip, page_rotation, page_user_unit
from core_pdf.impl.spec.s_07_syntax.inherited_values import collect_inherited_values
from core_pdf.impl.spec.s_07_syntax.stream import PdfStream
from core_pdf.impl.spec.s_07_syntax.types import (
    CachedPdfObject,
    InheritedValueMap,
    PdfDict,
    PdfObject,
    PdfValueResolver,
)
from core_pdf.impl.spec.s_07_syntax_primitives.coercion import parse_box
lazy from core_pdf.impl.capture.page import capture_page_program
lazy from core_pdf.impl.document.structure import PageStructure
lazy from core_pdf.impl.extract.pipeline import extract_page
lazy from core_pdf.impl.graphics.images import decode_image
lazy from core_pdf.impl.output.media import DrawingRecord, ImageMetadata, ImageRecord
lazy from core_pdf.impl.output.model import Page
lazy from core_pdf.impl.render.model import RenderOptions
lazy from core_pdf.impl.render.page import compose_page
lazy from core_pdf.impl.spec.s_08_graphics.color_spec import ColorSpace, parse_color_space
lazy from core_pdf.impl.spec.s_08_graphics.default_spaces import (
    DEFAULT_SPACE_KEYS,
    default_space_values,
    valid_default_space,
)
lazy from core_pdf.impl.spec.s_08_graphics.image_spec import ImageSource
lazy from core_pdf.impl.spec.s_11_transparency.blending_space import blending_space_of

if TYPE_CHECKING:
    from core_pdf.impl.base.raw_records import RawFormField
    from core_pdf.impl.base.runs import TextRun
    from core_pdf.impl.document.pdf_document import PdfDocument
    from core_pdf.impl.spec.s_08_graphics.optional_content import LayerKey


def resolve_annotation_dict(resolver: PdfValueResolver, value: object) -> PdfDict | None:
    value = resolver.resolve(value)
    return value if isinstance(value, dict) else None


def link_target(resolver: PdfValueResolver, action: PdfDict, link_type: str | None) -> str | None:
    key = "URI" if link_type == "URI" else "D" if link_type == "GoTo" else None
    if key is None:
        return None
    target = action.get(key)
    text = parse_text_string(target)
    return resolver.resolve_str(target) if text is None else text


def goto_action_destination(resolver: PdfValueResolver, action: object) -> PdfObject:
    if isinstance(action, dict) and resolver.resolve_name(action.get("S")) == "GoTo":
        return action.get("D")
    return None


def parts_after(parts: list[bytes], position: int) -> list[bytes]:
    """The parts that start after position in parts joined by one byte each: those after
    the part that holds position."""
    start = 0
    for index, part in enumerate(parts):
        end = start + len(part)
        if position <= end:
            return parts[index + 1 :]
        start = end + 1
    return []


PAGE_INHERITED_KEYS = (
    "MediaBox",
    "CropBox",
    "BleedBox",
    "TrimBox",
    "ArtBox",
    "Rotate",
    "Resources",
    "Annots",
)


# The farthest from the origin a corner of a page's box may be, in its units: a hundred
# thousand times the largest page there is (14,400 units: ISO 32000-1 Annex C).
MAX_PAGE_COORDINATE = 1.0e9

# The page a file gives no size for.
LETTER = (0.0, 0.0, 612.0, 792.0)


class PdfPage:
    document: PdfDocument[Any]
    page_dict: PdfDict
    page_number: int
    contents: CachedPdfObject | None

    def __init__(
        self,
        document: PdfDocument[Any],
        page_dict: PdfDict,
        page_number: int,
        *,
        inherited_values: Mapping[str, object] | None = None,
    ) -> None:
        self.document = document
        self.page_dict = page_dict
        self.page_number = page_number
        self.contents = self.page_dict.get("Contents")
        # Resolved on first use: opening a document should not load every page's resources.
        self.inherited_source = inherited_values
        self.resolved_inherited: InheritedValueMap | None = None

    @property
    def inherited_values(self) -> InheritedValueMap:
        values = self.resolved_inherited
        if values is None:
            source = self.inherited_source
            if source is None:
                values = self.collect_inherited_values()
            else:
                try:
                    values = cast("InheritedValueMap", dict(source))
                except PdfParseError, ValueError:
                    # Opening used to resolve these eagerly and, on this error, fall
                    # back to the recovered page tree; use that page's values instead.
                    values = self.document.recovered_inherited_values(self.page_dict)
            self.resolved_inherited = values
        return values

    @property
    def media_box(self) -> tuple[float, float, float, float]:
        """The page's MediaBox, or US Letter for a page that has none or one of no size,
        as MuPDF, pdf.js and pdfminer.six read such a page: its content is still there."""
        box = self.resolve_box("MediaBox")
        if box is None or box[2] <= box[0] or box[3] <= box[1]:
            self.document.recovery.malformed(
                "a page has no MediaBox of any size and was read as US Letter", "page-box"
            )
            return LETTER
        return box

    @property
    def crop_box(self) -> tuple[float, float, float, float] | None:
        return self.resolve_box("CropBox")

    @property
    def bleed_box(self) -> tuple[float, float, float, float] | None:
        return self.resolve_box("BleedBox")

    @property
    def trim_box(self) -> tuple[float, float, float, float] | None:
        return self.resolve_box("TrimBox")

    def annotation_dicts(self) -> list[PdfDict]:
        return self._annotation_dicts(strict=False)

    def _annotation_dicts(self, *, strict: bool) -> list[PdfDict]:
        recovery = self.document.recovery
        malformed = recovery.malformed
        try:
            raw_annots = self.document.resolver.resolve(self.inherited_values.get("Annots"))
        except PdfParseError as error:
            # An array that cannot be read costs the page its annotations, not its drawing.
            raw_annots = recovery.reject(error, "annotations", None)
        if raw_annots is None:
            return []
        if not isinstance(raw_annots, list):
            if strict:
                malformed("invalid page Annots array")
                return []
            annots: list[PdfObject] = [raw_annots]
        else:
            annots = raw_annots
        resolved_annots: list[PdfDict] = []
        for annot_ref in annots:
            try:
                annot = resolve_annotation_dict(self.document.resolver, annot_ref)
            except PdfParseError as error:
                annot = recovery.reject(error, "annotation", None)
            if annot is not None:
                resolved_annots.append(annot)
            elif strict:
                malformed("invalid page annotation entry")
        return resolved_annots

    def get_annotations(self) -> list[RawAnnotation]:
        malformed = self.document.recovery.malformed
        results = []
        for annot in self._annotation_dicts(strict=True):
            subtype = self.document.resolver.name_at(annot, "Subtype")
            try:
                rect = self.document.resolver.resolve_box(annot.get("Rect"))
            except ValueError:
                rect = None
            if rect is None:
                malformed("invalid page annotation rectangle")
                continue
            contents = self.document.resolver.resolve_str(annot.get("Contents")) or ""
            dest = annot.get("Dest")
            action = resolve_annotation_dict(self.document.resolver, annot.get("A"))
            if dest is None:
                dest = goto_action_destination(self.document.resolver, action)

            results.append(
                RawAnnotation(
                    subtype=subtype,
                    rect=rect,
                    contents=contents,
                    dict=annot,
                    dest=dest,
                    action=action,
                )
            )
        return results

    def get_links(self, annots: Iterable[PdfDict] | None = None) -> list[RawLink]:
        annots = self._annotation_dicts(strict=False) if annots is None else annots
        resolver = self.document.resolver
        records: list[RawLink] = []
        for annot in annots:
            subtype = resolver.name_at(annot, "Subtype")
            if subtype != "Link":
                continue

            rect = parse_box(annot.get("Rect"))
            if rect is None:
                rect = resolver.resolve_box(annot.get("Rect"))
            if rect is None:
                continue

            action = resolve_annotation_dict(resolver, annot.get("A"))
            link_type = None
            url = None
            if action is not None:
                link_type = resolver.name_at(action, "S")
                url = link_target(resolver, action, link_type)

            records.append(
                RawLink(
                    bbox=rect,
                    url=url,
                    link_type=link_type,
                    page_number=self.page_number,
                    dict=annot,
                )
            )

        return records

    def get_fields(self) -> list[RawFormField]:
        return list(self.document.cached_fields_by_page().get(self.page_number - 1, ()))

    @property
    def art_box(self) -> tuple[float, float, float, float] | None:
        return self.resolve_box("ArtBox")

    @property
    def rotation(self) -> int:
        rotate = self.document.resolver.resolve(self.inherited_values.get("Rotate"))
        if type(rotate) is float and rotate.is_integer():
            # 90.0: writers emit a real for the integer the entry requires.
            rotate = int(rotate)
        try:
            return page_rotation(rotate)
        except ValueError as error:
            # A Rotate that is not a multiple of 90 says nothing a page can do: the page
            # is shown as the entry's default shows it, unrotated, rather than not at all.
            return self.document.recovery.reject(error, "rotate", 0)

    @property
    def user_unit(self) -> float:
        try:
            return page_user_unit(self.document.resolver.resolve(self.page_dict.get("UserUnit")))
        except (ValueError, PdfParseError) as error:
            return self.document.recovery.reject(error, "user-unit", 1.0)

    @property
    def label(self) -> str | None:
        return self.document.page_label(self.page_number - 1)

    @property
    def resources(self) -> PdfDict:
        return (
            resolve_resource_dict(self.inherited_values.get("Resources"), self.document.resolver)
            or {}
        )

    @property
    def content_streams(self) -> tuple[PdfStream, ...]:
        queue: deque[object] = deque()
        try:
            contents = self.document.resolver.resolve(self.contents)
        except PdfParseError as error:
            return self.document.recovery.reject(error, "content-stream", ())
        if isinstance(contents, (list, tuple)):
            queue.extend(contents)
        elif contents is not None:
            queue.append(contents)
        streams: list[PdfStream] = []
        # Contents is a stream or an array of streams (7.7.3.3). An array inside it is
        # read as its streams, once: one that holds itself, or that several arrays hold,
        # would otherwise be read without end.
        expanded: set[int] = {id(contents)}
        while queue:
            try:
                stream = self.document.resolver.resolve(queue.popleft())
            except PdfParseError as error:
                self.document.recovery.reject(error, "content-stream", None)
                continue
            if isinstance(stream, (list, tuple)):
                if id(stream) not in expanded:
                    expanded.add(id(stream))
                    queue.extendleft(reversed(stream))
                else:
                    self.document.recovery.malformed(
                        "an array of content streams is held twice and was read once",
                        "content-stream",
                    )
                continue
            if isinstance(stream, PdfStream):
                streams.append(self.document.resolver.resolve_stream(stream))
        return tuple(streams)

    def consume_contents(self, state: TextState) -> None:
        """Run the page's content streams. A stream that cannot be decoded is left out, and
        one that cannot be read to its end keeps what it painted before the token that
        stopped it; the streams after it are read all the same. Nothing is run twice. This
        holds for every file: a page is not lost to one bad stream because the file's
        cross-reference table happens to be intact."""
        if self.contents is None:
            return
        resources = self.resources
        content_streams = self.content_streams
        executor = state.stream_executor
        recovery = self.document.recovery
        if len(content_streams) == 1:
            try:
                executor.consume(content_streams[0], resources, state.graphics.ctm, 0)
            except PdfParseError as error:
                recovery.reject(error, "content-stream", None)
            return
        parts: list[bytes] = []
        for stream in content_streams:
            try:
                parts.append(stream.data)
            except PdfParseError as error:
                recovery.reject(error, "content-stream", None)
        # The streams are one stream (7.8.2), so they are run joined, and an operator's
        # operands may lie in the stream before it. After a token that cannot be read,
        # reading starts again at the stream after the one that holds it.
        while parts:
            data = b"\n".join(parts)
            frame = ContentStreamFrame(
                PdfStream(raw_data=data, spec=None), resources, state.graphics.ctm, 0, None
            )
            try:
                executor.consume_frame(frame)
            except PdfParseError as error:
                recovery.reject(error, "content-stream", None)
                stopped = len(data) if frame.lexer is None else frame.lexer.pos
                parts = parts_after(parts, stopped)
            else:
                return

    def get_page_program(
        self,
        *,
        hidden_layers: frozenset[LayerKey] | None = None,
        fields: Iterable[RawFormField] | None = None,
        annotations: Iterable[RawAnnotation] | None = None,
        options: CaptureOptions = DEFAULT_CAPTURE,
        cmyk_page: bool = False,
        in_page_space: bool = False,
    ) -> PageProgram:
        return capture_page_program(
            self,
            hidden_layers=hidden_layers,
            fields=fields,
            annotations=annotations,
            options=options,
            cmyk_page=cmyk_page,
            in_page_space=in_page_space,
        )

    def collect_inherited_values(self) -> InheritedValueMap:
        return collect_inherited_values(
            self.page_dict,
            PAGE_INHERITED_KEYS,
            self.document.resolver.resolve,
            stop_at_malformed_parent=True,
        )

    def resolve_box(self, key: str) -> tuple[float, float, float, float] | None:
        """The page's box, whichever two opposite corners the PDF gives it by (7.9.5)."""
        try:
            box = self.document.resolver.resolve_box(self.inherited_values.get(key))
        except ValueError:
            return None
        if box is None:
            return None
        if not all(-MAX_PAGE_COORDINATE <= value <= MAX_PAGE_COORDINATE for value in box):
            if any(value != value for value in box):
                return None
            # Read as reaching as far as a box can: what the page holds is still in it.
            self.document.recovery.limit(
                "page-box", f"a page's {key} reaches farther than a page can and was cut short"
            )
            box = (
                min(max(box[0], -MAX_PAGE_COORDINATE), MAX_PAGE_COORDINATE),
                min(max(box[1], -MAX_PAGE_COORDINATE), MAX_PAGE_COORDINATE),
                min(max(box[2], -MAX_PAGE_COORDINATE), MAX_PAGE_COORDINATE),
                min(max(box[3], -MAX_PAGE_COORDINATE), MAX_PAGE_COORDINATE),
            )
        return normalize_rect(box)

    def effective_page_clip(self) -> tuple[float, float, float, float] | None:
        media = self.media_box
        crop = self.resolve_box("CropBox")
        if crop is None:
            return media
        clip = page_clip(media, crop)
        return media if clip[0] >= clip[2] or clip[1] >= clip[3] else clip

    def resolve_transparency_group_alpha(self) -> float | None:
        resolver = self.document.resolver
        group = resolver.dict_at(self.page_dict, "Group")
        if group is None:
            return None
        if resolver.name_at(group, "S") != "Transparency":
            return None
        ca = resolver.float_at(group, "ca", None)
        if ca is None:
            return None
        return clamp01(ca)

    def resolve_transparency_group_space(self) -> ColorSpace | None:
        """The colour space of the page group's CS entry, if it can blend (11.4.7): the
        page's blending space, or with None the output device's."""
        entry = self.resolve_transparency_group_entry()
        return None if entry is None else entry[0]

    def resolve_transparency_group_entry(self) -> tuple[ColorSpace, object] | None:
        """resolve_transparency_group_space, and the space's value as resolved from the
        PDF."""
        resolver = self.document.resolver
        group = resolver.dict_at(self.page_dict, "Group")
        if group is None or resolver.name_at(group, "S") != "Transparency":
            return None
        raw = group.get("CS")
        if raw is None:
            return None
        value: object = resolver.deep_resolve(raw)
        try:
            space = parse_color_space(value)
        except ValueError, TypeError:
            return None
        space, value = self.default_color_entry(space, value)
        return (space, value) if blending_space_of(space) is not None else None

    def default_color_space(self, space: ColorSpace) -> ColorSpace:
        """A device space as the page resources' default space for it, if they name a valid
        one (8.6.5.6): the page group's CS is remapped as any group's is (11.6.6)."""
        return self.default_color_entry(space, None)[0]

    def default_color_entry(self, space: ColorSpace, value: object) -> tuple[ColorSpace, object]:
        """default_color_space, with the value of space, as resolved from the PDF, and of
        the space it is remapped to."""
        if space.kind not in DEFAULT_SPACE_KEYS:
            return space, value
        resolver = self.document.resolver
        color_spaces = resolve_resource_dict(self.resources.get("ColorSpace"), resolver)
        remapped_value = default_space_values(color_spaces, resolver.deep_resolve).get(space.kind)
        if remapped_value is None:
            return space, value
        try:
            remapped = parse_color_space(remapped_value)
        except ValueError, TypeError:
            return space, value
        if valid_default_space(space.kind, remapped):
            return remapped, remapped_value
        return space, value

    @property
    def structure(self) -> PageStructure:
        structure = self.document.structure
        if structure is None:
            return PageStructure(self, [])
        return structure.page_structure(self)

    @property
    def width(self) -> float:
        mb = self.media_box
        return mb[2] - mb[0]

    @property
    def height(self) -> float:
        mb = self.media_box
        return mb[3] - mb[1]

    @property
    def width_points(self) -> float:
        return self.width * self.user_unit

    @property
    def height_points(self) -> float:
        return self.height * self.user_unit

    @property
    def chars(self) -> list[TextRun]:
        return list(self.get_page_program().runs)

    @property
    def structured_view(self) -> Page:
        return self.extract()

    def recording(self) -> Recording:
        """The time this page is being read: see PdfDocument.recording."""
        return self.document.recording(self.page_number)

    @pauses_collector
    @records
    def extract(self) -> Page:
        with self.document.acquire_operation() as operation:
            context = ExtractionScope(cancelled=lambda: operation.cancelled)
            return self.run_extract_page(context)

    def run_extract_page(self, context: ExtractionScope) -> Page:
        return extract_page(self, context)

    @staticmethod
    def drawing_records(drawings: Iterable[Any]) -> tuple[DrawingRecord, ...]:
        return tuple(
            DrawingRecord.from_captured(
                drawing,
                raw_data=bytes(drawing.raw_data) if drawing.raw_data is not None else None,
                image_clip=rect_tuple(drawing.image_clip),
                items=tuple(drawing.items),
                rect=rect_tuple(drawing.rect),
            )
            for drawing in drawings
            if drawing.kind not in {"scope-begin", "scope-end"}
        )

    def extract_images(
        self, *, include_inline: bool = True, include_xobjects: bool = True
    ) -> tuple[ImageRecord, ...]:
        if not include_inline and not include_xobjects:
            return ()
        return self.extract_program_images(
            self.get_page_program(),
            include_inline=include_inline,
            include_xobjects=include_xobjects,
        )

    def extract_program_images(
        self, program: PageProgram, *, include_inline: bool = True, include_xobjects: bool = True
    ) -> tuple[ImageRecord, ...]:
        images: list[ImageRecord] = []
        if include_xobjects:
            images.extend(
                ImageRecord.from_captured(drawing)
                for drawing in self.drawing_records(program.drawings)
                if drawing.kind == "image"
            )
        if include_inline:
            images.extend(
                ImageRecord(
                    kind="inline-image",
                    seqno=image.seqno,
                    fill=image.fill,
                    fill_opacity=image.fill_opacity,
                    blend_mode=image.blend_mode,
                    soft_mask_alpha=image.soft_mask_alpha,
                    raw_data=image.data,
                    dictionary=image.dictionary,
                    image_source=image.image_source,
                    image_clip=image.image_clip,
                )
                for image in program.inline_images
            )
        for index, image in enumerate(images):
            source = image.image_source
            raster = decode_image(source) if isinstance(source, ImageSource) else None
            if raster is not None:
                images[index] = replace(
                    image,
                    data=raster,
                    image_metadata=ImageMetadata(
                        width=raster.width,
                        height=raster.height,
                        channels=raster.channels,
                        color_model=raster.color_model,
                        alpha=raster.has_alpha,
                        stride=raster.stride,
                        source_rect=(0.0, 0.0, raster.width, raster.height),
                        transform=None,
                        clipping=rect_tuple(image.image_clip),
                    ),
                )
        return tuple(images)

    @pauses_collector
    @records
    def render(self, options: RenderOptions | None = None) -> Any:
        options = options or RenderOptions()
        fields: tuple[RawFormField, ...] = ()
        if options.include_layers:
            with suppress(ValueError):
                fields = tuple(self.get_fields())
        annotations = tuple(self.get_annotations()) if options.include_annotations else None
        program = self.get_page_program(
            fields=fields, annotations=annotations or None, options=RENDER_CAPTURE
        )
        return compose_page(
            self,
            options,
            page_program=program,
            fields=fields,
            annotations=annotations,
            semantic_context=self.document.resolver.semantic_context,
        )
