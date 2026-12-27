"""pypdf's PdfWriter, over a table of generic objects and core-pdf's serializer."""

from __future__ import annotations

import hashlib
import logging
import sys
from collections.abc import Iterable
from copy import copy, replace
from io import BytesIO, IOBase
from pathlib import Path
from typing import Any, Literal, NamedTuple, NoReturn, cast

from core_pdf.impl.document.object_writer import serialize_object
from core_pdf.impl.spec.exceptions import PdfParseError as CorePdfParseError
lazy from core_pdf_compat.pypdf._page_labels import index2labels

from ._doc_common import DocumentInformation, PdfDocCommon, _VirtualList, highest_header
from ._encryption import Encryption
from ._generic_trees import EmbeddedFile, ReferenceLink, extract_links
from ._images import ImageFile, VirtualListImages, content_stream_images, image_ids, page_image
from ._page_merge import (
    Transformation,
    add_cm,
    as_matrix,
    merge_page,
    merge_resources,
    scale_page,
    transfer_rotation,
    transform_page,
)
from ._read_trace import Reads, read_contents, read_data, read_resources
from ._text import (
    ALL_ORIENTATIONS,
    TextOptions,
    counting_visitors,
    extract_form_text,
    extract_layout_text,
    extract_legacy_text,
    irregular_contents,
    irregular_dictionaries_reported,
    resuming_visitors,
)
from ._writer_clone import CloneWriter
from ._writer_edit import EditWriter
from ._writer_forms import FormWriter
from ._writer_merge import MergeWriter
from ._writer_outline import OutlineWriter
from ._writer_save import SaveWriter
from .actions import Action
from .constants import UserAccessPermissions
from .errors import (
    DeprecationError,
    LimitReachedError,
    PageSizeNotDefinedError,
    PdfReadError,
    PyPdfError,
)
from .generic import (
    PAGE_FIT,
    ArrayObject,
    ContentStream,
    Destination,
    DictionaryObject,
    IndirectObject,
    NameObject,
    NullObject,
    NumberObject,
    PdfObject,
    RectangleObject,
    StreamObject,
    TextStringObject,
    ViewerPreferences,
    create_string_object,
    is_null_or_none,
    to_core,
)

logger = logging.getLogger(__name__)

LAYOUTS = (
    "/NoLayout",
    "/SinglePage",
    "/OneColumn",
    "/TwoColumnLeft",
    "/TwoColumnRight",
    "/TwoPageLeft",
    "/TwoPageRight",
)
MODES = ("/UseNone", "/UseOutlines", "/UseThumbs", "/FullScreen", "/UseOC", "/UseAttachments")


def _page_resources(page: Any) -> Any:
    """pypdf's _get_page_resources: the inherited /Resources, empty if missing or malformed."""
    resources = page.get_inherited("/Resources", DictionaryObject())
    if is_null_or_none(resources):
        return DictionaryObject()
    if not isinstance(resources, DictionaryObject):
        logger.warning("Page resources are not a dictionary: %s", resources)
        return DictionaryObject()
    return resources


def _font_resources(resources: Any) -> Any:
    """pypdf's _get_font_resources: /Font, empty if missing or malformed."""
    fonts = resources.get("/Font")
    if is_null_or_none(fonts):
        return DictionaryObject()
    fonts = fonts.get_object()
    if not isinstance(fonts, DictionaryObject):
        logger.warning("Font resources are not a dictionary: %s", fonts)
        return DictionaryObject()
    return fonts


def _positional_text_arguments(
    args: tuple[Any, ...], orientations: int | tuple[int, ...], space_width: float | None
) -> tuple[tuple[int, ...], float | None]:
    # pypdf once took a leading string argument, and still accepts the old order.
    offset = None
    if args:
        if isinstance(args[0], str):
            offset = 2
        elif isinstance(args[0], (tuple, int)):
            offset = 0
        else:
            raise TypeError(f"Invalid positional parameter {args[0]}")
    if offset is not None:
        if len(args) > offset:
            if not isinstance(args[offset], (tuple, int)):
                raise TypeError(f"Invalid positional parameter {args[offset]}")
            orientations = args[offset]
        if len(args) > offset + 1:
            if not isinstance(args[offset + 1], (float, int)):
                raise TypeError(f"Invalid positional parameter {args[offset + 1]}")
            space_width = args[offset + 1]
    return ((orientations,) if isinstance(orientations, int) else orientations), space_width


def _page_box(name: str, *fallbacks: str) -> property:
    # A box read from the page stays in it, so changing the rectangle changes the page.
    def getter(page: PageObject) -> RectangleObject:
        box = page.get(name, NullObject()).get_object()
        if isinstance(box, RectangleObject):
            return box
        if is_null_or_none(box):
            for key in fallbacks:
                box = page.get(key, NullObject()).get_object()
                if not is_null_or_none(box):
                    break
        if not isinstance(box, ArrayObject):
            raise TypeError(f"Expected an array of four values for {name}, got {box}")
        length = len(box)
        if length > 4:
            # pypdf once wrote boxes this way, so files with them exist.
            logger.warning("Expected four values, got %d: %s", length, box)
        elif length < 4:
            raise ValueError(f"Expected four values for {name}, got {length}: {box}")
        rectangle = RectangleObject(tuple(box[:4]))
        page[NameObject(name)] = rectangle
        return rectangle

    def setter(page: PageObject, value: Any) -> None:
        if isinstance(value, (list, tuple)) and len(value) < 4:
            # The getter cannot read fewer than four values back (pypdf #4009).
            raise ValueError(f"Expected four values for {name}, got {len(value)}: {value}")
        page[NameObject(name)] = value

    def deleter(page: PageObject) -> None:
        del page[name]

    return property(getter, setter, deleter)


class PageObject(DictionaryObject):
    """A page as a dictionary, like pypdf's. It may be held by a writer or stand alone."""

    original_page: PageObject  # very local use in writer when appending

    def __init__(self, pdf: Any = None, indirect_reference: Any = None) -> None:
        super().__init__()
        # pypdf's attribute: the document the page was made for. A page a writer copies in
        # (add_page, append, add_blank_page) has None, and a deep copy of a page has a copy
        # of the document. _document is the one that holds the page.
        self.pdf = pdf
        self.indirect_reference = indirect_reference
        self._source_content: tuple[Any, ...] | None = None
        self._content_stream_images: dict[str, ImageFile | None] | None = None

    @staticmethod
    def create_blank_page(
        pdf: Any = None, width: float | None = None, height: float | None = None
    ) -> PageObject:
        if width is None or height is None:
            if pdf is None or not len(pdf.pages):
                raise PageSizeNotDefinedError
            box = pdf.pages[len(pdf.pages) - 1].mediabox
            width, height = box.width, box.height
        page = PageObject(pdf)
        page[NameObject("/Type")] = NameObject("/Page")
        page[NameObject("/Parent")] = NullObject()
        page[NameObject("/Resources")] = DictionaryObject()
        page[NameObject("/MediaBox")] = RectangleObject((0, 0, width, height))
        return page

    def _merge_resources(
        self, res1: Any, res2: Any, resource: str, new_res1: bool = True
    ) -> tuple[DictionaryObject, dict[str, NameObject]]:
        return merge_resources(self, res1, res2, resource, new_res1)

    def scale(self, sx: float, sy: float) -> None:
        scale_page(self, sx, sy)

    def scale_by(self, factor: float) -> None:
        self.scale(factor, factor)

    def scale_to(self, width: float, height: float) -> None:
        box = self.mediabox
        self.scale(width / float(box.width), height / float(box.height))

    mediabox = _page_box("/MediaBox")
    cropbox = _page_box("/CropBox", "/MediaBox")
    bleedbox = _page_box("/BleedBox", "/CropBox", "/MediaBox")
    trimbox = _page_box("/TrimBox", "/CropBox", "/MediaBox")
    artbox = _page_box("/ArtBox", "/CropBox", "/MediaBox")

    @property
    def rotation(self) -> int:
        angle = self.get_resolved("/Rotate", 0)
        # A null /Rotate is a missing one (ISO 32000-2 7.3.9).
        return 0 if is_null_or_none(angle) else int(angle)

    @rotation.setter
    def rotation(self, angle: int) -> None:
        # pypdf rounds to the nearest multiple of 90.
        self[NameObject("/Rotate")] = NumberObject(((int(angle) + 45) // 90 * 90) % 360)

    @property
    def _document(self) -> Any:
        """The reader or writer whose object the page is, or the one it was made for."""
        reference = self.indirect_reference
        return self.pdf if reference is None else reference.pdf

    @property
    def writer(self) -> PdfWriter | None:
        pdf = self._document
        return pdf if isinstance(pdf, PdfWriter) else None

    @property
    def annotations(self) -> Any:
        if "/Annots" not in self:
            return None
        annotations = self["/Annots"].get_object()
        if not isinstance(annotations, ArrayObject):
            logger.warning("Annotations are not an array: %s", annotations)
            return None
        return annotations

    @annotations.setter
    def annotations(self, value: Any) -> None:
        if value is not None:
            self[NameObject("/Annots")] = value
        elif "/Annots" in self:
            del self["/Annots"]

    @property
    def page_number(self) -> int | None:
        # By its reference, as in pypdf: a copy of a page has its original's number.
        reference = self.indirect_reference
        if reference is None:
            return None
        return cast("int | None", reference.pdf._get_page_number_by_indirect(reference))

    @property
    def user_unit(self) -> float:
        return self.get_resolved("/UserUnit", 1)

    def _parse_images_from_content_stream(self) -> dict[str, ImageFile | None]:
        return content_stream_images(self)

    def _get_ids_image(
        self, obj: Any = None, ancest: list[str] | None = None, call_stack: list[Any] | None = None
    ) -> list[Any]:
        return image_ids(self, obj, ancest, call_stack)

    def _get_image(self, id: Any, obj: Any = None) -> ImageFile:  # noqa: A002
        return page_image(self, id, obj)

    @property
    def images(self) -> VirtualListImages:
        return VirtualListImages(self._get_ids_image, self._get_image)

    @property
    def inline_images(self) -> NoReturn:
        raise DeprecationError(
            "PageObject.inline_images is deprecated and was removed in pypdf 7.0.0. "
            "Use PageObject.images instead."
        )

    @inline_images.setter
    def inline_images(self, value: dict[str, ImageFile] | None) -> NoReturn:
        del value
        raise DeprecationError(
            "PageObject.inline_images is deprecated and was removed in pypdf 7.0.0."
        )

    def _content_keys(self) -> tuple[Any, ...]:
        return tuple(self.get(key) for key in ("/Contents", "/Resources", "/Rotate"))

    def extract_text(
        self,
        *args: Any,
        orientations: int | tuple[int, ...] = ALL_ORIENTATIONS,
        space_width: float | None = None,
        visitor_operand_before: Any = None,
        visitor_operand_after: Any = None,
        visitor_text: Any = None,
        extraction_mode: str = "plain",
        **kwargs: Any,
    ) -> str:
        if extraction_mode not in {"plain", "layout"}:
            raise ValueError(f"Invalid text extraction mode '{extraction_mode}'")
        orientations, space_width = _positional_text_arguments(args, orientations, space_width)
        if extraction_mode == "layout":
            visitors = {
                "visitor_operand_before": visitor_operand_before,
                "visitor_operand_after": visitor_operand_after,
                "visitor_text": visitor_text,
            }
            for name, visitor in visitors.items():
                if visitor:
                    logger.warning("Argument %s is ignored in layout mode", name)
        resources = _page_resources(self)
        if extraction_mode != "layout" and not resources:
            # pypdf reads no text, and no damage, from a page without resources.
            return ""
        # core-pdf reads the fonts and the content from its own objects. The reader is asked
        # for each object pypdf reads, where pypdf reads it, so that it has read and holds
        # what pypdf's reader has, and fails where pypdf's fails.
        _font_resources(resources)
        reads = Reads(resources, self._fonts_read())
        if extraction_mode == "layout":
            contents = self.get_resolved("/Contents")
            if not isinstance(contents, (ArrayObject, StreamObject)):
                return ""  # No content can be extracted (certainly an empty page).
            read_contents(contents)
        elif "/Contents" in self:
            read_contents(self["/Contents"])
        fonts = resources.get_resolved("/Font")
        if is_null_or_none(self.get_resolved("/Contents")) and not fonts:
            return ""  # Without contents, only reading a font can still fail.
        options = TextOptions(
            orientations,
            visitor_operand_before,
            visitor_operand_after,
            visitor_text,
            # pypdf's layout mode does not take it.
            space_width=None if extraction_mode == "layout" else space_width,
        )
        layout = (
            {
                "space_vertically": kwargs.get("layout_mode_space_vertically", True),
                "scale_weight": kwargs.get("layout_mode_scale_weight", 1.25),
                "strip_rotated": kwargs.get("layout_mode_strip_rotated", True),
                "font_height_weight": kwargs.get("layout_mode_font_height_weight", 1),
                "debug_path": kwargs.get("layout_mode_debug_path"),
            }
            if extraction_mode == "layout"
            else None
        )
        damaged = self._damaged_source()
        try:
            pdf, source = self._text_source()
        except CorePdfParseError, AttributeError, TypeError, ValueError:
            pdf, source = None, None  # Core cannot walk the page tree pypdf's reader walks.
        if source is not None:
            # A visitor has had the page's first calls by the time core fails, and reading
            # the page again must not give it them twice.
            attempt, made = counting_visitors(options) if options.has_visitor else (options, {})
            try:
                return self._extract_text_from(pdf, source, attempt, layout, damaged, reads)
            except CorePdfParseError:
                if made:
                    options = resuming_visitors(options, made)
        # Core cannot parse an object pypdf's reader reads: the text comes from the objects
        # as the facade reads them.
        return self._extract_text_from(*self._text_source(True), options, layout, True, reads)

    def _fonts_read(self) -> dict[int, object]:
        """The fonts whose parts this page's reader was asked for already."""
        caches = getattr(self._document, "text_caches", None)
        return {} if caches is None else caches.fonts_to_read(self._document)

    def _extract_text_from(
        self,
        pdf: Any,
        source: Any,
        options: TextOptions,
        layout: dict[str, Any] | None,
        damaged: bool,
        reads: Reads,
    ) -> str:
        with irregular_dictionaries_reported(pdf):
            data = (
                self._get_contents_as_bytes()
                if damaged or irregular_contents(self, pdf, source)
                else None
            )
            if layout is not None:
                return extract_layout_text(source, pdf.text_caches, data, pdf, reads, **layout)
            options = replace(options, reader=pdf)
            return extract_legacy_text(source, pdf.text_caches, options, data, reads)

    def _damaged_source(self) -> bool:
        """Whether the page comes from a file core recovered differently from pypdf's reader.

        Its content streams are then read as pypdf's reader reads them.
        """
        from . import PdfReader

        pdf = self._document
        return isinstance(pdf, PdfReader) and pdf._core_xref_differs

    def _text_source(self, serialized: bool = False) -> tuple[Any, Any]:
        """The reader and core-pdf page to extract from."""
        # A changed page has no copy in a file, so it goes through a serialized document, as
        # does one whose objects core reads otherwise than pypdf's reader.
        from . import PdfReader

        pdf = self._document
        source = pdf._core_page(self) if isinstance(pdf, PdfReader) and not serialized else None
        if source is not None:
            return pdf, source
        writer = self.writer
        if writer is None:
            writer = PdfWriter()
            page = self
            if page.get("/Type") != "/Page":
                # pypdf extracts from a page dictionary without /Type; the copy needs one.
                page = copy(self)
                page[NameObject("/Type")] = NameObject("/Page")
            writer.add_page(page)
            number = 0
        else:
            number = cast(int, self.page_number)
        reader = PdfReader(BytesIO(writer._serialized()))
        return reader, reader._core_page(reader.pages[number])

    def extract_xform_text(
        self,
        xform: Any,
        orientations: tuple[int, ...] = ALL_ORIENTATIONS,
        space_width: float | None = None,
        visitor_operand_before: Any = None,
        visitor_operand_after: Any = None,
        visitor_text: Any = None,
    ) -> str:
        pdf, source = self._text_source()
        options = TextOptions(
            orientations,
            visitor_operand_before,
            visitor_operand_after,
            visitor_text,
            pdf,
            space_width=space_width,
        )
        # As pypdf's _extract_text on a form: its resources, its fonts, then its content.
        resources = read_resources(xform)
        reads = None
        if resources:
            reads = Reads(resources, self._fonts_read())
            read_data(xform)
        return extract_form_text(source, to_core(xform), pdf.text_caches, options, reads)

    def get_contents(self) -> ContentStream | None:
        contents = self.get_resolved("/Contents")
        if is_null_or_none(contents):
            return None
        if not isinstance(contents, (ArrayObject, StreamObject)):
            logger.warning("Page contents are not a stream or an array: %s", contents)
            return None
        return ContentStream(contents, self._document)

    def compress_content_streams(self, level: int = -1) -> None:
        """Join this page's content streams into one Flate-encoded stream."""
        if self.writer is None:
            raise ValueError("Page must be part of a PdfWriter")
        content = self.get_contents()
        if content is not None:
            self.replace_contents(content.flate_encode(level))

    def _get_contents_as_bytes(self) -> bytes | None:
        contents = self.get_contents()
        return None if contents is None else contents.get_data()

    def replace_contents(self, content: Any) -> None:
        # Old streams become null objects, so replaced content does not stay in the output.
        # A stream another page still uses is left alone.
        writer = self.writer
        if writer is None:
            if self._document is not None:
                raise DeprecationError(
                    "Calling `PageObject.replace_contents()` for pages not assigned to a writer "
                    "is deprecated and has been removed in pypdf 7.0.0. Attach the page to the "
                    "writer first or use `PdfWriter(clone_from=...)` directly. The existing "
                    "approach has proved being unreliable."
                )
            # Nothing to number it with yet. Adding the page to a writer numbers the streams.
            if is_null_or_none(content):
                self.pop(NameObject("/Contents"), None)
            else:
                self[NameObject("/Contents")] = content
            return
        current = self.get_resolved("/Contents")
        slot = self.get("/Contents")
        if isinstance(current, ArrayObject):
            replaced = list(current)
        else:
            replaced = [slot]
        shared = writer._contents_of_other_pages(self)
        for reference in replaced:
            if isinstance(reference, IndirectObject) and reference.idnum not in shared:
                writer._replace_object(reference, NullObject())
        if is_null_or_none(content):
            if isinstance(slot, IndirectObject) and slot.idnum not in shared:
                writer._replace_object(slot, NullObject())
            self.pop(NameObject("/Contents"), None)
            return
        if isinstance(content, ArrayObject):
            content = ArrayObject(writer._add_object(item) for item in content)
        attached = getattr(content, "indirect_reference", None)
        if isinstance(slot, IndirectObject) and slot.idnum not in shared and attached is None:
            # The page keeps its object number, as in pypdf.
            writer._replace_object(slot, content)
        else:
            self[NameObject("/Contents")] = writer._add_object(content)

    def merge_page(self, page2: Any, expand: bool = False, over: bool = True) -> None:
        merge_page(self, page2, over=over, expand=expand)

    def merge_transformed_page(
        self, page2: Any, ctm: Any, over: bool = True, expand: bool = False
    ) -> None:
        matrix = as_matrix(ctm)
        merge_page(self, page2, lambda stream: add_cm(stream, matrix), matrix, over, expand)

    def merge_scaled_page(
        self, page2: Any, scale: float, over: bool = True, expand: bool = False
    ) -> None:
        self.merge_transformed_page(page2, Transformation().scale(scale, scale), over, expand)

    def merge_rotated_page(
        self, page2: Any, rotation: float, over: bool = True, expand: bool = False
    ) -> None:
        self.merge_transformed_page(page2, Transformation().rotate(rotation), over, expand)

    def merge_translated_page(
        self, page2: Any, tx: float, ty: float, over: bool = True, expand: bool = False
    ) -> None:
        self.merge_transformed_page(page2, Transformation().translate(tx, ty), over, expand)

    def add_transformation(self, ctm: Any, expand: bool = False) -> None:
        transform_page(self, as_matrix(ctm), expand)

    @staticmethod
    def _add_transformation_matrix(contents: Any, pdf: Any, ctm: Any) -> ContentStream:
        """The contents as a content stream that starts with the matrix."""
        stream = contents if isinstance(contents, ContentStream) else ContentStream(contents, pdf)
        return add_cm(stream, ctm)

    def add_action(self, trigger: Any, action: Any) -> None:
        Action._create_new(self, trigger, action)

    def delete_action(self, trigger: Any) -> None:
        Action._delete(self, trigger)

    def transfer_rotation_to_content(self) -> None:
        transfer_rotation(self)

    def rotate(self, angle: int) -> PageObject:
        if angle % 90:
            raise ValueError("Rotation angle must be a multiple of 90")
        self[NameObject("/Rotate")] = NumberObject(self.rotation + angle)
        return self


class SaveReport(NamedTuple):
    """How the last save was made. Every write sets ``PdfWriter.last_save``.

    ``removed`` names objects the document no longer reaches that are still in the file. A
    full rewrite writes every object the writer holds, as pypdf does, so it keeps them. An
    incremental update keeps the source's bytes, so ``superseded`` objects stay readable in
    their earlier version, and so do removed ones.
    """

    kind: Literal["full", "incremental"]
    objects_written: int
    superseded: tuple[int, ...]
    removed: tuple[int, ...]


def _digest_core(core: Any) -> bytes:
    return hashlib.blake2b(serialize_object(core), digest_size=16).digest()


class PdfWriter(
    OutlineWriter, MergeWriter, EditWriter, FormWriter, CloneWriter, SaveWriter, PdfDocCommon
):
    def __init__(
        self,
        fileobj: Any = "",
        clone_from: Any = None,
        incremental: bool = False,
        full: bool = False,
        strict: bool = False,
        *,
        keep_initial_header: bool = False,
        incremental_clone_object_count_limit: int | None = 500_000,
        incremental_clone_object_id_limit: int | None = 1_000_000,
    ) -> None:
        self.strict = strict
        self.incremental = incremental or full
        self._objects: list[Any] = []
        # For each source document, by id, its object numbers' numbers here. The document
        # is kept too, because an id can be reused once its object is freed.
        self._id_translated: dict[int, dict[Any, Any]] = {}
        # Copies of a page a link reached before the page itself was added; see _add_page.
        self._superseded_pages: set[int] = set()
        self._encryption: Encryption | None = None
        self._encrypt_entry: dict[Any, Any] | None = None
        self._file_id: bytes | None = None
        self._idnum_hash: dict[bytes, Any] = {}
        # For an incremental update: a digest of each object as read, and what the file reached.
        self._original_hash: list[bytes | None] = []
        self._original_reachable: set[int] = set()
        # While the writer opens and while it writes: each object's core form by index, and
        # the changed objects. Nothing changes the objects meanwhile, so the steps share them.
        self._write_cores: dict[int, Any] | None = None
        self._increment_cache: list[IndirectObject] | None = None
        self.last_save: SaveReport | None = None
        self._objects_written = 0
        self._info_obj: Any = None
        self._file_identifiers: Any = None
        self.flattened_pages: list[PageObject] = []
        self._page_id2num: dict[int, int] = {}
        # Links on added pages, and where each added page went, for _resolve_links.
        self._unresolved_links: list[tuple[ReferenceLink, ReferenceLink]] = []
        self._merged_in_pages: dict[Any, Any] = {}
        self._count_limit = incremental_clone_object_count_limit or sys.maxsize
        self._id_limit = incremental_clone_object_id_limit or sys.maxsize
        self._header = b"%PDF-1.3"
        # The document appended to, in incremental mode only.
        self._reader: Any = None
        if self.incremental:
            fileobj = self._incremental_source(fileobj)
            self._reader = fileobj
            self._header = fileobj.pdf_header.encode()
        else:
            self._info_obj = self._add_object(
                DictionaryObject({NameObject("/Producer"): TextStringObject("pypdf")})
            )
        source = self._clone_source(fileobj, clone_from)
        self.temp_fileobj = fileobj
        self.fileobj: Any = fileobj if isinstance(fileobj, (str, Path)) else ""
        # A document cloned from fileobj is not written back to it by __exit__.
        self._is_cloned_from_fileobj = source is not None and source is fileobj
        if source is None:
            self._pages = self._add_object(
                DictionaryObject(
                    {
                        NameObject("/Type"): NameObject("/Pages"),
                        NameObject("/Count"): NumberObject(0),
                        NameObject("/Kids"): ArrayObject(),
                    }
                )
            )
            self._root_object = DictionaryObject(
                {NameObject("/Type"): NameObject("/Catalog"), NameObject("/Pages"): self._pages}
            )
            self._add_object(self._root_object)
        else:
            reader: Any = source if isinstance(source, PdfDocCommon) else self._reader_for(source)
            self.clone_document_from_reader(reader)
            if keep_initial_header and not self.incremental:
                self._header = reader.pdf_header.encode()
        if full and not incremental:
            self.incremental = False

    @staticmethod
    def _incremental_source(fileobj: Any) -> Any:
        from . import PdfReader

        if isinstance(fileobj, (str, Path)):
            fileobj = BytesIO(Path(fileobj).read_bytes())
        if isinstance(fileobj, BytesIO):
            fileobj = PdfReader(fileobj)
        if not isinstance(fileobj, PdfReader):
            raise PyPdfError("Invalid type for incremental mode")
        return fileobj

    @staticmethod
    def _clone_source(fileobj: Any, clone_from: Any) -> Any:
        """The document to start from: pypdf also takes it in place of the output file."""
        if isinstance(fileobj, (str, Path, BytesIO)) and (fileobj == "" or clone_from is not None):
            return clone_from
        if isinstance(fileobj, (str, Path)):
            path = Path(fileobj)
            return fileobj if path.exists() and path.stat().st_size else clone_from
        if isinstance(fileobj, IOBase):
            position = fileobj.tell()
            empty = fileobj.seek(0, 2) == 0
            fileobj.seek(position)
            return clone_from if empty else fileobj
        return fileobj

    @property
    def _info(self) -> DictionaryObject | None:
        return None if self._info_obj is None else self._info_obj.get_object()

    @_info.setter
    def _info(self, value: Any) -> None:
        if value is None:
            if self._info_obj is not None:
                self._objects[self._info_obj.idnum - 1] = None
            self._info_obj = None
            return
        if self._info_obj is None:
            self._info_obj = self._add_object(DictionaryObject())
        info = self._info_obj.get_object()
        items = list(dict.items(value.get_object()))
        info.clear()
        for key, item in items:
            dict.__setitem__(info, key, item)

    @property
    def xmp_metadata(self) -> Any:
        return self.root_object.xmp_metadata

    @xmp_metadata.setter
    def xmp_metadata(self, value: Any) -> None:
        catalog = self.root_object
        if value is None:
            catalog.pop("/Metadata", None)
            return
        current = catalog.get("/Metadata")
        if isinstance(current, IndirectObject):
            stream = current.get_object()
        else:
            stream = StreamObject()
            stream[NameObject("/Type")] = NameObject("/Metadata")
            stream[NameObject("/Subtype")] = NameObject("/XML")
            catalog[NameObject("/Metadata")] = self._add_object(stream)
        stream.set_data(
            value if isinstance(value, bytes) else value.stream._get_data_without_caching()
        )

    def __enter__(self) -> PdfWriter:
        return self

    def __exit__(self, *_: object) -> None:
        # An existing file was the source. pypdf leaves it alone, so it is not overwritten.
        if self.temp_fileobj and not self._is_cloned_from_fileobj:
            self.write(self.temp_fileobj)

    def close(self) -> None:
        return None

    def _translation(self, source: Any) -> dict[Any, Any]:
        # Looked up first: setdefault would build the new table on every call.
        key = id(source)
        translated = self._id_translated.get(key)
        if translated is None:
            translated = self._id_translated[key] = {"PreventGC": source}
        return translated

    def _add_object(self, obj: Any) -> IndirectObject:
        if (
            getattr(obj, "indirect_reference", None) is not None
            and obj.indirect_reference.pdf == self
        ):
            return obj.indirect_reference
        # check for /Contents in Pages (/Contents in annotations are strings)
        if isinstance(obj, DictionaryObject) and isinstance(
            obj.get("/Contents", None), (ArrayObject, DictionaryObject)
        ):
            obj[NameObject("/Contents")] = self._add_object(obj["/Contents"])
        self._objects.append(obj)
        obj.indirect_reference = IndirectObject(len(self._objects), 0, self)
        return obj.indirect_reference

    def _contents_of_other_pages(self, page: PageObject) -> set[int]:
        """Stream numbers other pages use. Pages can share a content stream."""
        numbers: set[int] = set()
        for other in self._page_list():
            # A deep copy of a page keeps the page's reference, and counts as the same page.
            same = other.indirect_reference == page.indirect_reference
            contents = None if same else other.get("/Contents")
            if isinstance(contents, IndirectObject):
                numbers.add(contents.idnum)
                contents = contents.get_object()
            if isinstance(contents, ArrayObject):
                for item in contents:
                    if isinstance(item, IndirectObject):
                        numbers.add(item.idnum)
        return numbers

    def _replace_object(self, indirect_reference: Any, obj: Any) -> Any:
        if isinstance(indirect_reference, IndirectObject):
            if indirect_reference.pdf != self:
                raise ValueError("PDF must be self")
            indirect_reference = indirect_reference.idnum
        gen = self._objects[indirect_reference - 1].indirect_reference.generation
        if (
            getattr(obj, "indirect_reference", None) is not None
            and obj.indirect_reference.pdf != self
        ):
            obj = obj.clone(self)
        self._objects[indirect_reference - 1] = obj
        obj.indirect_reference = IndirectObject(indirect_reference, gen, self)

        assert isinstance(obj, PdfObject), "mypy"
        return obj

    def get_object(self, indirect_reference: Any) -> Any:
        if isinstance(indirect_reference, int):
            obj = self._objects[indirect_reference - 1]
        elif indirect_reference.pdf != self:
            raise ValueError("PDF must be self")
        else:
            obj = self._objects[indirect_reference.idnum - 1]
        if obj is None:
            raise PdfReadError(f"Object {indirect_reference!r} not found!")
        return obj

    def get_reference(self, obj: Any) -> IndirectObject:
        reference = getattr(obj, "indirect_reference", None)
        if reference is not None and reference.pdf is self:
            return reference
        return IndirectObject(self._objects.index(obj) + 1, 0, self)

    @property
    def root_object(self) -> DictionaryObject:  # ty: ignore[invalid-property-type-override]
        return self._root_object

    @property
    def pdf_header(self) -> str:
        return self._header.decode()

    @pdf_header.setter
    def pdf_header(self, value: str | bytes) -> None:
        self._header = value.encode() if isinstance(value, str) else value

    @property
    def metadata(self) -> DocumentInformation | None:
        info = self._info
        if info is None:
            return None
        output = DocumentInformation()
        for key, value in dict.items(info):
            dict.__setitem__(output, key, value)
        output.indirect_reference = self._info_obj
        return output

    @metadata.setter
    def metadata(self, value: Any) -> None:
        if value is None:
            self._info = None
            return
        if self._info is not None:
            self._info.clear()
        self.add_metadata(value)

    def add_metadata(self, infos: Any) -> None:
        if isinstance(infos, PdfObject):
            infos = infos.get_object()
        if self._info is None:
            self._info = DictionaryObject()
        info = cast(DictionaryObject, self._info)
        for key, value in list(infos.items()):
            value = value.get_object() if isinstance(value, PdfObject) else value
            info[NameObject(key)] = create_string_object(str(value))

    @property
    def pages(self) -> _VirtualList:  # ty: ignore[invalid-property-type-override]
        return _VirtualList(self.get_num_pages, self.get_page)

    def get_num_pages(self) -> int:
        return len(self._page_list())

    def get_page(self, page_number: int) -> PageObject:
        return self._page_list()[page_number]

    def _page_list(self) -> list[PageObject]:
        # pypdf flattens again when the list was reset, as after a failed walk.
        if cast(Any, self.flattened_pages) is None:
            self._flatten()
        return self.flattened_pages

    def _get_page_number_by_indirect(self, indirect_reference: Any) -> int | None:
        if is_null_or_none(indirect_reference):
            return None
        if isinstance(indirect_reference, IndirectObject):
            if indirect_reference.pdf is not self:
                # A page of another document is no page of this one.
                return None
            idnum = indirect_reference.idnum
        else:
            idnum = indirect_reference
        pages = self.flattened_pages
        # A remembered number still holds if the page there has this object number.
        number = self._page_id2num.get(idnum)
        if number is not None and number < len(pages):
            reference = pages[number].indirect_reference
            if reference is not None and reference.idnum == idnum:
                return number
        # Pages were added, inserted or removed since, or this is no page of the writer.
        # A page that appears twice keeps its first position.
        self._page_id2num = {}
        for index, page in enumerate(pages):
            if (reference := page.indirect_reference) is not None:
                self._page_id2num.setdefault(reference.idnum, index)
        return self._page_id2num.get(idnum)

    def get_page_number(self, page: Any) -> int | None:
        return self._get_page_number_by_indirect(page.indirect_reference)

    def _get_page_in_node(self, page_number: int) -> tuple[DictionaryObject, int]:
        """The tree node and /Kids position of a page, or the top node and -1 past the end."""
        top = self.root_object["/Pages"]
        visited: set[int] = set()

        def search(node: DictionaryObject, low: int) -> tuple[Any, int]:
            if id(node) in visited:
                raise LimitReachedError("Detected cycle in /Pages hierarchy when retrieving page.")
            visited.add(id(node))
            size = node.get_resolved("/Count", 1)
            if node.get("/Type") == "/Page":
                return (node, -1) if page_number == low else (None, low + 1)
            if page_number - low >= size:
                return (top, -1) if node == top else (None, low + size)
            for index, kid in enumerate(node["/Kids"]):
                found, position = search(kid.get_object(), low)
                if found is not None:
                    return (node, index) if position < 0 else (found, position)
                low = position
            raise PyPdfError("Unexpectedly cannot find the node.")

        if page_number < 0:
            raise PyPdfError("Invalid page number")
        return search(top, 0)

    def _add_page(self, page: Any, index: int, excluded_keys: Iterable[Any] = ()) -> PageObject:
        if not isinstance(page, PageObject) or page.get("/Type") != "/Page":
            raise ValueError("Invalid page object")
        page_org = page
        excluded_keys = list(excluded_keys)
        excluded = {key for key in excluded_keys if isinstance(key, str)}
        excluded_keys += ["/Parent", "/StructParents"]
        # Acrobat does not accept two indirect references pointing on the same page;
        # therefore in order to add multiple copies of the same page, we need to create a
        # new dictionary for the page, however the objects below (including content) are
        # not duplicated:
        reference: Any = page_org.indirect_reference
        if reference is not None and (
            earlier := self._id_translated.get(id(reference.pdf), {}).get(
                (reference.idnum, reference.generation)
            )
        ):
            # A copy a link made earlier stays in the file unreached once the link is
            # patched to this one, as in pypdf. It duplicates a page still in the document,
            # so its being written hides nothing removed, and _report_save does not warn.
            self._superseded_pages.add(earlier)
        try:  # delete an already existing page
            del self._id_translated[id(reference.pdf)][(reference.idnum, reference.generation)]
        except MemoryError:
            raise
        except Exception:  # noqa: BLE001, S110
            pass
        # A page of this writer comes back itself, and is then in the page tree twice.
        output = cast("PageObject", page_org.clone(self, False, excluded_keys).get_object())
        source = page.pdf
        if source is not None:
            self._header = highest_header(self.pdf_header, source.pdf_header).encode()
        node, position = self._get_page_in_node(index)
        output[NameObject("/Parent")] = node.indirect_reference
        reference = cast(IndirectObject, output.indirect_reference)
        if position >= 0:
            node["/Kids"].insert(position, reference)
            self.flattened_pages.insert(index, output)
        else:
            node["/Kids"].append(reference)
            self.flattened_pages.append(output)
        current: Any = node
        for _ in range(1000):
            if is_null_or_none(current):
                break
            item = current.get_object()
            item[NameObject("/Count")] = NumberObject(item["/Count"] + 1)
            current = item.get("/Parent")
        else:
            raise PyPdfError("Too many recursive calls!")
        if source is not None:
            # As in pypdf: the page's links may aim at pages not added yet, so they are kept
            # and patched to the copies when the file is written. Excluded annotations,
            # as append and merge exclude them while cloning, have no links to pair.
            if "/Annots" not in excluded:
                self._unresolved_links.extend(extract_links(output, page))
            self._merged_in_pages[page.indirect_reference] = output.indirect_reference
        return output

    def add_page(self, page: Any, excluded_keys: Iterable[Any] = ()) -> PageObject:
        return self._add_page(page, len(self.flattened_pages), excluded_keys)

    def insert_page(
        self, page: Any, index: int = 0, excluded_keys: Iterable[Any] = ()
    ) -> PageObject:
        if index < 0:
            index += len(self.flattened_pages)
        if index < 0:
            raise ValueError("Invalid index value")
        if index >= len(self.flattened_pages):
            return self.add_page(page, excluded_keys)
        return self._add_page(page, index, excluded_keys)

    def add_blank_page(self, width: float | None = None, height: float | None = None) -> PageObject:
        return self.add_page(PageObject.create_blank_page(self, width, height))

    def insert_blank_page(
        self, width: float | None = None, height: float | None = None, index: int = 0
    ) -> PageObject:
        count = len(self.pages)
        if not -count <= index <= count:
            raise IndexError(f"Index should be in range [-{count}, {count}]")
        # As in pypdf, a missing or negative size comes from the neighbouring page.
        width_unset = width is None or width < 0
        height_unset = height is None or height < 0
        if width_unset or height_unset:
            if not len(self.pages):
                raise PageSizeNotDefinedError
            box = self.pages[min(index, len(self.pages) - 1)].mediabox
            width = box.width if width_unset else width
            height = box.height if height_unset else height
        return self.insert_page(PageObject.create_blank_page(self, width, height), index)

    def remove_page(self, page: Any, clean: bool = False) -> None:
        if cast(Any, self.flattened_pages) is None:
            self._flatten()
        if isinstance(page, IndirectObject):
            target = page.get_object()
            if not isinstance(target, PageObject):
                logger.warning("IndirectObject is not referencing a page")
                return
            page = target
        if not isinstance(page, int):
            try:
                page = self.flattened_pages.index(page)
            except ValueError:
                logger.warning("Cannot find page in pages")
                return
        if not 0 <= page < len(self.flattened_pages):
            logger.warning("Page number is out of range")
            return
        reference = self.flattened_pages[page].indirect_reference
        del self.pages[page]
        if clean and reference is not None:
            self._replace_object(reference, NullObject())

    def append_pages_from_reader(self, reader: Any, after_page_append: Any = None) -> None:
        for index in range(len(reader.pages)):
            page = self.add_page(reader.pages[index])
            if callable(after_page_append):
                after_page_append(page)

    def get_threads_root(self) -> ArrayObject:
        if "/Threads" not in self._root_object:
            self._root_object[NameObject("/Threads")] = ArrayObject()
        return self._root_object["/Threads"]

    @property
    def threads(self) -> ArrayObject:  # ty: ignore[invalid-property-type-override]
        return self.get_threads_root()

    @property
    def open_destination(self) -> Any:
        return self._read_open_destination()

    @open_destination.setter
    def open_destination(self, dest: Any) -> None:
        name = NameObject("/OpenAction")
        if dest is None:
            self._root_object.pop(name, None)
        elif isinstance(dest, str):
            self._root_object[name] = TextStringObject(dest)
        elif isinstance(dest, Destination):
            self._root_object[name] = dest.dest_array
        elif isinstance(dest, PageObject):
            page = NullObject() if dest.indirect_reference is None else dest.indirect_reference
            self._root_object[name] = Destination("Opening", page, PAGE_FIT).dest_array

    def _set_catalog_name(self, key: str, value: Any, allowed: Any, label: str) -> None:
        if not isinstance(value, NameObject):
            if value not in allowed:
                logger.warning("%s should be one of: %s", label, ", ".join(allowed))
            value = NameObject(value)
        self._root_object[NameObject(key)] = value

    def _set_page_layout(self, layout: Any) -> None:
        self._set_catalog_name("/PageLayout", layout, LAYOUTS, "Layout")

    def set_page_layout(self, layout: Any) -> None:
        self._set_page_layout(layout)

    def _get_page_layout(self) -> Any:
        return self._root_object.get_resolved("/PageLayout")

    @property
    def page_layout(self) -> Any:
        return self._get_page_layout()

    @page_layout.setter
    def page_layout(self, layout: Any) -> None:
        self._set_page_layout(layout)

    def _get_page_mode(self) -> Any:
        return self._root_object.get_resolved("/PageMode")

    @property
    def page_mode(self) -> Any:
        return self._get_page_mode()

    @page_mode.setter
    def page_mode(self, mode: Any) -> None:
        self._set_catalog_name("/PageMode", mode, MODES, "Mode")

    @property
    def page_labels(self) -> list[str]:
        return index2labels(self, len(self.pages))

    @property
    def user_access_permissions(self) -> UserAccessPermissions | None:
        encryption = self._encryption
        return None if encryption is None else UserAccessPermissions(encryption.P)

    @property
    def are_permissions_valid(self) -> bool | None:
        # pypdf answers for a file it has decrypted, which a writer's own encryption is not.
        return None

    def create_viewer_preferences(self) -> ViewerPreferences:
        preferences = ViewerPreferences()
        self._root_object[NameObject("/ViewerPreferences")] = self._add_object(preferences)
        return preferences

    def add_js(self, javascript: str) -> NoReturn:
        del javascript
        raise DeprecationError(
            "add_js is deprecated and was removed in pypdf 7.0.0. Use add_open_action instead."
        )

    def add_open_action(self, action: Action) -> None:
        """Add an action to the document-level JavaScript name tree, as pypdf 6.21 does."""
        return Action._create_open_action(self, action)

    def add_attachment(self, filename: str, data: str | bytes) -> EmbeddedFile:
        return EmbeddedFile._create_new(self, filename, data)

    @staticmethod
    def _reader_for(source: Any) -> Any:
        from . import PdfReader

        return PdfReader(source)

    def list_objects_in_increment(self) -> list[IndirectObject]:
        """The new and changed objects an incremental save writes."""
        if self._increment_cache is not None:
            return list(self._increment_cache)
        known = len(self._original_hash)
        changed = [
            item.indirect_reference
            for index, item in enumerate(self._objects)
            if item is not None
            and (
                index >= known or _digest_core(self._core_form(index)) != self._original_hash[index]
            )
        ]
        if self._write_cores is not None:
            self._increment_cache = changed
        return list(changed)

    def _core_form(self, index: int) -> Any:
        """The core form of self._objects[index], made once per write."""
        cores = self._write_cores
        if cores is None:
            return to_core(self._objects[index])
        if index not in cores:
            cores[index] = to_core(self._objects[index])
        return cores[index]

    def _repr_mimebundle_(
        self, include: Iterable[str] | None = None, exclude: Iterable[str] | None = None
    ) -> dict[str, Any]:
        output = BytesIO()
        self.write(output)
        data = {"application/pdf": output.getvalue()}
        if include is not None:
            data = {key: value for key, value in data.items() if key in include}
        if exclude is not None:
            data = {key: value for key, value in data.items() if key not in exclude}
        return data


__all__ = ("PageObject", "PdfWriter", "SaveReport")
