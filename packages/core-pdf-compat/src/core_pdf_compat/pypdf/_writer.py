"""pypdf's PdfWriter, over a table of generic objects and core-pdf's serializer."""

from __future__ import annotations

import hashlib
import logging
import sys
from collections.abc import Iterable, Iterator, Sequence
from copy import copy, replace
from io import BytesIO, IOBase
from pathlib import Path
from typing import Any, Literal, NamedTuple, NoReturn, cast
lazy import secrets

from core_pdf.impl.base.types import PdfReference
from core_pdf.impl.document.object_writer import serialize_object
from core_pdf.impl.spec.exceptions import PdfParseError as CorePdfParseError
lazy from core_pdf.impl.document.editing import (
    TRAILER_KEYS,
    EditableDocument,
    SavedPdf,
    file_header,
    references_in,
    serialize_body,
)
lazy from core_pdf.impl.spec.s_07_security.output import describe_encryption
lazy from core_pdf.impl.spec.s_07_syntax.serialize import ObjectLayout

from ._doc_common import DocumentInformation, PdfDocCommon, _VirtualList, highest_header
from ._encryption import EncryptAlgorithm, Encryption
from ._generic_trees import EmbeddedFile, NamedReferenceLink, ReferenceLink, extract_links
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
from ._page_tree import flatten_page_tree
from ._text import (
    ALL_ORIENTATIONS,
    TextOptions,
    extract_form_text,
    extract_layout_text,
    extract_legacy_text,
    irregular_contents,
    irregular_dictionaries_reported,
)
from ._writer_edit import EditWriter
from ._writer_forms import FormWriter
from ._writer_merge import MergeWriter
from ._writer_outline import OutlineWriter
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
    _SCALAR_TYPES,
    PAGE_FIT,
    ArrayObject,
    ByteStringObject,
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
    _trimmed_ignore_fields,
    core_reference,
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


ALL_DOCUMENT_PERMISSIONS = UserAccessPermissions.all()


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
    args: tuple[Any, ...], orientations: int | tuple[int, ...], space_width: float
) -> tuple[tuple[int, ...], float]:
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
        box = page.get_resolved(name)
        if isinstance(box, RectangleObject):
            return box
        for key in (name, *fallbacks):
            box = page.get_resolved(key)
            if not is_null_or_none(box):
                break
        if not isinstance(box, ArrayObject):
            raise ValueError(f"Expected an array of four values for {name}, got {box}")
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

    def __init__(self, pdf: Any = None, indirect_reference: Any = None) -> None:
        super().__init__()
        self._pdf = pdf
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
        return int(self.get_resolved("/Rotate", 0))

    @rotation.setter
    def rotation(self, angle: int) -> None:
        # pypdf rounds to the nearest multiple of 90.
        self[NameObject("/Rotate")] = NumberObject(((int(angle) + 45) // 90 * 90) % 360)

    @property
    def pdf(self) -> Any:
        reference = self.indirect_reference
        return self._pdf if reference is None else reference.pdf

    @property
    def writer(self) -> PdfWriter | None:
        pdf = self.pdf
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
        document = self.pdf
        if document is None:
            return None
        pages = document._page_list()
        return next((index for index, page in enumerate(pages) if page is self), None)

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
        space_width: float = 200.0,
        visitor_operand_before: Any = None,
        visitor_operand_after: Any = None,
        visitor_text: Any = None,
        extraction_mode: str = "plain",
        **kwargs: Any,
    ) -> str:
        if extraction_mode not in {"plain", "layout"}:
            raise ValueError(f"Invalid text extraction mode '{extraction_mode}'")
        orientations, _ = _positional_text_arguments(args, orientations, space_width)
        if extraction_mode == "layout":
            visitors = {
                "visitor_operand_before": visitor_operand_before,
                "visitor_operand_after": visitor_operand_after,
                "visitor_text": visitor_text,
            }
            for name, visitor in visitors.items():
                if visitor:
                    logger.warning("Argument %s is ignored in layout mode", name)
        if extraction_mode == "layout":
            self._check_layout_resources()
            contents = self.get_resolved("/Contents")
            if not isinstance(contents, (ArrayObject, StreamObject)):
                return ""  # No content can be extracted (certainly an empty page).
            resources = self.get_resolved("/Resources")
            if not isinstance(resources, DictionaryObject):
                resources = DictionaryObject()
        else:
            resources = _page_resources(self)
            if not resources:
                # pypdf reads no text, and no damage, from a page without resources.
                return ""
            _font_resources(resources)
        fonts = resources.get_resolved("/Font")
        if is_null_or_none(self.get_resolved("/Contents")) and not fonts:
            return ""  # Without contents, only reading a font can still fail.
        options = TextOptions(
            orientations, visitor_operand_before, visitor_operand_after, visitor_text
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
            try:
                return self._extract_text_from(pdf, source, options, layout, damaged)
            except CorePdfParseError:
                pass
        # Core cannot parse an object pypdf's reader reads: the text comes from the objects
        # as the facade reads them.
        return self._extract_text_from(*self._text_source(True), options, layout, True)

    def _extract_text_from(
        self,
        pdf: Any,
        source: Any,
        options: TextOptions,
        layout: dict[str, Any] | None,
        damaged: bool,
    ) -> str:
        with irregular_dictionaries_reported(pdf):
            data = (
                self._get_contents_as_bytes()
                if damaged or irregular_contents(self, pdf, source)
                else None
            )
            if layout is not None:
                return extract_layout_text(source, pdf.text_caches, data, pdf, **layout)
            options = replace(options, reader=pdf)
            return extract_legacy_text(source, pdf.text_caches, options, data)

    def _check_layout_resources(self) -> None:
        """Warn where pypdf's layout mode does, looking for /Font in /Resources up the tree."""
        node: Any = self
        visited: set[int] = set()
        while True:
            if id(node) in visited:
                logger.warning("Detected cycle in /Parent hierarchy when retrieving fonts.")
                break
            visited.add(id(node))
            resources = node.get("/Resources", DictionaryObject())
            if isinstance(resources, IndirectObject):
                resources = resources.get_object()
            if not isinstance(resources, DictionaryObject):
                logger.warning("Page resources are not a dictionary: %s", resources)
            elif self.pdf is not None:
                _font_resources(resources)
            parent = node.get("/Parent", NullObject())
            if isinstance(parent, IndirectObject):
                parent = parent.get_object()
            if not isinstance(parent, DictionaryObject):
                break
            node = parent

    def _damaged_source(self) -> bool:
        """Whether the page comes from a file core recovered differently from pypdf's reader.

        Its content streams are then read as pypdf's reader reads them.
        """
        from . import PdfReader

        return isinstance(self.pdf, PdfReader) and self.pdf._core_xref_differs

    def _text_source(self, serialized: bool = False) -> tuple[Any, Any]:
        """The reader and core-pdf page to extract from."""
        # A changed page has no copy in a file, so it goes through a serialized document, as
        # does one whose objects core reads otherwise than pypdf's reader.
        from . import PdfReader

        pdf = self.pdf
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
        space_width: float = 200.0,
        visitor_operand_before: Any = None,
        visitor_operand_after: Any = None,
        visitor_text: Any = None,
    ) -> str:
        del space_width
        pdf, source = self._text_source()
        options = TextOptions(
            orientations, visitor_operand_before, visitor_operand_after, visitor_text, pdf
        )
        return extract_form_text(source, to_core(xform), pdf.text_caches, options)

    def get_contents(self) -> ContentStream | None:
        contents = self.get_resolved("/Contents")
        return None if is_null_or_none(contents) else ContentStream(contents, self.pdf)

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
            if self.pdf is not None:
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

    def add_action(self, trigger: Any, action: Any) -> None:
        Action._create_new(self, trigger, action)

    def delete_action(self, trigger: Any) -> None:
        Action._delete(self, trigger)

    def transfer_rotation_to_content(self) -> None:
        transfer_rotation(self)

    def rotate(self, angle: int) -> PageObject:
        if angle % 90:
            raise ValueError("Rotation angle must be a multiple of 90")
        self[NameObject("/Rotate")] = NumberObject((self.rotation + angle) % 360)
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


class PdfWriter(OutlineWriter, MergeWriter, EditWriter, FormWriter, PdfDocCommon):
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
        self._chain_visited: set[tuple[int, int]] = set()
        # Copies of a page a link reached before the page itself was added; see _import_page.
        self._superseded_pages: set[int] = set()
        self._importing = False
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
        self._write_increment: list[IndirectObject] | None = None
        self.last_save: SaveReport | None = None
        self._objects_written = 0
        self._info_obj: Any = None
        self._ID: Any = None
        self.flattened_pages: list[PageObject] = []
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
        self._cloned = False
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
            self._cloned = True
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
        stream.set_data(value if isinstance(value, bytes) else value.stream.get_data())

    def __enter__(self) -> PdfWriter:
        return self

    def __exit__(self, *_: object) -> None:
        # An existing file was the source. pypdf leaves it alone, so it is not overwritten.
        if self.temp_fileobj and not self._cloned:
            self.write(self.temp_fileobj)

    def close(self) -> None:
        return None

    def __deepcopy__(self, memo: Any) -> PdfWriter:
        # A deep copy of a page keeps its document, as a copied reference does.
        return self

    def _translation(self, source: Any) -> dict[Any, Any]:
        # Looked up first: setdefault would build the new table on every call.
        key = id(source)
        translated = self._id_translated.get(key)
        if translated is None:
            translated = self._id_translated[key] = {"PreventGC": source}
        return translated

    def _add_object(self, value: Any) -> IndirectObject:
        reference = getattr(value, "indirect_reference", None)
        if reference is not None and reference.pdf is self:
            return reference
        self._objects.append(value)
        reference = IndirectObject(len(self._objects), 0, self)
        value.indirect_reference = reference
        return reference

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

    def _replace_object(self, indirect: Any, obj: Any) -> Any:
        if isinstance(indirect, IndirectObject):
            if indirect.pdf is not self:
                raise ValueError("PDF must be self")
            number = indirect.idnum
        else:
            number = indirect
        current = getattr(obj, "indirect_reference", None)
        if current is not None and current.pdf is not self:
            imported: Any = self._import(obj, current.pdf)
            obj = imported.get_object() if isinstance(imported, IndirectObject) else imported
        generation = getattr(indirect, "generation", 0)
        self._objects[number - 1] = obj
        obj.indirect_reference = IndirectObject(number, generation, self)
        return obj

    def get_object(self, indirect_reference: Any) -> Any:
        if isinstance(indirect_reference, IndirectObject) and indirect_reference.pdf is not self:
            raise ValueError("PDF must be self")
        number = getattr(indirect_reference, "idnum", indirect_reference)
        found = self._objects[number - 1] if 0 < number <= len(self._objects) else None
        if found is None:
            raise PdfReadError(f"Object {indirect_reference!r} not found!")
        return found

    def get_reference(self, obj: Any) -> IndirectObject:
        reference = getattr(obj, "indirect_reference", None)
        if reference is not None and reference.pdf is self:
            return reference
        return IndirectObject(self._objects.index(obj) + 1, 0, self)

    @property
    def root_object(self) -> DictionaryObject:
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
        if isinstance(indirect_reference, int):
            indirect_reference = IndirectObject(indirect_reference, 0, self)
        target = indirect_reference.get_object()
        return target.page_number if isinstance(target, PageObject) else None

    def get_page_number(self, page: Any) -> int | None:
        return page.page_number if isinstance(page, PageObject) else None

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
        # Numbers in the list mean a limit on the depth in pypdf: only the page's level is cut.
        fields = [*excluded_keys, "/Parent", "/StructParents"]
        excluded = {key for key in fields[:-2] if isinstance(key, str)}
        output = self._import_page(page, fields)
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
        count = len(self.flattened_pages)
        if index < 0:
            index += count
        if index < 0:
            raise ValueError("Invalid index value")
        return self._add_page(page, min(index, count), excluded_keys)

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

    def _import_page(self, page: Any, fields: list[Any]) -> PageObject:
        reference = page.indirect_reference
        owner = getattr(reference, "pdf", None)
        translated = self._translation(owner)
        # A page gets a dictionary of its own each time, as in pypdf, even if a link copied it
        # before: that copy stays, and the link keeps pointing at it.
        output: Any = PageObject()
        # pypdf's clone passes the excluded keys down to every level below the page, so a
        # page a link reaches is copied without its /Parent. A key after a number n is left
        # out only n levels deep: [1, "/B"] drops the page's /B, not a font's.
        fields = _trimmed_ignore_fields(fields)
        excluded = {key for key in fields if isinstance(key, str)}
        number = self._add_object(output).idnum
        if reference is not None:
            # A copy a link made earlier stays in the file unreached once the link is
            # patched to this one, as in pypdf. It duplicates a page still in the document,
            # so its being written hides nothing removed, and _report_save does not warn.
            if (earlier := translated.get(reference.idnum)) is not None:
                self._superseded_pages.add(earlier)
            translated[reference.idnum] = number
        for key, value in dict.items(page):
            if key not in excluded:
                dict.__setitem__(output, key, self._import(value, owner, fields))
        for key in ("/Resources", "/MediaBox", "/CropBox", "/Rotate"):
            if key not in output and key not in excluded:
                inherited = page.get_inherited(key)
                if inherited is not None:
                    dict.__setitem__(
                        output, NameObject(key), self._import(inherited, owner, fields)
                    )
        return output

    def _import(self, value: Any, owner: Any, fields: Sequence[Any] = ()) -> Any:
        """Copy a value from another document, with what it refers to.

        Objects are numbered depth first, as pypdf does. Work goes on a stack of generators
        rather than through recursion, as a real outline can be longer than Python's stack.
        """
        outermost = not self._importing
        if outermost:
            # pypdf's clone keeps one set of the items it reached along linked lists.
            self._chain_visited = set()
            self._importing = True
        try:
            pending: list[Iterator[None]] = []
            output = self._bring(value, owner, pending, fields)
            while pending:
                if next(pending[-1], self) is self:
                    pending.pop()
        finally:
            if outermost:
                self._importing = False
        return output

    def _bring(
        self,
        value: Any,
        owner: Any,
        pending: list[Any],
        fields: Sequence[Any] = (),
        target: Any = None,
    ) -> Any:
        """`target`, if not None, is what `value`, a reference, has just been read as."""
        if type(value) in _SCALAR_TYPES:
            return value
        if isinstance(value, IndirectObject):
            if value.pdf is self:
                return value
            # A page built outside a writer can hold references from several documents.
            owner = value.pdf
            translated = self._translation(owner)
            if value.idnum in translated:
                return self._numbered_reference(translated[value.idnum])
            if target is None:
                target = value.get_object()
            if target is None:
                target = NullObject()
            duplicate = self._empty_copy(target)
            if duplicate is target:
                # A plain value is shared with the source, which must keep its own reference.
                duplicate = copy(target)
                duplicate.indirect_reference = None
            reference = self._add_object(duplicate)
            translated[value.idnum] = reference.idnum
            if isinstance(target, (DictionaryObject, ArrayObject)):
                pending.append(self._fill_copy(duplicate, target, owner, pending, fields))
            return reference
        duplicate = self._empty_copy(value)
        if duplicate is value:
            return value
        pending.append(self._fill_copy(duplicate, value, owner, pending, fields))
        # A page built outside a writer can hold a stream directly, which PDF does not allow.
        return self._add_object(duplicate) if isinstance(duplicate, StreamObject) else duplicate

    def _numbered_reference(self, number: int) -> IndirectObject:
        """The reference to object `number`: the object's own, shared as pypdf's clone shares
        it, when it still names that object; otherwise a new one.
        """
        found = self._objects[number - 1] if 0 < number <= len(self._objects) else None
        reference = getattr(found, "indirect_reference", None)
        if (
            type(reference) is IndirectObject
            and reference.pdf is self
            and reference.idnum == number
            and reference.generation == 0
        ):
            return reference
        return IndirectObject(number, 0, self)

    @staticmethod
    def _empty_copy(value: Any) -> Any:
        if isinstance(value, StreamObject):
            duplicate = (
                ContentStream(None, None) if isinstance(value, ContentStream) else type(value)()
            )
            # The stored bytes stay encoded, so they keep matching the copied /Filter.
            duplicate._data = value._stored_data()
            return duplicate
        if isinstance(value, DictionaryObject):
            return DictionaryObject()
        if isinstance(value, ArrayObject):
            return ArrayObject()
        return value

    def _bring_array_item(
        self, item: Any, owner: Any, pending: list[Any], fields: Sequence[Any]
    ) -> Any:
        """pypdf gives a stream in an array its own copy each time, so pages stop sharing it."""
        if type(item) in _SCALAR_TYPES:
            return item
        if isinstance(item, IndirectObject) and item.pdf is not self:
            target = item.get_object()
            if isinstance(target, StreamObject):
                duplicate = self._empty_copy(target)
                reference = self._add_object(duplicate)
                pending.append(self._fill_copy(duplicate, target, item.pdf, pending, fields))
                return reference
            # Read once: reading it again gives the same value, or another copy of it.
            return self._bring(item, owner, pending, fields, target)
        return self._bring(item, owner, pending, fields)

    def _number_chains(
        self,
        value: DictionaryObject,
        duplicate: Any,
        owner: Any,
        pending: list[Any],
        fields: Sequence[Any],
    ) -> None:
        """Number a linked list in order before its items are filled, as pypdf does.

        Each copy gets its link first, so the link key comes first in it. Filling the first
        item then follows its back link to `value`, so `value` finishes before the items, and
        that item holds the back link second. pypdf does this unless `value` was itself reached
        along a list, which its clone tracks in `visited`.
        """
        kind_resolved = False
        kind: Any = None
        for key, back in (("/Next", "/Prev"), ("/Prev", "/Next"), ("/N", "/V"), ("/V", "/N")):
            if key not in value or key in fields:
                continue
            if not kind_resolved:
                kind = value.get_resolved("/Type")
                kind_resolved = True
            start = len(pending)
            current: Any = value
            holder = duplicate
            members: list[tuple[Any, Any]] = []
            while key in current:
                link = dict.__getitem__(current, key)
                if not isinstance(link, IndirectObject) or link.pdf is self:
                    break
                current = link.get_object()
                if not isinstance(current, DictionaryObject):
                    break
                other = current.get_resolved("/Type")
                if kind is not None and other is not None and kind != other:
                    break
                if link.idnum in self._translation(link.pdf):
                    break
                reference = self._bring(link, owner, pending, fields)
                if not isinstance(holder, DictionaryObject) or key in holder:
                    break
                dict.__setitem__(holder, NameObject(key), reference)
                self._chain_visited.add((id(link.pdf), link.idnum))
                holder = reference.get_object() if isinstance(reference, IndirectObject) else None
                members.append((current, holder))
            if len(pending) == start and not members:
                continue
            chain = list(reversed(pending[start:]))
            del pending[start:]
            if members and self._fills_head_first(value, duplicate, members[0], back):
                # Below the generator filling `value`, so these run once it is done.
                pending[start - 1 : start - 1] = chain
            else:
                pending.extend(chain)

    def _fills_head_first(
        self, value: DictionaryObject, duplicate: Any, first: tuple[Any, Any], back: str
    ) -> bool:
        source, copy = first
        link = dict.get(source, back)
        head = getattr(value, "indirect_reference", None)
        if not isinstance(link, IndirectObject) or head is None or not isinstance(copy, dict):
            return False
        if (link.idnum, link.generation) != (head.idnum, head.generation) or back in copy:
            return False
        if (id(head.pdf), head.idnum) in self._chain_visited:
            return False
        kinds = {source.get_resolved("/Type"), value.get_resolved("/Type")} - {None}
        if len(kinds) > 1:
            return False
        reference = getattr(duplicate, "indirect_reference", None)
        if reference is None:
            return False
        dict.__setitem__(copy, NameObject(back), reference)
        return True

    def _fill_copy(
        self, duplicate: Any, value: Any, owner: Any, pending: list[Any], fields: Sequence[Any] = ()
    ) -> Iterator[None]:
        if isinstance(value, DictionaryObject):
            # As pypdf's DictionaryObject._clone: each level counts down the limited keys.
            if fields:
                fields = _trimmed_ignore_fields(fields)
            before = len(pending)
            self._number_chains(value, duplicate, owner, pending, fields)
            if len(pending) != before:
                yield
            for key, item in dict.items(value):
                if key in fields:
                    continue
                if type(item) in _SCALAR_TYPES:
                    dict.__setitem__(duplicate, key, item)
                    continue
                before = len(pending)
                dict.__setitem__(duplicate, key, self._bring(item, owner, pending, fields))
                if len(pending) != before:
                    yield
        elif isinstance(value, ArrayObject):
            # ArrayObject keeps list's iteration; a subclass may not.
            for item in value if type(value) is ArrayObject else list.__iter__(value):
                if type(item) in _SCALAR_TYPES:
                    duplicate.append(item)
                    continue
                before = len(pending)
                duplicate.append(self._bring_array_item(item, owner, pending, fields))
                if len(pending) != before:
                    yield

    def clone_reader_document_root(self, reader: Any) -> None:
        self._info_obj = None
        if self.incremental:
            self._clone_in_place(reader)
        else:
            self._objects.clear()
            self._id_translated.clear()
            root = self._import(reader.trailer.raw_get("/Root"), reader)
            self._root_object = root.get_object()
            self._add_object(self._root_object)
            self._pages = self._add_object(self._root_object["/Pages"])
            self._root_object[NameObject("/Pages")] = self._pages
        self._check_trailer_size(reader)
        # Before flattening, which moves inherited entries into the pages as pypdf does.
        if self.incremental:
            # One core form per object serves both the hashes and the reachability walk.
            self._write_cores = {}
            try:
                self._original_hash = [
                    None if item is None else _digest_core(self._core_form(index))
                    for index, item in enumerate(self._objects)
                ]
                self._original_reachable = set(self._reachable())
            finally:
                self._write_cores = None
        self._flatten()
        for page in self.flattened_pages:
            self._replace_object(page.indirect_reference, page)
            if not self.incremental:
                page[NameObject("/Parent")] = self._pages
        if not self.incremental:
            # pypdf lists every page under the root and leaves /Count alone. The nodes this
            # leaves unreached are still written, as every object is.
            references = [page.indirect_reference for page in self.flattened_pages]
            self._pages.get_object()[NameObject("/Kids")] = ArrayObject(references)

    def _collect_incremental_clone_object_ids(self, reader: Any) -> list[int]:
        found = {number for entry in reader.xref.values() for number in entry}
        numbers = sorted((found | set(reader.xref_objStm)) - {0})
        if len(numbers) > self._count_limit:
            raise LimitReachedError(
                f"Incremental clone object count {len(numbers)} exceeds "
                f"maximum allowed count {self._count_limit}."
            )
        if numbers and numbers[-1] > self._id_limit:
            raise LimitReachedError(
                f"Incremental clone object ID {numbers[-1]} exceeds "
                f"maximum allowed ID {self._id_limit}."
            )
        return numbers

    def _clone_in_place(self, reader: Any) -> None:
        """Copy every object under its own number, as an update has to refer to them."""
        numbers = self._collect_incremental_clone_object_ids(reader)
        generations = {
            number: generation for generation, entry in reader.xref.items() for number in entry
        }
        self._objects = [None] * (numbers[-1] if numbers else 0)
        for number in numbers:
            generation = generations.get(number, 0)
            target = reader.get_object(IndirectObject(number, generation, reader))
            if target is None or isinstance(target, NullObject):
                continue
            duplicate = self._same_numbers(target)
            duplicate.indirect_reference = IndirectObject(number, generation, self)
            self._objects[number - 1] = duplicate
        reference = reader.trailer.raw_get("/Root")
        self._root_object = self._objects[reference.idnum - 1]
        self._pages = self._same_numbers(self._root_object.raw_get("/Pages"))

    def _same_numbers(self, value: Any) -> Any:
        if isinstance(value, IndirectObject):
            return IndirectObject(value.idnum, value.generation, self)
        duplicate = self._empty_copy(value)
        if isinstance(value, DictionaryObject):
            for key, item in dict.items(value):
                dict.__setitem__(duplicate, key, self._same_numbers(item))
        elif isinstance(value, ArrayObject):
            duplicate.extend(self._same_numbers(item) for item in list.__iter__(value))
        elif duplicate is value:
            duplicate = copy(value)
            duplicate.indirect_reference = None
        return duplicate

    def _check_trailer_size(self, reader: Any) -> None:
        size = reader.trailer.get_resolved("/Size")
        count = len(self._objects)
        if isinstance(size, int) and count > size:
            message = f"Object count {count} exceeds defined trailer size {size}"
            if self.strict:
                raise PdfReadError(message)
            logger.warning(message)

    def _flatten(self, list_only: bool = False) -> None:
        """List the pages, moving what they inherit from the tree into each of them."""
        self.flattened_pages = cast(Any, None)

        def make_page(
            node: DictionaryObject, reference: IndirectObject | None, inherit: dict[str, Any]
        ) -> PageObject:
            page = PageObject(self, reference)
            if reference is not None or not list_only:
                for key, item in dict.items(node):
                    dict.__setitem__(page, key, item)
            for key, item in inherit.items():
                if key not in page:
                    dict.__setitem__(page, NameObject(key), item)
            return page

        pages = self.root_object.get("/Pages", NullObject()).get_object()
        self.flattened_pages = flatten_page_tree(
            pages,
            strict=self.strict,
            make_page=make_page,
            inherited_value=lambda node, key: node.raw_get(key),
            count_own_entries=lambda reference: reference is not None or not list_only,
        )

    def clone_document_from_reader(self, reader: Any, after_page_append: Any = None) -> None:
        self.clone_reader_document_root(reader)
        info = reader.trailer.get("/Info") if not isinstance(reader, PdfWriter) else None
        if not is_null_or_none(info):
            target = cast(Any, info).get_object()
            if isinstance(info, IndirectObject) and self.incremental:
                self._info_obj = IndirectObject(info.idnum, info.generation, self)
            elif isinstance(info, IndirectObject):
                # pypdf 7.0.0 clones the information dictionary with what it refers to: it is
                # numbered first, then its values.
                self._info_obj = self._import(info, reader)
            else:
                self._info_obj = self._add_object(self._import(target, reader))
        identifier = reader.trailer.get_resolved("/ID")
        if isinstance(identifier, ArrayObject):
            self._ID = ArrayObject(
                ByteStringObject(item.get_original_bytes())
                if isinstance(item, TextStringObject)
                else item
                for item in identifier
            )
        if callable(after_page_append):
            for page in self.flattened_pages:
                after_page_append(page)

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
        if self._write_increment is not None:
            return list(self._write_increment)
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
            self._write_increment = changed
        return list(changed)

    def _core_form(self, index: int) -> Any:
        """The core form of self._objects[index], made once per write."""
        cores = self._write_cores
        if cores is None:
            return to_core(self._objects[index])
        if index not in cores:
            cores[index] = to_core(self._objects[index])
        return cores[index]

    def write_stream(self, stream: Any) -> None:
        if hasattr(stream, "mode") and "b" not in stream.mode:
            logger.warning(
                "File <%s> to write to is not in binary mode. It may not be written to correctly.",
                stream.name,
            )
        self._resolve_links()
        self._write_cores = {}
        try:
            if (
                self.incremental
                and self._reader.is_encrypted
                and len(self.list_objects_in_increment()) > 0
            ):
                raise NotImplementedError(
                    "Writing incremental updates of encrypted PDF files is currently not supported."
                )
            data = self.write_bytes()
        finally:
            self._write_cores = None
            self._write_increment = None
        stream.write(data)

    def _resolve_links(self) -> None:
        """Aim the links of added pages at the copies of their target pages, as pypdf does."""
        known_names: set[str] | None = None
        for new_link, old_link in self._unresolved_links:
            old_page = old_link.find_referenced_page()
            if not old_page:
                continue
            new_page = self._merged_in_pages.get(old_page)
            if new_page is None:
                continue
            if isinstance(new_link, NamedReferenceLink):
                if known_names is None:
                    known_names = set(self.named_destinations)
                new_link.patch_reference(self, new_page, known_names=known_names)
            else:
                new_link.patch_reference(self, new_page)

    def generate_file_identifiers(self) -> None:
        """Random file identifiers, as pypdf 7.0.0 makes them (#4366): the first is kept once
        set, the second changes each time.
        """
        if self._ID:
            first = self._ID[0]
            second = ByteStringObject(secrets.token_bytes(16))
        else:
            first = ByteStringObject(secrets.token_bytes(16))
            second = first
        self._ID = ArrayObject((first, second))

    def encrypt(
        self,
        user_password: str,
        owner_password: str | None = None,
        use_128bit: bool = True,
        permissions_flag: UserAccessPermissions = ALL_DOCUMENT_PERMISSIONS,
        *,
        algorithm: str | None = None,
    ) -> None:
        """Encrypt the written file, as pypdf does. Only the key is kept, not the passwords."""
        if self.incremental:
            raise NotImplementedError(
                "Encrypting incremental PDF files is currently not supported."
            )
        if algorithm is None:
            chosen = EncryptAlgorithm.RC4_128 if use_128bit else EncryptAlgorithm.RC4_40
        else:
            try:
                chosen = EncryptAlgorithm[algorithm.replace("-", "_")]
            except KeyError:
                raise ValueError(f"Algorithm '{algorithm}' NOT supported") from None
        self.generate_file_identifiers()
        self._file_id = bytes(self._ID[0])
        encryption = Encryption.make(chosen, permissions_flag, self._file_id)
        self._encrypt_entry = encryption.write_entry(
            user_password, owner_password or user_password, strict=self.strict
        )
        self._encryption = encryption

    @property
    def is_encrypted(self) -> bool:
        return self._encryption is not None

    def write(self, stream: Any) -> tuple[bool, Any]:
        if stream == "":
            raise ValueError(f"Output({stream=}) is empty.")
        if isinstance(stream, (str, Path)):
            with Path(stream).open("wb") as handle:
                self.write_stream(handle)
            return True, handle
        self.write_stream(stream)
        stream.flush()
        return False, stream

    def _reachable(self) -> dict[int, Any]:
        """Core forms of the objects the file reaches, by object number.

        A full rewrite leaves out anything else, so removed pages and images are gone from
        the output rather than kept as unused objects.
        """
        trailer = self._trailer()
        output: dict[int, Any] = {}
        pending = references_in(trailer)
        visited: set[int] = set()
        while pending:
            reference = pending.pop()
            number = reference.object_number
            if number in visited or not 0 < number <= len(self._objects):
                continue
            visited.add(number)
            item = self._objects[number - 1]
            if item is None:
                continue
            core = self._core_form(number - 1)
            output[number] = core
            pending.extend(references_in(core))
        return output

    def _core_key(self, number: int, item: Any) -> PdfReference:
        """PdfReference(number, 0), shared with the core forms that refer to the object."""
        reference = getattr(item, "indirect_reference", None)
        if (
            type(reference) is IndirectObject
            and reference.pdf is self
            and reference.idnum == number
            and reference.generation == 0
        ):
            return core_reference(reference)
        return PdfReference(number, 0)

    def _trailer(self) -> dict[str, Any]:
        trailer = {"Root": to_core(self._root_object.indirect_reference)}
        if self._info_obj is not None:
            trailer["Info"] = to_core(self._info_obj)
        if self._ID is not None:
            trailer["ID"] = to_core(self._ID)
        return trailer

    def _serialized(self) -> bytes:
        header = file_header(self._header)
        # Every object the writer holds, as pypdf writes them, reached or not. A page removed
        # through the writer stays in the file, as in pypdf; EditableDocument.save drops it.
        objects: dict[PdfReference, Any] = {}
        for index, item in enumerate(self._objects):
            if item is not None:
                objects[self._core_key(index + 1, item)] = self._core_form(index)
        self._objects_written = len(objects)
        trailer = self._trailer()
        security = None
        exempt = set[int]()
        if self._encryption is not None:
            security = self._encryption.handler
            # Past every object in the table, as what is left out keeps its number.
            entry = PdfReference(len(self._objects) + 1, 0)
            objects[entry] = self._encrypt_entry
            exempt.add(entry.object_number)
            trailer["Encrypt"] = entry
        return header + serialize_body(
            len(header), objects, trailer, ObjectLayout.SPACED, security=security, exempt=exempt
        )

    def _incremental_update(self) -> SavedPdf | bytes:
        """The source's bytes, unchanged, followed by the objects that changed."""
        changed = self.list_objects_in_increment()
        document = self._reader._pdf
        editable = EditableDocument(document)
        trailer = self._trailer()
        same_trailer = all(editable.trailer.get(key) == trailer.get(key) for key in TRAILER_KEYS)
        if not changed and same_trailer:
            return bytes(document.raw_data)
        for reference in changed:
            core = to_core(reference.get_object())
            editable.set_object(PdfReference(reference.idnum, reference.generation), core)
        # pypdf numbers the xref stream after its own table, not after a declared /Size, which
        # can be too large. Every number in the file's sections stays clear of it.
        kept, compressed = editable.existing_entries()
        editable.next_object_number = max(len(self._objects), *kept, *compressed, 0) + 1
        for key in TRAILER_KEYS:
            editable.trailer.pop(key, None)
        editable.trailer.update(trailer)
        # An xref stream either way, and an encrypted source's update in the clear, as in pypdf.
        return editable.save_incremental(
            xref_stream=True, layout=ObjectLayout.SPACED, keep_encryption=False
        )

    def _report_save(self) -> None:
        if not self.incremental:
            # pypdf writes every object it holds, so what the document no longer reaches is
            # still in the file, and named here.
            reached = self._reachable().keys()
            kept = tuple(
                index + 1
                for index, item in enumerate(self._objects)
                if item is not None and index + 1 not in reached
            )
            self.last_save = SaveReport("full", self._objects_written, (), kept)
            if set(kept) - self._superseded_pages:
                logger.warning(
                    "Saved %d objects the document no longer reaches, as pypdf does. "
                    "EditableDocument.save leaves them out.",
                    len(kept),
                )
            return
        changed = {reference.idnum for reference in self.list_objects_in_increment()}
        present = {number for number, value in self._reachable().items() if value is not None}
        removed = tuple(sorted(self._original_reachable - present))
        superseded = tuple(
            number for number in sorted(changed) if number <= len(self._original_hash)
        )
        self.last_save = SaveReport("incremental", len(changed), superseded, removed)
        if removed:
            logger.warning(
                "Saved incrementally, so the %d removed objects stay readable in the earlier "
                "revision of the file. Write a full rewrite to remove them.",
                len(removed),
            )

    def write_bytes(self) -> SavedPdf:
        data = self._incremental_update() if self.incremental else self._serialized()
        self._report_save()
        if self.incremental and self.last_save is not None:
            # The writer's own table knows what it removed; the source's numbers are the same.
            return SavedPdf(
                bytes(data),
                incremental=True,
                encryption=getattr(data, "encryption", None),
                xref_stream=getattr(data, "xref_stream", False),
                removed=self.last_save.removed,
            )
        handler = None if self._encryption is None else self._encryption.handler
        encryption = None if handler is None else describe_encryption(handler.config)
        return SavedPdf(
            data, incremental=self.incremental, encryption=encryption, xref_stream=False
        )

    def _repr_mimebundle_(
        self, include: Iterable[str] | None = None, exclude: Iterable[str] | None = None
    ) -> dict[str, Any]:
        output = BytesIO()
        self.write(output)
        data = {"application/pdf": output}
        if include is not None:
            data = {key: value for key, value in data.items() if key in include}
        if exclude is not None:
            data = {key: value for key, value in data.items() if key not in exclude}
        return data


__all__ = ("PageObject", "PdfWriter", "SaveReport")
