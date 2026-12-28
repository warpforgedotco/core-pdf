"""pypdf's PdfWriter, over a table of generic objects and core-pdf's serializer."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import sys
from collections.abc import Iterable
from io import BytesIO, IOBase
from pathlib import Path
from typing import IO, Any, Literal, NamedTuple, NoReturn, Self, cast

from core_pdf.impl.document.object_writer import serialize_object
lazy from core_pdf_compat.pypdf._page_labels import index2labels

from ._deprecation import deprecation_with_replacement
from ._doc_common import DocumentInformation, PdfDocCommon, _VirtualList
from ._encryption import Encryption
from ._generic_trees import EmbeddedFile, ReferenceLink, extract_links
from ._page import PageObject
from ._writer_clone import CloneWriter
from ._writer_edit import EditWriter
from ._writer_forms import FormWriter
from ._writer_merge import MergeWriter
from ._writer_outline import OutlineWriter
from ._writer_save import SaveWriter
from .actions import Action
from .constants import CatalogAttributes, Core, PagesAttributes, UserAccessPermissions
from .errors import PdfReadError, PyPdfError
from .generic import (
    PAGE_FIT,
    ArrayObject,
    ByteStringObject,
    Destination,
    DictionaryObject,
    IndirectObject,
    NameObject,
    NullObject,
    NumberObject,
    PdfObject,
    StreamObject,
    TextStringObject,
    ViewerPreferences,
    create_string_object,
    is_null_or_none,
    logger_warning,
    to_core,
)
lazy from . import PdfReader
lazy from .xmp import XmpInformation

logger = logging.getLogger(__name__)

# pypdf logs these from its _writer module, which this one stands for.
_SOURCE = __name__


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


def _get_max_pdf_version_header(header1: str, header2: str) -> str:
    versions = ("%PDF-1.3", "%PDF-1.4", "%PDF-1.5", "%PDF-1.6", "%PDF-1.7", "%PDF-2.0")
    pdf_header_indices = []
    if header1 in versions:
        pdf_header_indices.append(versions.index(header1))
    if header2 in versions:
        pdf_header_indices.append(versions.index(header2))
    if len(pdf_header_indices) == 0:
        raise ValueError(f"Neither {header1!r} nor {header2!r} are proper headers")
    return versions[max(pdf_header_indices)]


class _RootPagePrefix:
    def __init__(self) -> None:
        self._kids: ArrayObject | None = None
        self._length = 0
        self._page_numbers: set[int] = set()
        self._has_other_kid = False

    def reset(self) -> None:
        self._kids = None

    def _update(self, kids: ArrayObject) -> None:
        if kids is self._kids and len(kids) == self._length:
            return
        self._kids = kids
        self._length = len(kids)
        self._page_numbers = set()
        self._has_other_kid = False

    def _is_new_page(self, kid: PdfObject) -> bool:
        if not isinstance(kid, IndirectObject) or kid.idnum in self._page_numbers:
            return False
        page = kid.get_object()
        return isinstance(page, DictionaryObject) and page.get("/Type") == "/Page"

    def contains(self, kids: ArrayObject, page_number: int) -> bool:
        self._update(kids)
        while not self._has_other_kid and len(self._page_numbers) <= page_number < len(kids):
            kid = kids[len(self._page_numbers)]
            if self._is_new_page(kid):
                self._page_numbers.add(kid.idnum)
            else:
                self._has_other_kid = True
        return page_number < len(self._page_numbers)

    def record_insertion(self, kids: ArrayObject, index: int) -> None:
        if kids is not self._kids or len(kids) != self._length + 1:
            self.reset()
            return
        self._length += 1
        if index > len(self._page_numbers):
            return
        kid = kids[index]
        if not self._is_new_page(kid):
            self.reset()
            return
        self._page_numbers.add(kid.idnum)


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
        incremental_clone_object_count_limit: int | None = 500000,
        incremental_clone_object_id_limit: int | None = 1000000,
    ) -> None:
        self.strict = strict
        self.incremental = incremental or full
        self._objects = []
        self._original_hash: list[bytes | None] = []
        self._idnum_hash: dict[bytes, tuple[IndirectObject, list[IndirectObject]]] = {}
        self._id_translated = {}
        self._info_obj: Any
        self._reader = None
        self._file_identifiers: ArrayObject | None = None
        self._unresolved_links: list[tuple[ReferenceLink, ReferenceLink]] = []
        self._merged_in_pages: dict[IndirectObject | None, IndirectObject | None] = {}
        # The facade's own state. Copies of a page a link reached before the page itself was
        # added (see _add_page); for an incremental update, what the file reached; while the
        # writer opens and while it writes, each object's core form by index, and the changed
        # objects; and how the last save was made.
        self._superseded_pages: set[int] = set()
        self._file_id: bytes | None = None
        self._original_reachable: set[int] = set()
        self._write_cores: dict[int, Any] | None = None
        self._increment_cache: list[IndirectObject] | None = None
        self.last_save: SaveReport | None = None
        self._objects_written = 0
        self._incremental_clone_object_count_limit = (
            incremental_clone_object_count_limit
            if isinstance(incremental_clone_object_count_limit, int)
            else sys.maxsize
        )
        self._incremental_clone_object_id_limit = (
            incremental_clone_object_id_limit
            if isinstance(incremental_clone_object_id_limit, int)
            else sys.maxsize
        )
        if self.incremental:
            if isinstance(fileobj, (str, Path)):
                with open(fileobj, "rb") as f:
                    fileobj = BytesIO(f.read(-1))
            if isinstance(fileobj, BytesIO):
                fileobj = PdfReader(fileobj)
            if not isinstance(fileobj, PdfReader):
                raise PyPdfError("Invalid type for incremental mode")
            self._reader = fileobj
            self._header = fileobj.pdf_header.encode()
            self._readonly = True
        else:
            self._header = b"%PDF-1.3"
            self._info_obj = self._add_object(
                DictionaryObject({NameObject("/Producer"): create_string_object("pypdf")})
            )

        def _get_clone_from(fileobj: Any, clone_from: Any) -> Any:
            if isinstance(fileobj, (str, Path, IO, BytesIO)) and (
                fileobj == "" or clone_from is not None
            ):
                return clone_from
            cloning = True
            if isinstance(fileobj, (str, Path)):
                fileobj_path = Path(fileobj)
                if not fileobj_path.exists() or fileobj_path.stat().st_size == 0:
                    cloning = False
            elif isinstance(fileobj, (IOBase, BytesIO)):
                t = fileobj.tell()
                if fileobj.seek(0, 2) == 0:
                    cloning = False
                fileobj.seek(t, 0)
            if cloning:
                clone_from = fileobj
            return clone_from

        clone_from = _get_clone_from(fileobj, clone_from)
        self.temp_fileobj = fileobj
        self.fileobj = ""
        self._with_as_usage = False
        self._is_cloned_from_fileobj = clone_from is not None and clone_from is fileobj
        pages = DictionaryObject(
            {
                NameObject(PagesAttributes.TYPE): NameObject("/Pages"),
                NameObject(PagesAttributes.COUNT): NumberObject(0),
                NameObject(PagesAttributes.KIDS): ArrayObject(),
            }
        )
        self.flattened_pages = []
        self._root_page_prefix = _RootPagePrefix()
        self._page_id2num: dict[int, int] = {}
        self._encryption: Encryption | None = None
        self._encrypt_entry: dict[Any, Any] | None = None
        if clone_from is not None:
            if not isinstance(clone_from, PdfReader):
                clone_from = PdfReader(clone_from)
            self.clone_document_from_reader(clone_from)
            if keep_initial_header and (not self.incremental):
                self._header = clone_from.pdf_header.encode()
        else:
            self._pages = self._add_object(pages)
            self._root_object = DictionaryObject(
                {
                    NameObject(PagesAttributes.TYPE): NameObject(Core.CATALOG),
                    NameObject(Core.PAGES): self._pages,
                }
            )
            self._add_object(self._root_object)
        if full and (not incremental):
            self.incremental = False
        if isinstance(self._file_identifiers, list):
            if isinstance(self._file_identifiers[0], TextStringObject):
                self._file_identifiers[0] = ByteStringObject(
                    self._file_identifiers[0].original_bytes
                )
            if isinstance(self._file_identifiers[1], TextStringObject):
                self._file_identifiers[1] = ByteStringObject(
                    self._file_identifiers[1].original_bytes
                )

    @property
    def _info(self) -> DictionaryObject | None:
        return (
            None if self._info_obj is None else cast(DictionaryObject, self._info_obj.get_object())
        )

    @_info.setter
    def _info(self, value: IndirectObject | DictionaryObject | None) -> None:
        if value is None:
            with contextlib.suppress(KeyError, AttributeError):
                self._objects[self._info_obj.indirect_reference.idnum - 1] = None
            self._info_obj = None
        else:
            if self._info_obj is None:
                self._info_obj = self._add_object(DictionaryObject())
            obj = cast(DictionaryObject, self._info_obj.get_object())
            obj.clear()
            obj.update(cast(DictionaryObject, value.get_object()))

    @property
    def xmp_metadata(self) -> XmpInformation | None:
        return cast(XmpInformation, self.root_object.xmp_metadata)

    @xmp_metadata.setter
    def xmp_metadata(self, value: XmpInformation | bytes | None) -> None:
        if value is None:
            if "/Metadata" in self.root_object:
                del self.root_object["/Metadata"]
            return
        metadata = self.root_object.get("/Metadata", None)
        if not isinstance(metadata, IndirectObject):
            if metadata is not None:
                del self.root_object["/Metadata"]
            metadata_stream = StreamObject()
            stream_reference = self._add_object(metadata_stream)
            self.root_object[NameObject("/Metadata")] = stream_reference
        else:
            metadata_stream = cast(StreamObject, metadata.get_object())
        if isinstance(value, XmpInformation):
            bytes_data = value.stream._get_data_without_caching()
        else:
            bytes_data = value
        metadata_stream.set_data(bytes_data)

    def __enter__(self) -> Self:
        self._with_as_usage = True
        self.fileobj = self.temp_fileobj
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: Any
    ) -> None:
        if self.fileobj and (not self._is_cloned_from_fileobj):
            self.write(self.fileobj)

    def close(self) -> None:
        return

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

    def get_reference(self, obj: PdfObject) -> IndirectObject:
        idnum = self._objects.index(obj) + 1
        ref = IndirectObject(idnum, 0, self)
        assert ref.get_object() == obj
        return ref

    @property
    def root_object(self) -> DictionaryObject:  # ty: ignore[invalid-property-type-override]
        return self._root_object

    @property
    def pdf_header(self) -> str:
        return self._header.decode()

    @pdf_header.setter
    def pdf_header(self, new_header: str | bytes) -> None:
        if isinstance(new_header, str):
            new_header = new_header.encode()
        self._header = new_header

    @property
    def metadata(self) -> DocumentInformation | None:
        return super().metadata

    @metadata.setter
    def metadata(self, value: Any) -> None:
        if value is None:
            self._info = None
            return
        if self._info is not None:
            self._info.clear()
        self.add_metadata(value)

    def add_metadata(self, infos: dict[str, Any]) -> None:
        args = {}
        if isinstance(infos, PdfObject):
            infos = cast(DictionaryObject, infos.get_object())
        for key, value in list(infos.items()):
            if isinstance(value, PdfObject):
                value = value.get_object()
            args[NameObject(key)] = create_string_object(str(value))
        if self._info is None:
            self._info = DictionaryObject()
        self._info.update(args)  # ty: ignore[unresolved-attribute]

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

    def _get_page_number_by_indirect(
        self, indirect_reference: int | NullObject | IndirectObject | None
    ) -> int | None:
        if is_null_or_none(indirect_reference):
            return None
        assert indirect_reference is not None, "mypy"
        if isinstance(indirect_reference, IndirectObject):
            if indirect_reference.pdf is not self:
                return None
            idnum = indirect_reference.idnum
        else:
            idnum = cast(int, indirect_reference)
        assert self.flattened_pages is not None, "mypy"
        pages = self.flattened_pages
        number = self._page_id2num.get(idnum)
        if (
            number is not None
            and number < len(pages)
            and (cast(IndirectObject, pages[number].indirect_reference).idnum == idnum)
        ):
            return number
        self._page_id2num = {}
        for index, page in enumerate(pages):
            self._page_id2num.setdefault(cast(IndirectObject, page.indirect_reference).idnum, index)
        return self._page_id2num.get(idnum)

    def get_page_number(self, page: Any) -> int | None:
        return self._get_page_number_by_indirect(page.indirect_reference)

    def _get_page_in_node(self, page_number: int) -> tuple[DictionaryObject, int]:
        top = cast(DictionaryObject, self.root_object["/Pages"])
        count = top.get("/Count", 1)
        kids = top.get("/Kids")
        if (
            isinstance(count, int)
            and 0 <= page_number < count
            and isinstance(kids, ArrayObject)
            and self._root_page_prefix.contains(kids, page_number)
        ):
            return (top, page_number)
        return super()._get_page_in_node(page_number)

    def _add_page(
        self, page: PageObject, index: int, excluded_keys: Iterable[str] = ()
    ) -> PageObject:
        if not isinstance(page, PageObject) or page.get(PagesAttributes.TYPE, None) != Core.PAGE:
            raise ValueError("Invalid page object")
        assert self.flattened_pages is not None, "mypy"
        page_org = page
        excluded_keys = list(excluded_keys)
        excluded_keys += [PagesAttributes.PARENT, "/StructParents"]
        # The facade's own: a copy a link made earlier stays in the file unreached once the
        # link is patched to this one, as in pypdf. It duplicates a page still in the
        # document, so its being written hides nothing removed, and _report_save does not warn.
        reference: Any = page_org.indirect_reference
        if reference is not None and (
            earlier := self._id_translated.get(id(reference.pdf), {}).get(
                (reference.idnum, reference.generation)
            )
        ):
            self._superseded_pages.add(earlier)
        try:
            del self._id_translated[id(reference.pdf)][reference.idnum, reference.generation]
        except MemoryError:
            raise
        except Exception:
            pass
        page = cast("PageObject", page_org.clone(self, False, excluded_keys).get_object())
        if self.incremental and page_org.pdf == self._reader:
            self._root_page_prefix.reset()
        if page_org.pdf is not None:
            other = page_org.pdf.pdf_header
            self.pdf_header = _get_max_pdf_version_header(self.pdf_header, other)
        node, idx = self._get_page_in_node(index)
        page[NameObject(PagesAttributes.PARENT)] = node.indirect_reference
        kids = cast(ArrayObject, node[PagesAttributes.KIDS])
        if idx >= 0:
            kids.insert(idx, page.indirect_reference)
            self.flattened_pages.insert(index, page)
        else:
            idx = len(kids)
            kids.append(page.indirect_reference)
            self.flattened_pages.append(page)
        self._root_page_prefix.record_insertion(kids, idx)
        current: PdfObject | None = node
        recurse = 0
        while not is_null_or_none(current):
            assert current is not None, "mypy"
            node_dict = cast(DictionaryObject, current.get_object())
            node_dict[NameObject(PagesAttributes.COUNT)] = NumberObject(
                cast(int, node_dict[PagesAttributes.COUNT]) + 1
            )
            current = node_dict.get(PagesAttributes.PARENT, None)
            recurse += 1
            if recurse > 1000:
                raise PyPdfError("Too many recursive calls!")
        if page_org.pdf is not None:
            if "/Annots" not in excluded_keys:
                self._unresolved_links.extend(extract_links(page, page_org))
            self._merged_in_pages[page_org.indirect_reference] = page.indirect_reference
        return page

    def add_page(self, page: PageObject, excluded_keys: Iterable[str] = ()) -> PageObject:
        assert self.flattened_pages is not None, "mypy"
        return self._add_page(page, len(self.flattened_pages), excluded_keys)

    def insert_page(
        self, page: PageObject, index: int = 0, excluded_keys: Iterable[str] = ()
    ) -> PageObject:
        assert self.flattened_pages is not None, "mypy"
        if index < 0:
            index += len(self.flattened_pages)
        if index < 0:
            raise ValueError("Invalid index value")
        if index >= len(self.flattened_pages):
            return self.add_page(page, excluded_keys)
        return self._add_page(page, index, excluded_keys)

    def add_blank_page(self, width: float | None = None, height: float | None = None) -> PageObject:
        page = PageObject.create_blank_page(self, width, height)
        return self.add_page(page)

    def insert_blank_page(
        self, width: Any = None, height: Any = None, index: int = 0
    ) -> PageObject:
        num_pages = self.get_num_pages()
        if abs(index) > num_pages:
            raise IndexError(f"Index should be in range [-{num_pages}, {num_pages}]")
        if num_pages:
            fixed_index = min(index, num_pages - 1)
            mediabox = self.pages[fixed_index].mediabox
            if width is None or width <= 0:
                width = mediabox.width
            if height is None or height <= 0:
                height = mediabox.height
        page = PageObject.create_blank_page(self, width, height)
        self.insert_page(page, index)
        return page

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
        reader_num_pages = len(reader.pages)
        for reader_page_number in range(reader_num_pages):
            reader_page = reader.pages[reader_page_number]
            writer_page = self.add_page(reader_page)
            if callable(after_page_append):
                after_page_append(writer_page)

    def get_threads_root(self) -> ArrayObject:
        if Core.THREADS in self._root_object:
            threads = cast(ArrayObject, self._root_object[Core.THREADS])
        else:
            threads = ArrayObject()
            self._root_object[NameObject(Core.THREADS)] = threads
        return threads

    @property
    def threads(self) -> ArrayObject:  # ty: ignore[invalid-property-type-override]
        return self.get_threads_root()

    @property
    def open_destination(self) -> Destination | TextStringObject | ByteStringObject | None:
        return super().open_destination

    @open_destination.setter
    def open_destination(self, dest: Any) -> None:
        if dest is None:
            with contextlib.suppress(KeyError):
                del self._root_object["/OpenAction"]
        elif isinstance(dest, str):
            self._root_object[NameObject("/OpenAction")] = TextStringObject(dest)
        elif isinstance(dest, Destination):
            self._root_object[NameObject("/OpenAction")] = dest.dest_array
        elif isinstance(dest, PageObject):
            self._root_object[NameObject("/OpenAction")] = Destination(
                "Opening",
                dest.indirect_reference if dest.indirect_reference is not None else NullObject(),
                PAGE_FIT,
            ).dest_array

    _valid_layouts = (
        "/NoLayout",
        "/SinglePage",
        "/OneColumn",
        "/TwoColumnLeft",
        "/TwoColumnRight",
        "/TwoPageLeft",
        "/TwoPageRight",
    )

    _valid_modes = (
        "/UseNone",
        "/UseOutlines",
        "/UseThumbs",
        "/FullScreen",
        "/UseOC",
        "/UseAttachments",
    )

    def _set_page_layout(self, layout: Any) -> None:
        if not isinstance(layout, NameObject):
            if layout not in self._valid_layouts:
                logger_warning(
                    "Layout should be one of: %(layouts)s",
                    source=_SOURCE,
                    layouts=", ".join(self._valid_layouts),
                )
            layout = NameObject(layout)
        self._root_object.update({NameObject(CatalogAttributes.PAGE_LAYOUT): layout})

    def set_page_layout(self, layout: Any) -> None:
        self._set_page_layout(layout)

    def _get_page_layout(self) -> Any:
        try:
            return self._root_object[CatalogAttributes.PAGE_LAYOUT]
        except KeyError:
            return None

    @property
    def page_layout(self) -> Any:
        return self._get_page_layout()

    @page_layout.setter
    def page_layout(self, layout: Any) -> None:
        self._set_page_layout(layout)

    def _get_page_mode(self) -> Any:
        try:
            return self._root_object[CatalogAttributes.PAGE_MODE]
        except KeyError:
            return None

    @property
    def page_mode(self) -> Any:
        return self._get_page_mode()

    @page_mode.setter
    def page_mode(self, mode: Any) -> None:
        if isinstance(mode, NameObject):
            mode_name: NameObject = mode
        else:
            if mode not in self._valid_modes:
                logger_warning(
                    "Mode should be one of: %(modes)s",
                    source=_SOURCE,
                    modes=", ".join(self._valid_modes),
                )
            mode_name = NameObject(mode)
        self._root_object.update({NameObject(CatalogAttributes.PAGE_MODE): mode_name})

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
        o = ViewerPreferences()
        self._root_object[NameObject(CatalogAttributes.VIEWER_PREFERENCES)] = self._add_object(o)
        return o

    def add_js(self, javascript: str) -> NoReturn:  # noqa: ARG002
        deprecation_with_replacement("add_js", "add_open_action", "7.0.0")

    def add_open_action(self, action: Action) -> None:
        """Add an action to the document-level JavaScript name tree, as pypdf 6.21 does."""
        return Action._create_open_action(self, action)

    def add_attachment(self, filename: str, data: str | bytes) -> EmbeddedFile:
        return EmbeddedFile._create_new(self, filename, data)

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
