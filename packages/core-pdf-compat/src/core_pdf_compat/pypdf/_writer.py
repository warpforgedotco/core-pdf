"""pypdf's PdfWriter, over a table of generic objects and core-pdf's serializer."""

from __future__ import annotations

import hashlib
import logging
import sys
from collections.abc import Iterable
from io import BytesIO, IOBase
from pathlib import Path
from typing import Any, Literal, NamedTuple, NoReturn, cast

from core_pdf.impl.document.object_writer import serialize_object
lazy from core_pdf_compat.pypdf._page_labels import index2labels

from ._doc_common import DocumentInformation, PdfDocCommon, _VirtualList, highest_header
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
