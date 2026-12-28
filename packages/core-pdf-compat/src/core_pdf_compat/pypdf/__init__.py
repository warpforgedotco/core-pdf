# The reader's fallbacks for objects core cannot read, and its catalog search, follow
# pypdf._reader.PdfReader, Copyright (c) 2006, Mathieu Fenniak, under its BSD-style license.
from __future__ import annotations

import logging
import re
import sys
from copy import deepcopy
from io import BytesIO, UnsupportedOperation
from pathlib import Path
from types import TracebackType
from typing import Any, Self, cast

from core_pdf import PdfDocument
from core_pdf.impl.spec.exceptions import PdfError
from core_pdf.impl.spec.s_07_syntax.xref import PdfXRefEntry, key_for
from core_pdf.impl.spec.s_08_graphics.matrix import multiply_affine
from core_pdf_compat._shared import PdfInput
from core_pdf_compat.pdfminer.pdftypes import DocumentView
from core_pdf_compat.pypdf._configuration import (
    Configuration,
    apply_configuration,
    apply_legacy_configuration,
    get_configuration,
    overwrite_configuration,
)
from core_pdf_compat.pypdf._doc_common import DocumentInformation, PdfDocCommon, define_in
from core_pdf_compat.pypdf._encryption import Encryption, PasswordType
from core_pdf_compat.pypdf._generic_read import (
    read_non_whitespace,
    read_object,
    read_until_whitespace,
    skip_over_comment,
    skip_over_whitespace,
)
from core_pdf_compat.pypdf._page_tree import flatten_page_tree
from core_pdf_compat.pypdf._reader_objects import READ_AS_PYPDF, ObjectReader
from core_pdf_compat.pypdf._reader_scan import (
    FREE_GENERATION,
    OBJECT_HEADER,
    XrefScan,
    plain_header,
)
from core_pdf_compat.pypdf._text import LegacyTextCaches
from core_pdf_compat.pypdf.constants import ImageType, ObjectDeletionFlag, TrailerKeys
from core_pdf_compat.pypdf.generic import (
    ArrayObject,
    ByteStringObject,
    Destination,
    DictionaryObject,
    IndirectObject,
    NameObject,
    NullObject,
    RectangleObject,
    TextStringObject,
    cached_core_reference,
    is_null_or_none,
    logger_warning,
)
lazy from core_pdf_compat.pypdf.errors import (
    FileNotDecryptedError,
    LimitReachedError,
    PdfReadError,
    WrongPasswordError,
)
lazy from core_pdf_compat.pypdf.pagerange import PageRange, parse_filename_page_ranges
lazy from core_pdf_compat.pypdf.papersizes import PaperSize

__version__ = "7.4.2"

logger = logging.getLogger(__name__)

INHERITED_PAGE_ATTRIBUTES = ("/Resources", "/MediaBox", "/CropBox", "/Rotate")

Rectangle = RectangleObject


def _source_bytes(stream: PdfInput) -> tuple[Any, bytes, bool]:
    """The stream to keep, its bytes, and whether this reader opened it."""
    if "b" not in getattr(stream, "mode", "b"):
        logger.warning(
            "PdfReader stream/file object is not in binary mode. It may not be read correctly."
        )
    if isinstance(stream, (str, Path)):
        with open(stream, "rb") as source:
            data = source.read()
        return BytesIO(data), data, True
    readable: Any = stream
    readable.seek(0)
    try:
        return readable, bytes(readable.read()), False
    except UnicodeDecodeError as error:
        raise UnsupportedOperation("cannot read header") from error


def _holds_object(data: bytes, offset: object, number: int, generation: int) -> bool:
    header = OBJECT_HEADER.match(data, offset) if isinstance(offset, int) else None
    return header is not None and (int(header[1]), int(header[2])) == (number, generation)


class PdfReader(ObjectReader, PdfDocCommon):
    # How many lines pypdf reads back from the end for startxref past a run of %%EOF markers.
    _MAX_STARTXREF_RECOVERY_LINES = 1000

    def __deepcopy__(self, memo: Any) -> PdfReader:
        """A reader of its own, as a deep copy of pypdf's is: its stream, tables and the
        objects read so far are copied, changes to them included. A copied page then has
        the copy for its document, while a reference keeps the document it had, as
        pypdf's IndirectObject does. Core's document only reads the bytes both share."""
        clone = self.__class__.__new__(self.__class__)
        memo[id(self)] = clone
        for name, value in self.__dict__.items():
            if name in {"_pdf", "_data"}:
                clone.__dict__[name] = value
            elif name == "text_caches":
                clone.__dict__[name] = LegacyTextCaches()
            else:
                clone.__dict__[name] = deepcopy(value, memo)
        return clone

    def __copy__(self) -> PdfReader:
        # A shallow copy shares everything, core's document too.
        clone = self.__class__.__new__(self.__class__)
        clone.__dict__.update(self.__dict__)
        return clone

    def __getstate__(self) -> dict[str, Any]:
        """What pickle takes of a reader, as it takes pypdf's: its stream, its tables and
        the objects read so far. Core's document and the fonts read for text are compiled
        objects pickle refuses, and both are made again from the stream's bytes.
        """
        state = dict(self.__dict__)
        del state["_pdf"]
        del state["text_caches"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Reached only for a reader that holds no reference: pickle fails on the first
        # one it restores, as it does with pypdf's.
        self.__dict__.update(state)
        self.text_caches = LegacyTextCaches()
        # The key came with the state; core has only the empty password to open with.
        self._open_core(None)

    def __init__(
        self,
        stream: PdfInput,
        strict: bool = False,
        password: str | bytes | None = None,
        *,
        root_object_recovery_limit: int | None = 10_000,
        xref_stream_maximum_entries: int = 2_000_000,
        xref_rebuild_maximum_entries: int = 2_000_000,
    ) -> None:
        self.strict = strict
        self.flattened_pages: list[PageObject] | None = None
        self.resolved_objects: dict[tuple[int, int], Any] = {}
        self.trailer: Any = DictionaryObject()
        self.text_caches = LegacyTextCaches()
        self._named_destinations_cache: dict[str, Destination] | None = None
        self._validated_root: Any = None
        self._root_object_recovery_limit = (
            sys.maxsize if root_object_recovery_limit is None else root_object_recovery_limit
        )
        self._pdf: PdfDocument | None = None
        self._core_xref_differs = False
        self._object_stream_resolution_stack: list[int] = []
        # Where each object's header is, by number and generation, once a search was needed.
        self._object_recovery_cache: dict[tuple[int, int], int] | None = None
        self._known_objects: set[tuple[int, int]] = set()
        self._xref_stream_maximum_entries = xref_stream_maximum_entries
        self._xref_rebuild_maximum_entries = xref_rebuild_maximum_entries
        apply_legacy_configuration()
        self.read(stream)
        self._override_encryption = False
        self._encryption: Encryption | None = None
        if self.is_encrypted:
            self._handle_encryption(password)
        elif password is not None:
            raise PdfReadError("Not an encrypted file")
        self._open_core(password)

    def read(self, stream: PdfInput) -> None:
        self.stream, self._data, self._stream_opened = _source_bytes(stream)
        scan = XrefScan(self._data, self.strict, self)
        scan.read()
        # Where the file says its last cross-reference section is, as pypdf keeps it.
        self._startxref = scan.startxref
        self.xref = scan.xref
        self.xref_free_entry = scan.xref_free_entry
        self.xref_objStm = scan.xref_objStm  # noqa: N815
        # What pypdf's walk over the cross-reference data found, even where core recovered more.
        self.trailer = scan.trailer
        self.xref_index = scan.xref_index

    def _rebuild_xref_table(self, stream: Any) -> None:
        """pypdf's rebuild of the cross-reference table, from the objects found in `stream`."""
        stream.seek(0, 0)
        scan = XrefScan(stream.read(), self.strict, self)
        # pypdf adds what it finds to the reader's own xref_objStm and trailer.
        scan.xref_objStm = self.xref_objStm
        scan.trailer = self.trailer
        try:
            scan._rebuild()
        finally:
            self.xref = scan.xref

    def _handle_encryption(self, password: str | bytes | None) -> None:
        self._override_encryption = True
        id_entry = self.trailer.get(TrailerKeys.ID, NullObject()).get_object()
        id1_entry = b""
        if isinstance(id_entry, ArrayObject) and id_entry:
            first_id_entry = id_entry[0].get_object()
            if isinstance(first_id_entry, (ByteStringObject, TextStringObject)):
                id1_entry = first_id_entry.original_bytes
            else:
                logger_warning(
                    "Ignoring non-string first /ID entry of the trailer", source=__name__
                )
        elif not isinstance(id_entry, NullObject):
            logger_warning("Ignoring malformed /ID entry of the trailer", source=__name__)
        encrypt_entry = self.trailer[TrailerKeys.ENCRYPT]
        if not isinstance(encrypt_entry, DictionaryObject):
            raise PdfReadError("/Encrypt entry of the trailer is not a dictionary")
        self._encryption = Encryption.read(encrypt_entry, id1_entry)
        pwd = password if password is not None else b""
        if (
            self._encryption.verify(pwd, strict=self.strict) == PasswordType.NOT_DECRYPTED
            and password is not None
        ):
            raise WrongPasswordError("Wrong password")
        self._override_encryption = False

    def _open_core(self, password: str | bytes | None) -> None:
        """Open core's document of the same bytes. It serves the reads and the text core gives
        as pypdf does; where core cannot open the file, or has another key for it than
        pypdf's, everything is read with pypdf's own calls."""
        try:
            self._pdf = PdfDocument.open(
                self._data, password=password or "", verify_permissions=False
            )
        except PdfError, ValueError:
            self._pdf = None
        self.__dict__.pop("_core_page_ids", None)
        self._align_core_xref()

    def _get_named_destinations(self) -> dict[str, Destination]:
        # A reader's destinations do not change; a writer's can.
        if self._named_destinations_cache is None:
            self._named_destinations_cache = super()._get_named_destinations()
        return self._named_destinations_cache

    def _flatten(self, list_only: bool = False) -> None:
        self.flattened_pages = None

        def make_page(
            node: DictionaryObject, reference: IndirectObject | None, inherit: dict[str, Any]
        ) -> PageObject:
            page = PageObject(self, reference)
            if not list_only:
                page.update(node)
            for key, value in inherit.items():
                if key not in page:
                    page[NameObject(key)] = value
            page._source_content = page._content_keys()
            return page

        pages = self.root_object.get("/Pages", NullObject()).get_object()
        # Assigned only once the walk is done, so a failure leaves no partial list.
        self.flattened_pages = flatten_page_tree(
            pages,
            strict=self.strict,
            make_page=make_page,
            inherited_value=lambda node, key: node[key],
            count_own_entries=lambda reference: reference is not None or not list_only,
        )

    def _page_list(self) -> list[PageObject]:
        if self.flattened_pages is None:
            self._flatten()
        return cast(list[PageObject], self.flattened_pages)

    @property
    def pages(self) -> Any:
        return _VirtualList(lambda: len(self._page_list()), lambda index: self._page_list()[index])

    @property
    def num_pages(self) -> int:
        return len(self._page_list())

    def get_num_pages(self) -> int:
        return self.num_pages

    def remove_page(self, page: int | PageObject | IndirectObject, clean: bool = False) -> None:
        pages = self._page_list()
        target = page.get_object() if isinstance(page, IndirectObject) else page
        if isinstance(page, IndirectObject) and not isinstance(target, PageObject):
            logger.warning("IndirectObject is not referencing a page")
            return
        if not isinstance(target, int):
            if target not in pages:
                logger.warning("Cannot find page in pages")
                return
            target = pages.index(target)
        if not 0 <= target < len(pages):
            logger.warning("Page number is out of range")
            return
        reference = pages[target].indirect_reference
        del self.pages[target]
        if clean and reference is not None:
            self._replace_object(reference, NullObject())

    def get_page(self, page_number: int) -> PageObject:
        return self._page_list()[page_number]

    def get_page_number(self, page: PageObject) -> int | None:
        return self._get_page_number_by_indirect(page.indirect_reference)

    def _get_page_number_by_indirect(self, indirect_reference: Any) -> int | None:
        if is_null_or_none(indirect_reference):
            return None
        number = getattr(indirect_reference, "idnum", indirect_reference)
        return self._page_numbers().get(number)

    def _page_numbers(self) -> dict[int, int]:
        pages = self._page_list()
        numbers = self.__dict__.get("_page_number_map")
        if numbers is None or len(numbers) > len(pages):
            numbers = {
                page.indirect_reference.idnum: index
                for index, page in reversed(list(enumerate(pages)))
                if page.indirect_reference is not None
            }
            self.__dict__["_page_number_map"] = numbers
        return numbers

    def _core_page(self, page: PageObject) -> Any:
        """core-pdf's copy of ``page``, if it still shows what the file holds."""
        if self._pdf is None or page.indirect_reference is None:
            return None
        if not self.xref:
            # pypdf reads by its tables, and a closed reader has none.
            return None
        if page._source_content != page._content_keys():
            return None
        if not self._headers_are_plain():
            return None
        identifiers = self.__dict__.get("_core_page_ids")
        if identifiers is None:
            numbers = DocumentView(self._pdf).page_ids()
            # Core's pages are these only if it found as many.
            identifiers = (
                {number: index for index, number in enumerate(numbers)}
                if len(numbers) == len(self._pdf.pages)
                else {}
            )
            self.__dict__["_core_page_ids"] = identifiers
        index = identifiers.get(page.indirect_reference.idnum)
        return None if index is None else self._pdf.pages[index]

    def _headers_are_plain(self) -> bool:
        """Whether every object of pypdf's tables starts with its own plain header, so
        that core reads the objects pypdf reads. Where one does not, core takes an object
        near it and pypdf the value after it, and a page is extracted from the objects as
        the facade reads them."""
        plain = self.__dict__.get("_plain_headers")
        if plain is None:
            data = self._data
            plain = all(
                plain_header(data, offset, number, generation)
                for generation, table in self.xref.items()
                if generation != FREE_GENERATION
                for number, offset in table.items()
                if isinstance(offset, int)
            )
            self.__dict__["_plain_headers"] = plain
        return bool(plain)

    def _align_core_xref(self) -> None:
        """Point core's recovered cross-reference table at the objects pypdf's reader reads.

        A damaged file can leave an entry of core's recovered table at an offset that holds no
        such object, or leave out an object, where pypdf's xref walk found it; core then reads
        it where pypdf's get_object does.
        """
        source = self._pdf
        if source is None or not source.xref_was_recovered:
            return
        core = source.xref
        for generation, entries in self.xref.items():
            free = self.xref_free_entry.get(generation, {})
            for number, offset in entries.items():
                if number < 0 or not 0 <= generation <= 65535:
                    continue  # Core has no object under such a number or generation.
                key = key_for(number, generation)
                entry = core.get(key)
                if entry is None and not free.get(number, False) and isinstance(offset, int):
                    self._core_xref_differs = True
                    found = self._pypdf_object_offset(number, generation, offset)
                    core[key] = PdfXRefEntry(found, generation)
                    source.resolver.objects.pop(key, None)
                    continue
                if entry is None or entry.object_stream is not None or entry.offset == offset:
                    continue
                self._core_xref_differs = True
                if not (
                    _holds_object(self._data, offset, number, generation)
                    and not _holds_object(self._data, entry.offset, number, generation)
                ):
                    continue
                core[key] = entry._replace(offset=offset)
                source.resolver.objects.pop(key, None)

    def _pypdf_object_offset(self, number: int, generation: int, offset: int) -> int:
        """Where pypdf's get_object reads the object: its xref offset when the header there
        matches, else the first `number generation obj` in the file, else its xref offset."""
        if _holds_object(self._data, offset, number, generation):
            return offset
        match = re.search(rf"\s{number}\s+{generation}\s+obj".encode(), self._data)
        return offset if match is None else match.start(0) + 1

    def get_object(self, indirect_reference: Any) -> Any:  # noqa: C901, PLR0912, PLR0915
        # pypdf's get_object, call for call, so that it runs out of stack where pypdf does.
        # Only _read_with_core is the facade's: core's parse of the object, taken where it
        # gives what the lines after it would.
        if isinstance(indirect_reference, int):
            indirect_reference = IndirectObject(indirect_reference, 0, self)
        retval = self.cache_get_indirect_object(
            indirect_reference.generation, indirect_reference.idnum
        )
        key = (indirect_reference.generation, indirect_reference.idnum)
        if key in self.resolved_objects:
            return retval
        core = None
        if indirect_reference.generation == 0 and indirect_reference.idnum in self.xref_objStm:
            retval = self._get_object_from_stream(indirect_reference)
        elif (
            indirect_reference.generation in self.xref
            and indirect_reference.idnum in self.xref[indirect_reference.generation]
        ):
            if self.xref_free_entry.get(indirect_reference.generation, {}).get(
                indirect_reference.idnum, False
            ):
                return NullObject()
            start = self.xref[indirect_reference.generation][indirect_reference.idnum]
            if getattr(self._stream, "closed", False) is True:
                # pypdf reads each object from its stream when it is first asked for, so a
                # closed one refuses here.
                self._stream.seek(start, 0)
            if type(indirect_reference) is IndirectObject:
                # The core form the reference already has serves the read and the object's own.
                core = cached_core_reference(indirect_reference)
            retval = self._read_with_core(
                indirect_reference.idnum, indirect_reference.generation, core
            )
            if retval is READ_AS_PYPDF:
                core = None
                stream = BytesIO(self._data)
                stream.seek(start, 0)
                try:
                    idnum, generation = self.read_object_header(stream)
                    if (
                        idnum != indirect_reference.idnum
                        or generation != indirect_reference.generation
                    ):
                        raise PdfReadError("Not matching, we parse the file for it")
                except MemoryError:
                    raise
                except Exception:  # noqa: BLE001
                    offset = self._get_object_recovery_offset(
                        indirect_reference.idnum, indirect_reference.generation
                    )
                    if offset is not None:
                        logger_warning(
                            "Object ID %(idnum)d,%(generation)d ref repaired",
                            source=__name__,
                            idnum=indirect_reference.idnum,
                            generation=indirect_reference.generation,
                        )
                        self.xref[indirect_reference.generation][indirect_reference.idnum] = offset
                        stream.seek(offset)
                        idnum, generation = self.read_object_header(stream)
                    else:
                        idnum = -1
                        generation = -1  # exception will be raised below
                if idnum != indirect_reference.idnum and self.xref_index:
                    # xref table probably had bad indexes due to not being zero-indexed
                    if self.strict:
                        raise PdfReadError(
                            f"Expected object ID ({indirect_reference.idnum} "
                            f"{indirect_reference.generation}) "
                            f"does not match actual ({idnum} {generation}); "
                            "xref table not zero-indexed."
                        )
                    # xref table is corrected in non-strict mode
                elif idnum != indirect_reference.idnum and self.strict:
                    # some other problem
                    raise PdfReadError(
                        f"Expected object ID ({indirect_reference.idnum} "
                        f"{indirect_reference.generation}) "
                        f"does not match actual ({idnum} {generation})."
                    )
                if self.strict:
                    assert generation == indirect_reference.generation
                current_object = (indirect_reference.idnum, indirect_reference.generation)
                if current_object in self._known_objects:
                    raise LimitReachedError(
                        f"Detected loop with self reference for {indirect_reference!r}."
                    )
                self._known_objects.add(current_object)
                retval = read_object(stream, self)
                self._known_objects.remove(current_object)
                # override encryption is used for the /Encrypt dictionary
                if not self._override_encryption and self._encryption is not None:
                    # if we don't have the encryption key:
                    if not self._encryption.is_decrypted():
                        raise FileNotDecryptedError("File has not been decrypted")
                    # otherwise, decrypt here...
                    retval = self._encryption.decrypt_object(
                        retval,
                        indirect_reference.idnum,
                        indirect_reference.generation,
                        strict=self.strict,
                    )
        else:
            if getattr(self._stream, "closed", False) is True:
                # pypdf searches its stream for the object, which a closed one refuses.
                self._stream.tell()
            offset = self._get_object_recovery_offset(
                indirect_reference.idnum, indirect_reference.generation
            )
            if offset is not None:
                logger_warning(
                    "Object %(idnum)d %(generation)d found",
                    source=__name__,
                    idnum=indirect_reference.idnum,
                    generation=indirect_reference.generation,
                )
                if indirect_reference.generation not in self.xref:
                    self.xref[indirect_reference.generation] = {}
                self.xref[indirect_reference.generation][indirect_reference.idnum] = offset
                stream = BytesIO(self._data)
                stream.seek(offset)
                self.read_object_header(stream)
                retval = read_object(stream, self)
                # override encryption is used for the /Encrypt dictionary
                if not self._override_encryption and self._encryption is not None:
                    # if we don't have the encryption key:
                    if not self._encryption.is_decrypted():
                        raise FileNotDecryptedError("File has not been decrypted")
                    # otherwise, decrypt here...
                    retval = self._encryption.decrypt_object(
                        retval,
                        indirect_reference.idnum,
                        indirect_reference.generation,
                        strict=self.strict,
                    )
            else:
                logger_warning(
                    "Object %(idnum)d %(generation)d not defined.",
                    source=__name__,
                    idnum=indirect_reference.idnum,
                    generation=indirect_reference.generation,
                )
                if self.strict:
                    raise PdfReadError("Could not find object.")
        # For ObjStm objects, _get_object_from_stream already cached the result during
        # batch parsing; skip the redundant cache write to avoid "Overwriting cache"
        # warnings.
        if not (
            indirect_reference.generation == 0 and indirect_reference.idnum in self.xref_objStm
        ):
            self.cache_indirect_object(
                indirect_reference.generation, indirect_reference.idnum, retval
            )
            if core is not None and retval is not None:
                retval.indirect_reference._core_reference = core
        return retval

    @property
    def stream(self) -> Any:
        return self._stream

    @stream.setter
    def stream(self, value: Any) -> None:
        # pypdf reads objects from `stream` as they are needed, so a stream set after opening
        # is what later reads see. Those then follow pypdf's reading over its bytes.
        self._stream = value
        if getattr(self, "_data", None) is not None:
            position = value.tell()
            value.seek(0)
            self._data = value.read()
            value.seek(position)
            self._stream_replaced = True

    def cache_get_indirect_object(self, generation: int, idnum: int) -> Any:
        try:
            return self.resolved_objects.get((generation, idnum))
        except RecursionError as exception:
            raise PdfReadError("Maximum recursion depth reached.") from exception

    def cache_indirect_object(self, generation: int, idnum: int, obj: Any) -> Any:
        if (generation, idnum) in self.resolved_objects:
            message = f"Overwriting cache for {generation} {idnum}"
            if self.strict:
                raise PdfReadError(message)
            logger.warning(message)
        self.resolved_objects[(generation, idnum)] = obj
        if obj is not None:
            obj.indirect_reference = IndirectObject(idnum, generation, self)
        return obj

    def read_object_header(self, stream: Any) -> tuple[int, int]:
        # pypdf's: white-space before the header is tolerated, and reported when strict.
        skip_over_comment(stream)
        extra = skip_over_whitespace(stream)
        stream.seek(-1, 1)
        number = read_until_whitespace(stream, max_bytes=64, strict=self.strict)
        extra |= skip_over_whitespace(stream)
        stream.seek(-1, 1)
        generation = read_until_whitespace(stream, max_bytes=64, strict=self.strict)
        extra |= skip_over_whitespace(stream)
        stream.seek(-1, 1)
        stream.read(3)
        read_non_whitespace(stream)
        stream.seek(-1, 1)
        if extra and self.strict:
            logger.warning(
                "Superfluous whitespace found in object header %r %r", number, generation
            )
        try:
            return int(number), int(generation)
        except (ValueError, OverflowError) as error:
            # A ValueError, as pypdf raises: other types would break later processing.
            raise ValueError(
                f"Invalid indirect object reference ({number!r} {generation!r} R): {error}"
            ) from error

    def _replace_object(self, indirect: IndirectObject, obj: Any) -> Any:
        if indirect.pdf is not self:
            raise ValueError("Cannot update PdfReader with external object")
        key = (indirect.generation, indirect.idnum)
        if key not in self.resolved_objects:
            if indirect.idnum not in self.xref.get(indirect.generation, ()):
                raise ValueError("Cannot find referenced object")
            self.get_object(indirect)
        self.resolved_objects[key] = obj
        obj.indirect_reference = indirect
        return obj

    @property
    def _info(self) -> DictionaryObject | None:
        info: Any = self.trailer.get(TrailerKeys.INFO, None)
        if is_null_or_none(info):
            return None
        assert info is not None, "mypy"
        info = info.get_object()
        if not isinstance(info, DictionaryObject):
            raise PdfReadError(
                "Trailer not found or does not point to a document information dictionary"
            )
        return info

    def _next_object_number(self) -> int:
        # pypdf 7.0.0 allocates past the declared /Size, the file's cross-reference
        # tables and every cached object (#4190).
        size = self.trailer.get("/Size", 0)
        return (
            max(
                (size if isinstance(size, int) else 0) - 1,
                max((number for entries in self.xref.values() for number in entries), default=0),
                max(self.xref_objStm, default=0),
                max((number for _, number in self.resolved_objects), default=0),
            )
            + 1
        )

    def add_form_topname(self, name: str) -> DictionaryObject | None:
        form = self.root_object.get_resolved("/AcroForm")
        if not isinstance(form, DictionaryObject) or "/Fields" not in form:
            return None
        group = DictionaryObject()
        group[NameObject("/T")] = TextStringObject(name)
        group[NameObject("/Kids")] = form["/Fields"]
        reference = IndirectObject(self._next_object_number(), 0, self)
        group.indirect_reference = reference
        self.resolved_objects[(0, reference.idnum)] = group
        form[NameObject("/Fields")] = ArrayObject([reference])
        for field in group["/Kids"]:
            item = field.get_object()
            if "/Parent" in item:
                logger.warning(
                    "Top Level Form Field %s has a non-expected parent", item.indirect_reference
                )
            item[NameObject("/Parent")] = reference
        return group

    def rename_form_topname(self, name: str) -> DictionaryObject | None:
        form = self.root_object.get_resolved("/AcroForm")
        if not isinstance(form, DictionaryObject) or "/Fields" not in form:
            return None
        group = form["/Fields"][0].get_object()
        group[NameObject("/T")] = TextStringObject(name)
        return group

    @property
    def xmp_metadata(self) -> Any:
        try:
            self._override_encryption = self._encryption is not None and (
                not self._encryption.encrypt_metadata
            )
            return self.root_object.xmp_metadata
        finally:
            self._override_encryption = False

    @property
    def root_object(self) -> DictionaryObject:
        if self._validated_root:
            return self._validated_root
        root = self.trailer.get(TrailerKeys.ROOT, NullObject()).get_object()
        root_dictionary: DictionaryObject
        if isinstance(root, DictionaryObject):
            root_dictionary = root
        else:
            root_dictionary = DictionaryObject()
        if is_null_or_none(root):
            logger_warning('Cannot find "/Root" key in trailer', source=__name__)
        elif root_dictionary.get("/Type") == "/Catalog":
            self._validated_root = root_dictionary
        else:
            logger_warning("Invalid Root object in trailer", source=__name__)
        if self._validated_root is None:
            logger_warning('Searching object with "/Catalog" key', source=__name__)
            number_of_objects = cast(int, self.trailer.get("/Size", 0))
            if not isinstance(number_of_objects, int):
                number_of_objects = 0
            for i in range(number_of_objects):
                if i >= self._root_object_recovery_limit:
                    raise LimitReachedError("Maximum Root object recovery limit reached.")
                try:
                    obj = self.get_object(i + 1)
                except MemoryError:
                    raise
                except Exception:
                    obj = None
                if isinstance(obj, DictionaryObject) and obj.get("/Type") == "/Catalog":
                    self._validated_root = obj
                    logger_warning(
                        "Root found at %(obj_reference)r",
                        source=__name__,
                        obj_reference=obj.indirect_reference,
                    )
                    break
        if self._validated_root is None:
            if "/Pages" in root_dictionary:
                logger_warning(
                    "Possible root found at %(root_ref)r, but missing /Catalog key",
                    source=__name__,
                    root_ref=root_dictionary.indirect_reference,
                )
                self._validated_root = root_dictionary
            else:
                raise PdfReadError("Cannot find Root object in pdf")
        return self._validated_root

    @property
    def page_layout(self) -> Any:
        # The catalog's entry as it is, as in pypdf: a NameObject in a valid file, and
        # whatever object a damaged one has there.
        try:
            return self.root_object["/PageLayout"]
        except KeyError:
            return None

    @property
    def page_mode(self) -> Any:
        try:
            return self.root_object["/PageMode"]
        except KeyError:
            return None

    @property
    def _file_identifiers(self) -> ArrayObject | None:
        """The trailer's /ID array, or None without one."""
        identifiers = self.trailer.get("/ID", None)
        if is_null_or_none(identifiers):
            return None
        identifiers = identifiers.get_object()
        if not isinstance(identifiers, ArrayObject):
            raise PdfReadError("Trailer /ID entry does not point to an array")
        return identifiers

    @property
    def pdf_header(self) -> str:
        # From the stream, as pypdf reads it: a closed one raises.
        position = self.stream.tell()
        self.stream.seek(0, 0)
        header = cast(bytes, self.stream.read(8)).decode("utf-8", "backslashreplace")
        self.stream.seek(position, 0)
        return header

    def _repr_mimebundle_(self, include: Any = None, exclude: Any = None) -> dict[str, Any]:
        data = {"application/pdf": self._data}
        if include is not None:
            data = {key: value for key, value in data.items() if key in include}
        if exclude is not None:
            data = {key: value for key, value in data.items() if key not in exclude}
        return data

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        if self._stream_opened:
            self.stream.close()
        self.flattened_pages = []
        self.resolved_objects = {}
        self.trailer = DictionaryObject()
        self.xref = {}
        self.xref_free_entry = {}
        self.xref_objStm = {}
        # Core's document may be another reader's too (a shallow copy's): it is let go, not
        # closed. Pages kept by a caller are then extracted from the objects they hold.
        self._pdf = None

    @property
    def is_encrypted(self) -> bool:
        return TrailerKeys.ENCRYPT in self.trailer

    def decrypt(self, password: str | bytes) -> PasswordType:
        if not self._encryption:
            raise PdfReadError("Not encrypted file")
        # TODO: raise Exception for wrong password
        password_type = self._encryption.verify(password, strict=self.strict)
        if password_type != PasswordType.NOT_DECRYPTED and self._pdf is None:
            self._open_core(password)
        return password_type


def mult(m: list[float], n: list[float]) -> list[float]:
    return list(multiply_affine(m, n))


define_in(PdfReader, ObjectReader)

__all__ = (
    "Configuration",
    "apply_configuration",
    "get_configuration",
    "overwrite_configuration",
    "PageRange",
    "PaperSize",
    "__version__",
    "mult",
    "parse_filename_page_ranges",
    "DocumentInformation",
    "ObjectDeletionFlag",
    "ImageType",
    "PageObject",
    "PasswordType",
    "Transformation",
    "PdfWriter",
    "Destination",
    "PdfReader",
    "Rectangle",
)

from ._page import PageObject, Transformation, _VirtualList  # noqa: E402
from ._writer import PdfWriter  # noqa: E402
