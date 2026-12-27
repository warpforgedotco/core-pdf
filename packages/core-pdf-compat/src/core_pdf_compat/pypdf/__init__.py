# The reader's fallbacks for objects core cannot read, and its catalog search, follow
# pypdf._reader.PdfReader, Copyright (c) 2006, Mathieu Fenniak, under its BSD-style license.
from __future__ import annotations

import logging
import re
import sys
from copy import deepcopy
from io import BytesIO, UnsupportedOperation
from pathlib import Path
from typing import Any, cast

from core_pdf import PdfDocument
from core_pdf.impl.base.exceptions import PdfUnsupportedError
from core_pdf.impl.spec.exceptions import PdfError, PdfParseError, PdfPasswordError
from core_pdf.impl.spec.s_07_syntax.xref import PdfXRefEntry, key_for
from core_pdf.impl.spec.s_08_graphics.matrix import multiply_affine
from core_pdf_compat._shared import ClosingMixin, PdfInput
from core_pdf_compat.pdfminer.pdftypes import DocumentView
from core_pdf_compat.pypdf._configuration import (
    Configuration,
    apply_configuration,
    apply_legacy_configuration,
    get_configuration,
    overwrite_configuration,
)
from core_pdf_compat.pypdf._doc_common import DocumentInformation, PdfDocCommon
from core_pdf_compat.pypdf._encryption import (
    PasswordType,
    check_encryption_entry,
    check_file_identifier,
    encrypts_metadata,
)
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
from core_pdf_compat.pypdf.constants import ImageType, ObjectDeletionFlag, UserAccessPermissions
from core_pdf_compat.pypdf.generic import (
    ArrayObject,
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
lazy from core_pdf_compat.pypdf._page_labels import index2labels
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
    if isinstance(stream, (bytes, bytearray, memoryview)):
        return BytesIO(stream), bytes(stream), False
    readable: Any = stream
    readable.seek(0)
    try:
        return readable, bytes(readable.read()), False
    except UnicodeDecodeError as error:
        raise UnsupportedOperation("cannot read header") from error


def _holds_object(data: bytes, offset: object, number: int, generation: int) -> bool:
    header = OBJECT_HEADER.match(data, offset) if isinstance(offset, int) else None
    return header is not None and (int(header[1]), int(header[2])) == (number, generation)


class PdfReader(ObjectReader, PdfDocCommon, ClosingMixin):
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
        try:
            self._pdf = PdfDocument.open(self._data)
        except PdfError, ValueError:
            self._pdf = None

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
        self.text_caches = LegacyTextCaches()
        self._named_destinations_cache: dict[str, Destination] | None = None
        self._validated_root: Any = None
        self._root_object_recovery_limit = (
            sys.maxsize if root_object_recovery_limit is None else root_object_recovery_limit
        )
        self._pdf: PdfDocument | None = None
        self._core_xref_differs = False
        self._decryption_pending = False
        self._object_stream_resolution_stack: list[int] = []
        # Where each object's header is, by number and generation, once a search was needed.
        self._object_recovery_cache: dict[tuple[int, int], int] | None = None
        self._known_objects: set[tuple[int, int]] = set()
        # What the last check of /Perms against /P found, made when a password opens the file.
        self._permissions_valid = True
        self._xref_stream_maximum_entries = xref_stream_maximum_entries
        self._xref_rebuild_maximum_entries = xref_rebuild_maximum_entries
        self._override_encryption = False
        self._encrypts_metadata = True
        self._encrypt_entry: DictionaryObject | None = None
        self._file_identifier_usable = True
        apply_legacy_configuration()
        self.read(stream)
        self._open(password)

    def read(self, stream: PdfInput) -> None:
        self.stream, self._data, self._stream_opened = _source_bytes(stream)
        scan = XrefScan(self._data, self.strict, self)
        scan.read()
        self.xref = scan.xref
        self.xref_free_entry = scan.xref_free_entry
        self.xref_objStm = scan.xref_objStm  # noqa: N815
        self._scan_trailer = scan.trailer
        self.xref_index = scan.xref_index

    def _rebuild_xref_table(self, stream: Any) -> None:
        """pypdf's rebuild of the cross-reference table, from the objects found in `stream`."""
        stream.seek(0, 0)
        scan = XrefScan(stream.read(), self.strict, self)
        scan._rebuild()
        self.xref = scan.xref

    def _check_encryption(self) -> None:
        """pypdf 7.0.0's checks of the trailer's /ID and /Encrypt when opening (#4197).

        The objects are read as pypdf reads them, undecrypted, and cached so, as pypdf's are.
        """
        if "/Encrypt" not in self.trailer:
            return
        self._override_encryption = True
        try:
            identifier = self.trailer.get("/ID", NullObject()).get_object()
            self._file_identifier_usable = check_file_identifier(identifier)
            entry = self.trailer["/Encrypt"]
            if not isinstance(entry, DictionaryObject):
                raise PdfReadError("/Encrypt entry of the trailer is not a dictionary")
            check_encryption_entry(entry)
            self._encrypts_metadata = encrypts_metadata(entry)
            self._encrypt_entry = entry
        finally:
            self._override_encryption = False

    def _open(self, password: str | bytes | None) -> None:
        self._check_encryption()
        try:
            self._pdf = PdfDocument.open(
                self._data, password=password or "", verify_permissions=False
            )
            self._note_permissions(self._pdf)
        except PdfPasswordError as error:
            if password is not None:
                raise WrongPasswordError("Wrong password") from error
            self._decryption_pending = True
        except PdfUnsupportedError as error:
            if password and self._file_identifier_usable:
                raise
            if password is not None and not self._file_identifier_usable:
                # pypdf derives the key from an empty identifier, which does not match.
                raise WrongPasswordError("Wrong password") from error
            self._decryption_pending = True
        except PdfParseError, ValueError:
            # pypdf finds out when something asks for the catalog, not on opening.
            self._pdf = None
        if password is not None and self._pdf is not None and not self.is_encrypted:
            raise PdfReadError("Not an encrypted file")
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
            # pypdf's PageObject fills itself from its reference; an inline node is copied
            # only when not list_only.
            if reference is not None or not list_only:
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
                if not self._override_encryption and self.is_encrypted:
                    # if we don't have the encryption key:
                    if self._decryption_pending:
                        raise FileNotDecryptedError("File has not been decrypted")
                    # otherwise, decrypt here...
                    retval = self._decrypted_as_pypdf(
                        retval, indirect_reference.idnum, indirect_reference.generation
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
                if not self._override_encryption and self.is_encrypted:
                    # if we don't have the encryption key:
                    if self._decryption_pending:
                        raise FileNotDecryptedError("File has not been decrypted")
                    # otherwise, decrypt here...
                    retval = self._decrypted_as_pypdf(
                        retval, indirect_reference.idnum, indirect_reference.generation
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
    def _info(self) -> Any:
        info = self.trailer.get_resolved("/Info")
        return info if isinstance(info, DictionaryObject) else None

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
    def trailer(self) -> Any:
        # pypdf's trailer is what its walk over the cross-reference data found, even where
        # core recovered more.
        return self.__dict__.get("_generic_trailer", self._scan_trailer)

    @property
    def metadata(self) -> DocumentInformation | None:
        info = self.trailer.get_resolved("/Info")
        if is_null_or_none(info):
            return None
        if not isinstance(info, DictionaryObject):
            raise PdfReadError(
                "Trailer not found or does not point to a document information dictionary"
            )
        metadata = DocumentInformation()
        metadata.update(info)
        return metadata

    @property
    def xmp_metadata(self) -> Any:
        if self._decryption_pending and not self._encrypts_metadata:
            # Metadata stored in clear is read without the password (#4151).
            self._override_encryption = True
            try:
                root = self.trailer["/Root"]
                return root.xmp_metadata if isinstance(root, DictionaryObject) else None
            finally:
                self._override_encryption = False
        return super().xmp_metadata

    @property
    def root_object(self) -> Any:
        if self._decryption_pending:
            raise FileNotDecryptedError("File has not been decrypted")
        if self._validated_root is None:
            self._validated_root = self._find_root()
        return self._validated_root

    def _find_root(self) -> Any:
        root = self.trailer.get("/Root", NullObject()).get_object()
        # A catalog that is not a dictionary is treated as an empty one, and recovered.
        root_dictionary = root if isinstance(root, DictionaryObject) else DictionaryObject()
        if is_null_or_none(root):
            logger.warning('Cannot find "/Root" key in trailer')
        elif root_dictionary.get("/Type") == "/Catalog":
            return root_dictionary
        else:
            logger.warning("Invalid Root object in trailer")
        logger.warning('Searching object with "/Catalog" key')
        size = self.trailer.get("/Size", 0)
        # A damaged trailer may give a /Size that is no integer: read as a missing one.
        for number in range(1, size + 1 if isinstance(size, int) else 1):
            if number > self._root_object_recovery_limit:
                raise LimitReachedError("Maximum Root object recovery limit reached.")
            try:
                candidate = self.get_object(number)
            except Exception:  # noqa: BLE001 - pypdf skips whatever fails here
                continue
            if isinstance(candidate, DictionaryObject) and candidate.get("/Type") == "/Catalog":
                logger.warning("Root found at %r", candidate.indirect_reference)
                return candidate
        if "/Pages" in root_dictionary:
            logger.warning(
                "Possible root found at %r, but missing /Catalog key",
                root_dictionary.indirect_reference,
            )
            return root_dictionary
        raise PdfReadError("Cannot find Root object in pdf")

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
    def page_labels(self) -> list[str]:
        if self._decryption_pending:
            # pypdf counts the pages first, which refuses.
            raise FileNotDecryptedError("File has not been decrypted")
        if self._pdf is None:
            return []
        return index2labels(self, len(self.pages))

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

    def close(self) -> None:
        if self._stream_opened:
            self.stream.close()
        if self._pdf is not None:
            self._pdf.close()
        self.flattened_pages = []
        self.resolved_objects = {}
        self.__dict__["_generic_trailer"] = DictionaryObject()
        # pypdf empties its tables, so an object not kept by a caller is then searched for
        # in the stream, and not found in one the reader closed.
        self.xref = {}
        self.xref_free_entry = {}
        self.xref_objStm = {}

    @property
    def is_encrypted(self) -> bool:
        return self._decryption_pending or bool(getattr(self._pdf, "decipher", None))

    @property
    def _security_handler(self) -> Any:
        return None if self._pdf is None else self._pdf.security_handler

    @property
    def user_access_permissions(self) -> UserAccessPermissions | None:
        handler = self._security_handler
        if handler is not None:
            return UserAccessPermissions(handler.config.permissions)
        if self._decryption_pending and self._encrypt_entry is not None:
            # As pypdf reads /P on opening, before any password: unsigned.
            permissions = self._encrypt_entry.get_resolved("/P")
            if isinstance(permissions, int):
                return UserAccessPermissions((permissions + 0x100000000) % 0x100000000)
        return None

    @property
    def are_permissions_valid(self) -> bool | None:
        """None for a plain or a still locked file, and otherwise what the last password
        that opened the file found, as pypdf: False for a /Perms that does not match /P,
        which pypdf warns about and reads all the same.
        """
        return None if self._security_handler is None else self._permissions_valid

    def _note_permissions(self, pdf: PdfDocument) -> None:
        """pypdf checks /Perms each time a password opens the file, and warns each time."""
        handler = pdf.security_handler
        if handler is None:
            return
        self._permissions_valid = handler.permissions_valid
        if not handler.permissions_valid:
            logging.getLogger("core_pdf_compat.pypdf._encryption").warning(
                "ignore '/Perms' verify failed"
            )

    def decrypt(self, password: str | bytes) -> PasswordType:
        if not self.is_encrypted:
            raise PdfReadError("Not encrypted file")
        try:
            pdf = PdfDocument.open(self._data, password=password, verify_permissions=False)
        except PdfPasswordError, PdfUnsupportedError:
            return PasswordType.NOT_DECRYPTED
        self._note_permissions(pdf)
        handler = pdf.security_handler
        kind = "user" if handler is None else handler.password_kind
        if self._decryption_pending:
            self._pdf = pdf
            self._decryption_pending = False
        else:
            pdf.close()
        return PASSWORD_TYPES[kind]


PASSWORD_TYPES = {"user": PasswordType.USER_PASSWORD, "owner": PasswordType.OWNER_PASSWORD}


def mult(m: list[float], n: list[float]) -> list[float]:
    return list(multiply_affine(m, n))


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

from ._page import _VirtualList  # noqa: E402
from ._page_merge import Transformation  # noqa: E402
from ._writer import PageObject, PdfWriter  # noqa: E402
