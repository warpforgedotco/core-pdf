"""The parts of PdfWriter that copy another document's objects into its own table."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from copy import copy
from typing import Any, cast

from ._page_tree import flatten_page_tree
from .errors import LimitReachedError, PdfReadError
from .generic import (
    ArrayObject,
    ByteStringObject,
    ContentStream,
    DictionaryObject,
    IndirectObject,
    NameObject,
    NullObject,
    StreamObject,
    TextStringObject,
    is_null_or_none,
    logger_warning,
)

# The mixin is one of PdfWriter's bases, so its module cannot import _writer eagerly.
lazy from ._writer import PageObject, PdfWriter, _digest_core

# pypdf logs these from its _writer module.
logger = logging.getLogger("core_pdf_compat.pypdf._writer")


_NO_REFERENCE: Any = object()


class CloneWriter:
    # PdfWriter's state, set in its __init__.
    strict: bool
    incremental: bool
    flattened_pages: list[PageObject]
    _objects: list[Any]
    _root_object: DictionaryObject
    _pages: Any
    _info_obj: Any
    _file_identifiers: Any
    _id_translated: dict[int, dict[Any, Any]]
    _superseded_pages: set[int]
    _original_hash: list[bytes | None]
    _original_reachable: set[int]
    _write_cores: dict[int, Any] | None
    _count_limit: int
    _id_limit: int

    # Provided by the classes PdfWriter is built from.
    root_object: Any
    _add_object: Any
    _core_form: Any
    _translation: Any
    _replace_object: Any
    _reachable: Any

    def _import(self, value: Any, owner: Any = None, fields: Sequence[Any] = ()) -> Any:
        """pypdf's clone of a value of another document into this one, for the callers that
        number their copies themselves: a container given directly is copied as a direct
        one, a stream as a new object, and a plain value is the value.
        """
        del owner
        if isinstance(value, IndirectObject):
            return value.clone(self, False, fields)
        if not isinstance(value, (DictionaryObject, ArrayObject)):
            return value
        # Without a reference of its own the clone is not entered in the object table.
        own = value.__dict__.pop("indirect_reference", _NO_REFERENCE)
        try:
            duplicate = value.clone(self, False, fields)
        finally:
            if own is not _NO_REFERENCE:
                value.indirect_reference = own
        return self._add_object(duplicate) if isinstance(duplicate, StreamObject) else duplicate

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

    def clone_reader_document_root(self, reader: Any) -> None:
        self._info_obj = None
        if self.incremental:
            self._clone_in_place(reader)
        else:
            self._objects.clear()
            self._root_object = reader.root_object.clone(self)
            self._pages = self._root_object.raw_get("/Pages")

        trailer_size = cast(int, reader.trailer["/Size"])
        if len(self._objects) > trailer_size:
            if self.strict:
                raise PdfReadError(
                    f"Object count {len(self._objects)} exceeds defined trailer size {trailer_size}"
                )
            logger_warning(
                "Object count %(object_count)d exceeds defined trailer size %(trailer_size)d",
                source=logger.name,
                object_count=len(self._objects),
                trailer_size=trailer_size,
            )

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

        try:
            self._flatten()
        except IndexError as exception:
            raise PdfReadError("Got index error while flattening.") from exception

        for p in self.flattened_pages:
            self._replace_object(cast(IndirectObject, p.indirect_reference).idnum, p)
            if not self.incremental:
                p[NameObject("/Parent")] = self._pages
        if not self.incremental:
            # pypdf lists every page under the root and leaves /Count alone. The nodes this
            # leaves unreached are still written, as every object is.
            cast(DictionaryObject, self._pages.get_object())[NameObject("/Kids")] = ArrayObject(
                [p.indirect_reference for p in self.flattened_pages]
            )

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
        # A generation only grows when a number is reused, so the highest one listed is the
        # one references point to.
        generations = {
            number: generation
            for generation in sorted(reader.xref)
            for number in reader.xref[generation]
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
        if self.incremental:
            info = reader.trailer.get("/Info") if not isinstance(reader, PdfWriter) else None
            if isinstance(info, IndirectObject):
                self._info_obj = IndirectObject(info.idnum, info.generation, self)
            elif not is_null_or_none(info):
                self._info_obj = self._add_object(cast(Any, info).clone(self))
        else:
            inf = reader._info
            if inf is not None:
                self._info_obj = self._add_object(inf.clone(self))
        identifier = reader._file_identifiers
        if identifier is not None:
            self._file_identifiers = ArrayObject(
                ByteStringObject(item.original_bytes)
                if isinstance(item, TextStringObject)
                else item
                for item in identifier
            )
        if callable(after_page_append):
            for page in self.flattened_pages:
                after_page_append(page)
