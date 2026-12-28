"""The parts of PdfWriter that copy another document's objects into its own table."""

from __future__ import annotations

import contextlib
from typing import Any, cast

from ._page_tree import flatten_page_tree
from .errors import LimitReachedError, PdfReadError
from .generic import (
    ArrayObject,
    DictionaryObject,
    IndirectObject,
    NameObject,
    NullObject,
    logger_warning,
)

# The mixin is one of PdfWriter's bases, so its module cannot import _writer eagerly.
lazy from ._page import PageObject
lazy from ._writer import _digest_core

# pypdf logs these from its _writer module.
_SOURCE = "core_pdf_compat.pypdf._writer"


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
    _incremental_clone_object_count_limit: int
    _incremental_clone_object_id_limit: int
    _reader: Any
    _info: Any

    # Provided by the classes PdfWriter is built from.
    root_object: Any
    _add_object: Any
    _core_form: Any
    _replace_object: Any
    _reachable: Any

    def clone_reader_document_root(self, reader: Any) -> None:
        self._info_obj = None
        if self.incremental:
            object_ids = self._collect_incremental_clone_object_ids(reader)
            self._objects = [None] * (object_ids[-1] if object_ids else 0)
            generations = {
                object_id: generation
                for generation in sorted(reader.xref)
                for object_id in reader.xref[generation]
            }
            for object_id in object_ids:
                generation = generations.get(object_id, 0)
                reader_object = reader.get_object(IndirectObject(object_id, generation, reader))
                if reader_object is not None:
                    self._objects[object_id - 1] = reader_object.replicate(self)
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
                source=_SOURCE,
                object_count=len(self._objects),
                trailer_size=trailer_size,
            )
        # must be done here before rewriting
        if self.incremental:
            # The facade's own, where pypdf keeps each object's hash_bin: a digest of each
            # object's core form, and what the file reaches. One core form per object serves
            # both.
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
        assert self.flattened_pages is not None
        for p in self.flattened_pages:
            self._replace_object(cast(IndirectObject, p.indirect_reference).idnum, p)
            if not self.incremental:
                p[NameObject("/Parent")] = self._pages
        if not self.incremental:
            cast(DictionaryObject, self._pages.get_object())[NameObject("/Kids")] = ArrayObject(
                [p.indirect_reference for p in self.flattened_pages]
            )

    def _collect_incremental_clone_object_ids(self, reader: Any) -> list[int]:
        object_ids: set[int] = set()
        for xref_entry in reader.xref.values():
            object_ids.update(filter(None, xref_entry))
        object_ids.update(filter(None, reader.xref_objStm))
        object_count = len(object_ids)
        if object_count > self._incremental_clone_object_count_limit:
            raise LimitReachedError(
                f"Incremental clone object count {object_count} exceeds "
                f"maximum allowed count {self._incremental_clone_object_count_limit}."
            )
        max_object_id = max(object_ids, default=0)
        if max_object_id > self._incremental_clone_object_id_limit:
            raise LimitReachedError(
                f"Incremental clone object ID {max_object_id} exceeds "
                f"maximum allowed ID {self._incremental_clone_object_id_limit}."
            )
        return sorted(object_ids)

    def _flatten(self, list_only: bool = False) -> None:
        """List the pages, moving what they inherit from the tree into each of them."""
        self.flattened_pages = cast(Any, None)

        def make_page(
            node: DictionaryObject, reference: IndirectObject | None, inherit: dict[str, Any]
        ) -> PageObject:
            page = PageObject(self, reference)
            if not list_only:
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
        inf = reader._info
        if self.incremental:
            if inf is not None:
                self._info_obj = cast(IndirectObject, inf.clone(self).indirect_reference)
                assert isinstance(self._info, DictionaryObject), "mypy"
                # The facade's digest, where pypdf stores the dictionary's hash_bin.
                index = self._info_obj.indirect_reference.idnum - 1
                self._original_hash[index] = _digest_core(self._core_form(index))
        elif inf is not None:
            self._info_obj = self._add_object(inf.clone(self))
        with contextlib.suppress(AttributeError):
            self._file_identifiers = cast(ArrayObject, reader._file_identifiers).clone(self)
        if callable(after_page_append):
            for page in cast(
                ArrayObject, cast(DictionaryObject, self._pages.get_object())["/Kids"]
            ):
                after_page_append(page.get_object())
