"""The parts of PdfWriter that copy another document's objects into its own table."""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator, Sequence
from copy import copy
from typing import Any, cast

from ._page_tree import flatten_page_tree
from .errors import LimitReachedError, PdfReadError
from .generic import (
    _SCALAR_TYPES,
    ArrayObject,
    ByteStringObject,
    ContentStream,
    DictionaryObject,
    IndirectObject,
    NameObject,
    NullObject,
    StreamObject,
    TextStringObject,
    _trimmed_ignore_fields,
    is_null_or_none,
)

# The mixin is one of PdfWriter's bases, so its module cannot import _writer eagerly.
lazy from ._writer import PageObject, PdfWriter, _digest_core

# pypdf logs these from its _writer module.
logger = logging.getLogger("core_pdf_compat.pypdf._writer")


# Below this many of pypdf's frames nothing is checked: the stack is not measured at all.
_DEPTH_UNCHECKED = 64
# How many frames fewer than this module's stack shows are left where pypdf reads the next
# object: what its reader takes for one object, less the frames this module holds that
# pypdf's clone does not. Fitted to pypdf 7.4.2 for a copy that starts from a page and for
# one that starts from the catalog: see _check_depth.
_PAGE_ENTRY_FRAMES = 6
_ROOT_ENTRY_FRAMES = 3


def _clone_frames(value: Any) -> int:
    """The frames pypdf's clone of a container holds while it copies what is inside:
    clone and _clone for a dictionary, one more _clone for a stream, clone for an array.
    """
    if isinstance(value, StreamObject):
        return 3
    return 2 if isinstance(value, DictionaryObject) else 1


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
    _chain_visited: set[tuple[int, int]]
    _superseded_pages: set[int]
    _importing: bool
    _clone_room: int | None
    _clone_entry_frames: int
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
            if (earlier := translated.get((reference.idnum, reference.generation))) is not None:
                self._superseded_pages.add(earlier)
            translated[(reference.idnum, reference.generation)] = number
        for key, value in dict.items(page):
            if key not in excluded:
                dict.__setitem__(output, key, self._import(value, owner, fields))
        for key in ("/Resources", "/MediaBox", "/CropBox", "/Rotate"):
            if key not in output and key not in excluded:
                try:
                    inherited = page.get_inherited(key)
                except LimitReachedError:
                    # /Parent entries that lead back to the page. pypdf reads what a page
                    # inherits on the way down from the root, never up, and adds the page.
                    inherited = None
                if inherited is not None:
                    dict.__setitem__(
                        output, NameObject(key), self._import(inherited, owner, fields)
                    )
        return output

    def _import(
        self,
        value: Any,
        owner: Any,
        fields: Sequence[Any] = (),
        entry_frames: int = _PAGE_ENTRY_FRAMES,
    ) -> Any:
        """Copy a value from another document, with what it refers to.

        Objects are numbered depth first, as pypdf does. Work goes on a stack of generators
        rather than through recursion, with the depth pypdf's recursion would have reached
        counted beside it: see `_check_depth`.
        """
        outermost = not self._importing
        if outermost:
            # pypdf's clone keeps one set of the items it reached along linked lists.
            self._chain_visited = set()
            self._importing = True
            self._clone_room = None
            self._clone_entry_frames = entry_frames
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

    def _check_depth(self, depth: int, reading: bool) -> None:
        """Fail where pypdf's clone runs out of stack.

        pypdf clones by recursion: a reference takes one frame, and what it names two for a
        dictionary, three for a stream and one for an array, so a chain of some 330
        dictionaries ends the default limit of 1000. `depth` is the frames pypdf would hold
        here. Out of stack while it reads the next object, pypdf's reader raises
        PdfReadError; elsewhere the RecursionError passes. Which of the two a file gives
        changes with one frame more under the caller, and pypdf sometimes catches the error
        and leaves the copy short; this gives the first where a reference is read, the
        second otherwise, at pypdf's depth to within a level.
        """
        room = self._clone_room
        if room is None:
            frame: Any = sys._getframe(1)
            used = 0
            while frame is not None:
                used += 1
                frame = frame.f_back
            room = self._clone_room = sys.getrecursionlimit() - used
        if depth + (self._clone_entry_frames if reading else 0) <= room:
            return
        error = RecursionError("maximum recursion depth exceeded")
        if reading:
            raise PdfReadError("Error reading PDF file.") from error
        raise error

    def _bring(
        self,
        value: Any,
        owner: Any,
        pending: list[Any],
        fields: Sequence[Any] = (),
        target: Any = None,
        depth: int = 0,
        linked: bool = False,
    ) -> Any:
        """`target`, if not None, is what `value`, a reference, has just been read as.
        `depth` is how many frames pypdf's recursive clone holds where it copies `value`,
        and `linked` says `value` is an item of a linked list, which pypdf copies in a loop.
        """
        if type(value) in _SCALAR_TYPES:
            return value
        if isinstance(value, IndirectObject):
            if value.pdf is self:
                return value
            # A page built outside a writer can hold references from several documents.
            owner = value.pdf
            translated = self._translation(owner)
            if (key := (value.idnum, value.generation)) in translated:
                return self._numbered_reference(translated[key])
            if depth > _DEPTH_UNCHECKED:
                self._check_depth(depth, True)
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
            translated[key] = reference.idnum
            if isinstance(target, (DictionaryObject, ArrayObject)):
                # IndirectObject.clone, then the object's clone, unless a list's loop made it.
                below = depth + _clone_frames(target) - (1 if linked else -1)
                pending.append(self._fill_copy(duplicate, target, owner, pending, fields, below))
            return reference
        duplicate = self._empty_copy(value)
        if duplicate is value:
            return value
        if depth > _DEPTH_UNCHECKED:
            self._check_depth(depth, False)
        below = depth + _clone_frames(value)
        pending.append(self._fill_copy(duplicate, value, owner, pending, fields, below))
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
        self, item: Any, owner: Any, pending: list[Any], fields: Sequence[Any], depth: int = 0
    ) -> Any:
        """pypdf gives a stream in an array its own copy each time, so pages stop sharing it."""
        if type(item) in _SCALAR_TYPES:
            return item
        if isinstance(item, IndirectObject) and item.pdf is not self:
            if depth > _DEPTH_UNCHECKED:
                self._check_depth(depth, True)
            target = item.get_object()
            if isinstance(target, StreamObject):
                duplicate = self._empty_copy(target)
                reference = self._add_object(duplicate)
                below = depth + 1 + _clone_frames(target)
                pending.append(self._fill_copy(duplicate, target, item.pdf, pending, fields, below))
                return reference
            # Read once: reading it again gives the same value, or another copy of it.
            return self._bring(item, owner, pending, fields, target, depth)
        return self._bring(item, owner, pending, fields, None, depth)

    def _number_chains(
        self,
        value: DictionaryObject,
        duplicate: Any,
        owner: Any,
        pending: list[Any],
        fields: Sequence[Any],
        depth: int = 0,
    ) -> None:
        """Number a linked list in order before its items are filled, as pypdf does.

        Each copy gets its link first, so the link key comes first in it. Filling the first
        item then follows its back link to `value`, so `value` finishes before the items, and
        that item holds the back link second. pypdf does this unless `value` was itself reached
        along a list, which its clone tracks in `visited`.

        Only an indirect object is a node of a list, as in pypdf: a direct dictionary has no
        object number to know it by, so its links are copied in the order of its entries.
        """
        if getattr(value, "indirect_reference", None) is None:
            return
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
                if (link.idnum, link.generation) in self._translation(link.pdf):
                    break
                reference = self._bring(link, owner, pending, fields, None, depth, True)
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
        self,
        duplicate: Any,
        value: Any,
        owner: Any,
        pending: list[Any],
        fields: Sequence[Any] = (),
        depth: int = 0,
    ) -> Iterator[None]:
        """`depth` is the frames pypdf holds where it copies what `value` contains."""
        if isinstance(value, DictionaryObject):
            # As pypdf's DictionaryObject._clone: each level counts down the limited keys.
            if fields:
                fields = _trimmed_ignore_fields(fields)
            before = len(pending)
            self._number_chains(value, duplicate, owner, pending, fields, depth)
            if len(pending) != before:
                yield
            for key, item in dict.items(value):
                if key in fields:
                    continue
                if type(item) in _SCALAR_TYPES:
                    dict.__setitem__(duplicate, key, item)
                    continue
                before = len(pending)
                dict.__setitem__(
                    duplicate, key, self._bring(item, owner, pending, fields, None, depth)
                )
                if len(pending) != before:
                    yield
        elif isinstance(value, ArrayObject):
            # ArrayObject keeps list's iteration; a subclass may not.
            for item in value if type(value) is ArrayObject else list.__iter__(value):
                if type(item) in _SCALAR_TYPES:
                    duplicate.append(item)
                    continue
                before = len(pending)
                duplicate.append(self._bring_array_item(item, owner, pending, fields, depth))
                if len(pending) != before:
                    yield

    def clone_reader_document_root(self, reader: Any) -> None:
        self._info_obj = None
        if self.incremental:
            self._clone_in_place(reader)
        else:
            self._objects.clear()
            self._id_translated.clear()
            root = self._import(reader.trailer.raw_get("/Root"), reader, (), _ROOT_ENTRY_FRAMES)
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
