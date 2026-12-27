# Ported from pypdf 7.4.2, Copyright (c) 2006, Mathieu Fenniak, under its BSD-style license.
"""The parts of PdfWriter that merge another document: pages, outline, links, forms, articles.

pypdf's own methods, statement for statement, so a merge numbers, orders and drops objects as
pypdf's does, and runs out of stack where pypdf's does.
"""

from __future__ import annotations

import re
from io import BytesIO, FileIO, IOBase
from itertools import pairwise
from pathlib import Path
from re import Pattern
from typing import Any, cast

from ._configuration import get_configuration
from ._doc_common import PdfDocCommon, TraversalState
from .constants import Core
from .errors import LimitReachedError
from .generic import (
    PAGE_FIT,
    ArrayObject,
    Destination,
    DictionaryObject,
    FloatObject,
    IndirectObject,
    NameObject,
    NullObject,
    NumberObject,
    PdfObject,
    TextStringObject,
    TreeObject,
    is_null_or_none,
    logger_warning,
)
from .pagerange import PageRange, PageRangeSpec

# The mixin is one of PdfWriter's bases, so its module cannot import _writer eagerly.
lazy from . import PdfReader
lazy from ._writer import PageObject

# pypdf logs these from its _writer module.
_SOURCE = "core_pdf_compat.pypdf._writer"

# An index of the named destinations only pays off above this many of them.
_NAMED_DESTINATION_INDEX_MINIMUM = 32


class _NamedDestinationIndex:
    def __init__(self, *, is_enabled: bool) -> None:
        self._is_enabled = is_enabled
        self._names: list[Any] | None = None
        self._length = 0
        self._strings: set[str] = set()
        self._is_sorted = False
        self._pending: list[tuple[str, Any]] = []

    def _update(self, names: list[Any]) -> None:
        if names is self._names and len(names) == self._length:
            return
        self.flush()
        self._names = names
        self._length = len(names)
        self._strings = {entry for entry in names if isinstance(entry, str)}
        keys = names[::2]
        self._is_sorted = (
            self._length % 2 == 0
            and all(isinstance(key, str) for key in keys)
            and all((previous <= key for previous, key in pairwise(keys)))
        )

    def contains(self, container: Any, title: Any) -> bool:
        if isinstance(container, IndirectObject):
            container = container.get_object()
        if not self._is_enabled or not isinstance(container, list) or (not isinstance(title, str)):
            return title in container
        self._update(container)
        return title in self._strings

    def insert(self, names: list[Any], title: Any, destination: Any) -> bool:
        if not self._is_enabled:
            return False
        self._update(names)
        if not self._is_sorted or not isinstance(title, str):
            self.flush()
            return False
        self._pending.append((title, destination))
        self._strings.add(title)
        return True

    def record_insertion(self, names: list[Any], title: Any) -> None:
        if names is self._names and isinstance(title, str):
            self._strings.add(title)
            self._length = len(names)

    def flush(self) -> None:
        if not self._pending:
            return
        names = self._names
        assert names is not None, "mypy"
        pairs = [(names[i], names[i + 1]) for i in range(0, len(names), 2)]
        pairs += [(TextStringObject(title), destination) for title, destination in self._pending]
        pairs.sort(key=lambda pair: pair[0])
        names[:] = [entry for pair in pairs for entry in pair]
        self._pending = []
        self._length = len(names)


class MergeWriter:
    _objects: list[Any]
    _root_object: DictionaryObject
    _id_translated: dict[int, dict[Any, Any]]
    pages: Any
    threads: Any

    # Provided by the classes PdfWriter is built from.
    get_named_dest_root: Any
    get_outline_root: Any
    add_outline_item: Any
    add_named_destination_array: Any
    get_object: Any
    _add_object: Any
    add_page: Any
    insert_page: Any

    def clean_page(self, page: PageObject | IndirectObject) -> PageObject:
        page = cast("PageObject", page.get_object())
        for a in page.get("/Annots", []):
            a_obj = a.get_object()
            d = a_obj.get("/Dest", None)
            act = a_obj.get("/A", None)
            if isinstance(d, NameObject):
                a_obj[NameObject("/Dest")] = TextStringObject(d)
            elif act is not None:
                act = act.get_object()
                d = act.get("/D", None)
                if isinstance(d, NameObject):
                    act[NameObject("/D")] = TextStringObject(d)
        return page

    def _create_stream(self, fileobj: Any) -> IOBase:
        stream: IOBase
        if isinstance(fileobj, (str, Path)):
            with FileIO(fileobj, "rb") as f:
                stream = BytesIO(f.read())
        elif hasattr(fileobj, "seek") and hasattr(fileobj, "read"):
            fileobj.seek(0)
            filecontent = fileobj.read()
            stream = BytesIO(filecontent)
        else:
            raise NotImplementedError(
                "Merging requires an object that PdfReader can parse. "
                "Typically, that is a Path or a string representing a Path, "
                "a file object, or an object implementing .seek and .read. "
                "Passing a PdfReader directly works as well."
            )
        return stream

    def append(
        self,
        fileobj: Any,
        outline_item: str
        | PageRange
        | tuple[int, int]
        | tuple[int, int, int]
        | list[int]
        | None = None,
        pages: PageRange
        | tuple[int, int]
        | tuple[int, int, int]
        | list[int]
        | list[PageObject]
        | None = None,
        import_outline: bool = True,
        excluded_fields: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        if excluded_fields is None:
            excluded_fields = ()
        if isinstance(outline_item, (tuple, list, PageRange)):
            if isinstance(pages, bool):
                if not isinstance(import_outline, bool):
                    excluded_fields = import_outline
                import_outline = pages
            pages = outline_item
            self.merge(None, fileobj, None, pages, import_outline, excluded_fields)
        else:
            self.merge(None, fileobj, outline_item, pages, import_outline, excluded_fields)

    def merge(
        self,
        position: int | None,
        fileobj: Any,
        outline_item: str | None = None,
        pages: PageRangeSpec | list[PageObject] | None = None,
        import_outline: bool = True,
        excluded_fields: list[str] | tuple[str, ...] | None = (),
    ) -> None:
        if isinstance(fileobj, PdfDocCommon):
            reader = fileobj
        else:
            stream = self._create_stream(fileobj)
            reader = PdfReader(stream, strict=False)
        if excluded_fields is None:
            excluded_fields = ()
        if pages is None:
            pages = list(range(len(reader.pages)))
        elif isinstance(pages, PageRange):
            pages = list(range(*pages.indices(len(reader.pages))))
        elif isinstance(pages, list):
            pass
        elif isinstance(pages, tuple) and len(pages) <= 3:
            pages = list(range(*pages))
        elif not isinstance(pages, tuple):
            raise TypeError('"pages" must be a tuple of (start, stop[, step]) or a list')
        srcpages: dict[tuple[int, int], PageObject] = {}
        for page in pages:
            if isinstance(page, PageObject):
                pg = page
            else:
                pg = reader.pages[page]
            assert pg.indirect_reference is not None
            source_key = (pg.indirect_reference.idnum, pg.indirect_reference.generation)
            if position is None:
                srcpages[source_key] = self.add_page(
                    pg, [*list(excluded_fields), 1, "/B", 1, "/Annots"]
                )
            else:
                srcpages[source_key] = self.insert_page(
                    pg, position, [*list(excluded_fields), 1, "/B", 1, "/Annots"]
                )
                position += 1
            srcpages[source_key].original_page = pg
        reader._named_destinations = reader.named_destinations
        arr: Any
        named_destinations = _NamedDestinationIndex(
            is_enabled=len(reader._named_destinations) >= _NAMED_DESTINATION_INDEX_MINIMUM
        )
        try:
            for dest in reader._named_destinations.values():
                self._merge__process_named_dests(
                    dest=dest,
                    reader=reader,
                    srcpages=srcpages,
                    named_destinations=named_destinations,
                )
        finally:
            named_destinations.flush()
        outline_item_typ: TreeObject
        if outline_item is not None:
            outline_item_typ = cast(
                "TreeObject",
                self.add_outline_item(
                    title=TextStringObject(outline_item),
                    page_number=next(iter(srcpages.values())).indirect_reference,
                    fit=PAGE_FIT,
                ).get_object(),
            )
        else:
            outline_item_typ = self.get_outline_root()
        _ro = reader.root_object
        if import_outline and Core.OUTLINES in _ro:
            outline = self._get_filtered_outline(
                node=_ro.get(Core.OUTLINES, None), pages=srcpages, reader=reader
            )
            self._insert_filtered_outline(outline, outline_item_typ, None)
        if "/Annots" not in excluded_fields:
            parent_fields: dict[tuple[int, int], DictionaryObject] = {}
            for pag in srcpages.values():
                lst = self._insert_filtered_annotations(
                    annots=pag.original_page.get("/Annots", []),
                    page=pag,
                    pages=srcpages,
                    reader=reader,
                    parent_fields=parent_fields,
                )
                if len(lst) > 0:
                    pag[NameObject("/Annots")] = lst
                self.clean_page(pag)
            self._set_cloned_kids(parent_fields, reader)
        acro_form = _ro.get("/AcroForm")
        if acro_form is not None:
            acro_form = acro_form.get_object()
            if not is_null_or_none(acro_form) and (not isinstance(acro_form, DictionaryObject)):
                logger_warning(
                    "AcroForm is not a dictionary: %(acro_form)s",
                    source=_SOURCE,
                    acro_form=acro_form,
                )
        if isinstance(acro_form, DictionaryObject):
            writer_acro_form = self._root_object.get("/AcroForm")
            if writer_acro_form is None or not isinstance(
                writer_acro_form.get_object(), DictionaryObject
            ):
                self._root_object[NameObject("/AcroForm")] = self._add_object(
                    acro_form.clone(self, False, ("/Fields",))
                )
                arr = ArrayObject()
            else:
                arr = (
                    cast(DictionaryObject, writer_acro_form.get_object())
                    .get("/Fields", ArrayObject())
                    .get_object()
                )
                if not isinstance(arr, ArrayObject):
                    arr = ArrayObject()
            fields = acro_form.get("/Fields", ArrayObject()).get_object()
            if not isinstance(fields, ArrayObject):
                logger_warning(
                    "AcroForm /Fields is not an array: %(fields)s", source=_SOURCE, fields=fields
                )
                fields = ArrayObject()
            trslat = self._id_translated[id(reader)]
            known = {
                x.idnum
                for x in arr
                if isinstance(x, IndirectObject) and x.generation == 0 and (x.pdf is self)
            }
            for f in fields:
                if not isinstance(f, IndirectObject):
                    continue
                field_key = (f.idnum, f.generation)
                if field_key in trslat and trslat[field_key] not in known:
                    known.add(trslat[field_key])
                    arr.append(IndirectObject(trslat[field_key], 0, self))
            cast(DictionaryObject, self._root_object["/AcroForm"])[NameObject("/Fields")] = arr
        if "/B" not in excluded_fields:
            self.add_filtered_articles("", srcpages, reader)

    def _merge__process_named_dests(
        self,
        dest: Any,
        reader: PdfDocCommon,
        srcpages: dict[tuple[int, int], PageObject],
        named_destinations: _NamedDestinationIndex,
    ) -> None:
        arr: Any = dest.dest_array
        if (
            "/Names" in self._root_object
            and named_destinations.contains(self.get_named_dest_root(), dest["/Title"])
            or dest["/Page"] is None
            or isinstance(dest["/Page"], NullObject)
        ):
            pass
        elif isinstance(dest["/Page"], int):
            try:
                p = reader.pages[dest["/Page"]]
            except IndexError:
                return
            assert p.indirect_reference is not None
            source_key = (p.indirect_reference.idnum, p.indirect_reference.generation)
            try:
                arr[NumberObject(0)] = NumberObject(srcpages[source_key].page_number)
                self._add_named_destination_array_indexed(dest["/Title"], arr, named_destinations)
            except KeyError:
                pass
        else:
            page_reference = dest["/Page"].indirect_reference
            source_key = (page_reference.idnum, page_reference.generation)
            if source_key in srcpages:
                arr[NumberObject(0)] = srcpages[source_key].indirect_reference
                self._add_named_destination_array_indexed(dest["/Title"], arr, named_destinations)

    def _add_named_destination_array_indexed(
        self, title: Any, destination: Any, named_destinations: _NamedDestinationIndex
    ) -> None:
        names = self.get_named_dest_root()
        if not named_destinations.insert(names, title, destination):
            self.add_named_destination_array(title, destination)
            named_destinations.record_insertion(names, title)

    def _add_articles_thread(
        self,
        *,
        thread: DictionaryObject,
        pages: dict[tuple[int, int], PageObject],
        reader: Any,
        traversal_state: TraversalState,
    ) -> IndirectObject:
        new_thread = thread.clone(self, force_duplicate=True, ignore_fields=("/F",))
        self.threads.append(new_thread.indirect_reference)
        first_article = cast("DictionaryObject", thread["/F"])
        current_article: DictionaryObject | None = first_article
        new_article: DictionaryObject | None = None
        visited: set[int] = set()
        configuration = get_configuration()
        while current_article is not None:
            article_id = id(current_article)
            if article_id in visited:
                raise LimitReachedError("Detected cyclic article structure.")
            visited.add(article_id)
            traversal_state.entry_count += 1
            if traversal_state.entry_count > configuration.articles_maximum_entries:
                raise LimitReachedError(
                    f"Maximum article entry limit reached: "
                    f"{traversal_state.entry_count} > {configuration.articles_maximum_entries}."
                )
            page = self._get_cloned_page(
                cast("PageObject", current_article.get("/P", NullObject()).get_object()),
                pages,
                reader,
            )
            if page is not None:
                if new_article is None:
                    new_article = cast(
                        "DictionaryObject", self._add_object(DictionaryObject()).get_object()
                    )
                    new_first = new_article
                    new_thread[NameObject("/F")] = new_article.indirect_reference
                else:
                    new_article2 = cast(
                        "DictionaryObject",
                        self._add_object(
                            DictionaryObject({NameObject("/V"): new_article.indirect_reference})
                        ).get_object(),
                    )
                    new_article[NameObject("/N")] = new_article2.indirect_reference
                    new_article = new_article2
                new_article[NameObject("/P")] = page
                new_article[NameObject("/T")] = new_thread.indirect_reference
                new_article[NameObject("/R")] = current_article["/R"]
                page_object = cast("PageObject", page.get_object())
                if "/B" not in page_object:
                    page_object[NameObject("/B")] = ArrayObject()
                cast("ArrayObject", page_object["/B"]).append(new_article.indirect_reference)
            current_article = cast("DictionaryObject", current_article["/N"])
            if current_article == first_article:
                new_article[NameObject("/N")] = new_first.indirect_reference  # type: ignore[index]  # ty: ignore[invalid-assignment]
                new_first[NameObject("/V")] = new_article.indirect_reference  # type: ignore[union-attr]  # ty: ignore[unresolved-attribute]
                current_article = None
        assert new_thread.indirect_reference is not None
        return new_thread.indirect_reference

    def add_filtered_articles(
        self, fltr: Pattern[Any] | str, pages: dict[tuple[int, int], PageObject], reader: Any
    ) -> None:
        if isinstance(fltr, str):
            fltr = re.compile(fltr)
        traversal_state = TraversalState()
        for page in pages.values():
            original_page = page.original_page
            for article in original_page.get("/B", ()):
                article_obj = article.get_object()
                if is_null_or_none(article_obj):
                    continue
                thread = article_obj.get("/T")
                if thread is None:
                    continue
                thread = thread.get_object()
                thread_reference = thread.indirect_reference
                thread_key = (thread_reference.idnum, thread_reference.generation)
                if thread_key not in self._id_translated[id(reader)] and fltr.search(
                    thread.get("/I", {}).get("/Title", "")
                ):
                    self._add_articles_thread(
                        thread=thread, pages=pages, reader=reader, traversal_state=traversal_state
                    )

    def _get_cloned_page(
        self,
        page: IndirectObject | PageObject | NullObject | int | None,
        pages: dict[tuple[int, int], PageObject],
        reader: Any,
    ) -> IndirectObject | None:
        if isinstance(page, NullObject):
            return None
        if isinstance(page, int):
            try:
                page = reader.pages[page].indirect_reference
            except IndexError:
                return None
        if isinstance(page, DictionaryObject) and page.get("/Type", "") == "/Page":
            _i = page.indirect_reference
        elif isinstance(page, IndirectObject):
            _i = page
        try:
            return pages[_i.idnum, _i.generation].indirect_reference  # type: ignore[union-attr]  # ty: ignore[unresolved-attribute]
        except MemoryError:
            raise
        except Exception:
            return None

    def _insert_filtered_annotations(
        self,
        *,
        annots: IndirectObject | list[PdfObject] | None,
        page: PageObject,  # noqa: ARG002
        pages: dict[tuple[int, int], PageObject],
        reader: Any,
        parent_fields: dict[tuple[int, int], DictionaryObject] | None = None,
    ) -> list[Destination]:
        outlist = ArrayObject()
        if isinstance(annots, IndirectObject):
            annots = cast("list[Any]", annots.get_object())
        if annots is None:
            return outlist
        if not isinstance(annots, list):
            logger_warning(
                "Expected list of annotations, got %(annots)s of type %(annots_type)s.",
                source=_SOURCE,
                annots=annots,
                annots_type=annots.__class__.__name__,
            )
            return outlist
        configuration = get_configuration()
        if len(annots) > configuration.annotations_maximum_per_page:
            raise LimitReachedError(
                f"Maximum annotations per page exceeded: "
                f"{len(annots)} > {configuration.annotations_maximum_per_page}."
            )
        for an in annots:
            ano = cast("DictionaryObject", an.get_object())
            if (
                ano.get("/Subtype") != "/Link"
                or "/A" not in ano
                or cast("DictionaryObject", ano["/A"])["/S"] != "/GoTo"
                or ("/Dest" in ano)
            ):
                if (
                    parent_fields is not None
                    and ano.get("/Subtype") == "/Widget"
                    and isinstance(ano.get("/Parent"), IndirectObject)
                ):
                    outlist.append(self._clone_widget_annotation(ano, parent_fields))
                elif "/Dest" not in ano:
                    outlist.append(self._add_object(ano.clone(self)))
                else:
                    d = ano["/Dest"]
                    if isinstance(d, str):
                        if str(d) in self.get_named_dest_root():
                            outlist.append(ano.clone(self).indirect_reference)
                    else:
                        if not isinstance(d, ArrayObject) or not d:
                            continue
                        p = self._get_cloned_page(d[0], pages, reader)
                        if p is not None:
                            anc = ano.clone(self, ignore_fields=("/Dest",))
                            anc[NameObject("/Dest")] = ArrayObject([p, *d[1:]])
                            outlist.append(self._add_object(anc))
            else:
                d = cast("DictionaryObject", ano["/A"]).get("/D", NullObject())
                if is_null_or_none(d):
                    continue
                if isinstance(d, str):
                    if str(d) in self.get_named_dest_root():
                        outlist.append(ano.clone(self).indirect_reference)
                else:
                    if not isinstance(d, ArrayObject) or not d:
                        continue
                    p = self._get_cloned_page(d[0], pages, reader)
                    if p is not None:
                        anc = ano.clone(self, ignore_fields=("/D",))
                        cast("DictionaryObject", anc["/A"])[NameObject("/D")] = ArrayObject(
                            [p, *d[1:]]
                        )
                        outlist.append(self._add_object(anc))
        return outlist

    def _clone_widget_annotation(
        self, annotation: DictionaryObject, parent_fields: dict[tuple[int, int], DictionaryObject]
    ) -> IndirectObject:
        clone = annotation.clone(self, ignore_fields=(1, "/Parent"))
        source, target = (annotation, clone)
        while isinstance(source.get("/Parent"), IndirectObject):
            parent_reference = cast(IndirectObject, source.get("/Parent"))
            source_parent = parent_reference.get_object()
            if not isinstance(source_parent, DictionaryObject):
                break
            parent = source_parent.clone(self, ignore_fields=(1, "/Kids", 1, "/Parent"))
            target[NameObject("/Parent")] = parent.indirect_reference
            parent_key = (parent_reference.idnum, parent_reference.generation)
            if parent_key in parent_fields:
                break
            parent_fields[parent_key] = source_parent
            source, target = (source_parent, parent)
        assert clone.indirect_reference is not None
        return clone.indirect_reference

    def _set_cloned_kids(
        self, parent_fields: dict[tuple[int, int], DictionaryObject], reader: Any
    ) -> None:
        translated = self._id_translated.get(id(reader), {})
        for parent_key, source_parent in parent_fields.items():
            kids = source_parent.get("/Kids", ArrayObject())
            parent = cast(DictionaryObject, self.get_object(translated[parent_key]))
            parent[NameObject("/Kids")] = ArrayObject(
                IndirectObject(translated[kid.idnum, kid.generation], 0, self)
                for kid in cast(ArrayObject, kids)
                if isinstance(kid, IndirectObject) and (kid.idnum, kid.generation) in translated
            )

    def _get_filtered_outline(
        self,
        *,
        node: Any,
        pages: dict[tuple[int, int], PageObject],
        reader: Any,
        visited: set[int] | None = None,
        depth: int = 0,
        traversal_state: TraversalState | None = None,
    ) -> list[Destination]:
        if visited is None:
            visited = set()
        if traversal_state is None:
            traversal_state = TraversalState()
        new_outline: list[Destination] = []
        if node is None:
            return new_outline
        node = node.get_object()
        if is_null_or_none(node):
            node = DictionaryObject()
        if not isinstance(node, DictionaryObject):
            logger_warning("Outline node is not a dictionary: %(node)s", source=_SOURCE, node=node)
            return new_outline
        configuration = get_configuration()
        configuration = get_configuration()
        if depth > configuration.outline_maximum_depth:
            raise LimitReachedError(
                f"Maximum outline depth reached: {depth} > {configuration.outline_maximum_depth}."
            )
        if node.get("/Type", "") == "/Outlines" or "/Title" not in node:
            node_id = id(node)
            if node_id in visited:
                logger_warning("Detected cycle in outlines.", source=_SOURCE)
                return []
            visited.add(node_id)
            node = node.get("/First", None)
            if node is not None:
                node = node.get_object()
                new_outline += self._get_filtered_outline(
                    node=node,
                    pages=pages,
                    reader=reader,
                    visited=visited,
                    depth=depth + 1,
                    traversal_state=traversal_state,
                )
        else:
            cloned_page: IndirectObject | NullObject | None
            while True:
                node = node.get_object()
                if not isinstance(node, DictionaryObject):
                    logger_warning(
                        "Outline node is not a dictionary: %(node)s", source=_SOURCE, node=node
                    )
                    break
                node_id = id(node)
                if node_id in visited:
                    logger_warning("Detected cycle in outlines.", source=_SOURCE)
                    break
                visited.add(node_id)
                traversal_state.entry_count += 1
                if traversal_state.entry_count > configuration.outline_maximum_entries:
                    raise LimitReachedError(
                        f"Maximum outline entry limit reached: "
                        f"{traversal_state.entry_count} > {configuration.outline_maximum_entries}."
                    )
                destination = reader._build_outline_item(node)
                cloned_page = self._get_cloned_page(
                    cast("PageObject", destination["/Page"]), pages, reader
                )
                if cloned_page is None:
                    cloned_page = NullObject()
                destination[NameObject("/Page")] = cloned_page
                if "/First" in node:
                    destination._filtered_children = self._get_filtered_outline(
                        node=node["/First"],
                        pages=pages,
                        reader=reader,
                        visited=visited,
                        depth=depth + 1,
                        traversal_state=traversal_state,
                    )
                else:
                    destination._filtered_children = []
                if (
                    not isinstance(cloned_page, NullObject)
                    or len(destination._filtered_children) > 0
                ):
                    new_outline.append(destination)
                if "/Next" not in node:
                    break
                node = node["/Next"]
        return new_outline

    def _clone_outline(self, dest: Destination) -> TreeObject:
        n_ol = TreeObject()
        self._add_object(n_ol)
        n_ol[NameObject("/Title")] = TextStringObject(dest["/Title"])
        if not isinstance(dest["/Page"], NullObject):
            if dest.node is not None and "/A" in dest.node:
                n_ol[NameObject("/A")] = dest.node["/A"].clone(self)
            else:
                n_ol[NameObject("/Dest")] = dest.dest_array
        if dest.node is not None:
            n_ol[NameObject("/F")] = NumberObject(dest.node.get("/F", 0))
            color = dest.node.get("/C", NullObject()).get_object()
            if not isinstance(color, list):
                color = [FloatObject(0.0), FloatObject(0.0), FloatObject(0.0)]
            n_ol[NameObject("/C")] = ArrayObject(color)
        return n_ol

    def _insert_filtered_outline(
        self,
        outlines: list[Destination],
        parent: TreeObject | IndirectObject,
        before: IndirectObject | None = None,
    ) -> None:
        for dest in outlines:
            if dest.get("/Type", "") == "/Outlines" or "/Title" not in dest:
                np = parent
            else:
                np = self._clone_outline(dest)
                cast(TreeObject, parent.get_object()).insert_child(np, before, self)
            self._insert_filtered_outline(dest._filtered_children, np, None)

    def reset_translation(self, reader: PdfReader | IndirectObject | None = None) -> None:
        if reader is None:
            self._id_translated = {}
        elif isinstance(reader, PdfReader):
            try:
                del self._id_translated[id(reader)]
            except MemoryError:
                raise
            except Exception:
                pass
        elif isinstance(reader, IndirectObject):
            try:
                del self._id_translated[id(reader.pdf)]
            except MemoryError:
                raise
            except Exception:
                pass
        else:
            raise TypeError(f"Invalid parameter {reader}")


__all__ = ["MergeWriter"]
