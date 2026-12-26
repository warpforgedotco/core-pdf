# Follows pypdf 7.4.2's merging, Copyright (c) 2006-2008, Mathieu Fenniak,
# under its BSD-style license.
"""The parts of PdfWriter that merge another document: pages, outline, links, forms, articles.

Only what the selected pages use comes across. An outline item, a named destination or a link
aimed at a page left out is dropped, so a partial merge carries no titles from those pages.
"""

from __future__ import annotations

import logging
import re
from io import BytesIO, IOBase
from pathlib import Path
from re import Pattern
from typing import Any, cast

from ._configuration import get_configuration
from ._doc_common import TraversalState
from .errors import LimitReachedError
from .generic import (
    ArrayObject,
    Destination,
    DictionaryObject,
    FloatObject,
    IndirectObject,
    NameObject,
    NullObject,
    NumberObject,
    TextStringObject,
    TreeObject,
    is_null_or_none,
)
from .pagerange import PageRange

logger = logging.getLogger(__name__)


class MergeWriter:
    _objects: list[Any]
    _root_object: DictionaryObject
    pages: Any
    threads: Any

    # Provided by the classes PdfWriter is built from.
    get_named_dest_root: Any
    get_outline_root: Any
    add_outline_item: Any
    add_named_destination_array: Any
    _add_object: Any
    _translation: Any
    _import: Any
    add_page: Any
    insert_page: Any

    @staticmethod
    def _create_stream(fileobj: Any) -> BytesIO:
        if isinstance(fileobj, (str, Path)):
            return BytesIO(Path(fileobj).read_bytes())
        if hasattr(fileobj, "seek") and hasattr(fileobj, "read"):
            fileobj.seek(0)
            return BytesIO(fileobj.read())
        raise NotImplementedError(
            "Merging requires an object that PdfReader can parse. "
            "Typically, that is a Path or a string representing a Path, "
            "a file object, or an object implementing .seek and .read. "
            "Passing a PdfReader directly works as well."
        )

    def append(
        self,
        fileobj: Any,
        outline_item: Any = None,
        pages: Any = None,
        import_outline: bool = True,
        excluded_fields: Any = None,
    ) -> None:
        excluded = () if excluded_fields is None else excluded_fields
        if isinstance(outline_item, (tuple, list, PageRange)):
            if isinstance(pages, bool):
                if not isinstance(import_outline, bool):
                    excluded = import_outline
                import_outline = pages
            self.merge(None, fileobj, None, outline_item, import_outline, excluded)
        else:
            self.merge(None, fileobj, outline_item, pages, import_outline, excluded)

    @staticmethod
    def _selected_pages(pages: Any, reader: Any) -> list[Any]:
        count = len(reader.pages)
        if pages is None:
            return list(range(count))
        if isinstance(pages, PageRange):
            return list(range(*pages.indices(count)))
        if isinstance(pages, list):
            return pages
        if isinstance(pages, tuple) and len(pages) <= 3:
            return list(range(*pages))
        if isinstance(pages, tuple):
            # pypdf reads a longer tuple as the pages themselves, like a list.
            return list(pages)
        raise TypeError('"pages" must be a tuple of (start, stop[, step]) or a list')

    def merge(
        self,
        position: int | None,
        fileobj: Any,
        outline_item: str | None = None,
        pages: Any = None,
        import_outline: bool = True,
        excluded_fields: Any = (),
    ) -> None:
        from . import PdfReader
        from ._doc_common import PdfDocCommon
        from ._writer import PageObject

        if isinstance(fileobj, PdfDocCommon):
            reader: Any = fileobj
        elif isinstance(fileobj, (IOBase, str, Path)) or hasattr(fileobj, "read"):
            reader = PdfReader(self._create_stream(fileobj), strict=False)
        else:
            self._create_stream(fileobj)
        excluded = list(() if excluded_fields is None else excluded_fields)
        source_pages: dict[tuple[int, int], Any] = {}
        for page in self._selected_pages(pages, reader):
            original = page if isinstance(page, PageObject) else reader.pages[page]
            source = cast(IndirectObject, original.indirect_reference)
            number = (source.idnum, source.generation)
            # As in pypdf: /B and /Annots are left out of the page itself only, one level.
            cut = [*excluded, 1, "/B", 1, "/Annots"]
            if position is None:
                source_pages[number] = self.add_page(original, cut)
            else:
                source_pages[number] = self.insert_page(original, position, cut)
                position += 1
            source_pages[number].original_page = original

        reader._named_destinations = reader.named_destinations
        for destination in reader._named_destinations.values():
            self._merge__process_named_dests(destination, reader, source_pages)

        root = reader.root_object
        if outline_item is not None:
            # Of no pages, pypdf's next() raises StopIteration.
            first = next(iter(source_pages.values())).indirect_reference
            parent = self.add_outline_item(
                title=TextStringObject(outline_item), page_number=first
            ).get_object()
        else:
            parent = self.get_outline_root()
        if import_outline and "/Outlines" in root:
            filtered = self._get_filtered_outline(
                node=root.get("/Outlines"), pages=source_pages, reader=reader
            )
            self._insert_filtered_outline(filtered, parent, None)

        if "/Annots" not in excluded:
            parent_fields: dict[tuple[int, int], DictionaryObject] = {}
            for added in source_pages.values():
                links = self._insert_filtered_annotations(
                    added.original_page.get("/Annots", []),
                    added,
                    source_pages,
                    reader,
                    parent_fields=parent_fields,
                )
                if len(links) > 0:
                    added[NameObject("/Annots")] = links
                self.clean_page(added)
            self._set_cloned_kids(parent_fields, reader)
        self._merge_form(reader)
        if "/B" not in excluded:
            self.add_filtered_articles("", source_pages, reader)

    def _merge_form(self, reader: Any) -> None:
        # pypdf 7.0.0 skips a form that is not a dictionary and /Fields that are not an
        # array, with a warning, and keeps only the fields copied through the pages.
        root = reader.root_object
        if "/AcroForm" not in root:
            return
        form = root["/AcroForm"]
        if is_null_or_none(form):
            return
        if not isinstance(form, DictionaryObject):
            logger.warning("AcroForm is not a dictionary: %s", form)
            return
        translated = self._translation(reader)
        raw_form = root.raw_get("/AcroForm")
        writer_form = self._root_object.get("/AcroForm")
        if writer_form is None or not isinstance(writer_form.get_object(), DictionaryObject):
            kept = DictionaryObject()
            if (
                isinstance(raw_form, IndirectObject)
                and (raw_form.idnum, raw_form.generation) in translated
            ):
                # Already copied, through a field that refers to it: pypdf reuses that copy.
                reference = IndirectObject(
                    translated[(raw_form.idnum, raw_form.generation)], 0, self
                )
            elif isinstance(raw_form, IndirectObject):
                # pypdf clones the form through its reference: the dictionary is numbered
                # first, then what it holds, in order.
                reference = self._add_object(kept)
                translated[(raw_form.idnum, raw_form.generation)] = reference.idnum
                for key, value in dict.items(form):
                    if key != "/Fields":
                        dict.__setitem__(kept, key, self._import(value, reader))
            else:
                for key, value in dict.items(form):
                    if key != "/Fields":
                        dict.__setitem__(kept, key, value)
                reference = self._add_object(self._import(kept, reader))
            self._root_object[NameObject("/AcroForm")] = reference
            fields: Any = ArrayObject()
        else:
            fields = writer_form.get_object().get("/Fields", ArrayObject()).get_object()
            if not isinstance(fields, ArrayObject):
                fields = ArrayObject()
        source_fields = form.get("/Fields", ArrayObject()).get_object()
        if not isinstance(source_fields, ArrayObject):
            logger.warning("AcroForm /Fields is not an array: %s", source_fields)
            source_fields = ArrayObject()
        for field in source_fields:
            # Only the fields copied through the pages are known.
            if isinstance(field, IndirectObject) and (field.idnum, field.generation) in translated:
                reference = IndirectObject(translated[(field.idnum, field.generation)], 0, self)
                if reference not in fields:
                    fields.append(reference)
        self._root_object["/AcroForm"][NameObject("/Fields")] = fields

    def _merge__process_named_dests(
        self, dest: Any, reader: Any, pages: dict[tuple[int, int], Any]
    ) -> None:
        array: Any = dest.dest_array
        # The root is the tree's one array of names, flattened if it had /Kids.
        known = self.get_named_dest_root() if "/Names" in self._root_object else ()
        page = dest["/Page"]
        if dest["/Title"] in known or is_null_or_none(page):
            return
        if isinstance(page, int):
            # A page number instead of a reference is only meant for remote destinations.
            try:
                source = reader.pages[page].indirect_reference
            except IndexError:
                return
            if (key := (source.idnum, source.generation)) in pages:
                array[NumberObject(0)] = NumberObject(pages[key].page_number)
                self.add_named_destination_array(dest["/Title"], array)
        elif (key := (page.indirect_reference.idnum, page.indirect_reference.generation)) in pages:
            array[NumberObject(0)] = pages[key].indirect_reference
            self.add_named_destination_array(dest["/Title"], array)

    def _clone(self, value: Any, reader: Any, ignored: tuple[str, ...] = ()) -> Any:
        """A copy of a source dictionary without some keys, with what it refers to."""
        reference = getattr(value, "indirect_reference", None)
        if not ignored and reference is not None and reference.pdf is reader:
            # Recorded as a copy, so that /Fields can find a field that came with a page.
            return self._import(reference, reader).get_object()
        kept = DictionaryObject()
        for key, item in dict.items(value):
            if key not in ignored:
                dict.__setitem__(kept, key, item)
        return self._import(kept, reader)

    def _add_articles_thread(
        self, *, thread: Any, pages: dict[tuple[int, int], Any], reader: Any, traversal_state: Any
    ) -> Any:
        """Clone a thread with the articles on the pages given. traversal_state holds the
        number of articles one call of add_filtered_articles has read, in every thread."""
        new_thread = self._clone(thread, reader, ("/F",))
        reference = self._add_object(new_thread)
        self.threads.append(reference)
        if thread.indirect_reference is not None:
            self._translation(reader)[
                (thread.indirect_reference.idnum, thread.indirect_reference.generation)
            ] = reference.idnum
        first = thread["/F"]
        current: Any = first
        article: Any = None
        new_first: Any = None
        visited: set[int] = set()
        limit = get_configuration().articles_maximum_entries
        while current is not None:
            if id(current) in visited:
                raise LimitReachedError("Detected cyclic article structure.")
            visited.add(id(current))
            traversal_state.entry_count += 1
            if (count := traversal_state.entry_count) > limit:
                raise LimitReachedError(f"Maximum article entry limit reached: {count} > {limit}.")
            page = self._get_cloned_page(
                current.get("/P", NullObject()).get_object(), pages, reader
            )
            if page is not None:
                following = DictionaryObject()
                self._add_object(following)
                if article is None:
                    new_first = following
                    new_thread[NameObject("/F")] = following.indirect_reference
                else:
                    following[NameObject("/V")] = article.indirect_reference
                    article[NameObject("/N")] = following.indirect_reference
                article = following
                article[NameObject("/P")] = page
                article[NameObject("/T")] = reference
                article[NameObject("/R")] = current["/R"]
                page_object = page.get_object()
                if "/B" not in page_object:
                    page_object[NameObject("/B")] = ArrayObject()
                page_object["/B"].append(article.indirect_reference)
            current = current["/N"]
            if current == first:
                if article is not None:
                    article[NameObject("/N")] = new_first.indirect_reference
                    new_first[NameObject("/V")] = article.indirect_reference
                current = None
        return reference

    def add_filtered_articles(
        self, fltr: Any, pages: dict[tuple[int, int], Any], reader: Any
    ) -> None:
        pattern = re.compile(fltr) if isinstance(fltr, str) else fltr
        if not isinstance(pattern, Pattern):
            pattern = re.compile("")
        translated = self._translation(reader)
        traversal_state = TraversalState()
        for page in pages.values():
            for item in page.original_page.get("/B", ()):
                article = item.get_object()
                if is_null_or_none(article):
                    continue
                thread = article.get("/T")
                if thread is None:
                    continue
                thread = thread.get_object()
                info = thread.get_resolved("/I", {})
                if (
                    thread.indirect_reference.idnum,
                    thread.indirect_reference.generation,
                ) not in translated and pattern.search(info.get("/Title", "")):
                    self._add_articles_thread(
                        thread=thread, pages=pages, reader=reader, traversal_state=traversal_state
                    )

    def _get_cloned_page(self, page: Any, pages: dict[tuple[int, int], Any], reader: Any) -> Any:
        if isinstance(page, NullObject):
            return None
        if isinstance(page, int):
            # A destination can name the page by its index in the source document.
            try:
                page = reader.pages[page].indirect_reference
            except IndexError:
                return None
        if isinstance(page, DictionaryObject) and page.get_resolved("/Type") == "/Page":
            page = page.indirect_reference
        if not isinstance(page, IndirectObject):
            return None
        added = pages.get((page.idnum, page.generation))
        return None if added is None else added.indirect_reference

    def _link_with_page(self, page: Any, reader: Any, array: ArrayObject) -> Any:
        return ArrayObject([page, *(self._import(item, reader) for item in array[1:])])

    def _insert_filtered_annotations(
        self,
        annots: Any,
        page: Any,
        pages: dict[tuple[int, int], Any],
        reader: Any,
        parent_fields: dict[tuple[int, int], DictionaryObject] | None = None,
    ) -> ArrayObject:
        del page
        output = ArrayObject()
        if isinstance(annots, IndirectObject):
            annots = annots.get_object()
        if annots is None:
            return output
        if not isinstance(annots, list):
            logger.warning(
                "Expected list of annotations, got %s of type %s.", annots, type(annots).__name__
            )
            return output
        if len(annots) > (most := get_configuration().annotations_maximum_per_page):
            raise LimitReachedError(
                f"Maximum annotations per page exceeded: {len(annots)} > {most}."
            )
        for item in annots:
            annotation = item.get_object()
            # In pypdf's order: the action of an annotation that is no link is not read.
            go_to = not (
                annotation.get("/Subtype") != "/Link"
                or "/A" not in annotation
                or annotation["/A"]["/S"] != "/GoTo"
                or "/Dest" in annotation
            )
            if go_to:
                self._filter_go_to(annotation, annotation["/A"], pages, reader, output)
            elif (
                parent_fields is not None
                and annotation.get("/Subtype") == "/Widget"
                and isinstance(annotation.get("/Parent"), IndirectObject)
            ):
                output.append(self._clone_widget_annotation(annotation, reader, parent_fields))
            elif "/Dest" not in annotation:
                output.append(self._add_object(self._clone(annotation, reader)))
            else:
                self._filter_dest(annotation, pages, reader, output)
        return output

    def _clone_ignoring(self, source: Any, reader: Any, ignored: tuple[str, ...]) -> Any:
        """pypdf's clone with top-level keys left out: numbered first, then its entries in
        order, and recorded as the copy of its source, which a second clone returns."""
        translated = self._translation(reader)
        reference = source.indirect_reference
        own = reference is not None and reference.pdf is reader
        if own and (reference.idnum, reference.generation) in translated:
            existing = IndirectObject(
                translated[(reference.idnum, reference.generation)], 0, self
            ).get_object()
            if existing is not None and len(existing) > 0:
                return existing
        copy = DictionaryObject()
        number = self._add_object(copy)
        if own:
            translated[(reference.idnum, reference.generation)] = number.idnum
        for key, item in dict.items(source):
            if key not in ignored:
                dict.__setitem__(copy, key, self._import(item, reader))
        return copy

    def _clone_widget_annotation(
        self, annotation: Any, reader: Any, parent_fields: dict[tuple[int, int], DictionaryObject]
    ) -> IndirectObject:
        """A widget linked to copies of its parent fields made without their /Kids, so that
        sibling fields' widgets and pages left out stay out (pypdf #4078). _set_cloned_kids
        fills the kids in once every annotation is copied."""
        clone = self._clone_ignoring(annotation, reader, ("/Parent",))
        source, target = annotation, clone
        while isinstance(source.get("/Parent"), IndirectObject):
            parent_reference = source.get("/Parent")
            source_parent = parent_reference.get_object()
            if not isinstance(source_parent, DictionaryObject):
                break
            parent = self._clone_ignoring(source_parent, reader, ("/Kids", "/Parent"))
            target[NameObject("/Parent")] = parent.indirect_reference
            if (parent_reference.idnum, parent_reference.generation) in parent_fields:
                # The ancestors are linked already.
                break
            parent_fields[(parent_reference.idnum, parent_reference.generation)] = source_parent
            source, target = source_parent, parent
        return cast(IndirectObject, clone.indirect_reference)

    def _set_cloned_kids(
        self, parent_fields: dict[tuple[int, int], DictionaryObject], reader: Any
    ) -> None:
        """The copied parent fields' /Kids: the copied kids, in their original order."""
        translated = self._translation(reader)
        for parent_key, source_parent in parent_fields.items():
            kids = source_parent.get("/Kids", ArrayObject())
            parent = IndirectObject(translated[parent_key], 0, self).get_object()
            parent[NameObject("/Kids")] = ArrayObject(
                IndirectObject(translated[(kid.idnum, kid.generation)], 0, self)
                for kid in kids
                if isinstance(kid, IndirectObject) and (kid.idnum, kid.generation) in translated
            )

    def _filter_dest(self, annotation: Any, pages: Any, reader: Any, output: ArrayObject) -> None:
        target = annotation["/Dest"]
        if isinstance(target, str):
            if str(target) in self.get_named_dest_root():
                output.append(self._add_object(self._clone(annotation, reader)))
        elif isinstance(target, ArrayObject) and target:
            page = self._get_cloned_page(target[0], pages, reader)
            if page is not None:
                copy = self._clone(annotation, reader, ("/Dest",))
                copy[NameObject("/Dest")] = self._link_with_page(page, reader, target)
                output.append(self._add_object(copy))

    def _filter_go_to(
        self, annotation: Any, action: Any, pages: Any, reader: Any, output: ArrayObject
    ) -> None:
        # As pypdf: a destination given by reference is read, and then is neither a name
        # nor an array, so its link is left out.
        target = action.get("/D", NullObject())
        if is_null_or_none(target):
            return
        if isinstance(target, str):
            if str(target) in self.get_named_dest_root():
                output.append(self._add_object(self._clone(annotation, reader)))
        elif isinstance(target, ArrayObject) and target:
            page = self._get_cloned_page(target[0], pages, reader)
            if page is not None:
                link = self._link_with_page(page, reader, target)
                output.append(self._copy_go_to(annotation, action, link, reader))

    def _copy_go_to(self, annotation: Any, action: Any, link: Any, reader: Any) -> Any:
        """A link with a new destination, numbered and ordered as pypdf's clone that leaves
        out /D at every level: the link first, then its entries in order, its action among
        them, which gets the new /D last.
        """
        copy = DictionaryObject()
        source = getattr(annotation, "indirect_reference", None)
        reference = None
        if source is not None and source.pdf is reader:
            translated = self._translation(reader)
            if (source.idnum, source.generation) in translated:
                # pypdf's clone returns the copy made before, through a structure element
                # for one, and the new destination goes into its action.
                existing = IndirectObject(translated[(source.idnum, source.generation)], 0, self)
                found = existing.get_object()
                if isinstance(found, DictionaryObject) and len(found) > 0:
                    found_action = found.get("/A")
                    if found_action is not None:
                        found_action.get_object()[NameObject("/D")] = link
                    return existing
            reference = self._add_object(copy)
            self._translation(reader)[(source.idnum, source.generation)] = reference.idnum
        for key, item in dict.items(annotation):
            if key == "/A":
                new_action = DictionaryObject()
                value: Any = new_action
                if isinstance(item, IndirectObject):
                    value = self._add_object(new_action)
                for name, entry in dict.items(action):
                    if name != "/D":
                        dict.__setitem__(new_action, name, self._import(entry, reader))
                new_action[NameObject("/D")] = link
            else:
                value = self._import(item, reader)
            dict.__setitem__(copy, key, value)
        return reference if reference is not None else self._add_object(copy)

    def clean_page(self, page: Any) -> Any:
        """Turn destinations given as names into strings, which name trees require."""
        page = page.get_object()
        for item in page.get_resolved("/Annots", ()):
            annotation = item.get_object()
            target = annotation.get_resolved("/Dest")
            action = annotation.get_resolved("/A")
            if isinstance(target, NameObject):
                annotation[NameObject("/Dest")] = TextStringObject(target)
            elif action is not None:
                target = action.get_resolved("/D")
                if isinstance(target, NameObject):
                    action[NameObject("/D")] = TextStringObject(target)
        return page

    def _get_filtered_outline(
        self,
        *,
        node: Any,
        pages: dict[tuple[int, int], Any],
        reader: Any,
        visited: set[int] | None = None,
        depth: int = 0,
        traversal_state: Any = None,
    ) -> list[Destination]:
        """The outline items that are part of the given pages.

        pypdf keeps an item for a page left out when an item below it stays, with its title.
        Here the item goes and what stays below it moves up, so no such title is carried.
        """
        visited = set() if visited is None else visited
        counted = TraversalState() if traversal_state is None else traversal_state
        output: list[Destination] = []
        if node is None:
            return output
        node = node.get_object()
        if is_null_or_none(node):
            node = DictionaryObject()
        if not isinstance(node, DictionaryObject):
            logger.warning("Outline node is not a dictionary: %s", node)
            return output
        configuration = get_configuration()
        if depth > (deepest := configuration.outline_maximum_depth):
            raise LimitReachedError(f"Maximum outline depth reached: {depth} > {deepest}.")
        below: dict[str, Any] = {
            "pages": pages,
            "reader": reader,
            "visited": visited,
            "depth": depth + 1,
            "traversal_state": counted,
        }
        if node.get_resolved("/Type", "") == "/Outlines" or "/Title" not in node:
            if id(node) in visited:
                logger.warning("Detected cycle in outlines.")
                return []
            visited.add(id(node))
            first = node.get("/First")
            if first is not None:
                output += self._get_filtered_outline(node=first.get_object(), **below)
            return output
        while True:
            node = cast(Any, node.get_object())
            if not isinstance(node, DictionaryObject):
                logger.warning("Outline node is not a dictionary: %s", node)
                break
            if id(node) in visited:
                logger.warning("Detected cycle in outlines.")
                break
            visited.add(id(node))
            counted.entry_count += 1
            if (count := counted.entry_count) > (most := configuration.outline_maximum_entries):
                raise LimitReachedError(f"Maximum outline entry limit reached: {count} > {most}.")
            destination = reader._build_outline_item(node)
            target = destination["/Page"]
            page = self._get_cloned_page(target, pages, reader)
            children: list[Destination] = []
            if "/First" in node:
                children = self._get_filtered_outline(node=node["/First"], **below)
            destination[NameObject("/Page")] = NullObject() if page is None else page
            destination._filtered_children = children
            if page is not None:
                output.append(destination)
            elif children and is_null_or_none(target):
                # A heading with no destination of its own.
                output.append(destination)
            else:
                output += children
            if "/Next" not in node:
                break
            node = node["/Next"]
        return output

    def _clone_outline(self, destination: Destination) -> TreeObject:
        item = TreeObject()
        self._add_object(item)
        item[NameObject("/Title")] = TextStringObject(destination["/Title"])
        node = destination.node
        if not isinstance(destination["/Page"], NullObject):
            if node is not None and "/A" in node:
                action = node["/A"]
                reader = getattr(node.indirect_reference, "pdf", None)
                # Cloned as it is, as in pypdf: its page is already among the copied pages.
                item[NameObject("/A")] = self._clone(action, reader)
            else:
                item[NameObject("/Dest")] = destination.dest_array
        if node is not None:
            item[NameObject("/F")] = NumberObject(node.get_resolved("/F", 0))
            color = node.get_resolved("/C")
            if not isinstance(color, list):
                color = [FloatObject(0.0), FloatObject(0.0), FloatObject(0.0)]
            item[NameObject("/C")] = ArrayObject(color)
        return item

    def _insert_filtered_outline(
        self, outlines: list[Destination], parent: Any, before: Any = None
    ) -> None:
        for destination in outlines:
            if destination.get_resolved("/Type", "") == "/Outlines" or "/Title" not in destination:
                item = parent
            else:
                item = self._clone_outline(destination)
                parent.get_object().insert_child(item, before, self)
            self._insert_filtered_outline(destination._filtered_children, item, None)

    def reset_translation(self, reader: Any = None) -> None:
        from . import PdfReader

        copies: dict[int, Any] = getattr(self, "_id_translated")
        if reader is None:
            copies.clear()
        elif isinstance(reader, PdfReader):
            copies.pop(id(reader), None)
        elif isinstance(reader, IndirectObject):
            copies.pop(id(reader.pdf), None)
        else:
            raise TypeError(f"Invalid parameter {reader}")


__all__ = ["MergeWriter"]
