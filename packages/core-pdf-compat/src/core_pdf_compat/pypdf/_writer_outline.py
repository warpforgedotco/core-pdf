# Follows pypdf 7.4.2's outline handling, Copyright (c) 2006-2008, Mathieu Fenniak,
# under its BSD-style license.
"""The parts of PdfWriter that build the outline and named destinations."""

from __future__ import annotations

import logging
from typing import Any, cast

from ._deprecation import deprecate_positional_arguments
from ._page import PageObject
from .constants import Core, GoToActionArguments, OutlineFontFlag, PageAttributes
from .errors import LimitReachedError, PyPdfError
from .generic import (
    PAGE_FIT,
    ArrayObject,
    BooleanObject,
    Destination,
    DictionaryObject,
    Fit,
    FloatObject,
    IndirectObject,
    NameObject,
    NullObject,
    NumberObject,
    RectangleObject,
    TextStringObject,
    TreeObject,
    create_string_object,
    hex_to_rgb,
    is_null_or_none,
    logger_warning,
)
from .types import OutlineItemType, OutlineType

logger = logging.getLogger(__name__)

# pypdf logs these from its _writer module, which this one stands for.
_SOURCE = "core_pdf_compat.pypdf._writer"


def _create_outline_item(
    action_ref: IndirectObject | None,
    title: str,
    color: tuple[float, float, float] | str | None,
    italic: bool,
    bold: bool,
) -> TreeObject:
    outline_item = TreeObject()
    if action_ref is not None:
        outline_item[NameObject("/A")] = action_ref
    outline_item.update({NameObject("/Title"): create_string_object(title)})
    if color:
        if isinstance(color, str):
            color = hex_to_rgb(color)
        outline_item.update({NameObject("/C"): ArrayObject([FloatObject(c) for c in color])})
    if italic or bold:
        format_flag = 0
        if italic:
            format_flag += OutlineFontFlag.italic
        if bold:
            format_flag += OutlineFontFlag.bold
        outline_item.update({NameObject("/F"): NumberObject(format_flag)})
    return outline_item


class OutlineWriter:
    _root_object: DictionaryObject
    pages: Any

    # Provided by the classes PdfWriter is built from.
    get_named_dest_root: Any
    _add_object: Any
    _replace_object: Any

    def get_outline_root(self) -> TreeObject:
        outline: TreeObject | None = None
        if Core.OUTLINES in self._root_object:
            entry = self._root_object[Core.OUTLINES]
            if isinstance(entry, TreeObject):
                outline = entry
            elif isinstance(entry, DictionaryObject):
                outline = TreeObject(entry)
                reference = getattr(entry, "indirect_reference", None)
                if reference is None:
                    self._root_object[NameObject(Core.OUTLINES)] = self._add_object(outline)
                else:
                    self._replace_object(reference.idnum, outline)
            elif not is_null_or_none(entry):
                logger_warning(
                    "Outlines are not a dictionary: %(entry)s", source=_SOURCE, entry=entry
                )
        if outline is None:
            outline = TreeObject()
            outline.update({})
            outline_ref = self._add_object(outline)
            self._root_object[NameObject(Core.OUTLINES)] = outline_ref
        return outline

    def add_outline_item_destination(
        self,
        page_destination: IndirectObject | PageObject | TreeObject,
        parent: TreeObject | IndirectObject | None = None,
        before: TreeObject | IndirectObject | None = None,
        is_open: bool = True,
    ) -> IndirectObject:
        page_destination = cast(PageObject, page_destination.get_object())
        if isinstance(page_destination, PageObject):
            return self.add_outline_item_destination(
                Destination(
                    f"page #{page_destination.page_number}",
                    cast(IndirectObject, page_destination.indirect_reference),
                    Fit.fit(),
                )
            )
        if parent is None:
            parent = self.get_outline_root()
        page_destination[NameObject("/%is_open%")] = BooleanObject(is_open)
        parent = cast(TreeObject, parent.get_object())
        page_destination_ref = self._add_object(page_destination)
        if before is not None:
            before = before.indirect_reference
        parent.insert_child(
            page_destination_ref, before, self, page_destination.inc_parent_counter_outline
        )
        if "/Count" not in page_destination:
            page_destination[NameObject("/Count")] = NumberObject(0)
        return page_destination_ref

    def add_outline_item_dict(
        self,
        outline_item: OutlineItemType,
        parent: TreeObject | IndirectObject | None = None,
        before: TreeObject | IndirectObject | None = None,
        is_open: bool = True,
    ) -> IndirectObject:
        outline_item_object = TreeObject()
        outline_item_object.update(outline_item)
        return self.add_outline_item_destination(outline_item_object, parent, before, is_open)

    @deprecate_positional_arguments("8.0.0")
    def add_outline_item(
        self,
        *,
        title: str,
        page_number: PageObject | IndirectObject | int | None,
        parent: TreeObject | IndirectObject | None = None,
        before: TreeObject | IndirectObject | None = None,
        color: tuple[float, float, float] | str | None = None,
        bold: bool = False,
        italic: bool = False,
        fit: Fit = PAGE_FIT,
        is_open: bool = True,
    ) -> IndirectObject:
        page_ref: NullObject | IndirectObject | NumberObject | None
        if page_number is None:
            action_ref = None
        else:
            if isinstance(page_number, IndirectObject):
                page_ref = page_number
            elif isinstance(page_number, PageObject):
                page_ref = page_number.indirect_reference
            elif isinstance(page_number, int):
                try:
                    page_ref = self.pages[page_number].indirect_reference
                except IndexError:
                    page_ref = NumberObject(page_number)
            else:
                raise TypeError(f"page_number: invalid type {type(page_number)}")
            if page_ref is None:
                logger_warning(
                    "can not find reference of page %(page_number)s",
                    source=_SOURCE,
                    page_number=page_number,
                )
                page_ref = NullObject()
            dest = Destination(NameObject("/" + title + " outline item"), page_ref, fit)
            action_ref = self._add_object(
                DictionaryObject(
                    {
                        NameObject(GoToActionArguments.D): dest.dest_array,
                        NameObject(GoToActionArguments.S): NameObject("/GoTo"),
                    }
                )
            )
        outline_item = self._add_object(
            _create_outline_item(action_ref, title, color, italic, bold)
        )
        if parent is None:
            parent = self.get_outline_root()
        return self.add_outline_item_destination(outline_item, parent, before, is_open)

    def add_outline(self) -> None:
        raise NotImplementedError(
            "This method is not yet implemented. Use :meth:`add_outline_item` instead."
        )

    def find_outline_item(
        self,
        outline_item: IndirectObject | str,
        root: OutlineType | None = None,
        *,
        visited: set[int] | None = None,
    ) -> list[int] | None:
        if root is None:
            outline = self.get_outline_root()
        else:
            outline = cast("TreeObject", root)
        if visited is None:
            visited = set()
        index = 0
        while outline is not None:
            if (
                outline.indirect_reference == outline_item
                or outline.get("/Title", None) == outline_item
            ):
                return [index]
            outline_id = id(outline)
            if outline_id in visited:
                raise LimitReachedError("Detected cyclic outline hierarchy.")
            visited.add(outline_id)
            if "/First" in outline:
                result = self.find_outline_item(
                    outline_item=outline_item,
                    root=cast(OutlineType, outline["/First"]),
                    visited=visited,
                )
                if result:
                    return ([index] if "/Title" in outline else []) + result
            if "/Next" in outline:
                index += 1
                outline = cast(TreeObject, outline["/Next"])
            else:
                return None
        raise PyPdfError("This line is theoretically unreachable.")

    def add_named_destination_array(
        self, title: TextStringObject, destination: IndirectObject | ArrayObject
    ) -> None:
        named_dest = self.get_named_dest_root()
        i = 0
        while i < len(named_dest):
            if title < named_dest[i]:
                named_dest.insert(i, destination)
                named_dest.insert(i, TextStringObject(title))
                return
            i += 2
        named_dest.extend([TextStringObject(title), destination])
        return

    def add_named_destination_object(self, page_destination: Any) -> IndirectObject:
        page_destination_ref = self._add_object(page_destination.dest_array)
        self.add_named_destination_array(
            cast("TextStringObject", page_destination["/Title"]), page_destination_ref
        )
        return page_destination_ref

    def _get_page_reference(self, page_number: int) -> Any:
        """A page's reference by its number, reporting a bad index as pypdf does."""
        pages = self.pages
        count = len(pages)
        if not (-count <= page_number < count):
            raise IndexError(f"Page number {page_number} is out of range")
        return pages[page_number].indirect_reference

    def add_named_destination(
        self, title: str, page_number: int, fit: Fit | None = None
    ) -> IndirectObject:
        page_ref = self._get_page_reference(page_number)
        if fit is None:
            top = cast(DictionaryObject, page_ref.get_object()).get(PageAttributes.MEDIABOX)
            top = RectangleObject(top).top if top is not None else 0
            fit = Fit.fit_horizontally(top=top)
        if not isinstance(title, TextStringObject):
            title = TextStringObject(str(title))
        dest = DictionaryObject()
        dest.update(
            {
                NameObject(GoToActionArguments.D): Destination(title, page_ref, fit).dest_array,
                NameObject(GoToActionArguments.S): NameObject("/GoTo"),
            }
        )
        dest_ref = self._add_object(dest)
        self.add_named_destination_array(title, dest_ref)
        return dest_ref


__all__ = ["OutlineWriter"]
