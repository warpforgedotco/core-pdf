# Follows pypdf's writer, Copyright (c) 2006-2008, Mathieu Fenniak,
# under its BSD-style license.
"""The parts of PdfWriter that change what is on the pages: annotations, labels, removals."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from ._deprecation import deprecate_with_replacement, deprecation_with_replacement
from .annotations import border_array
from .constants import ImageType, ObjectDeletionFlag, PageLabelStyle
from .generic import (
    ArrayObject,
    ContentStream,
    Destination,
    DictionaryObject,
    Fit,
    FloatObject,
    IndirectObject,
    NameObject,
    NullObject,
    NumberObject,
    PdfObject,
    RectangleObject,
    StreamObject,
    TextStringObject,
    TreeObject,
    is_null_or_none,
)

logger = logging.getLogger(__name__)

ATTACHMENT_ANNOTATIONS = ("/FileAttachment", "/Sound", "/Movie", "/Screen")
DRAWING_OPERATORS = tuple(b"w J j M d i W W* b b* B B* S s f f* F n m l c v y h re sh".split())
TEXT_OPERATORS = (b"Tj", b"TJ", b"'", b'"')


def pdf_objectify(value: Any) -> Any:
    if isinstance(value, PdfObject):
        return value
    if isinstance(value, dict):
        output = DictionaryObject()
        for key, item in value.items():
            output[NameObject(key)] = pdf_objectify(item)
        return output
    if isinstance(value, str):
        return NameObject(value) if value.startswith("/") else TextStringObject(value)
    if isinstance(value, (float, int)):
        return FloatObject(value)
    if isinstance(value, list):
        return ArrayObject(pdf_objectify(item) for item in value)
    raise NotImplementedError(f"{type(value)=} could not be cast to a PdfObject")


def _nums_insert(key: NumberObject, value: DictionaryObject, nums: ArrayObject) -> None:
    index = len(nums)
    while index != 0 and key <= nums[index - 2]:
        index -= 2
    if index < len(nums) and key == nums[index]:
        nums[index + 1] = value
    else:
        nums.insert(index, key)
        nums.insert(index + 1, value)


def _collect_page_label_nums(node: DictionaryObject, nums: ArrayObject) -> None:
    """Add the /Nums of every leaf under node to nums, in the order of the tree, each
    node once."""
    visited: set[int] = set()
    stack = [node]
    while stack:
        current = stack.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        if not is_null_or_none(current.get("/Kids")):
            stack.extend(kid.get_object() for kid in reversed(current["/Kids"]))
        else:
            nums.extend(current["/Nums"])


def _nums_clear_range(key: NumberObject, last: int, nums: ArrayObject) -> None:
    index = nums.index(key) + 2
    while index < len(nums) and nums[index] <= last:
        del nums[index : index + 2]


def _font_ids(resources: Any, names: list[str]) -> list[Any]:
    """The resource names, such as /F1, of fonts with the given names."""
    found: dict[str, list[Any]] = {}

    def walk(value: Any, key: Any, seen: set[int]) -> None:
        value = value.get_object() if isinstance(value, IndirectObject) else value
        if isinstance(value, dict):
            if id(value) in seen:
                return
            seen.add(id(value))
            if value.get("/Type") == "/Font":
                name = str(value.get("/BaseFont", "")).lstrip("/").split("+")[-1]
                ids = found.setdefault(name, [])
                if key not in ids:
                    ids.append(key)
            for child, item in dict.items(value):
                walk(item, child, seen)
        elif isinstance(value, list):
            for item in list.__iter__(value):
                walk(item, None, seen)

    walk(resources, None, set())
    return [identifier for name in names for identifier in found.get(name, ())]


class EditWriter:
    _objects: list[Any]
    _root_object: DictionaryObject
    _info: Any
    _file_identifiers: Any
    _encrypt_entry: Any
    _idnum_hash: dict[bytes, Any]
    root_object: Any
    pages: Any
    _add_object: Any
    _get_page_reference: Any

    def add_annotation(self, page_number: Any, annotation: Any) -> DictionaryObject:
        from ._page import PageObject

        page = self.pages[page_number] if isinstance(page_number, int) else page_number
        if not isinstance(page, PageObject):
            raise TypeError("page: invalid type")
        added = pdf_objectify(annotation)
        added[NameObject("/P")] = page.indirect_reference
        if page.annotations is None:
            page[NameObject("/Annots")] = ArrayObject()
        assert page.annotations is not None
        deferred = added.get("/Dest")
        if (
            added.get("/Subtype") == "/Link"
            and isinstance(deferred, DictionaryObject)
            and "target_page_index" in deferred
        ):
            fit = Fit(fit_type=deferred["fit"], fit_args=dict.__getitem__(deferred, "fit_args"))
            index = deferred["target_page_index"]
            # A page that exists already is referenced; a later one stays a number (pypdf #4076).
            target_page: Any = (
                self.pages[index].indirect_reference
                if 0 <= index < len(self.pages)
                else NumberObject(index)
            )
            target = Destination(NameObject("/LinkName"), target_page, fit)
            added[NameObject("/Dest")] = target.dest_array
        page.annotations.append(self._add_object(added))
        if added.get_resolved("/Subtype") == "/Popup" and "/Parent" in added:
            added["/Parent"][NameObject("/Popup")] = added.indirect_reference
        return added

    def add_uri(self, page_number: int, uri: str, rect: Any, border: Any = None) -> None:
        page = self._get_page_reference(page_number).get_object()
        if isinstance(rect, str):
            coords = [float(n) for n in rect.strip().strip("[]").split()]
            rect = RectangleObject(coords)
        elif not isinstance(rect, RectangleObject):
            rect = RectangleObject(rect)
        link = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Annot"),
                NameObject("/Subtype"): NameObject("/Link"),
                NameObject("/P"): page.indirect_reference,
                NameObject("/Rect"): rect,
                NameObject("/H"): NameObject("/I"),
                NameObject("/Border"): border_array(border, 2),
                NameObject("/A"): DictionaryObject(
                    {
                        NameObject("/S"): NameObject("/URI"),
                        NameObject("/URI"): TextStringObject(uri),
                    }
                ),
            }
        )
        reference = self._add_object(link)
        if "/Annots" in page:
            page["/Annots"].append(reference)
        else:
            page[NameObject("/Annots")] = ArrayObject([reference])

    def set_page_label(
        self,
        page_index_from: int,
        page_index_to: int,
        style: Any = None,
        prefix: str | None = None,
        start: int | None = 0,
    ) -> None:
        if style is None and prefix is None:
            raise ValueError("At least one of style and prefix must be given")
        if style is not None and style not in tuple(PageLabelStyle):
            raise ValueError(f"style must be one of: {', '.join(PageLabelStyle)}, got {style!r}")
        if page_index_from < 0:
            raise ValueError("page_index_from must be greater or equal than 0")
        if page_index_to < page_index_from:
            raise ValueError("page_index_to must be greater or equal than page_index_from")
        if page_index_to >= len(self.pages):
            raise ValueError("page_index_to exceeds number of pages")
        if start is not None and start != 0 and start < 1:
            raise ValueError("If given, start must be greater or equal than one")
        self._set_page_label(page_index_from, page_index_to, style, prefix, start)

    def _set_page_label(
        self,
        page_index_from: int,
        page_index_to: int,
        style: Any = None,
        prefix: str | None = None,
        start: int | None = 0,
    ) -> None:
        default = DictionaryObject({NameObject("/S"): NameObject("/D")})
        label = DictionaryObject()
        if style is not None:
            label[NameObject("/S")] = NameObject(style)
        if prefix is not None:
            label[NameObject("/P")] = TextStringObject(prefix)
        if start is not None and start != 0:
            label[NameObject("/St")] = NumberObject(start)
        catalog = self._root_object
        labels = catalog.get("/PageLabels", TreeObject()).get_object()
        if "/Nums" in labels:
            nums = labels["/Nums"]
        else:
            # pypdf 7.1.1: a tree of /Kids is read into one /Nums array, which replaces it.
            nums = ArrayObject()
            if "/Kids" in labels:
                _collect_page_label_nums(labels, nums)
            if not nums:
                _nums_insert(NumberObject(0), default, nums)
        first = NumberObject(page_index_from)
        _nums_insert(first, label, nums)
        _nums_clear_range(first, page_index_to, nums)
        index = nums.index(first) + 2
        following = nums[index] if index < len(nums) else None
        if following != page_index_to + 1 and page_index_to + 1 < len(self.pages):
            _nums_insert(NumberObject(page_index_to + 1), default, nums)
        labels.pop(NameObject("/Kids"), None)
        labels[NameObject("/Nums")] = nums
        catalog[NameObject("/PageLabels")] = labels

    def remove_links(self) -> None:
        for page in self.pages:
            self.remove_objects_from_page(page, ObjectDeletionFlag.ALL_ANNOTATIONS)

    def remove_annotations(self, subtypes: Any) -> None:
        for page in self.pages:
            self._remove_annots_from_page(page, subtypes)

    def _remove_annots_from_page(self, page: Any, subtypes: Iterable[str] | None) -> None:
        page = page.get_object()
        if "/Annots" not in page:
            return
        annots = page["/Annots"]
        if not isinstance(annots, ArrayObject):
            logger.warning("Annotations are not an array: %s", annots)
            return
        index = 0
        while index < len(annots):
            item = annots[index]
            target = item.get_object()
            # An entry that is no dictionary has no subtype: it goes only with all of them.
            subtype = target.get("/Subtype") if isinstance(target, DictionaryObject) else None
            if subtypes is None or (subtype is not None and subtype in subtypes):
                if isinstance(item, IndirectObject):
                    self._objects[item.idnum - 1] = NullObject()
                del annots[index]
            else:
                index += 1

    def remove_objects_from_page(
        self, page: Any, to_delete: Any, text_filters: dict[str, Any] | None = None
    ) -> None:
        from ._page import PageObject

        if isinstance(to_delete, (list, tuple)):
            for flag in to_delete:
                self.remove_objects_from_page(page, flag, text_filters)
            return
        # pypdf 7.1.0: every flag given takes effect, not the first one alone.
        for flag, subtypes in (
            (ObjectDeletionFlag.LINKS, ("/Link",)),
            (ObjectDeletionFlag.ATTACHMENTS, ATTACHMENT_ANNOTATIONS),
            (ObjectDeletionFlag.OBJECTS_3D, ("/3D",)),
            (ObjectDeletionFlag.ALL_ANNOTATIONS, None),
        ):
            if to_delete & flag:
                self._remove_annots_from_page(page, subtypes)
        if not to_delete & (ObjectDeletionFlag.TEXT | ObjectDeletionFlag.IMAGES):
            return
        operators: tuple[bytes, ...] = ()
        if to_delete & ObjectDeletionFlag.DRAWING_IMAGES:
            operators += DRAWING_OPERATORS
        if to_delete & ObjectDeletionFlag.TEXT:
            operators += TEXT_OPERATORS
        if not isinstance(page, PageObject):
            page = PageObject(self, page.indirect_reference)
        if "/Contents" not in page:
            return
        content = page.get_contents()
        images, forms = self._clean_forms(page, [], operators, to_delete, text_filters)
        self._clean_content(content, images, forms, operators, to_delete, text_filters)
        page.replace_contents(content)

    def _clean_content(
        self,
        content: Any,
        images: list[str],
        forms: list[str],
        operators: tuple[bytes, ...],
        to_delete: Any,
        text_filters: dict[str, Any] | None,
    ) -> None:
        del forms
        deleting_text = bool(to_delete & ObjectDeletionFlag.TEXT)
        fonts = (text_filters or {}).get("font_ids", []) if deleting_text else []
        font = None
        # The font is part of the graphics state, which q saves and Q restores.
        saved_fonts: list[Any] = []
        kept = []
        for operation in content.operations:
            operands, operator = operation
            if operator == b"q":
                saved_fonts.append(font)
            elif operator == b"Q":
                if saved_fonts:
                    font = saved_fonts.pop()
            elif operator == b"Tf":
                font = operands[0]
            matches = (
                (operator == b"INLINE IMAGE" and to_delete & ObjectDeletionFlag.INLINE_IMAGES)
                or operator in operators
                or (
                    operator == b"Do"
                    and to_delete & ObjectDeletionFlag.XOBJECT_IMAGES
                    and operands[0] in images
                )
            )
            # The filters narrow the text shown, and nothing else that is removed.
            removed = matches and not (
                operator in TEXT_OPERATORS and text_filters and font not in fonts
            )
            if not removed:
                kept.append(operation)
        content.operations = kept
        content.get_data()

    def _clean_forms(
        self,
        element: Any,
        stack: list[Any],
        operators: tuple[bytes, ...],
        to_delete: Any,
        text_filters: dict[str, Any] | None,
    ) -> tuple[list[str], list[str]]:
        reference = element.indirect_reference
        if any(
            item is element or (reference is not None and item.indirect_reference == reference)
            for item in stack
        ):
            return [], []
        resources = element.get("/Resources", NullObject()).get_object()
        if not isinstance(resources, DictionaryObject):
            if not is_null_or_none(resources):
                logger.warning("Resources are not a dictionary: %s", resources)
            resources = DictionaryObject()
        xobjects: Any = resources.get("/XObject", DictionaryObject()).get_object()
        if not isinstance(xobjects, DictionaryObject):
            if not is_null_or_none(xobjects):
                logger.warning("XObject resources are not a dictionary: %s", xobjects)
            xobjects = {}
        images: list[str] = []
        forms: list[str] = []
        for key, value in list(xobjects.items()):
            target = value.get_object()
            if not isinstance(target, DictionaryObject):
                continue
            replacement: Any = None
            subtype = target.get_resolved("/Subtype")
            if to_delete & ObjectDeletionFlag.XOBJECT_IMAGES and subtype == "/Image":
                replacement = NullObject()
                images.append(key)
            if subtype == "/Form":
                forms.append(key)
                replacement = self._form_content(target)
                stack.append(element)
                self._clean_forms(replacement, stack, operators, to_delete, text_filters)
            if replacement is None:
                continue
            if isinstance(value, IndirectObject):
                self._objects[value.idnum - 1] = replacement
                replacement.indirect_reference = value
            else:
                xobjects[key] = self._add_object(replacement)
        for key in images:
            del xobjects[key]
        if isinstance(element, StreamObject):
            self._clean_content(element, images, forms, operators, to_delete, text_filters)
        return images, forms

    def _form_content(self, form: Any) -> ContentStream:
        if isinstance(form, ContentStream):
            return form
        content = ContentStream(form, self)
        for key, item in dict.items(form):
            if key not in {"/Length", "/Filter", "/DecodeParms"}:
                dict.__setitem__(content, key, item)
        content.indirect_reference = form.indirect_reference
        return content

    def remove_images(self, to_delete: Any = None) -> None:
        if isinstance(to_delete, bool):
            deprecate_with_replacement(
                "Passing a boolean to remove_images", "ImageType.ALL", "8.0.0"
            )
        chosen = ImageType.ALL if to_delete is None or isinstance(to_delete, bool) else to_delete
        flags = ObjectDeletionFlag.NONE
        for name in ("XOBJECT_IMAGES", "INLINE_IMAGES", "DRAWING_IMAGES"):
            if chosen & ImageType[name]:
                flags |= ObjectDeletionFlag[name]
        for page in self.pages:
            self.remove_objects_from_page(page, flags)

    def remove_text(self, font_names: list[str] | None = None) -> None:
        for page in self.pages:
            filters = {}
            if font_names:
                filters["font_ids"] = _font_ids(page.get("/Resources"), font_names)
            self.remove_objects_from_page(page, ObjectDeletionFlag.TEXT, text_filters=filters)

    _UNSET = object()

    def compress_identical_objects(
        self,
        remove_identicals: Any = _UNSET,
        remove_orphans: Any = _UNSET,
        *,
        remove_duplicates: bool = True,
        remove_unreferenced: bool = True,
    ) -> None:
        if remove_identicals != self._UNSET:
            deprecation_with_replacement("remove_identicals", "remove_duplicates", "7.0.0")
        if remove_orphans != self._UNSET:
            deprecation_with_replacement("remove_orphans", "remove_unreferenced", "7.0.0")

        def replace_in_obj(obj: PdfObject, crossref: dict[IndirectObject, IndirectObject]) -> None:
            if isinstance(obj, DictionaryObject):
                key_val = obj.items()
            elif isinstance(obj, ArrayObject):
                key_val = enumerate(obj)  # type: ignore[assignment]
            else:
                return
            assert isinstance(obj, (DictionaryObject, ArrayObject))
            for k, v in key_val:
                if isinstance(v, IndirectObject):
                    if v in crossref:
                        obj[k] = crossref[v]
                else:
                    # The filtering on DictionaryObject and ArrayObject only
                    # will be performed within replace_in_obj.
                    replace_in_obj(v, crossref)

        self._idnum_hash = {}
        for idx, obj in enumerate(self._objects):
            if is_null_or_none(obj):
                continue
            assert obj is not None, "mypy"
            assert isinstance(obj.indirect_reference, IndirectObject)
            h = obj.hash_value()
            if remove_duplicates and h in self._idnum_hash:
                self._idnum_hash[h][1].append(obj.indirect_reference)
                self._objects[idx] = None
            else:
                self._idnum_hash[h] = (obj.indirect_reference, [])
        cnv = {v[0]: v[1] for v in self._idnum_hash.values() if len(v[1]) > 0}
        cnv_rev: dict[IndirectObject, IndirectObject] = {}
        for k, v in cnv.items():
            cnv_rev.update(zip(v, (k,) * len(v), strict=True))
        for obj in self._objects:
            if isinstance(obj, (DictionaryObject, ArrayObject)):
                replace_in_obj(obj, cnv_rev)
        if remove_unreferenced:
            reachable = self._find_reachable_objects()
            for idnum in range(1, len(self._objects) + 1):
                if idnum not in reachable:
                    self._objects[idnum - 1] = None

    def _find_reachable_objects(self) -> set[int]:
        reachable: set[int] = set()
        object_count = len(self._objects)
        objects_to_visit: list[Any] = []
        for obj in (self.root_object, self._info, self._file_identifiers, self._encrypt_entry):
            reference = getattr(obj, "indirect_reference", None)
            objects_to_visit.append(obj if reference is None else reference)
        while objects_to_visit:
            obj = objects_to_visit.pop()
            if isinstance(obj, IndirectObject):
                if (
                    obj.pdf is self
                    and obj.idnum not in reachable
                    and (0 < obj.idnum <= object_count)
                ):
                    reachable.add(obj.idnum)
                    objects_to_visit.append(self._objects[obj.idnum - 1])
            elif isinstance(obj, DictionaryObject):
                objects_to_visit.extend(obj.values())
            elif isinstance(obj, ArrayObject):
                objects_to_visit.extend(obj)
        return reachable


__all__ = ["EditWriter", "pdf_objectify"]
