# Follows pypdf's writer, Copyright (c) 2006-2008, Mathieu Fenniak,
# under its BSD-style license.
"""The parts of PdfWriter that change what is on the pages: annotations, labels, removals."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterable, Sequence
from typing import Any, cast

from ._deprecation import deprecate_with_replacement, deprecation_with_replacement
from ._page import PageObject
from ._page_labels import _collect_page_label_nums, nums_clear_range, nums_insert, nums_next
from .constants import (
    AnnotationDictionaryAttributes,
    CatalogAttributes,
    ImageType,
    ObjectDeletionFlag,
    PageAttributes,
    PageLabelStyle,
)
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
    logger_warning,
)
from .types import BorderArrayType

logger = logging.getLogger(__name__)

# pypdf logs these from its _writer module, which this one stands for.
_SOURCE = "core_pdf_compat.pypdf._writer"
_TEXT_SHOWING_OPERATORS = (b"Tj", b"TJ", b"'", b'"')


def _pdf_objectify(obj: dict[str, Any] | str | float | list[Any]) -> PdfObject:
    if isinstance(obj, PdfObject):
        return obj
    if isinstance(obj, dict):
        to_add = DictionaryObject()
        for key, value in obj.items():
            to_add[NameObject(key)] = _pdf_objectify(value)
        return to_add
    if isinstance(obj, str):
        if obj.startswith("/"):
            return NameObject(obj)
        return TextStringObject(obj)
    if isinstance(obj, (float, int)):
        return FloatObject(obj)
    if isinstance(obj, list):
        return ArrayObject(_pdf_objectify(i) for i in obj)
    raise NotImplementedError(f"type(obj)={type(obj)!r} could not be cast to a PdfObject")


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
    get_object: Any

    def add_annotation(
        self, page_number: int | PageObject, annotation: dict[str, Any]
    ) -> DictionaryObject:
        page = page_number
        if isinstance(page, int):
            page = self.pages[page]
        elif not isinstance(page, PageObject):
            raise TypeError("page: invalid type")
        to_add = cast(DictionaryObject, _pdf_objectify(annotation))
        to_add[NameObject("/P")] = page.indirect_reference
        if page.annotations is None:
            page[NameObject("/Annots")] = ArrayObject()
        assert page.annotations is not None
        destination = to_add.get("/Dest")
        if (
            to_add.get("/Subtype") == "/Link"
            and isinstance(destination, DictionaryObject)
            and ("target_page_index" in destination)
        ):
            target_page_reference: IndirectObject | NumberObject
            target_page_index = cast(int, destination["target_page_index"])
            fit_type = cast(str, destination["fit"])
            fit_args = cast(Sequence[Any], dict(destination)["fit_args"])
            if 0 <= target_page_index < len(self.pages):
                target_page_reference = cast(
                    IndirectObject, self.pages[target_page_index].indirect_reference
                )
            else:
                target_page_reference = NumberObject(target_page_index)
            to_add[NameObject("/Dest")] = Destination(
                NameObject("/LinkName"),
                target_page_reference,
                Fit(fit_type=fit_type, fit_args=fit_args),
            ).dest_array
        page.annotations.append(self._add_object(to_add))
        if to_add.get("/Subtype") == "/Popup" and NameObject("/Parent") in to_add:
            cast(DictionaryObject, to_add["/Parent"].get_object())[NameObject("/Popup")] = (
                to_add.indirect_reference
            )
        return to_add

    def add_uri(
        self, page_number: int, uri: str, rect: RectangleObject, border: Sequence[Any] | None = None
    ) -> None:
        page_link = self._get_page_reference(page_number)
        page_ref = cast(dict[str, Any], self.get_object(page_link))
        border_arr: BorderArrayType
        if border is not None:
            border_arr = [NumberObject(n) for n in border[:3]]
            if len(border) == 4:
                dash_pattern = ArrayObject([NumberObject(n) for n in border[3]])
                border_arr.append(dash_pattern)
        else:
            border_arr = [NumberObject(2), NumberObject(2), NumberObject(2)]
        if isinstance(rect, str):
            coords = [float(n) for n in rect.strip().strip("[]").split()]
            rect = RectangleObject(coords)
        elif isinstance(rect, RectangleObject):
            pass
        else:
            rect = RectangleObject(rect)
        lnk2 = DictionaryObject()
        lnk2.update(
            {NameObject("/S"): NameObject("/URI"), NameObject("/URI"): TextStringObject(uri)}
        )
        lnk = DictionaryObject()
        lnk.update(
            {
                NameObject(AnnotationDictionaryAttributes.Type): NameObject("/Annot"),
                NameObject(AnnotationDictionaryAttributes.Subtype): NameObject("/Link"),
                NameObject(AnnotationDictionaryAttributes.P): page_link,
                NameObject(AnnotationDictionaryAttributes.Rect): rect,
                NameObject("/H"): NameObject("/I"),
                NameObject(AnnotationDictionaryAttributes.Border): ArrayObject(border_arr),
                NameObject("/A"): lnk2,
            }
        )
        lnk_ref = self._add_object(lnk)
        if PageAttributes.ANNOTS in page_ref:
            page_ref[PageAttributes.ANNOTS].append(lnk_ref)
        else:
            page_ref[NameObject(PageAttributes.ANNOTS)] = ArrayObject([lnk_ref])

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
        style: PageLabelStyle | None = None,
        prefix: str | None = None,
        start: int | None = 0,
    ) -> None:
        default_page_label = DictionaryObject()
        default_page_label[NameObject("/S")] = NameObject("/D")
        new_page_label = DictionaryObject()
        if style is not None:
            new_page_label[NameObject("/S")] = NameObject(style)
        if prefix is not None:
            new_page_label[NameObject("/P")] = TextStringObject(prefix)
        if start is not None and start != 0:
            new_page_label[NameObject("/St")] = NumberObject(start)
        page_labels_key = NameObject(CatalogAttributes.PAGE_LABELS)
        page_labels = cast(
            DictionaryObject, self._root_object.get(page_labels_key, TreeObject()).get_object()
        )
        if "/Nums" in page_labels:
            nums = cast(ArrayObject, page_labels["/Nums"])
        else:
            nums = ArrayObject()
            if "/Kids" in page_labels:
                _collect_page_label_nums(page_labels, nums)
            if not nums:
                nums_insert(NumberObject(0), default_page_label, nums)
        nums_insert(NumberObject(page_index_from), new_page_label, nums)
        nums_clear_range(NumberObject(page_index_from), page_index_to, nums)
        next_label_pos, *_ = nums_next(NumberObject(page_index_from), nums)
        if next_label_pos != page_index_to + 1 and page_index_to + 1 < len(self.pages):
            nums_insert(NumberObject(page_index_to + 1), default_page_label, nums)
        page_labels.pop(NameObject("/Kids"), None)
        page_labels[NameObject("/Nums")] = nums
        self._root_object[page_labels_key] = page_labels

    def remove_links(self) -> None:
        for page in self.pages:
            self.remove_objects_from_page(page, ObjectDeletionFlag.ALL_ANNOTATIONS)

    def remove_annotations(self, subtypes: Any) -> None:
        for page in self.pages:
            self._remove_annots_from_page(page, subtypes)

    def _remove_annots_from_page(
        self, page: IndirectObject | PageObject | DictionaryObject, subtypes: Iterable[str] | None
    ) -> None:
        page = cast(DictionaryObject, page.get_object())
        if PageAttributes.ANNOTS in page:
            annotations = page[PageAttributes.ANNOTS]
            if not isinstance(annotations, ArrayObject):
                logger_warning(
                    "Annotations are not an array: %(annotations)s",
                    source=_SOURCE,
                    annotations=annotations,
                )
                return
            i = 0
            while i < len(annotations):
                an = annotations[i]
                obj = an.get_object()
                subtype = obj.get("/Subtype") if isinstance(obj, DictionaryObject) else None
                if subtypes is None or (subtype is not None and subtype in subtypes):
                    if isinstance(an, IndirectObject):
                        self._objects[an.idnum - 1] = NullObject()
                    del annotations[i]
                else:
                    i += 1

    def remove_objects_from_page(
        self,
        page: PageObject | DictionaryObject,
        to_delete: ObjectDeletionFlag | Iterable[ObjectDeletionFlag],
        text_filters: dict[str, Any] | None = None,
    ) -> None:
        if isinstance(to_delete, (list, tuple)):
            for to_d in to_delete:
                self.remove_objects_from_page(page, to_d, text_filters)
            return
        assert isinstance(to_delete, ObjectDeletionFlag)
        if to_delete & ObjectDeletionFlag.LINKS:
            self._remove_annots_from_page(page, ("/Link",))
        if to_delete & ObjectDeletionFlag.ATTACHMENTS:
            self._remove_annots_from_page(page, ("/FileAttachment", "/Sound", "/Movie", "/Screen"))
        if to_delete & ObjectDeletionFlag.OBJECTS_3D:
            self._remove_annots_from_page(page, ("/3D",))
        if to_delete & ObjectDeletionFlag.ALL_ANNOTATIONS:
            self._remove_annots_from_page(page, None)
        if not to_delete & (ObjectDeletionFlag.TEXT | ObjectDeletionFlag.IMAGES):
            return
        jump_operators = []
        if to_delete & ObjectDeletionFlag.DRAWING_IMAGES:
            jump_operators += [
                b"w",
                b"J",
                b"j",
                b"M",
                b"d",
                b"i",
                b"W",
                b"W*",
                b"b",
                b"b*",
                b"B",
                b"B*",
                b"S",
                b"s",
                b"f",
                b"f*",
                b"F",
                b"n",
                b"m",
                b"l",
                b"c",
                b"v",
                b"y",
                b"h",
                b"re",
                b"sh",
            ]
        if to_delete & ObjectDeletionFlag.TEXT:
            jump_operators += list(_TEXT_SHOWING_OPERATORS)
        if not isinstance(page, PageObject):
            page = PageObject(self, page.indirect_reference)
        if "/Contents" in page:
            content = cast(ContentStream, page.get_contents())
            images, forms = self._remove_objects_from_page__clean_forms(
                elt=page,
                stack=[],
                jump_operators=jump_operators,
                to_delete=to_delete,
                text_filters=text_filters,
            )
            self._remove_objects_from_page__clean(
                content=content,
                images=images,
                forms=forms,
                jump_operators=jump_operators,
                to_delete=to_delete,
                text_filters=text_filters,
            )
            page.replace_contents(content)
        return

    def remove_images(self, to_delete: ImageType = ImageType.ALL) -> None:
        if isinstance(to_delete, bool):
            deprecate_with_replacement(
                "Passing a boolean to remove_images", "ImageType.ALL", "8.0.0"
            )
            to_delete = ImageType.ALL
        i = ObjectDeletionFlag.NONE
        for image in ("XOBJECT_IMAGES", "INLINE_IMAGES", "DRAWING_IMAGES"):
            if to_delete & ImageType[image]:
                i |= ObjectDeletionFlag[image]
        for page in self.pages:
            self.remove_objects_from_page(page, i)

    def remove_text(self, font_names: list[str] | None = None) -> None:
        if not font_names:
            font_names = []
        for page in self.pages:
            resource_ids_to_remove = []
            if font_names:

                def get_font_info(
                    obj: Any, font_info: dict[str, Any] | None = None, key: str | None = None
                ) -> dict[str, Any]:
                    if font_info is None:
                        font_info = {}
                    if isinstance(obj, IndirectObject):
                        obj = obj.get_object()
                    if isinstance(obj, dict):
                        if obj.get("/Type") == "/Font":
                            font_name = obj.get("/BaseFont", "")
                            normalized_font_name = font_name.lstrip("/").split("+")[-1]
                            if normalized_font_name not in font_info:
                                font_info[normalized_font_name] = {
                                    "normalized_font_name": normalized_font_name,
                                    "resource_ids": [],
                                }
                            if key not in font_info[normalized_font_name]["resource_ids"]:
                                font_info[normalized_font_name]["resource_ids"].append(key)
                        for k in obj:
                            font_info = get_font_info(obj[k], font_info, k)
                    elif isinstance(obj, (list, ArrayObject)):
                        for child_obj in obj:
                            font_info = get_font_info(child_obj, font_info)
                    return font_info

                font_info = get_font_info(page.get("/Resources"))
                for font_name in font_names:
                    if font_name in font_info:
                        resource_ids_to_remove.extend(font_info[font_name]["resource_ids"])
            text_filters = {}
            if font_names:
                text_filters["font_ids"] = resource_ids_to_remove
            self.remove_objects_from_page(page, ObjectDeletionFlag.TEXT, text_filters=text_filters)

    def _remove_objects_from_page__clean_forms(
        self,
        elt: DictionaryObject,
        stack: list[DictionaryObject],
        jump_operators: list[bytes],
        to_delete: ObjectDeletionFlag,
        text_filters: dict[str, Any] | None = None,
    ) -> tuple[list[str], list[str]]:
        if elt in stack or (
            hasattr(elt, "indirect_reference")
            and any(elt.indirect_reference == getattr(x, "indirect_reference", -1) for x in stack)
        ):
            return ([], [])
        resources = elt.get("/Resources", NullObject()).get_object()
        if not isinstance(resources, DictionaryObject):
            if not is_null_or_none(resources):
                logger_warning(
                    "Resources are not a dictionary: %(resources)s",
                    source=_SOURCE,
                    resources=resources,
                )
            resources = DictionaryObject()
        d: dict[Any, Any] = resources.get("/XObject", DictionaryObject()).get_object()
        if not isinstance(d, DictionaryObject):
            if not is_null_or_none(d):
                logger_warning(
                    "XObject resources are not a dictionary: %(x_object)s",
                    source=_SOURCE,
                    x_object=d,
                )
            d = {}
        images = []
        forms = []
        for k, v in d.items():
            o = v.get_object()
            try:
                content: Any = None
                if to_delete & ObjectDeletionFlag.XOBJECT_IMAGES and o["/Subtype"] == "/Image":
                    content = NullObject()
                    images.append(k)
                if o["/Subtype"] == "/Form":
                    forms.append(k)
                    if isinstance(o, ContentStream):
                        content = o
                    else:
                        content = ContentStream(o, self)
                        content.update(
                            {
                                k1: v1
                                for k1, v1 in o.items()
                                if k1 not in ["/Length", "/Filter", "/DecodeParms"]
                            }
                        )
                        with contextlib.suppress(AttributeError):
                            content.indirect_reference = o.indirect_reference
                    stack.append(elt)
                    self._remove_objects_from_page__clean_forms(
                        elt=content,
                        stack=stack,
                        jump_operators=jump_operators,
                        to_delete=to_delete,
                        text_filters=text_filters,
                    )
                if content is not None:
                    if isinstance(v, IndirectObject):
                        self._objects[v.idnum - 1] = content
                    else:
                        d[k] = self._add_object(content)
            except TypeError, KeyError:
                pass
        for im in images:
            del d[im]
        if isinstance(elt, StreamObject):
            if not isinstance(elt, ContentStream):
                e = ContentStream(elt, self)
                e.update(elt.items())
                elt = e
            self._remove_objects_from_page__clean(
                content=elt,
                images=images,
                forms=forms,
                jump_operators=jump_operators,
                to_delete=to_delete,
                text_filters=text_filters,
            )
        return (images, forms)

    def _remove_objects_from_page__clean(
        self,
        content: ContentStream,
        images: list[str],
        forms: list[str],  # noqa: ARG002
        jump_operators: list[bytes],
        to_delete: ObjectDeletionFlag,
        text_filters: dict[str, Any] | None = None,
    ) -> None:
        font_id: NameObject | None = None
        font_id_stack: list[NameObject | None] = []
        font_ids_to_delete = []
        if text_filters and to_delete & ObjectDeletionFlag.TEXT:
            font_ids_to_delete = text_filters.get("font_ids", [])
        i = 0
        while i < len(content.operations):
            operands, operator = content.operations[i]
            if operator == b"q":
                font_id_stack.append(font_id)
            elif operator == b"Q":
                if font_id_stack:
                    font_id = font_id_stack.pop()
            elif operator == b"Tf":
                font_id = operands[0]
            if (
                operator == b"INLINE IMAGE"
                and to_delete & ObjectDeletionFlag.INLINE_IMAGES
                or operator in jump_operators
                or (
                    operator == b"Do"
                    and to_delete & ObjectDeletionFlag.XOBJECT_IMAGES
                    and (operands[0] in images)
                )
            ):
                if (
                    operator in _TEXT_SHOWING_OPERATORS
                    and text_filters
                    and (font_id not in font_ids_to_delete)
                ):
                    i += 1
                else:
                    del content.operations[i]
            else:
                i += 1
        content.get_data()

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


__all__ = ["EditWriter", "_pdf_objectify"]
