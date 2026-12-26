# Follows pypdf's page merging, Copyright (c) 2006-2008, Mathieu Fenniak,
# under its BSD-style license.
"""pypdf's page transformations and page merging, over the writer's generic objects."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable
from io import BytesIO
from typing import Any

from core_pdf.impl.spec.s_08_graphics.matrix import multiply_affine

from ._configuration import get_configuration
from .errors import LimitReachedError
from .generic import (
    ArrayObject,
    ContentStream,
    DictionaryObject,
    FloatObject,
    IndirectObject,
    NameObject,
    RectangleObject,
    StreamObject,
    is_null_or_none,
)

logger = logging.getLogger(__name__)

Matrix = tuple[float, float, float, float, float, float]

BOX_VALUES = 4

RESOURCE_KINDS = (
    "/ExtGState",
    "/ColorSpace",
    "/Pattern",
    "/Shading",
    "/XObject",
    "/Font",
    "/Properties",
)


def _multiply(m: Matrix, n: Matrix) -> Matrix:
    # A plain tuple, as pypdf's Transformation.ctm is.
    a, b, c, d, e, f = multiply_affine(m, n)
    return (a, b, c, d, e, f)


class Transformation:
    """A 2D transformation matrix, stored as PDF's six numbers [a b c d e f]."""

    def __init__(self, ctm: Matrix = (1, 0, 0, 1, 0, 0)) -> None:
        self.ctm = ctm

    @property
    def matrix(self) -> tuple[tuple[float, float, int], ...]:
        a, b, c, d, e, f = self.ctm
        return ((a, b, 0), (c, d, 0), (e, f, 1))

    @staticmethod
    def compress(matrix: Any) -> Matrix:
        return (matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1], matrix[2][0], matrix[2][1])

    def _to_cm(self) -> str:
        return " ".join(f"{value:.4f}" for value in self.ctm) + " cm"

    def transform(self, m: Transformation) -> Transformation:
        return Transformation(_multiply(self.ctm, m.ctm))

    def translate(self, tx: float = 0, ty: float = 0) -> Transformation:
        a, b, c, d, e, f = self.ctm
        return Transformation((a, b, c, d, e + tx, f + ty))

    def scale(self, sx: float | None = None, sy: float | None = None) -> Transformation:
        if sx is None and sy is None:
            raise ValueError("Either sx or sy must be specified")
        x = sy if sx is None else sx
        y = sx if sy is None else sy
        assert x is not None
        assert y is not None
        return Transformation(_multiply(self.ctm, (x, 0, 0, y, 0, 0)))

    def rotate(self, rotation: float) -> Transformation:
        angle = math.radians(rotation)
        cos, sin = math.cos(angle), math.sin(angle)
        return Transformation(_multiply(self.ctm, (cos, sin, -sin, cos, 0, 0)))

    def __repr__(self) -> str:
        return f"Transformation(ctm={self.ctm})"

    def apply_on(self, pt: Any, as_object: bool = False) -> Any:
        make = FloatObject if as_object else float
        x, y = float(pt[0]), float(pt[1])
        a, b, c, d, e, f = self.ctm
        point = (make(x * a + y * c + e), make(x * b + y * d + f))
        return list(point) if isinstance(pt, list) else point


def as_matrix(ctm: Transformation | Matrix) -> Matrix:
    return ctm.ctm if isinstance(ctm, Transformation) else ctm


# A page box and the boxes it defaults to, as PageObject.cropbox and .trimbox read them.
_MERGE_BOX_KEYS = {
    "cropbox": ("/CropBox", "/MediaBox"),
    "trimbox": ("/TrimBox", "/CropBox", "/MediaBox"),
}


def _box(page: DictionaryObject, *keys: str) -> RectangleObject:
    for key in keys:
        box = page.get_inherited(key)
        if not is_null_or_none(box):
            return RectangleObject(box)
    raise ValueError("The page has no /MediaBox")


def _own_resources(page: Any) -> DictionaryObject | None:
    """The /Resources a page holds itself, not those it inherits: None without any, and
    for a value that is no dictionary, which is reported."""
    resources = page.get_resolved("/Resources")
    if is_null_or_none(resources):
        return None
    if not isinstance(resources, DictionaryObject):
        logger.warning("Page resources are not a dictionary: %s", resources)
        return None
    return resources


def _corners(box: RectangleObject) -> list[tuple[float, float]]:
    left, bottom, right, top = map(float, box)
    return [(left, bottom), (left, top), (right, top), (right, bottom)]


def _bounds(points: Iterable[tuple[float, float]]) -> RectangleObject:
    xs, ys = zip(*points, strict=True)
    return RectangleObject((min(xs), min(ys), max(xs), max(ys)))


def _transformed(box: RectangleObject, ctm: Matrix | None) -> list[tuple[float, float]]:
    corners = _corners(box)
    if ctm is None:
        return corners
    a, b, c, d, e, f = map(float, ctm)
    transformation = Transformation((a, b, c, d, e, f))
    return [transformation.apply_on(corner) for corner in corners]


def add_cm(content: ContentStream, ctm: Matrix) -> ContentStream:
    """Put the matrix in front of the content. Content not parsed yet is not parsed for
    it: the operator is written in front of its data (pypdf 7.3.0)."""
    operands = [FloatObject(value) for value in ctm]
    if content._operations or not content._data:
        content._operations.insert(0, (operands, b"cm"))
        content._data = b""
    else:
        written = BytesIO()
        for operand in operands:
            operand.write_to_stream(written)
            written.write(b" ")
        content._data = written.getvalue() + b"cm\n" + content._data
    return content


def transform_page(page: Any, ctm: Matrix, expand: bool) -> None:
    content = page.get_contents()
    if content is not None:
        add_cm(content, ctm)
        content.isolate_graphics_state()
        page.replace_contents(content)
    if expand:
        page[NameObject("/MediaBox")] = _bounds(_transformed(page.mediabox, ctm))


def transfer_rotation(page: Any) -> None:
    """Move /Rotate into the content and the page boxes, leaving the page at 0."""
    angle = -page.rotation
    page.rotation = 0
    left, bottom, right, top = map(float, page.mediabox)
    centre = (-(left + right) / 2, -(bottom + top) / 2)
    turn = Transformation().translate(*centre).rotate(angle)
    corners = [turn.apply_on((left, bottom)), turn.apply_on((right, top))]
    turn = turn.translate(-min(x for x, _ in corners), -min(y for _, y in corners))
    transform_page(page, turn.ctm, False)
    for key in ("/MediaBox", "/CropBox", "/BleedBox", "/TrimBox", "/ArtBox"):
        if key in page:
            low_x, low_y, high_x, high_y = map(float, RectangleObject(page.get_resolved(key)))
            points = [turn.apply_on((low_x, low_y)), turn.apply_on((high_x, high_y))]
            page[NameObject(key)] = _bounds(points)


def scale_page(page: Any, sx: float, sy: float) -> None:
    transform_page(page, (sx, 0, 0, sy, 0, 0), False)
    # Boxes that were left out default to the crop box, so that one is scaled last of them.
    for key, box in (
        ("/BleedBox", page.bleedbox),
        ("/TrimBox", page.trimbox),
        ("/ArtBox", page.artbox),
        ("/CropBox", page.cropbox),
        ("/MediaBox", page.mediabox),
    ):
        page[NameObject(key)] = box.scale(sx, sy)
    annotations = page.get_resolved("/Annots")
    if isinstance(annotations, ArrayObject):
        for item in annotations:
            annotation = item.get_object()
            rect = (
                annotation.get_resolved("/Rect")
                if isinstance(annotation, DictionaryObject)
                else None
            )
            if isinstance(rect, ArrayObject) and len(rect) >= 4:
                rect[:4] = [
                    FloatObject(float(rect[index]) * (sx if index % 2 == 0 else sy))
                    for index in range(4)
                ]
    if "/VP" not in page:
        return
    viewports = page.get_resolved("/VP")
    # /VP is an array, but a single dictionary is scaled as well.
    for item in viewports if isinstance(viewports, ArrayObject) else [viewports]:
        viewport = item.get_object()
        bbox = viewport.get_resolved("/BBox") if isinstance(viewport, DictionaryObject) else None
        if not isinstance(bbox, ArrayObject) or len(bbox) != BOX_VALUES:
            logger.warning("Not scaling the viewport without a valid /BBox: %s", viewport)
            continue
        viewport[NameObject("/BBox")] = RectangleObject(bbox).scale(sx, sy)


class _Merge:
    """One merge of a source page into a page held by a writer."""

    def __init__(self, page: Any, source: DictionaryObject) -> None:
        self.page = page
        self.source = source
        self.writer = page.writer
        reference = getattr(source, "indirect_reference", None)
        self.owner = getattr(reference, "pdf", None)

    def bring(self, value: Any) -> Any:
        if self.writer is None:
            return value
        return self.writer._import(value, self.owner)

    def own(self, holder: DictionaryObject, key: str, empty: Any) -> Any:
        """The value under key. A page outside a writer may only share it, so it gets a copy."""
        value = holder.get_resolved(key)
        if value is None:
            value = empty
        elif self.writer is None:
            value = type(empty)(value)
        else:
            return value
        holder[NameObject(key)] = value
        return value

    def resources(self) -> dict[str, NameObject]:
        """Copy the source's resources in, and return the names that had to change."""
        # Malformed resources read as none, and are reported: the page's, then the source's.
        if not isinstance(_own_resources(self.page), DictionaryObject):
            self.page[NameObject("/Resources")] = DictionaryObject()
        theirs = _own_resources(self.source)
        if theirs is None:
            return {}
        ours = self.own(self.page, "/Resources", DictionaryObject())
        rename: dict[str, NameObject] = {}
        for kind in RESOURCE_KINDS:
            incoming = theirs.get_resolved(kind)
            if not isinstance(incoming, DictionaryObject):
                continue
            rename.update(self._merge_kind(self.own(ours, kind, DictionaryObject()), incoming))
        self._merge_proc_set(ours, theirs)
        return rename

    def _merge_kind(
        self, ours: DictionaryObject, incoming: DictionaryObject
    ) -> dict[str, NameObject]:
        rename = {}
        for key, raw in list(dict.items(incoming)):
            # pypdf compares the page's entry with the source's as the source stores it. A
            # reference into another document equals none of this writer's, so a resource
            # the writer already copied from that document still gets a new name.
            name = key
            attempt = 0
            while name in ours and dict.__getitem__(ours, name) != raw:
                name = f"{key}-{attempt}"
                attempt += 1
            value = self.bring(raw)
            if name != key:
                rename[key] = NameObject(name)
            dict.__setitem__(ours, NameObject(name), value)
        ordered = sorted(dict.items(ours))
        ours.clear()
        for key, value in ordered:
            dict.__setitem__(ours, key, value)
        return rename

    def _merge_proc_set(self, ours: DictionaryObject, theirs: DictionaryObject) -> None:
        incoming = theirs.get_resolved("/ProcSet")
        if not isinstance(incoming, ArrayObject):
            return
        names = self.own(ours, "/ProcSet", ArrayObject())
        names.extend(item for item in list(incoming) if item not in names)
        names.sort()

    def annotations(self, ctm: Matrix | None) -> None:
        incoming = self.source.get_resolved("/Annots")
        if not isinstance(incoming, ArrayObject) or not incoming:
            return
        if self.writer is None:
            if is_null_or_none(self.page.get_resolved("/Annots")):
                self.page[NameObject("/Annots")] = ArrayObject()
            annots = self.page.get_resolved("/Annots")
            annots = self.page[NameObject("/Annots")] = ArrayObject(annots)
            annots.extend(incoming)
            return
        annots = self.page.get_resolved("/Annots")
        if not isinstance(annots, ArrayObject):
            # pypdf 7.3.0: a null /Annots is a missing one; any other value is replaced.
            if not is_null_or_none(annots):
                logger.warning("Annotations are not an array: %s", annots)
            annots = self.page[NameObject("/Annots")] = ArrayObject()
        if len(incoming) > (most := get_configuration().annotations_maximum_per_page):
            raise LimitReachedError(
                f"Maximum annotations per page exceeded: {len(incoming)} > {most}."
            )
        transformation = Transformation() if ctm is None else Transformation(ctm)
        # A copy, as merging a page into itself would otherwise never finish.
        for item in list(incoming):
            annotation = item.get_object()
            if isinstance(annotation, DictionaryObject):
                annots.append(self._annotation(annotation, transformation))

    def _detached(
        self, value: DictionaryObject, *dropped: str
    ) -> tuple[DictionaryObject, IndirectObject]:
        """A new copy that leaves out the entries tying the object to its old page, and its
        reference.

        As pypdf's clone does, the copy is numbered and recorded as the copy of its source
        before anything it refers to is brought over. A reference back to the source, from
        its own appearance, its popup or a later annotation, then leads to this copy, not
        to another one.
        """
        copy = DictionaryObject()
        reference = self.writer._add_object(copy)
        source = getattr(value, "indirect_reference", None)
        if source is not None and source.pdf is not self.writer:
            translated = self.writer._translation(source.pdf)
            translated[(source.idnum, source.generation)] = reference.idnum
        kept = DictionaryObject()
        for key, item in dict.items(value):
            if key not in dropped:
                dict.__setitem__(kept, key, item)
        for key, item in dict.items(self.bring(kept)):
            dict.__setitem__(copy, key, item)
        return copy, reference

    def _annotation(self, annotation: DictionaryObject, transformation: Transformation) -> Any:
        copy, reference = self._detached(annotation, "/P", "/StructParent", "/Parent", "/Popup")
        rect = annotation.get_resolved("/Rect")
        if isinstance(rect, ArrayObject) and len(rect) >= 4:
            # All four corners: a rotation or a shear moves the other two outside the box
            # of the first two (pypdf 7.2.0).
            points = [transformation.apply_on((rect[x], rect[y])) for x in (0, 2) for y in (1, 3)]
            copy[NameObject("/Rect")] = ArrayObject(_bounds(points))
        quads = annotation.get_resolved("/QuadPoints")
        if isinstance(quads, ArrayObject):
            moved = ArrayObject()
            for index in range(0, len(quads) - 1, 2):
                moved.extend(transformation.apply_on((quads[index], quads[index + 1]), True))
            copy[NameObject("/QuadPoints")] = moved
        self._transform_appearance(copy, transformation)
        popup = annotation.get_resolved("/Popup")
        if isinstance(popup, DictionaryObject):
            popup_copy, popup_reference = self._detached(popup, "/P", "/Parent")
            popup_copy[NameObject("/Parent")] = reference
            popup_copy[NameObject("/P")] = self.page.indirect_reference
            copy[NameObject("/Popup")] = popup_reference
        copy[NameObject("/P")] = self.page.indirect_reference
        return reference

    def _transform_appearance(
        self, annotation: DictionaryObject, transformation: Transformation
    ) -> None:
        """Compose the transformation into the /Matrix of each normal appearance stream, as
        pypdf 6.21 does (pypdf #3968): a viewer fits the /BBox into /Rect without rotating, so
        moving /Rect alone would stretch the appearance. pypdf works on a fresh copy of the
        annotation, so the streams changed here are new copies too, and the source's stay.
        """
        appearance = annotation.get_resolved("/AP")
        if not isinstance(appearance, DictionaryObject) or "/N" not in appearance:
            return
        raw_normal = appearance.raw_get("/N")
        normal = raw_normal.get_object()
        if isinstance(normal, StreamObject):
            moved: Any = self._moved_appearance(raw_normal, transformation)
        elif isinstance(normal, DictionaryObject):
            states = [value.get_object() for value in dict.values(normal)]
            if not any(isinstance(state, StreamObject) for state in states):
                # Only a stream has a /Matrix. Nothing to move, so /N stays what it is, also
                # when it leads back to the annotation itself.
                return
            moved = DictionaryObject(
                {
                    key: self._moved_appearance(value, transformation)
                    for key, value in dict.items(normal)
                }
            )
            if isinstance(raw_normal, IndirectObject):
                moved = self.writer._add_object(moved)
        else:
            return
        new_appearance = DictionaryObject(dict.items(appearance))
        new_appearance[NameObject("/N")] = moved
        raw_appearance = annotation.raw_get("/AP")
        annotation[NameObject("/AP")] = (
            self.writer._add_object(new_appearance)
            if isinstance(raw_appearance, IndirectObject)
            else new_appearance
        )

    def _moved_appearance(self, value: Any, transformation: Transformation) -> Any:
        stream = value.get_object()
        if not isinstance(stream, StreamObject):
            return value
        duplicate = self.writer._empty_copy(stream)
        for key, item in dict.items(stream):
            dict.__setitem__(duplicate, key, item)
        old = tuple(stream.get_resolved("/Matrix", (1, 0, 0, 1, 0, 0)))
        duplicate[NameObject("/Matrix")] = ArrayObject(
            FloatObject(x) for x in Transformation(old).transform(transformation).ctm
        )
        return (
            self.writer._add_object(duplicate) if isinstance(value, IndirectObject) else duplicate
        )

    def content(
        self, rename: dict[str, NameObject], transform: Callable[[Any], Any] | None
    ) -> ContentStream | None:
        contents = self.source.get_resolved("/Contents")
        if is_null_or_none(contents):
            return None
        stream = ContentStream(contents, self.writer)
        # The box Configuration.page_merge_box names, the crop box unless it is changed.
        keys = _MERGE_BOX_KEYS[get_configuration().page_merge_box]
        left, bottom, right, top = map(float, _box(self.source, *keys))
        clip = [FloatObject(value) for value in (left, bottom, right - left, top - bottom)]
        stream.operations[:0] = [(clip, b"re"), ([], b"W"), ([], b"n")]
        if transform is not None:
            stream = transform(stream)
        for operands, _operator in stream.operations:
            if isinstance(operands, list):
                for index, item in enumerate(operands):
                    if isinstance(item, NameObject):
                        operands[index] = rename.get(item, item)
        stream.isolate_graphics_state()
        return stream


def merge_resources(
    page: Any, res1: DictionaryObject, res2: DictionaryObject, resource: str, new_res1: bool
) -> tuple[DictionaryObject, dict[str, NameObject]]:
    ours = res1.get_resolved(resource)
    if new_res1:
        ours = DictionaryObject() if ours is None else DictionaryObject(ours)
    incoming = res2.get_resolved(resource)
    incoming = DictionaryObject() if incoming is None else incoming
    return ours, _Merge(page, DictionaryObject())._merge_kind(ours, incoming)


def merge_page(
    page: Any,
    other: Any,
    transform: Callable[[Any], Any] | None = None,
    ctm: Matrix | None = None,
    over: bool = True,
    expand: bool = False,
) -> None:
    source = other
    merge = _Merge(page, source)
    rename = merge.resources()
    merge.annotations(ctm)
    # Read both before replacing, as the source may be this page.
    original = page.get_contents()
    incoming = merge.content(rename, transform)
    merged = ArrayObject()
    if original is not None:
        original.isolate_graphics_state()
        merged.append(original)
    if incoming is not None:
        merged.insert(len(merged) if over else 0, incoming)
    if expand:
        corners = _corners(page.mediabox) + _transformed(_box(source, "/MediaBox"), ctm)
        page[NameObject("/MediaBox")] = _bounds(corners)
    page.replace_contents(merged)


__all__ = [
    "Transformation",
    "add_cm",
    "as_matrix",
    "merge_page",
    "merge_resources",
    "scale_page",
    "transfer_rotation",
    "transform_page",
]
