# Ported from pypdf 7.4.2, Copyright (c) 2006, Mathieu Fenniak, under its BSD-style license.
"""pypdf's page class and Transformation.

The page's boxes, transformations, content replacement and merging are pypdf's own functions
and methods, statement for statement, so a changed page holds the objects pypdf's holds. Its
text and images are read by core-pdf.
"""

from __future__ import annotations

import contextlib
import logging
import math
from collections.abc import Callable, Iterable
from copy import copy, deepcopy, replace
from importlib.util import find_spec
from io import BytesIO
from typing import Any, NoReturn, Self, cast, overload

from core_pdf.impl.spec.exceptions import PdfParseError as CorePdfParseError

from ._configuration import get_configuration
from ._deprecation import deprecation, deprecation_no_replacement, deprecation_with_replacement
from ._doc_common import _VirtualList
from ._images import ImageFile, VirtualListImages, content_stream_images, image_ids, page_image
from ._read_trace import Reads, read_contents, read_resources
from ._text import (
    ALL_ORIENTATIONS,
    TextOptions,
    counting_visitors,
    extract_form_text,
    extract_layout_text,
    extract_legacy_text,
    irregular_contents,
    irregular_dictionaries_reported,
    resuming_visitors,
)
from .actions import Action
from .constants import AnnotationDictionaryAttributes, PageAttributes, Resources
from .errors import LimitReachedError, PageSizeNotDefinedError
from .generic import (
    ArrayObject,
    ContentStream,
    DictionaryObject,
    EncodedStreamObject,
    FloatObject,
    IndirectObject,
    NameObject,
    NullObject,
    NumberObject,
    PdfObject,
    RectangleObject,
    StreamObject,
    is_null_or_none,
    logger_warning,
    to_core,
)

# PdfWriter holds pages, so its module imports this one.
lazy from ._writer import PdfWriter

logger = logging.getLogger(__name__)

# pypdf logs these from its _page module, which this one stands for.
_SOURCE = __name__

# Read by pypdf's legacy configuration handling: a changed value overrides
# Configuration.page_merge_box, with a deprecation warning.
MERGE_CROP_BOX = "cropbox"

# pypdf's flag: without Pillow, the error is raised only when images are used.
try:
    pil_not_imported = find_spec("PIL") is None
except ValueError:  # A module set to None in sys.modules, as tests do to hide Pillow.
    pil_not_imported = True

CompressedTransformationMatrix = tuple[float, float, float, float, float, float]
TransformationMatrixType = tuple[
    tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]
]
PdfCommonDocProtocol = Any


def matrix_multiply(
    a: TransformationMatrixType, b: TransformationMatrixType
) -> TransformationMatrixType:
    return tuple(  # type: ignore[return-value]  # ty: ignore[invalid-return-type]
        tuple(
            sum((float(i) * float(j) for i, j in zip(row, col, strict=True)))
            for col in zip(*b, strict=True)
        )
        for row in a
    )


def _get_page_resources(obj: Any, inherit: bool = True) -> DictionaryObject:
    if inherit:
        resources = obj.get_inherited(key=PageAttributes.RESOURCES, default=DictionaryObject())
    else:
        resources = obj.get(PageAttributes.RESOURCES)
    if is_null_or_none(resources):
        return DictionaryObject()
    resources = resources.get_object()
    if not isinstance(resources, DictionaryObject):
        logger_warning(
            "Page resources are not a dictionary: %(resources)s",
            source=_SOURCE,
            resources=resources,
        )
        return DictionaryObject()
    return resources


def _get_rectangle(self: Any, name: str, defaults: Iterable[str]) -> RectangleObject:
    retval: PdfObject = self.get(name, NullObject()).get_object()
    if isinstance(retval, RectangleObject):
        return retval
    if is_null_or_none(retval):
        for d in defaults:
            retval = self.get(d, NullObject()).get_object()
            if not is_null_or_none(retval):
                break
    if not isinstance(retval, ArrayObject):
        raise TypeError(f"Expected an array of four values for {name}, got {retval}")
    if (length := len(retval)) != 4:
        if length > 4:
            logger_warning(
                "Expected four values, got %(length)d: %(retval)s",
                source=_SOURCE,
                length=length,
                retval=retval,
            )
            retval = RectangleObject(tuple(retval[:4]))
        else:
            raise ValueError(f"Expected four values for {name}, got {length}: {retval}")
    else:
        retval = RectangleObject(retval)
    _set_rectangle(self, name, retval)
    return retval


def _set_rectangle(self: Any, name: str, value: RectangleObject | float) -> None:
    if isinstance(value, (list, tuple)) and len(value) < 4:
        raise ValueError(f"Expected four values for {name}, got {len(value)}: {value}")
    self[NameObject(name)] = value


def _delete_rectangle(self: Any, name: str) -> None:
    del self[name]


def _create_rectangle_accessor(name: str, fallback: Iterable[str]) -> property:
    return property(
        lambda self: _get_rectangle(self, name, fallback),
        lambda self, value: _set_rectangle(self, name, value),
        lambda self: _delete_rectangle(self, name),
    )


class Transformation:
    def __init__(self, ctm: CompressedTransformationMatrix = (1, 0, 0, 1, 0, 0)) -> None:
        self.ctm = ctm

    @property
    def matrix(self) -> TransformationMatrixType:
        return (
            (self.ctm[0], self.ctm[1], 0),
            (self.ctm[2], self.ctm[3], 0),
            (self.ctm[4], self.ctm[5], 1),
        )

    @staticmethod
    def compress(matrix: TransformationMatrixType) -> CompressedTransformationMatrix:
        return (matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1], matrix[2][0], matrix[2][1])

    def _to_cm(self) -> str:
        return (
            f"{self.ctm[0]:.4f} {self.ctm[1]:.4f} {self.ctm[2]:.4f} "
            f"{self.ctm[3]:.4f} {self.ctm[4]:.4f} {self.ctm[5]:.4f} cm"
        )

    def transform(self, m: Transformation) -> Transformation:
        ctm = Transformation.compress(matrix_multiply(self.matrix, m.matrix))
        return Transformation(ctm)

    def translate(self, tx: float = 0, ty: float = 0) -> Transformation:
        m = self.ctm
        return Transformation(ctm=(m[0], m[1], m[2], m[3], m[4] + tx, m[5] + ty))

    def scale(self, sx: float | None = None, sy: float | None = None) -> Transformation:
        if sx is None and sy is None:
            raise ValueError("Either sx or sy must be specified")
        if sx is None:
            sx = sy
        if sy is None:
            sy = sx
        assert sx is not None
        assert sy is not None
        op: TransformationMatrixType = ((sx, 0, 0), (0, sy, 0), (0, 0, 1))
        ctm = Transformation.compress(matrix_multiply(self.matrix, op))
        return Transformation(ctm)

    def rotate(self, rotation: float) -> Transformation:
        rotation = math.radians(rotation)
        op: TransformationMatrixType = (
            (math.cos(rotation), math.sin(rotation), 0),
            (-math.sin(rotation), math.cos(rotation), 0),
            (0, 0, 1),
        )
        ctm = Transformation.compress(matrix_multiply(self.matrix, op))
        return Transformation(ctm)

    def __repr__(self) -> str:
        return f"Transformation(ctm={self.ctm})"

    @overload
    def apply_on(self, pt: list[float], as_object: bool = False) -> list[float]: ...

    @overload
    def apply_on(self, pt: tuple[float, float], as_object: bool = False) -> tuple[float, float]: ...

    def apply_on(
        self, pt: tuple[float, float] | list[float], as_object: bool = False
    ) -> tuple[float, float] | list[float]:
        typ = FloatObject if as_object else float
        pt1 = (
            typ(float(pt[0]) * self.ctm[0] + float(pt[1]) * self.ctm[2] + self.ctm[4]),
            typ(float(pt[0]) * self.ctm[1] + float(pt[1]) * self.ctm[3] + self.ctm[5]),
        )
        return list(pt1) if isinstance(pt, list) else pt1


def transform_annotation_appearance(
    annotation_obj: DictionaryObject, transformation: Transformation
) -> None:
    if "/AP" not in annotation_obj:
        return
    ap = cast(DictionaryObject, annotation_obj["/AP"])
    if "/N" not in ap:
        return
    normal_ap = ap["/N"]
    state_aps = (
        normal_ap.values()
        if isinstance(normal_ap, DictionaryObject) and (not isinstance(normal_ap, StreamObject))
        else [normal_ap]
    )
    for state_ap in state_aps:
        state_obj = state_ap.get_object()
        if not isinstance(state_obj, StreamObject):
            continue
        old_matrix = tuple(state_obj.get("/Matrix", (1, 0, 0, 1, 0, 0)))
        state_obj[NameObject("/Matrix")] = ArrayObject(
            FloatObject(x) for x in Transformation(old_matrix).transform(transformation).ctm
        )


def _get_font_resources(resources: Any) -> DictionaryObject:
    fonts = resources.get(Resources.FONT)
    if is_null_or_none(fonts):
        return DictionaryObject()
    fonts = fonts.get_object()
    if not isinstance(fonts, DictionaryObject):
        logger_warning(
            "Font resources are not a dictionary: %(fonts)s", source=_SOURCE, fonts=fonts
        )
        return DictionaryObject()
    return fonts


def _positional_text_arguments(
    args: tuple[Any, ...], orientations: int | tuple[int, ...], space_width: float | None
) -> tuple[tuple[int, ...], float | None]:
    # pypdf once took a leading string argument, and still accepts the old order.
    offset = None
    if args:
        if isinstance(args[0], str):
            offset = 2
        elif isinstance(args[0], (tuple, int)):
            offset = 0
        else:
            raise TypeError(f"Invalid positional parameter {args[0]}")
    if offset is not None:
        if len(args) > offset:
            if not isinstance(args[offset], (tuple, int)):
                raise TypeError(f"Invalid positional parameter {args[offset]}")
            orientations = args[offset]
        if len(args) > offset + 1:
            if not isinstance(args[offset + 1], (float, int)):
                raise TypeError(f"Invalid positional parameter {args[offset + 1]}")
            space_width = args[offset + 1]
    return ((orientations,) if isinstance(orientations, int) else orientations), space_width


class PageObject(DictionaryObject):
    """A page as a dictionary, like pypdf's. It may be held by a writer or stand alone."""

    original_page: PageObject  # very local use in writer when appending

    def __init__(self, pdf: Any = None, indirect_reference: IndirectObject | None = None) -> None:
        DictionaryObject.__init__(self)
        self.pdf = pdf
        self._content_stream_images: dict[str, ImageFile | None] | None = None
        self.indirect_reference = indirect_reference
        if not is_null_or_none(indirect_reference):
            assert indirect_reference is not None, "mypy"
            self.update(cast(DictionaryObject, indirect_reference.get_object()))
        # The facade's own: the entries the page's text was last read with.
        self._source_content: tuple[Any, ...] | None = None

    def hash_bin(self) -> int:
        return hash((DictionaryObject, tuple(((k, v.hash_bin()) for k, v in self.items()))))

    def hash_value_data(self) -> bytes:
        data = super().hash_value_data()
        data += f"{id(self)}".encode()
        return data

    @property
    def user_unit(self) -> float:
        return cast(float, self.get(PageAttributes.USER_UNIT, 1))

    @staticmethod
    def create_blank_page(pdf: Any = None, width: Any = None, height: Any = None) -> PageObject:
        page = PageObject(pdf)
        page.__setitem__(NameObject(PageAttributes.TYPE), NameObject("/Page"))
        page.__setitem__(NameObject(PageAttributes.PARENT), NullObject())
        page.__setitem__(NameObject(PageAttributes.RESOURCES), DictionaryObject())
        if width is None or height is None:
            if pdf is not None and len(pdf.pages) > 0:
                lastpage = pdf.pages[len(pdf.pages) - 1]
                width = lastpage.mediabox.width
                height = lastpage.mediabox.height
            else:
                raise PageSizeNotDefinedError
        page.__setitem__(
            NameObject(PageAttributes.MEDIABOX), RectangleObject((0, 0, width, height))
        )
        return page

    mediabox = _create_rectangle_accessor(PageAttributes.MEDIABOX, ())
    cropbox = _create_rectangle_accessor("/CropBox", (PageAttributes.MEDIABOX,))
    bleedbox = _create_rectangle_accessor("/BleedBox", ("/CropBox", PageAttributes.MEDIABOX))
    trimbox = _create_rectangle_accessor("/TrimBox", ("/CropBox", PageAttributes.MEDIABOX))
    artbox = _create_rectangle_accessor("/ArtBox", ("/CropBox", PageAttributes.MEDIABOX))

    @property
    def rotation(self) -> int:
        rotate_obj = self.get(PageAttributes.ROTATE, 0)
        if is_null_or_none(rotate_obj):
            return 0
        return rotate_obj if isinstance(rotate_obj, int) else rotate_obj.get_object()

    @rotation.setter
    def rotation(self, r: float) -> None:
        self[NameObject(PageAttributes.ROTATE)] = NumberObject((int(r) + 45) // 90 * 90 % 360)

    @property
    def page_number(self) -> int | None:
        if self.indirect_reference is None:
            return None
        page_number: int | None = self.indirect_reference.pdf._get_page_number_by_indirect(
            self.indirect_reference
        )
        return page_number

    @property
    def _document(self) -> Any:
        """The reader or writer whose object the page is, or the one it was made for."""
        reference = self.indirect_reference
        return self.pdf if reference is None else reference.pdf

    @property
    def writer(self) -> PdfWriter | None:
        pdf = self._document
        return pdf if isinstance(pdf, PdfWriter) else None

    @property
    def annotations(self) -> ArrayObject | None:
        if "/Annots" not in self:
            return None
        annotations = self["/Annots"].get_object()
        if not isinstance(annotations, ArrayObject):
            logger_warning(
                "Annotations are not an array: %(annotations)s",
                source=_SOURCE,
                annotations=annotations,
            )
            return None
        return annotations

    @annotations.setter
    def annotations(self, value: ArrayObject | None) -> None:
        if value is None:
            if "/Annots" not in self:
                return
            del self[NameObject("/Annots")]
        else:
            self[NameObject("/Annots")] = value

    def _parse_images_from_content_stream(self) -> dict[str, ImageFile | None]:
        return content_stream_images(self)

    def _get_ids_image(
        self, obj: Any = None, ancest: list[str] | None = None, call_stack: list[Any] | None = None
    ) -> list[Any]:
        return image_ids(self, obj, ancest, call_stack)

    def _get_image(self, id: Any, obj: Any = None) -> ImageFile:  # noqa: A002
        return page_image(self, id, obj)

    @property
    def images(self) -> VirtualListImages:
        return VirtualListImages(self._get_ids_image, self._get_image)

    @property
    def inline_images(self) -> NoReturn:
        deprecation_with_replacement("PageObject.inline_images", "PageObject.images", "7.0.0")

    @inline_images.setter
    def inline_images(self, value: dict[str, ImageFile] | None) -> NoReturn:  # noqa: ARG002
        deprecation_no_replacement("PageObject.inline_images", "7.0.0")

    def _content_keys(self) -> tuple[Any, ...]:
        return tuple(self.get(key) for key in ("/Contents", "/Resources", "/Rotate"))

    def extract_text(
        self,
        *args: Any,
        orientations: int | tuple[int, ...] = ALL_ORIENTATIONS,
        space_width: float | None = None,
        visitor_operand_before: Any = None,
        visitor_operand_after: Any = None,
        visitor_text: Any = None,
        extraction_mode: str = "plain",
        **kwargs: Any,
    ) -> str:
        if extraction_mode not in {"plain", "layout"}:
            raise ValueError(f"Invalid text extraction mode '{extraction_mode}'")
        orientations, space_width = _positional_text_arguments(args, orientations, space_width)
        if extraction_mode == "layout":
            visitors = {
                "visitor_operand_before": visitor_operand_before,
                "visitor_operand_after": visitor_operand_after,
                "visitor_text": visitor_text,
            }
            for name, visitor in visitors.items():
                if visitor:
                    logger.warning("Argument %s is ignored in layout mode", name)
        resources = _get_page_resources(self)
        if extraction_mode != "layout" and not resources:
            # pypdf reads no text, and no damage, from a page without resources.
            return ""
        # core-pdf reads the fonts and the content from its own objects. The reader is asked
        # for each object pypdf reads, where pypdf reads it, so that it has read and holds
        # what pypdf's reader has, and fails where pypdf's fails.
        _get_font_resources(resources)
        reads = Reads(resources, self._fonts_read())
        if extraction_mode == "layout":
            contents = self.get_resolved("/Contents")
            if not isinstance(contents, (ArrayObject, StreamObject)):
                return ""  # No content can be extracted (certainly an empty page).
            read_contents(contents)
        elif "/Contents" in self:
            try:
                read_contents(self["/Contents"])
            except AttributeError:
                return ""  # As pypdf: no content can be extracted.
        fonts = resources.get_resolved("/Font")
        if is_null_or_none(self.get_resolved("/Contents")) and not fonts:
            return ""  # Without contents, only reading a font can still fail.
        options = TextOptions(
            orientations,
            visitor_operand_before,
            visitor_operand_after,
            visitor_text,
            # pypdf's layout mode does not take it.
            space_width=None if extraction_mode == "layout" else space_width,
        )
        layout = (
            {
                "space_vertically": kwargs.get("layout_mode_space_vertically", True),
                "scale_weight": kwargs.get("layout_mode_scale_weight", 1.25),
                "strip_rotated": kwargs.get("layout_mode_strip_rotated", True),
                "font_height_weight": kwargs.get("layout_mode_font_height_weight", 1),
                "debug_path": kwargs.get("layout_mode_debug_path"),
            }
            if extraction_mode == "layout"
            else None
        )
        damaged = self._damaged_source()
        try:
            pdf, source = self._text_source()
        except CorePdfParseError, AttributeError, TypeError, ValueError:
            pdf, source = None, None  # Core cannot walk the page tree pypdf's reader walks.
        if source is not None:
            # A visitor has had the page's first calls by the time core fails, and reading
            # the page again must not give it them twice.
            attempt, made = counting_visitors(options) if options.has_visitor else (options, {})
            try:
                return self._extract_text_from(pdf, source, attempt, layout, damaged, reads)
            except CorePdfParseError:
                if made:
                    options = resuming_visitors(options, made)
        # Core cannot parse an object pypdf's reader reads: the text comes from the objects
        # as the facade reads them.
        return self._extract_text_from(*self._text_source(True), options, layout, True, reads)

    def _fonts_read(self) -> dict[int, object]:
        """The fonts whose parts this page's reader was asked for already."""
        caches = getattr(self._document, "text_caches", None)
        return {} if caches is None else caches.fonts_to_read(self._document)

    def _extract_text_from(
        self,
        pdf: Any,
        source: Any,
        options: TextOptions,
        layout: dict[str, Any] | None,
        damaged: bool,
        reads: Reads,
    ) -> str:
        with irregular_dictionaries_reported(pdf):
            # The bytes pypdf's ContentStream reads: an array's streams joined by newlines.
            contents = (
                self.get_contents() if damaged or irregular_contents(self, pdf, source) else None
            )
            data = None if contents is None else contents.get_data()
            if layout is not None:
                return extract_layout_text(source, pdf.text_caches, data, pdf, reads, **layout)
            options = replace(options, reader=pdf)
            return extract_legacy_text(source, pdf.text_caches, options, data, reads)

    def _damaged_source(self) -> bool:
        """Whether the page comes from a file core recovered differently from pypdf's reader.

        Its content streams are then read as pypdf's reader reads them.
        """
        from . import PdfReader

        pdf = self._document
        return isinstance(pdf, PdfReader) and pdf._core_xref_differs

    def _text_source(self, serialized: bool = False) -> tuple[Any, Any]:
        """The reader and core-pdf page to extract from."""
        # A changed page has no copy in a file, so it goes through a serialized document, as
        # does one whose objects core reads otherwise than pypdf's reader.
        from . import PdfReader

        pdf = self._document
        source = pdf._core_page(self) if isinstance(pdf, PdfReader) and not serialized else None
        if source is not None:
            return pdf, source
        writer = self.writer
        if writer is None:
            writer = PdfWriter()
            page = self
            if page.get("/Type") != "/Page":
                # pypdf extracts from a page dictionary without /Type; the copy needs one.
                page = copy(self)
                page[NameObject("/Type")] = NameObject("/Page")
            writer.add_page(page)
            number = 0
        else:
            number = cast(int, self.page_number)
        reader = PdfReader(BytesIO(writer._core_document()))
        return reader, reader._core_page(reader.pages[number])

    def extract_xform_text(
        self,
        xform: Any,
        orientations: tuple[int, ...] = ALL_ORIENTATIONS,
        space_width: float | None = None,
        visitor_operand_before: Any = None,
        visitor_operand_after: Any = None,
        visitor_text: Any = None,
    ) -> str:
        pdf, source = self._text_source()
        options = TextOptions(
            orientations,
            visitor_operand_before,
            visitor_operand_after,
            visitor_text,
            pdf,
            space_width=space_width,
        )
        # As pypdf's _extract_text on a form: its resources, its fonts, then its content.
        resources = read_resources(xform)
        reads = None
        if resources:
            reads = Reads(resources, self._fonts_read())
            read_contents(xform)
        return extract_form_text(source, to_core(xform), pdf.text_caches, options, reads)

    def add_action(self, trigger: Any, action: Any) -> None:
        return Action._create_new(self, trigger, action)

    def delete_action(self, trigger: Any) -> None:
        return Action._delete(self, trigger)

    def transfer_rotation_to_content(self) -> None:
        r = -self.rotation
        self.rotation = 0
        mb = RectangleObject(self.mediabox)
        trsf = (
            Transformation()
            .translate(-float(mb.left + mb.width / 2), -float(mb.bottom + mb.height / 2))
            .rotate(r)
        )
        pt1 = trsf.apply_on(mb.lower_left)
        pt2 = trsf.apply_on(mb.upper_right)
        trsf = trsf.translate(-min(pt1[0], pt2[0]), -min(pt1[1], pt2[1]))
        self.add_transformation(trsf, False)
        for b in ["/MediaBox", "/CropBox", "/BleedBox", "/TrimBox", "/ArtBox"]:
            if b in self:
                rr = RectangleObject(self[b])
                pt1 = trsf.apply_on(rr.lower_left)
                pt2 = trsf.apply_on(rr.upper_right)
                self[NameObject(b)] = RectangleObject(
                    (
                        min(pt1[0], pt2[0]),
                        min(pt1[1], pt2[1]),
                        max(pt1[0], pt2[0]),
                        max(pt1[1], pt2[1]),
                    )
                )

    def rotate(self, angle: int) -> Self:
        if angle % 90 != 0:
            raise ValueError("Rotation angle must be a multiple of 90")
        self[NameObject(PageAttributes.ROTATE)] = NumberObject(self.rotation + angle)
        return self

    def _merge_resources(
        self,
        original_resources: DictionaryObject,
        page2_resources: DictionaryObject,
        resource_type: Any,
        copy_original: bool = True,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            assert isinstance(self.indirect_reference, IndirectObject)
            pdf = self.indirect_reference.pdf
            is_pdf_writer = hasattr(pdf, "_add_object")
        except AssertionError, AttributeError:
            pdf = None
            is_pdf_writer = False

        def compute_unique_key(base_key: str) -> tuple[str, bool]:
            value = page2_type_resources.raw_get(base_key)
            computed_key = base_key
            idx = 0
            while computed_key in merged_type_resources:
                if merged_type_resources.raw_get(computed_key) == value:
                    return (computed_key, True)
                computed_key = f"{base_key}-{idx}"
                idx += 1
            return (computed_key, False)

        if copy_original:
            merged_type_resources = DictionaryObject()
            merged_type_resources.update(
                original_resources.get(resource_type, DictionaryObject()).get_object()
            )
        else:
            merged_type_resources = cast(DictionaryObject, original_resources[resource_type])
        page2_type_resources = cast(
            DictionaryObject, page2_resources.get(resource_type, DictionaryObject()).get_object()
        )
        rename_mapping = {}
        for key in page2_type_resources:
            unique_key, same_value = compute_unique_key(key)
            new_name = NameObject(unique_key)
            if key != unique_key:
                rename_mapping[key] = new_name
            if not same_value:
                if is_pdf_writer:
                    merged_type_resources[new_name] = page2_type_resources.raw_get(key).clone(pdf)
                    with contextlib.suppress(AttributeError):
                        merged_type_resources[new_name] = merged_type_resources[
                            new_name
                        ].indirect_reference
                else:
                    merged_type_resources[new_name] = page2_type_resources.raw_get(key)
            lst = sorted(merged_type_resources.items())
            merged_type_resources.clear()
            for el in lst:
                merged_type_resources[el[0]] = el[1]
        return (merged_type_resources, rename_mapping)

    @staticmethod
    def _content_stream_rename(
        stream: ContentStream, rename: dict[Any, Any], pdf: PdfCommonDocProtocol | None
    ) -> ContentStream:
        if not rename:
            return stream
        stream = ContentStream(stream, pdf)
        for operands, _operator in stream.operations:
            if isinstance(operands, list):
                for i, op in enumerate(operands):
                    if isinstance(op, NameObject):
                        operands[i] = rename.get(op, op)
            elif isinstance(operands, dict):
                for i, op in operands.items():
                    if isinstance(op, NameObject):
                        operands[i] = rename.get(op, op)
            else:
                raise AssertionError(f"Type of operands is {type(operands)}")
        return stream

    @staticmethod
    def _add_transformation_matrix(
        contents: Any, pdf: PdfCommonDocProtocol | None, ctm: CompressedTransformationMatrix
    ) -> ContentStream:
        content_stream = (
            contents if isinstance(contents, ContentStream) else ContentStream(contents, pdf)
        )
        operands = [FloatObject(x) for x in ctm]
        if content_stream._operations or not content_stream._data:
            content_stream._operations.insert(0, (operands, b"cm"))
            content_stream._data = b""
        else:
            operation = BytesIO()
            for operand in operands:
                operand.write_to_stream(operation)
                operation.write(b" ")
            content_stream._data = operation.getvalue() + b"cm\n" + content_stream._data
        return content_stream

    def _get_contents_as_bytes(self) -> bytes | None:
        if PageAttributes.CONTENTS in self:
            obj = self[PageAttributes.CONTENTS].get_object()
            if isinstance(obj, list):
                return b"".join(x.get_object().get_data() for x in obj)
            return cast(EncodedStreamObject, obj).get_data()
        return None

    def get_contents(self) -> ContentStream | None:
        if PageAttributes.CONTENTS in self:
            try:
                pdf = cast(IndirectObject, self.indirect_reference).pdf
            except AttributeError:
                pdf = None
            obj = self[PageAttributes.CONTENTS]
            if is_null_or_none(obj):
                return None
            resolved_object = obj.get_object()
            if not isinstance(resolved_object, (ArrayObject, StreamObject)):
                logger_warning(
                    "Page contents are not a stream or an array: %(contents)s",
                    source=_SOURCE,
                    contents=resolved_object,
                )
                return None
            return ContentStream(resolved_object, pdf)
        return None

    def replace_contents(
        self, content: ContentStream | EncodedStreamObject | ArrayObject | None
    ) -> None:
        if not hasattr(self, "indirect_reference") or self.indirect_reference is None:
            self[NameObject(PageAttributes.CONTENTS)] = content
            return
        if not isinstance(self.indirect_reference.pdf, PdfWriter):
            deprecation(
                "Calling `PageObject.replace_contents()` for pages not assigned to a writer is "
                "deprecated and has been removed in pypdf 7.0.0. Attach the page to the writer "
                "first or use `PdfWriter(clone_from=...)` directly. The existing approach has "
                "proved being unreliable."
            )
        writer = self.indirect_reference.pdf
        old_contents = self.get(PageAttributes.CONTENTS, None)
        if old_contents is not None:
            old_contents = old_contents.get_object()
        if isinstance(old_contents, ArrayObject):
            for reference in old_contents:
                if not isinstance(reference, IndirectObject):
                    continue
                writer._replace_object(indirect_reference=reference, obj=NullObject())
        if isinstance(content, ArrayObject):
            content = ArrayObject(writer._add_object(obj) for obj in content)
        if is_null_or_none(content):
            if PageAttributes.CONTENTS not in self:
                return
            contents_reference = self[PageAttributes.CONTENTS].indirect_reference
            assert contents_reference is not None, "mypy"
            writer._replace_object(indirect_reference=contents_reference, obj=NullObject())
            del self[PageAttributes.CONTENTS]
        elif not hasattr(self.get(PageAttributes.CONTENTS, None), "indirect_reference"):
            assert content is not None, "mypy"
            self[NameObject(PageAttributes.CONTENTS)] = writer._add_object(content)
        else:
            assert content is not None, "mypy"
            content.indirect_reference = self[PageAttributes.CONTENTS].indirect_reference
            assert content.indirect_reference is not None, "mypy"
            writer._replace_object(indirect_reference=content.indirect_reference, obj=content)
        self._content_stream_images = None

    def merge_page(self, page2: PageObject, expand: bool = False, over: bool = True) -> None:
        self._merge_page(page2, over=over, expand=expand)

    def _merge_page(
        self,
        page2: PageObject,
        page2_transformation: Callable[[Any], ContentStream] | None = None,
        ctm: CompressedTransformationMatrix | None = None,
        over: bool = True,
        expand: bool = False,
    ) -> None:
        try:
            assert isinstance(self.indirect_reference, IndirectObject)
            if hasattr(self.indirect_reference.pdf, "_add_object"):
                return self._merge_page_writer(page2, page2_transformation, ctm, over, expand)
        except AssertionError, AttributeError:
            pass
        new_resources = DictionaryObject()
        rename: dict[str, Any] = {}
        original_resources = cast(
            DictionaryObject, self.get(PageAttributes.RESOURCES, DictionaryObject()).get_object()
        )
        page2_resources = cast(
            DictionaryObject, page2.get(PageAttributes.RESOURCES, DictionaryObject()).get_object()
        )
        new_annotations = ArrayObject()
        for page in (self, page2):
            if PageAttributes.ANNOTS in page:
                annotations = page[PageAttributes.ANNOTS]
                if isinstance(annotations, ArrayObject):
                    new_annotations.extend(annotations)
        self[NameObject(PageAttributes.ANNOTS)] = new_annotations
        for resource_type in (
            Resources.EXT_G_STATE,
            Resources.COLOR_SPACE,
            Resources.PATTERN,
            Resources.SHADING,
            Resources.XOBJECT,
            Resources.FONT,
            Resources.PROPERTIES,
        ):
            merged_type_resources, rename_mapping = self._merge_resources(
                original_resources, page2_resources, resource_type
            )
            if merged_type_resources:
                new_resources[NameObject(resource_type)] = merged_type_resources
                rename.update(rename_mapping)
        new_resources[NameObject(Resources.PROC_SET)] = ArrayObject(
            sorted(
                set(original_resources.get(Resources.PROC_SET, ArrayObject()).get_object()).union(
                    set(page2_resources.get(Resources.PROC_SET, ArrayObject()).get_object())
                )
            )
        )
        new_content_array = ArrayObject()
        original_content = self.get_contents()
        if original_content is not None:
            original_content.isolate_graphics_state()
            new_content_array.append(original_content)
        page2_content = page2.get_contents()
        if page2_content is not None:
            configuration = get_configuration()
            rect = getattr(page2, configuration.page_merge_box)
            page2_content.operations.insert(
                0, (map(FloatObject, [rect.left, rect.bottom, rect.width, rect.height]), b"re")
            )
            page2_content.operations.insert(1, ([], b"W"))
            page2_content.operations.insert(2, ([], b"n"))
            if page2_transformation is not None:
                page2_content = page2_transformation(page2_content)
            page2_content = PageObject._content_stream_rename(page2_content, rename, self.pdf)
            page2_content.isolate_graphics_state()
            if over:
                new_content_array.append(page2_content)
            else:
                new_content_array.insert(0, page2_content)
        if expand:
            self._expand_mediabox(page2, ctm)
        self.replace_contents(ContentStream(new_content_array, self.pdf))
        self[NameObject(PageAttributes.RESOURCES)] = new_resources
        return None

    def _merge_page_writer(
        self,
        page2: PageObject,
        page2_transformation: Callable[[Any], ContentStream] | None = None,
        ctm: CompressedTransformationMatrix | None = None,
        over: bool = True,
        expand: bool = False,
    ) -> None:
        assert isinstance(self.indirect_reference, IndirectObject)
        pdf = self.indirect_reference.pdf
        original_resources = _get_page_resources(self, inherit=False)
        if self.get(PageAttributes.RESOURCES, NullObject()).get_object() is not original_resources:
            self[NameObject(PageAttributes.RESOURCES)] = original_resources
        page2_resources = _get_page_resources(page2, inherit=False)
        rename = {}
        for resource_type in (
            Resources.EXT_G_STATE,
            Resources.COLOR_SPACE,
            Resources.PATTERN,
            Resources.SHADING,
            Resources.XOBJECT,
            Resources.FONT,
            Resources.PROPERTIES,
        ):
            if resource_type in page2_resources:
                if resource_type not in original_resources:
                    original_resources[NameObject(resource_type)] = DictionaryObject()
                _, new_rename = self._merge_resources(
                    original_resources, page2_resources, resource_type, False
                )
                rename.update(new_rename)
        if Resources.PROC_SET in page2_resources:
            if Resources.PROC_SET not in original_resources:
                original_resources[NameObject(Resources.PROC_SET)] = ArrayObject()
            procedure_sets = cast(ArrayObject, original_resources[Resources.PROC_SET])
            for procedure_set in cast(ArrayObject, page2_resources[Resources.PROC_SET]):
                if procedure_set not in procedure_sets:
                    procedure_sets.append(procedure_set)
            procedure_sets.sort()
        if not is_null_or_none(page2.get(PageAttributes.ANNOTS, None)):
            annotations = self.get(PageAttributes.ANNOTS, NullObject()).get_object()
            if not isinstance(annotations, ArrayObject):
                if not is_null_or_none(annotations):
                    logger_warning(
                        "Annotations are not an array: %(annotations)s",
                        source=_SOURCE,
                        annotations=annotations,
                    )
                annotations = ArrayObject()
                self[NameObject(PageAttributes.ANNOTS)] = annotations
            if ctm is None:
                transformation = Transformation()
            else:
                transformation = Transformation(ctm)
            page2_annotations = cast(ArrayObject, page2[PageAttributes.ANNOTS])
            configuration = get_configuration()
            if len(page2_annotations) > configuration.annotations_maximum_per_page:
                raise LimitReachedError(
                    f"Maximum annotations per page exceeded: {len(page2_annotations)} > "
                    f"{configuration.annotations_maximum_per_page}."
                )
            for annotation in deepcopy(page2_annotations):
                annotation = annotation.get_object()
                annotation_copy = annotation.clone(
                    pdf, ignore_fields=("/P", "/StructParent", "/Parent"), force_duplicate=True
                )
                rectangle = cast(ArrayObject, annotation["/Rect"])
                points = [
                    transformation.apply_on((rectangle[0], rectangle[1]), True),
                    transformation.apply_on((rectangle[2], rectangle[1]), True),
                    transformation.apply_on((rectangle[0], rectangle[3]), True),
                    transformation.apply_on((rectangle[2], rectangle[3]), True),
                ]
                x_coordinates = [point[0] for point in points]
                y_coordinates = [point[1] for point in points]
                annotation_copy[NameObject("/Rect")] = ArrayObject(
                    (min(x_coordinates), min(y_coordinates), max(x_coordinates), max(y_coordinates))
                )
                if "/QuadPoints" in annotation:
                    quad_points = cast(ArrayObject, annotation["/QuadPoints"])
                    annotation_copy[NameObject("/QuadPoints")] = ArrayObject(
                        value
                        for i in range(0, len(quad_points), 2)
                        for value in transformation.apply_on(
                            (quad_points[i], quad_points[i + 1]), True
                        )
                    )
                transform_annotation_appearance(annotation_copy, transformation)
                with contextlib.suppress(KeyError):
                    annotation_copy["/Popup"][NameObject("/Parent")] = (
                        annotation_copy.indirect_reference
                    )
                annotation_copy[NameObject("/P")] = self.indirect_reference
                annotations.append(annotation_copy.indirect_reference)
        new_content_array = ArrayObject()
        original_content = self.get_contents()
        if original_content is not None:
            original_content.isolate_graphics_state()
            new_content_array.append(original_content)
        page2_content = page2.get_contents()
        if page2_content is not None:
            configuration = get_configuration()
            rect = getattr(page2, configuration.page_merge_box)
            page2_content.operations.insert(
                0, (map(FloatObject, [rect.left, rect.bottom, rect.width, rect.height]), b"re")
            )
            page2_content.operations.insert(1, ([], b"W"))
            page2_content.operations.insert(2, ([], b"n"))
            if page2_transformation is not None:
                page2_content = page2_transformation(page2_content)
            page2_content = PageObject._content_stream_rename(page2_content, rename, self.pdf)
            page2_content.isolate_graphics_state()
            if over:
                new_content_array.append(page2_content)
            else:
                new_content_array.insert(0, page2_content)
        if expand:
            self._expand_mediabox(page2, ctm)
        self.replace_contents(new_content_array)

    def _expand_mediabox(
        self,
        page2: PageObject,
        ctm: Any,  # CompressedTransformationMatrix | None
    ) -> None:
        corners1 = (
            self.mediabox.left.as_numeric(),
            self.mediabox.bottom.as_numeric(),
            self.mediabox.right.as_numeric(),
            self.mediabox.top.as_numeric(),
        )
        corners2 = (
            page2.mediabox.left.as_numeric(),
            page2.mediabox.bottom.as_numeric(),
            page2.mediabox.left.as_numeric(),
            page2.mediabox.top.as_numeric(),
            page2.mediabox.right.as_numeric(),
            page2.mediabox.top.as_numeric(),
            page2.mediabox.right.as_numeric(),
            page2.mediabox.bottom.as_numeric(),
        )
        if ctm is not None:
            ctm = tuple(float(x) for x in ctm)
            new_x = tuple(
                ctm[0] * corners2[i] + ctm[2] * corners2[i + 1] + ctm[4] for i in range(0, 8, 2)
            )
            new_y = tuple(
                ctm[1] * corners2[i] + ctm[3] * corners2[i + 1] + ctm[5] for i in range(0, 8, 2)
            )
        else:
            new_x = corners2[0:8:2]
            new_y = corners2[1:8:2]
        lowerleft = (min(new_x), min(new_y))
        upperright = (max(new_x), max(new_y))
        lowerleft = (min(corners1[0], lowerleft[0]), min(corners1[1], lowerleft[1]))
        upperright = (max(corners1[2], upperright[0]), max(corners1[3], upperright[1]))
        self.mediabox.lower_left = lowerleft
        self.mediabox.upper_right = upperright

    def merge_transformed_page(
        self,
        page2: PageObject,
        ctm: CompressedTransformationMatrix | Transformation,
        over: bool = True,
        expand: bool = False,
    ) -> None:
        if isinstance(ctm, Transformation):
            ctm = ctm.ctm
        self._merge_page(
            page2,
            lambda page2_content: PageObject._add_transformation_matrix(
                page2_content, page2.pdf, ctm
            ),
            ctm,
            over,
            expand,
        )

    def merge_scaled_page(
        self, page2: PageObject, scale: float, over: bool = True, expand: bool = False
    ) -> None:
        op = Transformation().scale(scale, scale)
        self.merge_transformed_page(page2, op, over, expand)

    def merge_rotated_page(
        self, page2: PageObject, rotation: float, over: bool = True, expand: bool = False
    ) -> None:
        op = Transformation().rotate(rotation)
        self.merge_transformed_page(page2, op, over, expand)

    def merge_translated_page(
        self, page2: PageObject, tx: float, ty: float, over: bool = True, expand: bool = False
    ) -> None:
        op = Transformation().translate(tx, ty)
        self.merge_transformed_page(page2, op, over, expand)

    def add_transformation(
        self,
        ctm: Any,  # Transformation | CompressedTransformationMatrix
        expand: bool = False,
    ) -> None:
        if isinstance(ctm, Transformation):
            ctm = ctm.ctm
        content = self.get_contents()
        if content is not None:
            content = PageObject._add_transformation_matrix(content, self.pdf, ctm)
            content.isolate_graphics_state()
            self.replace_contents(content)
        if expand:
            corners = [
                self.mediabox.left.as_numeric(),
                self.mediabox.bottom.as_numeric(),
                self.mediabox.left.as_numeric(),
                self.mediabox.top.as_numeric(),
                self.mediabox.right.as_numeric(),
                self.mediabox.top.as_numeric(),
                self.mediabox.right.as_numeric(),
                self.mediabox.bottom.as_numeric(),
            ]
            ctm = tuple(float(x) for x in ctm)
            new_x = [ctm[0] * corners[i] + ctm[2] * corners[i + 1] + ctm[4] for i in range(0, 8, 2)]
            new_y = [ctm[1] * corners[i] + ctm[3] * corners[i + 1] + ctm[5] for i in range(0, 8, 2)]
            self.mediabox.lower_left = (min(new_x), min(new_y))
            self.mediabox.upper_right = (max(new_x), max(new_y))

    def scale(self, sx: float, sy: float) -> None:
        self.add_transformation((sx, 0, 0, sy, 0, 0))
        self.bleedbox = self.bleedbox.scale(sx, sy)
        self.trimbox = self.trimbox.scale(sx, sy)
        self.artbox = self.artbox.scale(sx, sy)
        self.cropbox = self.cropbox.scale(sx, sy)
        self.mediabox = self.mediabox.scale(sx, sy)
        if PageAttributes.ANNOTS in self:
            annotations = self[PageAttributes.ANNOTS]
            if isinstance(annotations, ArrayObject):
                for annotation in annotations:
                    annotation_obj = annotation.get_object()
                    if AnnotationDictionaryAttributes.Rect in annotation_obj:
                        rectangle = annotation_obj[AnnotationDictionaryAttributes.Rect]
                        if isinstance(rectangle, ArrayObject):
                            rectangle[0] = FloatObject(float(rectangle[0]) * sx)
                            rectangle[1] = FloatObject(float(rectangle[1]) * sy)
                            rectangle[2] = FloatObject(float(rectangle[2]) * sx)
                            rectangle[3] = FloatObject(float(rectangle[3]) * sy)
        if PageAttributes.VP in self:
            viewports = self[PageAttributes.VP]
            if not isinstance(viewports, ArrayObject):
                viewports = ArrayObject([viewports])
            for viewport in viewports:
                viewport_obj = viewport.get_object()
                bbox = (
                    viewport_obj.get("/BBox")
                    if isinstance(viewport_obj, DictionaryObject)
                    else None
                )
                if isinstance(bbox, IndirectObject):
                    bbox = bbox.get_object()
                if not isinstance(bbox, ArrayObject) or len(bbox) != 4:
                    logger_warning(
                        "Not scaling the viewport without a valid /BBox: %(viewport)s",
                        source=_SOURCE,
                        viewport=viewport_obj,
                    )
                    continue
                viewport_obj[NameObject("/BBox")] = RectangleObject(bbox).scale(sx, sy)

    def scale_by(self, factor: float) -> None:
        self.scale(factor, factor)

    def scale_to(self, width: float, height: float) -> None:
        sx = width / float(self.mediabox.width)
        sy = height / float(self.mediabox.height)
        self.scale(sx, sy)

    def compress_content_streams(self, level: int = -1) -> None:
        content = self.get_contents()
        if content is not None:
            content_obj = content.flate_encode(level)
            try:
                reference: Any = content.indirect_reference
                reference.pdf._objects[reference.idnum - 1] = content_obj
            except AttributeError as exception:
                if self.indirect_reference is not None and hasattr(
                    self.indirect_reference.pdf, "_add_object"
                ):
                    self.replace_contents(content_obj)
                else:
                    raise ValueError("Page must be part of a PdfWriter") from exception

    def _get_fonts(self) -> tuple[set[str], set[str]]:
        obj = self.get_object()
        assert isinstance(obj, DictionaryObject)
        fonts: set[str] = set()
        embedded: set[str] = set()
        fonts, embedded = _get_fonts_walk(obj, fonts, embedded)
        unembedded = fonts - embedded
        return (embedded, unembedded)


def _get_fonts_walk(
    obj: DictionaryObject, fnt: set[str], emb: set[str]
) -> tuple[set[str], set[str]]:
    fontkeys = ("/FontFile", "/FontFile2", "/FontFile3")

    def process_font(f: PdfObject) -> None:
        nonlocal fnt, emb
        f = cast(DictionaryObject, f.get_object())
        if "/BaseFont" in f:
            fnt.add(cast(str, f["/BaseFont"]))
        if (
            "/CharProcs" in f
            or (
                "/FontDescriptor" in f
                and any(x in cast(DictionaryObject, f["/FontDescriptor"]) for x in fontkeys)
            )
            or (
                "/DescendantFonts" in f
                and "/FontDescriptor"
                in cast(DictionaryObject, cast(ArrayObject, f["/DescendantFonts"])[0].get_object())
                and any(
                    x
                    in cast(
                        DictionaryObject,
                        cast(
                            DictionaryObject,
                            cast(ArrayObject, f["/DescendantFonts"])[0].get_object(),
                        )["/FontDescriptor"],
                    )
                    for x in fontkeys
                )
            )
        ):
            try:
                emb.add(cast(str, f["/BaseFont"]))
            except KeyError:
                emb.add("(" + cast(str, f["/Subtype"]) + ")")

    if "/DR" in obj and "/Font" in cast(DictionaryObject, obj["/DR"]):
        for f in cast(DictionaryObject, cast(DictionaryObject, obj["/DR"])["/Font"]).values():
            process_font(f)
    if "/Resources" in obj:
        resources = cast(DictionaryObject, obj["/Resources"]).get_object()
        if not isinstance(resources, DictionaryObject):
            if not is_null_or_none(resources):
                logger_warning(
                    "Resources are not a dictionary: %(resources)s",
                    source=_SOURCE,
                    resources=resources,
                )
            resources = DictionaryObject()
        if "/Font" in resources:
            for f in cast(DictionaryObject, resources["/Font"]).values():
                process_font(f)
        if "/XObject" in resources:
            for x in cast(DictionaryObject, resources["/XObject"]).values():
                _get_fonts_walk(cast(DictionaryObject, x.get_object()), fnt, emb)
    if "/Annots" in obj:
        for a in cast(ArrayObject, obj["/Annots"]):
            _get_fonts_walk(cast(DictionaryObject, a.get_object()), fnt, emb)
    if "/AP" in obj:
        normal = cast(DictionaryObject, obj["/AP"]).get("/N")
        if normal is not None:
            normal = normal.get_object()
        if isinstance(normal, StreamObject):
            _get_fonts_walk(normal, fnt, emb)
        elif isinstance(normal, DictionaryObject):
            for a in normal.values():
                _get_fonts_walk(cast(DictionaryObject, a.get_object()), fnt, emb)
        elif not is_null_or_none(normal):
            logger_warning(
                "The normal appearance is not a stream or a dictionary: %(normal)s",
                source=_SOURCE,
                normal=normal,
            )
    return (fnt, emb)


__all__ = [
    "MERGE_CROP_BOX",
    "ImageFile",
    "PageObject",
    "Transformation",
    "VirtualListImages",
    "_VirtualList",
]
