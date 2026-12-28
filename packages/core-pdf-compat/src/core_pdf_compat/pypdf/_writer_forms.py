# Follows pypdf 7.4.2's form filling and appearance streams, Copyright (c) 2006-2008, Mathieu
# Fenniak, under its BSD-style license.
"""The parts of PdfWriter that fill forms, with the appearance streams of text fields.

A field's font is read from its resource dictionary, or from the standard 14 metrics. Text
goes out in one byte per character. pypdf's fallback of re-encoding an embedded TrueType font
for a character the font lacks, and its right-to-left shaping, are not here.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, NamedTuple, cast

from core_pdf.impl.adobe_fonts.agl.glyph_list import GLYPH_DATA
from core_pdf.impl.fonts.metrics import FONT_DATA, standard_14_widths

from ._page import PageObject, Transformation
from .constants import CatalogAttributes, InteractiveFormDictEntries, PageAttributes
from .constants import FieldDictionaryAttributes as FA  # noqa: N814
from .errors import PdfReadError, PyPdfError
from .generic import (
    ArrayObject,
    BooleanObject,
    ContentStream,
    DecodedStreamObject,
    DictionaryObject,
    FloatObject,
    IndirectObject,
    NameObject,
    NullObject,
    NumberObject,
    RectangleObject,
    StreamObject,
    TextStringObject,
    is_null_or_none,
    logger_warning,
)

logger = logging.getLogger(__name__)

# pypdf logs these from its _writer module, which this one stands for.
_SOURCE = "core_pdf_compat.pypdf._writer"

DEFAULT_FONT_SIZE_IN_MULTILINE = 12
MINIMUM_FONT_SIZE = 4.0
FONT_SIZE_STEP = 0.2
GLYPH_UNITS = 1000
ENCODINGS = {
    "/WinAnsiEncoding": "cp1252",
    "/MacRomanEncoding": "mac_roman",
    "/StandardEncoding": "cp1252",
}
# What a standard 14 font can switch to for characters outside its usual encoding.
CORE_FONT_ENCODINGS = ("cp1250", "cp1252", "cp1254", "cp1257", "iso8859_15")
LEFT, CENTER, RIGHT = 0, 1, 2


def _character_table(encoding: str) -> tuple[str, ...]:
    return tuple(bytes((code,)).decode(encoding, "replace") for code in range(256))


class _Font(NamedTuple):
    """What an appearance stream needs to know about a font."""

    widths: Mapping[int, float]
    default_width: float
    bbox: tuple[float, float, float, float]
    ascent: float
    encoding: str = "cp1252"
    core_name: str | None = None

    @classmethod
    def core(cls, name: str = "Helvetica", encoding: str = "cp1252") -> _Font:
        props = cast(dict[str, Any], FONT_DATA[name]["props"])
        widths = standard_14_widths(name, _character_table(encoding)) or {}
        left, bottom, right, top = props["FontBBox"]
        return cls(widths, 0.0, (left, bottom, right, top), props["Ascent"], encoding, name)

    @classmethod
    def from_resource(cls, resource: DictionaryObject) -> _Font:
        encoding = ENCODINGS.get(str(resource.get_resolved("/Encoding")), "cp1252")
        base = str(resource.get_resolved("/BaseFont", "")).removeprefix("/").split("+")[-1]
        descriptor = resource.get_resolved("/FontDescriptor")
        fallback = cls.core(base if base in FONT_DATA else "Helvetica", encoding)
        if not isinstance(descriptor, DictionaryObject):
            return fallback
        widths = dict(fallback.widths)
        first = resource.get_resolved("/FirstChar", 0)
        listed = resource.get_resolved("/Widths", ())
        for offset, width in enumerate(listed):
            widths[first + offset] = float(width.get_object())
        box = descriptor.get_resolved("/FontBBox", fallback.bbox)
        left, bottom, right, top = (float(item.get_object()) for item in box)
        return cls(
            widths,
            float(descriptor.get_resolved("/MissingWidth", 0)),
            (left, bottom, right, top),
            float(descriptor.get_resolved("/Ascent", fallback.ascent)),
            encoding,
            None,
        )

    def text_width(self, text: str) -> float:
        codes = text.encode(self.encoding, "replace")
        return sum(self.widths.get(code, self.default_width) for code in codes)

    def can_encode(self, text: str) -> bool:
        try:
            text.encode(self.encoding)
        except UnicodeEncodeError:
            return False
        return True

    def core_resource(self) -> DictionaryObject:
        encoding: Any = NameObject("/WinAnsiEncoding")
        if self.encoding != "cp1252":
            names = {text: name for name, text in GLYPH_DATA.items()}
            table = _character_table(self.encoding)
            differences = ArrayObject([NumberObject(128)])
            differences.extend(NameObject(f"/{names.get(c, '.notdef')}") for c in table[128:])
            encoding = DictionaryObject({NameObject("/Differences"): differences})
        return DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject(f"/{self.core_name or 'Helvetica'}"),
                NameObject("/Encoding"): encoding,
            }
        )


class _Color(NamedTuple):
    """pypdf.generic._color's DeviceGray, DeviceRGB and DeviceCMYK: normalized values and the
    non-stroking operator they go with."""

    values: tuple[float, ...]
    operator: str

    @classmethod
    def from_normalized_values(cls, color: Any, operator: str | None = None) -> _Color | None:
        """A color from 1, 3 or 4 values in 0 to 1, if operator (when given) is its operator."""
        if color is None:
            return None
        expected = {1: "g", 3: "rg", 4: "k"}.get(len(color))
        if expected is None or (operator is not None and operator != expected):
            return None
        if not all(isinstance(value, (int, float)) and 0.0 <= value <= 1.0 for value in color):
            return None
        return cls(tuple(color), expected)

    def as_operator(self, stroke: bool = False) -> str:
        values = " ".join(f"{round(value, 3):g}" for value in self.values)
        return f"{values} {self.operator.upper() if stroke else self.operator}"


BLACK = _Color((0.0,), "g")


def _parse_default_appearance(default_appearance: Any) -> tuple[str | None, float, _Color | None]:
    """The font name and size of a /DA's last complete Tf, and its last color, as pypdf 6.21
    reads them; other operators are ignored (ISO 32000-2 12.7.4.3)."""
    stream = ContentStream(None, None)
    data = getattr(default_appearance, "original_bytes", None)
    stream.set_data(data if data is not None else str(default_appearance).encode("latin-1"))
    try:
        operations = stream.operations
    except PdfReadError:
        return None, 0.0, None
    font_name: str | None = None
    font_size = 0.0
    font_color: _Color | None = None
    for operands, operator in operations:
        if operator == b"Tf":
            if (
                len(operands) == 2
                and isinstance(operands[0], NameObject)
                and isinstance(operands[1], (int, float))
            ):
                font_name, font_size = str(operands[0]), float(operands[1])
        elif (
            color := _Color.from_normalized_values(operands, operator.decode("latin-1"))
        ) is not None:
            font_color = color
    return font_name, font_size, font_color


class _Line(NamedTuple):
    width: float
    text: str


class _Layout(NamedTuple):
    rectangle: RectangleObject
    border_width: float
    border_style: str
    is_multiline: bool
    alignment: int
    is_comb: bool
    max_length: int | None


def _wrap(
    font: _Font, size: float, leading: float, width: float, height: float, text: str
) -> tuple[list[_Line], float]:
    """Break text into lines, reducing the size until they fit the field."""
    space = font.text_width(" ") * size / GLYPH_UNITS
    lines: list[_Line] = []
    for paragraph in text.splitlines():
        words: list[str] = []
        used = 0.0
        for word in paragraph.split(" "):
            word_width = font.text_width(word) * size / GLYPH_UNITS
            if words and used + space + word_width > width:
                lines.append(_Line(used, " ".join(words)))
                words, used = [word], word_width
            elif not words and word_width > width:
                lines.append(_Line(word_width, word))
            else:
                used += word_width + (space if words else 0)
                words.append(word)
        if words or not paragraph.strip():
            lines.append(_Line(used, " ".join(words)))
    # The leading comes from the lowest and highest points of the font's bounding box, so it
    # also covers the descenders of the last line.
    needed = len(lines) * leading * size
    if needed > height and size - FONT_SIZE_STEP >= MINIMUM_FONT_SIZE:
        return _wrap(font, size - FONT_SIZE_STEP, leading, width, height, text)
    return lines, round(size, 1)


def _escape(data: bytes) -> bytes:
    return data.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def _layout_lines(
    text: str,
    selection: list[str] | None,
    font: _Font,
    size: float,
    layout: _Layout,
    width: float,
    height: float,
) -> tuple[list[_Line], float, bool]:
    leading = (font.bbox[3] - font.bbox[1]) / GLYPH_UNITS
    multiline = layout.is_multiline
    if size == 0:
        if selection:
            # Lines are matched against the selection, so they are not wrapped.
            multiline = False
        if multiline:
            lines, size = _wrap(font, DEFAULT_FONT_SIZE_IN_MULTILINE, leading, width, height, text)
            return lines, size, multiline
        unscaled = font.text_width(text) / GLYPH_UNITS
        fitted = min(height / leading, width / (unscaled or 1))
        size = round(max(fitted, MINIMUM_FONT_SIZE), 1)
        return [_Line(unscaled * size, text)], size, multiline
    if layout.is_comb:
        limit = layout.max_length
        if limit and len(text) > limit:
            logger.warning(
                "Length of text %s exceeds maximum length (%d) of field, input truncated.",
                text,
                limit,
            )
        characters = text[: limit or len(text)]
        return (
            [_Line(font.text_width(c) * size / GLYPH_UNITS, c) for c in characters],
            size,
            multiline,
        )
    return (
        [_Line(font.text_width(line) * size / GLYPH_UNITS, line) for line in text.splitlines()],
        size,
        multiline,
    )


def _appearance_data(
    text: str,
    selection: list[str] | None,
    font: _Font,
    font_name: str,
    font_size: float,
    font_color: _Color,
    layout: _Layout,
) -> bytes:
    rectangle = layout.rectangle
    box_width, box_height = float(rectangle.width), float(rectangle.height)
    leading = (font.bbox[3] - font.bbox[1]) / GLYPH_UNITS
    # pypdf 6.21 keeps a zero margin for no border, and at least 1 point horizontally.
    margin = layout.border_width * (2 if layout.border_style in {"/B", "/I"} else 1)
    side = max(margin, 1)
    height = box_height - 2 * margin
    width = box_width - 4 * side
    lines, size, multiline = _layout_lines(text, selection, font, font_size, layout, width, height)
    if multiline:
        y_offset = height + margin - font.bbox[3] * size / GLYPH_UNITS
    else:
        y_offset = margin + (height - font.ascent * size / GLYPH_UNITS) / 2
    # The name is escaped again, as its /Resources key is, so that one holding white space or
    # a delimiter stays a single Tf operand.
    escaped_name = NameObject(font_name).renumber().decode()
    appearance = f"{escaped_name} {size} Tf {font_color.as_operator()}"
    # Clip to the area inside the border. A path-painting operator has to end the path W
    # makes the clipping path; n ends it without painting it.
    clip = (
        f"q\n/Tx BMC \nq\n{margin} {margin} {round(box_width - 2 * margin, 3)} "
        f"{round(box_height - 2 * margin, 3)} re\nW\nn\n"
    ).encode()
    # Path operators are not allowed inside a text object, so the highlights of the selected
    # options are drawn before it.
    highlights = bytearray()
    output = bytearray(f"BT\n{appearance}\n".encode())
    selected = "".join(selection or ())
    position: float = 0
    for number, (line_width, line) in enumerate(lines):
        if selected and line in selected:
            bottom = round(y_offset - number * size * leading - 1, 3)
            highlights += f"1 {bottom} {box_width - 2} {size + 2} re\n".encode()
        if layout.is_comb and layout.max_length:
            cell = box_width / layout.max_length
            start = number * cell + (cell - line_width) / 2
        elif layout.alignment == RIGHT:
            start = box_width - side * 2 - line_width
        elif layout.alignment == CENTER:
            start = (box_width - line_width) / 2
        else:
            start = side * 2
        if number == 0:
            down = y_offset
        else:
            down = 0.0 if layout.is_comb else -size * leading
        output += f"{round(start - position, 3)} {round(down, 3)} Td\n".encode()
        position = start
        output += b"(" + _escape(line.encode(font.encoding, "replace")) + b") Tj\n"
    if highlights:
        highlights += b"0.5 0.5 0.5 rg\nf\n"
    return clip + bytes(highlights) + bytes(output + b"ET\nQ\nEMC\nQ\n")


def _find_font(
    font_name: str, annotation: DictionaryObject, form: DictionaryObject, text: str
) -> tuple[str, _Font, Any]:
    """The font to draw with, its name, and its resource if the file has one."""
    resources = annotation.get_inherited("/DR", form.get_resolved("/DR", DictionaryObject()))
    fonts = resources.get_resolved("/Font", DictionaryObject())
    resource = fonts.get_resolved(font_name)
    if resource:
        font = _Font.from_resource(resource)
    else:
        if font_name.removeprefix("/") not in FONT_DATA:
            logger.warning("Font dictionary for %s not found; defaulting to Helvetica.", font_name)
            font_name = "/Helvetica"
        font = _Font.core(font_name.removeprefix("/"))
    if not font.can_encode(text) and font.core_name is not None:
        # A standard 14 font has no embedded program, so it can take another encoding.
        for encoding in CORE_FONT_ENCODINGS:
            other = _Font.core(font.core_name, encoding)
            if other.can_encode(text):
                return f"/PYPDF1{encoding}", other, None
    if not font.can_encode(text):
        logger.warning(
            "Text string '%s' contains characters not supported by font encoding. "
            "This may result in text corruption. "
            "Consider calling writer.update_page_form_field_values with auto_regenerate=True.",
            text,
        )
    return font_name, font, resource


def _add_rotation(stream: StreamObject, rectangle: RectangleObject, rotation: int) -> None:
    matrix = Transformation().rotate(rotation)
    width, height = float(rectangle.width), float(rectangle.height)
    corners = [matrix.apply_on(c) for c in ((width, 0.0), (0.0, height), (width, height))]
    matrix = matrix.translate(
        -min(0.0, *(c[0] for c in corners)), -min(0.0, *(c[1] for c in corners))
    )
    stream[NameObject("/Matrix")] = ArrayObject(FloatObject(round(i, 3)) for i in matrix.ctm)


def text_appearance(
    writer: Any,
    page: Any,
    flatten: bool,
    form: DictionaryObject,
    field: DictionaryObject,
    annotation: DictionaryObject,
    user_font_name: str = "",
    user_font_size: float = -1,
) -> DecodedStreamObject:
    """An appearance stream for a text or choice field."""
    left, bottom, right, top = (float(item) for item in annotation.get_resolved("/Rect"))
    width, height = abs(right - left), abs(top - bottom)
    if page.get_inherited("/Rotate") in {90, 270}:
        width, height = height, width
    rectangle = RectangleObject((0, 0, width, height))

    default_appearance = annotation.get_inherited("/DA", form.get_resolved("/DA"))
    if not default_appearance:
        default_appearance = TextStringObject("/Helv 0 Tf 0 g")

    flags = field.get_resolved(FA.Ff, 0)
    field_type = field.get_resolved(FA.FT, "/Tx")
    selection: list[str] = []
    if field_type == "/Ch" and flags & FA.FfBits.Combo == 0:
        options = annotation.get_inherited(FA.Opt, [])
        text = "\n".join(_option_text(item) for item in options)
        value = field.get_resolved("/V", [])
        selection = list(value) if isinstance(value, list) else [value]
    else:
        text = field.get_resolved("/V", "")
    if field_type == "/Tx" and flags & FA.FfBits.Password:
        # A password field shows one asterisk per character (ISO 32000-2 table 228).
        text = "*" * len(str(text))

    # /DA holds at least "font size Tf" (ISO 32000-2 12.7.4.3), and maybe a color.
    da_font_name, font_size, font_color = _parse_default_appearance(default_appearance)
    if da_font_name is None:
        logger.warning(
            "Could not read a complete Tf operator from the default appearance %r; "
            "defaulting to /Helv 0 Tf.",
            str(default_appearance),
        )
        da_font_name, font_size = "/Helv", 0.0
    font_size = user_font_size if user_font_size > 0 else font_size

    font_name, font, resource = _find_font(user_font_name or da_font_name, annotation, form, text)
    if font_name != da_font_name:
        annotation[NameObject("/DA")] = TextStringObject(
            default_appearance.replace(da_font_name, font_name)
        )

    reference = _sync_font(writer, font_name, font, resource, form, page if flatten else None)

    border_width, border_style = 1, "/S"
    border = field.get_resolved("/BS")
    if border is not None:
        border_width = border.get_resolved("/W", border_width)
        border_style = border.get_resolved("/S", border_style)
    characteristics = field.get_inherited("/MK")
    rotation = 0
    border_color = background_color = None
    if isinstance(characteristics, DictionaryObject):
        rotation = int(characteristics.get_resolved("/R", 0)) % 360
        border_color = _Color.from_normalized_values(characteristics.get_resolved("/BC"))
        background_color = _Color.from_normalized_values(characteristics.get_resolved("/BG"))
    # pypdf 6.21 draws the background and border (pypdf #4033); without a border color the
    # border width is zero, which leaves more room for the text.
    parts: list[str] = []
    box_width, box_height = float(rectangle.width), float(rectangle.height)
    if background_color is not None:
        parts.append(f"0 0 {box_width} {box_height} re\n{background_color.as_operator()}\nf\n")
    if border_width > 0:
        if border_color is not None:
            stroke_width = f"{border_width} w\n" if border_width != 1 else ""
            parts.append(
                f"{border_width} {border_width} {box_width - 2 * border_width} "
                f"{box_height - 2 * border_width} re\n{stroke_width}"
                f"{border_color.as_operator(stroke=True)}\ns\n"
            )
        else:
            border_width = 0
    prefix = "".join(["q\n", *parts, "Q\n"]).encode() if parts else b""
    comb = bool(flags & FA.FfBits.Comb)
    layout = _Layout(
        rectangle,
        border_width,
        border_style,
        bool(flags & FA.FfBits.Multiline),
        field.get_resolved("/Q", LEFT),
        comb,
        annotation.get_resolved("/MaxLen") if comb else None,
    )
    stream = DecodedStreamObject()
    stream[NameObject("/Type")] = NameObject("/XObject")
    stream[NameObject("/Subtype")] = NameObject("/Form")
    stream[NameObject("/BBox")] = rectangle
    if rotation:
        _add_rotation(stream, rectangle, rotation)
    stream.set_data(
        prefix
        + _appearance_data(text, selection, font, font_name, font_size, font_color or BLACK, layout)
    )
    stream[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject(font_name): reference})}
    )
    _keep_appearance_entries(annotation, stream, font_name, reference)
    return stream


def _option_text(option: Any) -> str:
    option = option.get_object()
    # An option is its text, or a pair of the exported value and its text.
    return option[1].get_object() if isinstance(option, list) else option


def _sync_font(
    writer: Any, font_name: str, font: _Font, resource: Any, form: DictionaryObject, page: Any
) -> Any:
    """Make sure the form's resources, and the page's when flattening, have the font."""
    if "/DR" not in form:
        form[NameObject("/DR")] = DictionaryObject()
    resources = form["/DR"]
    if "/Font" not in resources:
        resources[NameObject("/Font")] = DictionaryObject()
    fonts = resources["/Font"]
    if font_name not in fonts:
        created = resource or font.core_resource()
        fonts[NameObject(font_name)] = writer._add_object(created)
    reference = fonts.get(font_name)
    if page is not None:
        page_resources = page["/Resources"]
        if "/Font" not in page_resources:
            page_resources[NameObject("/Font")] = DictionaryObject()
        page_fonts = page_resources["/Font"]
        if font_name not in page_fonts:
            page_fonts[NameObject(font_name)] = reference
    return reference


def _keep_appearance_entries(
    annotation: DictionaryObject, stream: DecodedStreamObject, font_name: str, reference: Any
) -> None:
    appearance = annotation.get_resolved("/AP")
    if appearance is None:
        return
    normal = appearance.get_resolved("/N")
    if not isinstance(normal, DictionaryObject):
        return
    for key, value in dict.items(normal):
        if key in {"/BBox", "/Length", "/Subtype", "/Type", "/Filter"}:
            continue
        if key != "/Resources":
            stream[NameObject(key)] = value
            continue
        resources = value.get_object()
        if "/Font" not in resources:
            resources[NameObject("/Font")] = DictionaryObject()
        resources["/Font"][NameObject(font_name)] = reference


class FormWriter:
    _objects: list[Any]
    _root_object: DictionaryObject
    pages: Any
    _add_object: Any
    _replace_object: Any
    _get_qualified_field_name: Any

    FFBITS_NUL = FA.FfBits(0)

    def set_need_appearances_writer(self, state: bool = True) -> None:
        try:
            if CatalogAttributes.ACRO_FORM not in self._root_object:
                self._root_object[NameObject(CatalogAttributes.ACRO_FORM)] = self._add_object(
                    DictionaryObject()
                )
            need_appearances = NameObject(InteractiveFormDictEntries.NeedAppearances)
            cast(DictionaryObject, self._root_object[CatalogAttributes.ACRO_FORM])[
                need_appearances
            ] = BooleanObject(state)
        except MemoryError:
            raise
        except Exception as exc:
            logger_warning(
                "set_need_appearances_writer(%(state)s) catch : %(exc)s",
                source=_SOURCE,
                state=state,
                exc=exc,
            )

    def _merge_content_stream_to_page(self, page: PageObject, new_content_data: bytes) -> None:
        if NameObject("/Contents") in page:
            existing_content_ref = page[NameObject("/Contents")]
            existing_content = existing_content_ref.get_object()
            if isinstance(existing_content, ArrayObject):
                new_stream_obj = StreamObject()
                new_stream_obj.set_data(new_content_data)
                existing_content.append(self._add_object(new_stream_obj))
                page[NameObject("/Contents")] = self._add_object(existing_content)
            if isinstance(existing_content, StreamObject):
                merged_data = existing_content.get_data() + b"\n" + new_content_data
                new_stream = StreamObject()
                new_stream.set_data(merged_data)
                page[NameObject("/Contents")] = self._add_object(new_stream)
        else:
            new_stream = StreamObject()
            new_stream.set_data(new_content_data)
            page[NameObject("/Contents")] = self._add_object(new_stream)

    def _add_apstream_object(
        self,
        page: PageObject,
        appearance_stream_obj: StreamObject,
        object_name: str,
        x_offset: float,
        y_offset: float,
    ) -> None:
        pg_res = cast(DictionaryObject, page[PageAttributes.RESOURCES])
        xobject_ref = self._add_object(appearance_stream_obj)
        xobject_name = NameObject(f"/Fm_{object_name}")._sanitize()
        if "/XObject" not in pg_res:
            pg_res[NameObject("/XObject")] = DictionaryObject()
        pg_xo_res = cast(DictionaryObject, pg_res["/XObject"])
        if xobject_name not in pg_xo_res:
            pg_xo_res[xobject_name] = xobject_ref
        else:
            logger_warning(
                "XObject %(xobject_name)r already added to page resources. This might be an issue.",
                source=_SOURCE,
                xobject_name=xobject_name,
            )
        xobject_cm = Transformation().translate(x_offset, y_offset)
        xobject_drawing_commands = f"q\n{xobject_cm._to_cm()}\n{xobject_name} Do\nQ".encode()
        self._merge_content_stream_to_page(page, xobject_drawing_commands)

    def update_page_form_field_values(
        self,
        page: Any,
        fields: Mapping[str, Any],
        flags: FA.FfBits = FFBITS_NUL,
        auto_regenerate: bool | None = True,
        flatten: bool = False,
    ) -> None:
        # pypdf 7.2.0: a null entry, or a reference to nothing, reads as a missing one.
        form = self._root_object.get("/AcroForm", NullObject()).get_object()
        if is_null_or_none(form):
            raise PyPdfError("No /AcroForm dictionary in PDF of PdfWriter Object")
        if "/Fields" not in form:
            raise PyPdfError("No /Fields dictionary in PDF of PdfWriter Object")
        if isinstance(auto_regenerate, bool):
            self.set_need_appearances_writer(auto_regenerate)
        if page is None:
            page = list(self.pages)
        if isinstance(page, list):
            for item in page:
                if not is_null_or_none(item.get("/Annots", NullObject()).get_object()):
                    self.update_page_form_field_values(item, fields, flags, None, flatten=flatten)
            return
        annotations = page.get("/Annots", NullObject()).get_object()
        if is_null_or_none(annotations):
            logger.warning("No fields to update on this page")
            return
        for item in annotations:
            annotation = item.get_object()
            if annotation.get_resolved("/Subtype", "") != "/Widget":
                continue
            if "/FT" in annotation and "/T" in annotation:
                parent = annotation
            else:
                parent = annotation.get_resolved("/Parent", DictionaryObject())
            for name, value in fields.items():
                if (
                    self._get_qualified_field_name(parent=parent) == name
                    or parent.get_resolved("/T") == name
                ):
                    self._fill_field(page, form, annotation, parent, name, value, flags, flatten)

    def _fill_field(
        self,
        page: Any,
        form: DictionaryObject,
        annotation: DictionaryObject,
        parent: DictionaryObject,
        name: str,
        value: Any,
        flags: Any,
        flatten: bool,
    ) -> None:
        kind = parent.get_resolved(FA.FT)
        if kind == "/Ch" and "/I" in parent:
            del parent["/I"]
        if flags:
            annotation[NameObject(FA.Ff)] = NumberObject(flags)
        # Flattening without a value keeps the field's value and stamps what it shows.
        flatten_only = value is None and flatten
        if not flatten_only:
            if isinstance(value, list):
                parent[NameObject(FA.V)] = ArrayObject(TextStringObject(v) for v in value)
            elif isinstance(value, tuple):
                parent[NameObject(FA.V)] = TextStringObject(value[0])
            else:
                parent[NameObject(FA.V)] = TextStringObject(value)
        appearance: Any = None
        if kind == "/Btn":
            current = annotation.get("/AS", parent.get(FA.V, "/Off")) if flatten_only else value
            state = NameObject(current)
            if "/AP" in annotation:
                normal = annotation["/AP"]["/N"]
                if state not in normal:
                    state = NameObject("/Off")
                appearance = normal.get(state)
                if not flatten_only:
                    annotation[NameObject("/AS")] = state
                    annotation[NameObject(FA.V)] = state
            else:
                # Nothing to choose an appearance from: only the value is set, and a
                # viewer draws it, as with /NeedAppearances.
                logger.warning(
                    "No /AP dictionary in annotation; the appearance will not be updated"
                )
                if not flatten_only:
                    annotation[NameObject(FA.V)] = state
                    # A stale /AS selects nothing without /AP.
                    annotation.pop(NameObject("/AS"), None)
        elif kind in {"/Tx", "/Ch"}:
            extra = (value[1], value[2]) if isinstance(value, tuple) else ()
            appearance = text_appearance(self, page, flatten, form, parent, annotation, *extra)
            self._store_appearance(annotation, appearance)
        elif annotation.get_resolved(FA.FT) == "/Sig":
            logger.warning("Signature forms not implemented yet")
        if appearance is not None and flatten:
            left, bottom = annotation["/Rect"][0], annotation["/Rect"][1]
            target: Any = appearance.get_object() if appearance else appearance
            self._add_apstream_object(page, target, name, left, bottom)

    def _store_appearance(self, annotation: DictionaryObject, stream: StreamObject) -> None:
        if "/AP" not in annotation:
            annotation[NameObject("/AP")] = DictionaryObject()
        entries = annotation["/AP"]
        current = entries.get("/N")
        if isinstance(current, IndirectObject):
            # As pypdf: the replaced object keeps its generation.
            self._replace_object(current.idnum, stream)
        else:
            entries[NameObject("/N")] = self._add_object(stream)

    def reattach_fields(self, page: PageObject | None = None) -> list[DictionaryObject]:
        lst = []
        if page is None:
            for p in self.pages:
                lst += self.reattach_fields(p)
            return lst
        acro_form = self._root_object.get(CatalogAttributes.ACRO_FORM, NullObject()).get_object()
        if is_null_or_none(acro_form):
            acro_form = DictionaryObject()
            self._root_object[NameObject(CatalogAttributes.ACRO_FORM)] = acro_form
        af = cast(DictionaryObject, acro_form)
        field_array = af.get(InteractiveFormDictEntries.Fields, NullObject()).get_object()
        if is_null_or_none(field_array):
            field_array = ArrayObject()
            af[NameObject(InteractiveFormDictEntries.Fields)] = field_array
        fields = cast(ArrayObject, field_array)
        annotation_array = page.get("/Annots", NullObject()).get_object()
        if is_null_or_none(annotation_array):
            return lst
        annotations = cast(ArrayObject, annotation_array)
        for idx, annotation in enumerate(annotations):
            is_indirect = isinstance(annotation, IndirectObject)
            annotation = cast(DictionaryObject, annotation.get_object())
            if annotation.get("/Subtype", "") == "/Widget" and "/FT" in annotation:
                if (
                    "indirect_reference" in annotation.__dict__
                    and annotation.indirect_reference in fields
                ):
                    continue
                if not is_indirect:
                    annotations[idx] = self._add_object(annotation)
                fields.append(annotation.indirect_reference)
                lst.append(annotation)
        return lst


__all__ = ["FormWriter"]
