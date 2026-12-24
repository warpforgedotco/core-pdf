# SPDX-License-Identifier: AGPL-3.0-only

"""ISO 32000-2 8.9.7: inline images: the BI dictionary, its abbreviations, and the data up to EI."""

from __future__ import annotations

from dataclasses import dataclass

from core_pdf.impl.spec.citations import cites
from core_pdf.impl.spec.exceptions import PdfParseError
from core_pdf.impl.spec.s_07_filters.decode_spec import normalize_stream_decode_spec
from core_pdf.impl.spec.s_07_filters.registry import FILTER_DESCRIPTOR_BY_NAME
from core_pdf.impl.spec.s_07_syntax.lexer import PdfLexer
from core_pdf.impl.spec.s_07_syntax.types import PdfDict, PdfObject
from core_pdf.impl.spec.s_07_syntax_primitives.coercion import decoded_name, is_pdf_null
from core_pdf.impl.spec.types import PdfName

INLINE_IMAGE_KEY_MAP = {
    "BPC": "BitsPerComponent",
    "CS": "ColorSpace",
    "D": "Decode",
    "DP": "DecodeParms",
    "F": "Filter",
    "H": "Height",
    "IM": "ImageMask",
    "I": "Interpolate",
    "W": "Width",
}

INLINE_IMAGE_COLOR_SPACE_MAP = {
    "G": "DeviceGray",
    "RGB": "DeviceRGB",
    "CMYK": "DeviceCMYK",
    "I": "Indexed",
}


def normalize_inline_color_space(value: PdfObject) -> PdfObject:
    name = decoded_name(value)
    if name in INLINE_IMAGE_COLOR_SPACE_MAP:
        return PdfName.of(INLINE_IMAGE_COLOR_SPACE_MAP[name])
    if isinstance(value, list) and value:
        values = list(value)
        values[0] = normalize_inline_color_space(values[0])
        if decoded_name(values[0]) == "Indexed" and len(values) > 1:
            values[1] = normalize_inline_color_space(values[1])
        return values
    return value


@dataclass(frozen=True, slots=True)
class InlineImage:
    dictionary: PdfDict
    data: bytes


class InlineImageDataLengthError(PdfParseError):
    def __init__(self, dictionary: PdfDict, data_start: int, expected_length: int) -> None:
        super().__init__("inline image data length does not match dimensions")
        self.dictionary = dictionary
        self.data_start = data_start
        self.expected_length = expected_length


def normalize_inline_image_dictionary(dictionary: PdfDict) -> PdfDict:
    normalized: PdfDict = {}
    for key, value in dictionary.items():
        key_name = decoded_name(key)
        if key_name is None:
            raise PdfParseError("inline image keys must be names")
        mapped_key = INLINE_IMAGE_KEY_MAP.get(key_name, key_name)
        if mapped_key == "ColorSpace":
            value = normalize_inline_color_space(value)
        normalized[PdfName.of(mapped_key)] = value
    return normalized


def inline_image_unfiltered_data_length(dictionary: PdfDict) -> int | None:
    if not is_pdf_null(dictionary.get("Filter")):
        return None
    width = dictionary.get("Width")
    height = dictionary.get("Height")
    bits = dictionary.get("BitsPerComponent")
    image_mask = dictionary.get("ImageMask")
    if type(width) is not int or type(height) is not int:
        return None
    if width <= 0 or height <= 0:
        return None
    if image_mask is True:
        bits = 1
        colors = 1
    else:
        if type(bits) is not int or bits <= 0:
            return None
        color_space = decoded_name(dictionary.get("ColorSpace"))
        if color_space in {None, "DeviceGray"}:
            colors = 1
        elif color_space == "DeviceRGB":
            colors = 3
        elif color_space == "DeviceCMYK":
            colors = 4
        else:
            return None
    row_bits = width * colors * bits
    return ((row_bits + 7) // 8) * height


def skip_inline_image_separator(lexer: PdfLexer) -> bool:
    if (
        lexer.pos >= lexer.data_len
        or lexer.raw_data[lexer.pos] not in lexer.lexical_rules.whitespace
    ):
        return False
    if lexer.raw_data[lexer.pos : lexer.pos + 2] == b"\r\n":
        lexer.advance(2)
    else:
        lexer.advance(1)
    return True


# The filters whose data is text, with a marker that ends it.
TEXT_FILTERS = frozenset(("ascii85", "ascii_hex"))


def inline_image_first_filter(dictionary: PdfDict) -> str | None:
    """The decoder of the filter the data as written is in, or None for no filter."""
    filters = normalize_stream_decode_spec(dictionary).steps
    if not filters:
        return None
    descriptor = FILTER_DESCRIPTOR_BY_NAME.get(filters[0].name)
    return None if descriptor is None else descriptor.decoder


@cites(
    "ISO 32000-2",
    "8.9.7",
    introduced="2.0",
    rule="An inline image's L or Length is the length of its data between ID and EI.",
)
def inline_image_counted_length(dictionary: PdfDict) -> int | None:
    """The length the image gives for its data, or None when it gives none."""
    for key in ("L", "Length"):
        value = dictionary.get(key)
        if type(value) is int and value >= 0:
            return value
    return None


def inline_image_end_at(lexer: PdfLexer, position: int) -> int | None:
    """The position after the EI that follows position and any white space, or None when
    something else does."""
    raw_data = lexer.raw_data
    data_len = lexer.data_len
    whitespace = lexer.lexical_rules.whitespace
    while position < data_len and raw_data[position] in whitespace:
        position += 1
    after = position + 2
    if raw_data[position:after] == b"EI" and (
        after == data_len or lexer.lexical_rules.separator_table[raw_data[after]]
    ):
        return after
    return None


def filtered_inline_image_data_end(dictionary: PdfDict, data: bytes, start: int) -> int | None:
    first_filter = inline_image_first_filter(dictionary)
    if first_filter is None:
        return None

    if first_filter == "ascii85":
        marker = data.find(b"~>", start)
        return None if marker < 0 else marker + 2
    if first_filter == "ascii_hex":
        marker = data.find(b">", start)
        return None if marker < 0 else marker + 1
    if first_filter == "jpeg":
        marker = data.find(b"\xff\xd9", start)
        return None if marker < 0 else marker + 2
    if first_filter == "run_length":
        pos = start
        while pos < len(data):
            length = data[pos]
            pos += 1
            if length == 128:
                return pos
            pos += length + 1 if length < 128 else 1
            if pos > len(data):
                return None
    return None


def parse_inline_image(lexer: PdfLexer) -> InlineImage:
    return parse_inline_image_data(lexer, parse_inline_image_dictionary(lexer))


def parse_inline_image_dictionary(lexer: PdfLexer) -> PdfDict:
    """Read the entries after BI as written, stopping after ID."""
    dictionary: PdfDict = {}
    while True:
        lexer.skip_ignored()
        if lexer.pos >= lexer.data_len:
            raise PdfParseError("unterminated inline image")
        if lexer.raw_data[lexer.pos : lexer.pos + 2] == b"ID":
            lexer.advance(2)
            return dictionary
        if lexer.raw_data[lexer.pos] != 47:
            raise PdfParseError("inline image keys must be names")
        key = PdfName.of(lexer.read_name())
        dictionary[key] = lexer.parse_object()


def parse_inline_image_data(lexer: PdfLexer, dictionary: PdfDict) -> InlineImage:
    separated = skip_inline_image_separator(lexer)
    start = lexer.pos
    normalized = normalize_inline_image_dictionary(dictionary)
    # Data that is text may follow ID at once: only other data needs the white space.
    if not separated and inline_image_first_filter(normalized) not in TEXT_FILTERS:
        raise PdfParseError("expected inline image data separator")
    raw_data = lexer.raw_data
    source_buffer = lexer.source_buffer
    source_bytes: bytes | None = source_buffer if type(source_buffer) is bytes else None

    # The length the image gives is believed when an EI follows the data it counts.
    counted = inline_image_counted_length(normalized)
    if counted is not None:
        counted_start = start
        if inline_image_first_filter(normalized) in TEXT_FILTERS:
            whitespace = lexer.lexical_rules.whitespace
            while counted_start < lexer.data_len and raw_data[counted_start] in whitespace:
                counted_start += 1
        counted_end = counted_start + counted
        after = inline_image_end_at(lexer, counted_end) if counted_end <= lexer.data_len else None
        if after is not None:
            image_data = (
                source_bytes[counted_start:counted_end]
                if source_bytes is not None
                else bytes(raw_data[counted_start:counted_end])
            )
            lexer.pos = after
            return InlineImage(normalized, image_data)

    exact_length = inline_image_unfiltered_data_length(normalized)
    if exact_length is not None and start + exact_length <= lexer.data_len:
        marker = start + exact_length
        while marker < lexer.data_len and raw_data[marker] in lexer.lexical_rules.whitespace:
            marker += 1
        if (
            marker > start + exact_length
            and raw_data[marker : marker + 2] == b"EI"
            and (
                marker + 2 == lexer.data_len
                or lexer.lexical_rules.separator_table[raw_data[marker + 2]]
            )
        ):
            image_data = (
                source_bytes[start : start + exact_length]
                if source_bytes is not None
                else bytes(raw_data[start : start + exact_length])
            )
            lexer.pos = marker + 2
            return InlineImage(normalized, image_data)

    if exact_length is not None:
        raise InlineImageDataLengthError(normalized, start, exact_length)
    return scan_inline_image_data(lexer, normalized, start)


def scan_inline_image_data(lexer: PdfLexer, dictionary: PdfDict, start: int) -> InlineImage:
    raw_data = lexer.raw_data
    source_buffer = lexer.source_buffer
    source_bytes: bytes | None = source_buffer if type(source_buffer) is bytes else None
    if source_bytes is not None:
        search_data = source_bytes
        data_start = start
        position_offset = 0
    else:
        search_data = bytes(raw_data[start:])
        data_start = 0
        position_offset = start

    hinted_end = filtered_inline_image_data_end(dictionary, search_data, data_start)
    pos = hinted_end if hinted_end is not None else data_start
    # The marker that ends data that is text ends the image's data, so the EI may follow
    # it at once; after any other data it follows white space.
    text_end = hinted_end if inline_image_first_filter(dictionary) in TEXT_FILTERS else None
    whitespace = lexer.lexical_rules.whitespace
    while True:
        marker = search_data.find(b"EI", pos)
        if marker < 0:
            raise PdfParseError("unterminated inline image data")
        after = marker + 2
        spaced = marker > data_start and search_data[marker - 1] in whitespace
        prev_ok = spaced or marker in (data_start, text_end)
        next_ok = (
            after >= len(search_data) or lexer.lexical_rules.separator_table[search_data[after]]
        )
        if prev_ok and next_ok:
            data_end = marker - 1 if spaced else marker
            image_data = search_data[data_start:data_end]
            lexer.pos = position_offset + after
            return InlineImage(dictionary, image_data)
        pos = marker + 1


__all__ = (
    "InlineImage",
    "InlineImageDataLengthError",
    "scan_inline_image_data",
    "parse_inline_image",
    "parse_inline_image_data",
    "parse_inline_image_dictionary",
)
