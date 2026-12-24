from __future__ import annotations

import logging
import re
import string
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from functools import cache
from importlib.util import find_spec
from typing import Any, Literal, cast

from core_pdf.impl.adobe_fonts.agl.glyph_list import GLYPH_DATA
from core_pdf.impl.adobe_fonts.cff.font import CFF_STANDARD_STRINGS, CFFFont
from core_pdf.impl.base.types import PdfName, PdfReference, PdfString
from core_pdf.impl.base.values import recover_pdf_name
from core_pdf.impl.capture.recovery import ContentFallback, content_scanner
from core_pdf.impl.fonts.cmap import ToUnicodeCMap
from core_pdf.impl.fonts.decoder import FontDecoder
from core_pdf.impl.fonts.metrics import LIGATURE_TEXT_TO_CHAR
from core_pdf.impl.recovery.lexer import PdfLexer
from core_pdf.impl.spec.exceptions import PdfParseError
from core_pdf.impl.spec.s_07_content.operations import ContentOperation, parse_content_token
from core_pdf.impl.spec.s_07_filters.errors import FilterError
from core_pdf.impl.spec.s_07_syntax.stream import PdfStream
from core_pdf.impl.spec.s_08_graphics.matrix import multiply_affine
from core_pdf_compat._text_state import (
    IDENTITY_MATRIX,
    TextMachine,
    character_direction,
    ensure_line_break,
    legacy_base_table,
    number_operand,
    orientation,
    predefined_encoding_codec,
    type1_encoding_entries,
)
from core_pdf_compat.pypdf._cmap_scan import scan_to_unicode
from core_pdf_compat.pypdf._configuration import get_configuration
from core_pdf_compat.pypdf._font_scan import (
    font_logger,
    scan_cid_widths,
    scan_encoding,
    scan_simple_widths,
)
from core_pdf_compat.pypdf._glyph_names import extra_glyphs
from core_pdf_compat.pypdf.generic import FloatObject, IndirectObject, NumberObject, to_generic
lazy from core_pdf_compat.pypdf._charsets import SYMBOL_ENCODING, ZAPF_DINGBATS_ENCODING
lazy from core_pdf_compat.pypdf._core_metrics import core_font_widths
lazy from core_pdf_compat.pypdf._generic_content import inline_image_spans, visited_operation
lazy from core_pdf_compat.pypdf._layout import layout_text
lazy from core_pdf_compat.pypdf.errors import LimitReachedError, PdfReadError
lazy from core_pdf_cythonized._pypdf_text import PypdfGlyphs, PypdfTextWalker


def pypdf_data(stream: PdfStream) -> bytes:
    """A stream's decoded data, tolerant where pypdf is.

    core-pdf decodes strictly. A filter error falls back to the facade's filters, which follow
    pypdf: a broken Flate stream, for one, gives what decompresses, with pypdf's warning.
    """
    filters = stream.dictionary.get("Filter")
    first = filters[0] if isinstance(filters, list) and filters else filters
    if isinstance(first, PdfName) and recover_pdf_name(first) in {"LZWDecode", "LZW"}:
        from core_pdf_compat.pypdf.filters import decode_stream_data  # noqa: PLC0415

        # pypdf limits what LZW decompresses to; core-pdf does not.
        return decode_stream_data(to_generic(stream))
    try:
        data = stream.data
    except FilterError:
        from core_pdf_compat.pypdf.filters import decode_stream_data  # noqa: PLC0415

        return decode_stream_data(to_generic(stream))
    if (
        isinstance(first, PdfName)
        and recover_pdf_name(first) in {"FlateDecode", "Fl"}
        and len(data) == len(stream.raw_data)
        and data == stream.raw_data
    ):
        from core_pdf_compat.pypdf.filters import decode_stream_data  # noqa: PLC0415

        # core-pdf gives a stream that does not decompress, but reads like content, as it is.
        return decode_stream_data(to_generic(stream))
    if isinstance(first, PdfName) and recover_pdf_name(first) in {"ASCII85Decode", "A85"}:
        from core_pdf_compat.pypdf.filters import warn_missing_ascii85_end  # noqa: PLC0415

        # core-pdf supplies a missing end marker silently; pypdf warns.
        warn_missing_ascii85_end(bytes(stream.raw_data))
    return data


FONT_PROGRAM_KEYS = frozenset({"FontFile", "FontFile2", "FontFile3"})


def without_program(descriptor_holder: object) -> object:
    """A font dictionary whose descriptor carries no font program."""
    if not isinstance(descriptor_holder, dict):
        return descriptor_holder
    descriptor = descriptor_holder.get("FontDescriptor")
    if not isinstance(descriptor, dict):
        return descriptor_holder
    descriptor = {key: value for key, value in descriptor.items() if key not in FONT_PROGRAM_KEYS}
    return {**descriptor_holder, PdfName(b"FontDescriptor"): descriptor}


def without_font_programs(font: dict[object, object]) -> dict[object, object]:
    """A resolved font, and its descendants, whose descriptors carry no font program."""
    stripped = cast(dict[object, object], without_program(font))
    descendants = font.get("DescendantFonts")
    if not isinstance(descendants, (list, tuple)):
        return stripped
    return {
        **stripped,
        PdfName(b"DescendantFonts"): [without_program(item) for item in descendants],
    }


def decode_compact_program(font: dict[object, object]) -> None:
    """Decode a Type 1 font's compact (CFF) program, raising the FilterError of one that
    cannot be decoded: pypdf, which reads that program, does not read the font, where
    core's FontDecoder reads the font without it."""
    descriptor = font.get("FontDescriptor")
    font_file = descriptor.get("FontFile3") if isinstance(descriptor, dict) else None
    if isinstance(font_file, PdfStream) and recover_pdf_name(
        font_file.dictionary.get("Subtype") or ""
    ) in {"Type1C", "OpenType"}:
        _ = font_file.data


INLINE_IMAGE_START = re.compile(rb"(?<!\S)BI(?=\s)")


def content_operations(data: bytes) -> Iterator[ContentOperation]:
    """core-pdf's operations, read as pypdf's content stream parser reads them.

    An inline image ends where pypdf's parser ends it (only a stream with a BI is searched,
    and an image pypdf cannot read raises its error), and a malformed number is pypdf's.
    """
    return pypdf_numbers(core_operations(data))


def core_operations(data: bytes) -> Iterator[ContentOperation]:
    if b"BI" not in data or INLINE_IMAGE_START.search(data) is None:
        yield from lexed_operations(data)
        return
    position = 0
    for start, end, image in inline_image_spans(data):
        yield from lexed_operations(data[position:start])
        yield "BI", (image,)
        position = end
    yield from lexed_operations(data[position:])


# Delimiters pypdf's parser cannot start an object with, which core's skips.
STRAY_DELIMITERS = frozenset(b")]>}{")


class PypdfContentFallback(ContentFallback):
    """core-pdf's fallback for a token its scanner hands back, raising where pypdf does on a
    delimiter that starts no object, rather than skipping it."""

    __slots__ = ()

    def __call__(self, cursor: int) -> ContentOperation | Literal[False] | None:
        lexer = self.lexer
        start = lexer.skip_ignored_at(cursor)
        if start < lexer.data_len and lexer.raw_data[start] in STRAY_DELIMITERS:
            delimiter = bytes(lexer.raw_data[start : start + 1])
            raise PdfReadError(f"Invalid Elementary Object starting with {delimiter!r}")
        return super().__call__(cursor)


# pypdf reads a number in chunks of 16, then 32, then 64 bytes, and stops at 64.
NUMBER_LENGTH_LIMIT = 64
LONG_NUMBER = re.compile(rb"[+,\-.0-9]{48,}")
# LONG_NUMBER's characters as "0" and every other byte as a space, so that a run of 48 of
# them is a substring search: the pattern itself rereads each shorter run from every
# character in it.
NUMBER_CHARACTERS = bytes(48 if byte in b"+,-.0123456789" else 32 for byte in range(256))
LONG_NUMBER_RUN = b"0" * 48


def check_number_lengths(data: bytes) -> None:
    """Raise pypdf's LimitReachedError for a number it would read past 64 bytes.

    pypdf has read 48 bytes of a number without its end when it reads the next 64, which
    crosses the limit unless the data ends first. Only data with so long a run of number
    characters is read token by token, to see that the run starts a token.
    """
    if LONG_NUMBER_RUN not in data.translate(NUMBER_CHARACTERS):
        return
    lexer = PdfLexer(data)
    try:
        while True:
            token = parse_content_token(lexer)
            if token is None:
                return
            start = token.start
            run = LONG_NUMBER.match(data, start)
            if run is not None and len(data) - start >= NUMBER_LENGTH_LIMIT:
                read = 48 + min(64, len(data) - start - 48)
                raise LimitReachedError(
                    f"Read stream length of {read} exceeds maximum allowed length of "
                    f"{NUMBER_LENGTH_LIMIT}."
                )
    except PdfParseError:
        return
    finally:
        lexer.close()


def lexed_operations(data: bytes) -> Iterator[ContentOperation]:
    """iter_content_operations, with PypdfContentFallback and pypdf's number length limit."""
    check_number_lengths(data)
    return scanned_operations(data)


def scanned_operations(data: bytes) -> Iterator[ContentOperation]:
    lexer = PdfLexer(data)
    scanner = content_scanner(lexer)
    step = PypdfContentFallback(lexer, scanner.operands, None, None)
    scan = scanner.next_operation
    while True:
        scanner.pos = lexer.pos
        result = scan()
        if isinstance(result, tuple):
            lexer.pos = scanner.pos
            yield result
            continue
        operation = step(result)
        if operation is None:
            return
        if operation is not False:
            yield operation


class OperationReader:
    """Reads the operations PypdfTextWalker leaves, as content_operations does."""

    __slots__ = ("data", "lexer", "scanner", "step")

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.lexer: PdfLexer | None = None

    def __call__(self, position: int) -> tuple[str, tuple[Any, ...], int] | None:
        """The operation at position and its end, or None at the end of the data.

        The operator is "" for one core reads from a malformed number, which pypdf_numbers
        splits: its parts join the operations after it.
        """
        lexer = self.lexer
        if lexer is None:
            lexer = self.lexer = PdfLexer(self.data)
            self.scanner = content_scanner(lexer)
            self.step = PypdfContentFallback(lexer, self.scanner.operands, None, None)
        scanner = self.scanner
        lexer.pos = position
        while True:
            scanner.pos = lexer.pos
            result = scanner.next_operation()
            if isinstance(result, tuple):
                lexer.pos = scanner.pos
                operation = result
            else:
                step = self.step(result)
                if step is None:
                    return None
                if step is False:
                    continue
                operation = step
            operator, operands = operation
            if operator and operator[0] in NUMBER_START:
                return "", (), position
            check_operator_start(operator)
            return operator, operands, lexer.pos


def content_parts(data: bytes) -> list[bytes]:
    """The parts of the data between inline images, as core_operations reads them."""
    if b"BI" not in data or INLINE_IMAGE_START.search(data) is None:
        return [data]
    parts = []
    position = 0
    for start, end, _ in inline_image_spans(data):
        parts.append(data[position:start])
        position = end
    parts.append(data[position:])
    return parts


def remaining_operations(parts: list[bytes], position: int) -> Iterator[ContentOperation]:
    """content_operations from a position in the first part, whose number lengths are checked."""

    def operations() -> Iterator[ContentOperation]:
        yield from scanned_operations(parts[0][position:])
        for part in parts[1:]:
            yield "BI", ()
            yield from lexed_operations(part)

    return pypdf_numbers(operations())


NUMBER_START = frozenset("+-.0123456789")
# What pypdf's content stream parser reads an operator or a number from.
OPERATOR_START = frozenset(string.ascii_letters + "'\"") | NUMBER_START
# pypdf reads a number as the characters up to the first outside "+,-." and the digits.
NUMBER_PREFIX = re.compile(r"[+,\-.0-9]*")


def pypdf_number(text: str) -> int | float:
    """pypdf's NumberObject or FloatObject of the text: 0, with its warning, if malformed."""
    value = text.encode("latin-1")
    return float(FloatObject(value)) if b"." in value else int(NumberObject(value))


def check_operator_start(operator: str) -> None:
    if operator and operator[0] not in OPERATOR_START:
        # pypdf reads an object there, and none starts with that character.
        raise PdfReadError(
            f"Invalid Elementary Object starting with {operator[0].encode('latin-1')!r}"
        )


def pypdf_numbers(operations: Iterator[ContentOperation]) -> Iterator[ContentOperation]:
    """Split the operators core reads from a malformed number, as pypdf's parser does.

    Where pypdf reads a number, and then an operator after it if letters follow, core reads
    one operator: "5Tm", "1.2.3", "7-5". The number joins the operands of what follows.
    """
    pending: list[Any] = []
    for operator, operands in operations:
        check_operator_start(operator)
        if operator and operator[0] in NUMBER_START:
            prefix = NUMBER_PREFIX.match(operator)
            length = prefix.end() if prefix is not None else 0
            pending.extend(operands)
            pending.append(pypdf_number(operator[:length]))
            operator = operator[length:]
            if not operator:
                continue
            operands, pending = tuple(pending), []
        elif pending:
            operands, pending = (*pending, *operands), []
        yield operator, operands


@dataclass(slots=True)
class LegacyFont:
    decoder: FontDecoder
    cmap: ToUnicodeCMap | None
    widths: Mapping[int, float]
    default_width: float
    space_width: float
    natural_space_width: float
    synthetic_space_width: float
    space_code_bytes: bytes
    encoding_table: tuple[str, ...] | None
    encoding_codec: str | None
    character_map: dict[str, str]
    difference_fallbacks: dict[bytes, str]
    width_uses_source_code: bool
    # pypdf's layout mode skips the text of a Type3 font it cannot map to characters.
    interpretable: bool = True
    simple_byte_table: tuple[tuple[tuple[str, ...], float], ...] | None = None
    parts_cache: dict[bytes, tuple[tuple[str, ...], float]] | None = None
    walker_glyphs: PypdfGlyphs | None = None
    # Whether the font gives its space no width, so that space_width is the one
    # extract_text was given (200 unless the caller says otherwise).
    space_is_default: bool = False
    # Whether the " " pypdf inserts measures as the font's space (its space is code 32).
    synthetic_is_space: bool = False
    spaced: dict[float, LegacyFont] | None = None

    __hash__ = None  # type: ignore[assignment]

    def with_space_width(self, space_width: float) -> LegacyFont:
        """The font as pypdf reads it when extract_text is given space_width: a font
        without a width for its space takes that one. The copy measures its own text."""
        if not self.space_is_default or space_width == self.space_width:
            return self
        known = self.spaced
        if known is None:
            known = self.spaced = {}
        font = known.get(space_width)
        if font is None:
            font = known[space_width] = replace(
                self,
                space_width=space_width,
                synthetic_space_width=space_width
                if self.synthetic_is_space
                else self.synthetic_space_width,
                simple_byte_table=None,
                parts_cache=None,
                walker_glyphs=None,
                spaced=None,
            )
        return font

    def get_simple_byte_table(
        self, table: tuple[str, ...]
    ) -> tuple[tuple[tuple[str, ...], float], ...]:
        cached = self.simple_byte_table
        if cached is not None:
            return cached
        char_map_get = self.character_map.get
        widths_get = self.widths.get
        default_width = self.default_width
        space_byte = self.space_code_bytes[0] if len(self.space_code_bytes) == 1 else -1
        space_width = self.space_width
        built = tuple(
            (
                tuple(char_map_get(character, character) for character in table[code]),
                space_width if code == space_byte else float(int(widths_get(code, default_width))),
            )
            for code in range(256)
        )
        self.simple_byte_table = built
        return built

    def glyphs(self) -> PypdfGlyphs:
        """decode_parts for PypdfTextWalker."""
        glyphs = self.walker_glyphs
        if glyphs is None:
            table = None
            if not self.decoder.is_cid_font and self.encoding_table is not None:
                table = self.get_simple_byte_table(self.encoding_table)
            glyphs = self.walker_glyphs = PypdfGlyphs(table, character_direction)
        return glyphs

    def decode_parts(self, data: bytes) -> tuple[tuple[str, ...], float]:
        if not self.decoder.is_cid_font and self.encoding_table is not None:
            byte_table = self.get_simple_byte_table(self.encoding_table)
            if len(data) == 1:
                return byte_table[data[0]]
            cache = self.parts_cache
            if cache is None:
                cache = self.parts_cache = {}
            elif len(data) <= 16 and (cached_result := cache.get(data)) is not None:
                return cached_result
            parts = tuple(part for code in data for part in byte_table[code][0])
            width = sum(byte_table[code][1] for code in data)
            if len(data) <= 16 and len(cache) < 4096:
                cache[data] = (parts, width)
            return parts, width
        cache = self.parts_cache
        can_cache = len(data) <= 16 and self.decoder.unicode.cff_unicode_repair_index is None
        if can_cache:
            if cache is None:
                cache = self.parts_cache = {}
            elif (cached_result := cache.get(data)) is not None:
                return cached_result
        glyphs = self.decoder.decode_glyphs(data)
        width = sum(self.glyph_width(glyph) for glyph in glyphs)
        mapped_every_glyph = False
        if self.cmap is not None:
            mappings = self.cmap.mappings
            parts = tuple(
                mappings.get(glyph.code_bytes, self.glyph_text(glyph)) for glyph in glyphs
            )
            mapped_every_glyph = bool(glyphs) and all(
                glyph.code_bytes in mappings for glyph in glyphs
            )
            if not glyphs:
                parts = tuple(self.cmap.decode(data, preserve_nulls=True))
        elif self.encoding_codec is not None:
            try:
                decoded = data.decode(self.encoding_codec, "surrogatepass")
            except UnicodeDecodeError:
                # pypdf's fallback for odd byte counts and unmapped codes.
                decoded = data.decode(self.encoding_codec, "replace")
            parts = tuple(decoded)
            # pypdf measures each character it decoded, looked up as a code in /W.
            width = sum(
                self.space_width
                if character == " "
                else float(self.widths.get(ord(character), self.default_width))
                for character in decoded
            )
        else:
            parts = tuple(self.glyph_text(glyph) for glyph in glyphs)
        if not any(parts) and not mapped_every_glyph:
            parts = tuple(data.decode("latin-1"))
        if can_cache and cache is not None and len(cache) < 4096:
            cache[data] = (parts, width)
        return parts, width

    def layout_word(self, data: bytes) -> tuple[str, str]:
        """The characters pypdf's layout mode decodes the bytes to before its character map,
        which it measures and counts, and the one it takes for a space."""
        if not self.decoder.is_cid_font and self.encoding_table is not None:
            # pypdf measures a simple font's raw character codes.
            space = chr(self.space_code_bytes[0]) if len(self.space_code_bytes) == 1 else ""
            return data.decode("latin-1"), space
        space = cmap_key_character(self.space_code_bytes) if self.space_code_bytes else " "
        codec = self.encoding_codec or "utf-16-be"
        try:
            return data.decode(codec, "surrogatepass"), space
        except UnicodeDecodeError:
            return data.decode(codec, "replace"), space

    def glyph_width(self, glyph: Any) -> float:
        if (
            not self.decoder.is_cid_font
            and self.encoding_table is not None
            and len(glyph.code_bytes) == 1
        ):
            # pypdf measures the raw character code.
            if glyph.code_bytes == self.space_code_bytes:
                return self.space_width
            return float(int(self.widths.get(glyph.code_bytes[0], self.default_width)))
        if glyph.code_bytes == self.space_code_bytes:
            return self.space_width
        width_code = glyph.char_code if self.width_uses_source_code else glyph.width_code
        width = self.widths.get(width_code, self.default_width)
        return float(width if self.decoder.is_cid_font else int(width))

    def glyph_text(self, glyph: Any) -> str:
        fallback = self.difference_fallbacks.get(glyph.code_bytes)
        if fallback is not None and glyph.unicode in {"", "\ufffd"}:
            return fallback
        if glyph.unicode_source == "undefined" and len(glyph.code_bytes) == 1:
            return glyph.code_bytes.decode("latin-1")
        if glyph.split_unicode:
            return LIGATURE_TEXT_TO_CHAR.get(glyph.unicode, glyph.unicode)
        return glyph.unicode


# The fixed-pitch fonts among pypdf's built-in core font metrics, whose flags it
# uses for a font without /Widths or /FontDescriptor.
# The names pypdf keeps encodings under; a font without /Encoding whose /BaseFont is one
# of them is mapped through that table.
PYPDF_CHARSET_NAMES = frozenset(
    {
        "StandardEncoding",
        "WinAnsiEncoding",
        "MacRomanEncoding",
        "PDFDocEncoding",
        "Symbol",
        "ZapfDingbats",
    }
)


def pypdf_charset(name: str) -> list[str]:
    """pypdf's charset_encoding table of that name."""
    if name == "Symbol":
        return list(SYMBOL_ENCODING)
    if name == "ZapfDingbats":
        return list(ZAPF_DINGBATS_ENCODING)
    table = legacy_base_table(name)
    if name == "PDFDocEncoding":
        # pypdf's table leaves these codes undefined, and spells the ligatures as one.
        for code in (22, 127, 159, 173):
            table[code] = "\x00"
        table[147], table[148] = "\ufb01", "\ufb02"
    return table


REFERENCE_FIXED_PITCH_CORE_FONTS = frozenset(
    {
        "Courier",
        "Courier-Bold",
        "Courier-BoldOblique",
        "Courier-Oblique",
        "CourierNew",
        "CourierNew,Bold",
        "CourierNew,BoldItalic",
        "CourierNew,Italic",
    }
)


@cache
def reference_reads_cff_encodings() -> bool:
    """pypdf reads a CFF font program's built-in encoding only with fontTools."""
    return find_spec("fontTools") is not None


def reference_cff_encoding(data: bytes) -> dict[int, str]:
    """The custom built-in encoding fontTools reads from a CFF font program.

    pypdf maps the encoding fontTools decodes, so this follows fontTools rather
    than the CFF specification: later codes overwrite earlier ones, a format 0
    encoding never assigns code 0, and any malformed table yields nothing. A
    predefined Standard or Expert encoding is not mapped either.
    """
    try:
        cff = CFFFont(data)
        position = cff.dict_offset(16, default=0)
    except ValueError:
        return {}
    if cff.is_cid_keyed or position in {0, 1}:
        return {}
    names = dict(enumerate(CFF_STANDARD_STRINGS)) | {
        sid: name for name, sid in cff.custom_string_sids.items()
    }
    charset = {gid: names.get(sid) for sid, gid in cff.cid_to_gid.items()}
    program = cff.data
    encoding: dict[int, str | None] = {}
    try:
        raw_format = program[position]
        count = program[position + 1]
        position += 2
        if raw_format & 127 == 0:
            for gid in range(1, count + 1):
                code = program[position]
                position += 1
                if code != 0:
                    encoding[code] = charset[gid]
        elif raw_format & 127 == 1:
            gid = 1
            for _ in range(count):
                first, left = program[position], program[position + 1]
                position += 2
                if first + left > 255:
                    return {}
                for offset in range(left + 1):
                    encoding[first + offset] = charset[gid + offset]
                gid += left + 1
        else:
            return {}
        if raw_format & 128:
            supplements = program[position]
            position += 1
            for _ in range(supplements):
                code = program[position]
                sid = int.from_bytes(program[position + 1 : position + 3], "big")
                position += 3
                encoding[code] = names[sid]
    except IndexError, KeyError:
        return {}
    return {code: name for code, name in encoding.items() if name is not None}


def cmap_key_character(code: bytes) -> str:
    """The character pypdf keys a ToUnicode source code by."""
    return code.decode("charmap" if len(code) == 1 else "utf-16-be", "surrogatepass")


logger = logging.getLogger(__name__)

ALL_ORIENTATIONS = (0, 90, 180, 270)
DEFAULT_SPACE_WIDTH = 200.0


class FormInvocations:
    """How many form XObjects one page extraction has entered, across nesting levels.

    pypdf stops descending into them past Configuration.xform_maximum_invocations_per_extraction,
    and says so once.
    """

    __slots__ = ("count", "has_logged")

    def __init__(self) -> None:
        self.count = 0
        self.has_logged = False


FACADE_LOGGER = logging.getLogger("core_pdf_compat.pypdf")


class LogRecorder(logging.Handler):
    """Keeps the records logged while a font is read, to repeat them when it is reused."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


class LegacyTextCaches:
    __slots__ = ("fonts", "forms")

    def __init__(self) -> None:
        self.fonts: dict[int, tuple[object, LegacyFont | None, tuple[logging.LogRecord, ...]]] = {}
        self.forms: dict[int, tuple[PdfStream, str]] = {}


class FontLeftOut(Exception):  # noqa: N818
    """A font pypdf leaves out of the page's fonts, without caching it."""


@dataclass(frozen=True, slots=True)
class TextOptions:
    """The extract_text arguments. ``reader`` turns visited objects into pypdf's."""

    orientations: tuple[int, ...] = ALL_ORIENTATIONS
    visitor_operand_before: Callable[[Any, Any, Any, Any], None] | None = None
    visitor_operand_after: Callable[[Any, Any, Any, Any], None] | None = None
    visitor_text: Callable[[Any, Any, Any, Any, Any], None] | None = None
    reader: Any = None
    layout: bool = False
    # The width pypdf gives the space of a font that has none for it.
    space_width: float = DEFAULT_SPACE_WIDTH

    @property
    def has_visitor(self) -> bool:
        return (
            self.visitor_text is not None
            or self.visitor_operand_before is not None
            or self.visitor_operand_after is not None
        )

    @property
    def is_plain(self) -> bool:
        return self == TextOptions(reader=self.reader)


VISITORS = ("visitor_operand_before", "visitor_operand_after", "visitor_text")


def counting_visitors(options: TextOptions) -> tuple[TextOptions, dict[str, int]]:
    """The options with each visitor counting the calls it gets, and the counts."""
    counts = dict.fromkeys(VISITORS, 0)

    def counting(name: str, visitor: Callable[..., None]) -> Callable[..., None]:
        def visit(*arguments: Any) -> None:
            counts[name] += 1
            visitor(*arguments)

        return visit

    visitors: dict[str, Any] = {
        name: counting(name, visitor)
        for name in VISITORS
        if (visitor := getattr(options, name)) is not None
    }
    return replace(options, **visitors), counts


def resuming_visitors(options: TextOptions, counts: Mapping[str, int]) -> TextOptions:
    """The options with each visitor left uncalled for the calls an extraction that failed
    had made to it, so that reading the page again gives a visitor each call once."""

    def resuming(visitor: Callable[..., None], made: int) -> Callable[..., None]:
        left = made

        def visit(*arguments: Any) -> None:
            nonlocal left
            if left:
                left -= 1
            else:
                visitor(*arguments)

        return visit

    visitors: dict[str, Any] = {
        name: resuming(visitor, counts[name])
        for name in VISITORS
        if (visitor := getattr(options, name)) is not None and counts[name]
    }
    return replace(options, **visitors) if visitors else options


class UnknownFont:
    """pypdf's "Unknown" font, for a Tf naming no font it read: every code shows as U+FFFD."""

    space_width = 250.0
    synthetic_space_width = 250.0
    default_width = 500.0
    space_code_bytes = b" "
    widths: Mapping[int, float] = {}

    def decode_parts(self, data: bytes) -> tuple[tuple[str, ...], float]:
        return ("\ufffd",) * len(data), 500.0 * len(data)

    def glyphs(self) -> PypdfGlyphs:
        return PypdfGlyphs(None, character_direction)


UNKNOWN_FONT = UnknownFont()


class LegacyTextExtractor(TextMachine[LegacyFont | UnknownFont]):
    def __init__(
        self,
        page: Any,
        resources: object | None = None,
        known_forms: set[int] | None = None,
        caches: LegacyTextCaches | None = None,
        invocations: FormInvocations | None = None,
        options: TextOptions | None = None,
    ) -> None:
        self.page = page
        self.options = TextOptions() if options is None else options
        self.memo_cm = list(IDENTITY_MATRIX)
        self.memo_tm = list(IDENTITY_MATRIX)
        self.font_name: str | None = None
        # The font named at each q, for Q to give back.
        self.font_names: list[str | None] = []
        self.document = page.document
        self.resources = resources if resources is not None else page.resources
        self.known_forms = known_forms if known_forms is not None else set()
        self.caches = caches if caches is not None else LegacyTextCaches()
        self.invocations = invocations if invocations is not None else FormInvocations()
        super().__init__(self.collect_fonts(self.resources))

    def collect_fonts(self, resources: object) -> dict[str, LegacyFont]:
        resolver = self.document.resolver
        resolved_resources = resolver.as_dict(resources)
        if resolved_resources is None:
            return {}
        raw_fonts = resolver.dict_at(resolved_resources, "Font")
        if raw_fonts is None:
            return {}
        fonts: dict[str, LegacyFont] = {}
        font_cache = self.caches.fonts
        as_dict = resolver.as_dict
        for resource_name, raw_font in raw_fonts.items():
            font = as_dict(raw_font)
            if font is None:
                if self.options.layout and self._reads_as_none(raw_font):
                    # pypdf's layout mode skips what is not a font dictionary, a null among
                    # them, but fails on a reference its reader reads as Python's None.
                    raise AttributeError("'NoneType' object has no attribute 'get_object'")
                continue
            known = font_cache.get(id(font))
            if known is None or known[0] is not font:
                recorder = LogRecorder()
                FACADE_LOGGER.addHandler(recorder)
                try:
                    legacy = self.legacy_font(font)
                except FontLeftOut:
                    continue
                finally:
                    FACADE_LOGGER.removeHandler(recorder)
                known = font_cache[id(font)] = (font, legacy, tuple(recorder.records))
            else:
                # pypdf reads every font afresh for each extraction, warning each time.
                for record in known[2]:
                    logging.getLogger(record.name).handle(record)
            if known[1] is not None:
                fonts[str(resource_name)] = known[1].with_space_width(self.options.space_width)
        return fonts

    def _reads_as_none(self, raw: object) -> bool:
        """Whether the facade reader, which reads objects as pypdf's does, gives None."""
        value = to_generic(raw, self.options.reader)
        if isinstance(value, IndirectObject):
            return value.get_object() is None
        return value is None

    def legacy_font(self, font: dict[object, object]) -> LegacyFont | None:
        resolve = self.document.resolver.resolve
        reader = self.options.reader

        def present(value: object) -> Any:
            return to_generic(value, reader)

        scan_encoding(font, resolve, present)
        subtype = recover_pdf_name(font.get("Subtype") or "")
        if subtype not in {"Type1", "MMType1", "TrueType", "Type3"}:
            # pypdf ignores a missing or malformed /DescendantFonts array.
            descendants = self.document.resolver.resolve(font.get("DescendantFonts"))
            if "DescendantFonts" in font and not isinstance(descendants, (list, tuple)):
                font_logger.warning(
                    "Expected an array for /DescendantFonts, got %s. Ignoring it.",
                    present(descendants),
                )
        elif self.interpretable(font, subtype):
            scan_simple_widths(font, resolve, present)
        try:
            self.read_font_programs(font, subtype)
        except (AttributeError, TypeError) as error:
            # pypdf's plain extraction leaves out a font it fails to read so, and reads it
            # again for the next page; its layout mode fails.
            if self.options.layout:
                raise
            raise FontLeftOut from error
        try:
            resolved_font = self.document.resolver.resolve_font_dict(font)
            try:
                if subtype in {"Type1", "MMType1"}:
                    decode_compact_program(resolved_font)
                decoder = FontDecoder(resolved_font)
            except FilterError:
                # pypdf does not read a composite font's program, so one that cannot be
                # decoded leaves the font usable, read without its program.
                if subtype in {"Type1", "MMType1", "TrueType", "Type3"}:
                    raise
                decoder = FontDecoder(without_font_programs(resolved_font))
            except TypeError, ValueError:
                raise
            except Exception:  # noqa: BLE001
                # The font program is one fontTools cannot read; pypdf never reads it.
                decoder = FontDecoder(without_font_programs(resolved_font))
        except TypeError, ValueError:
            return None
        cmap: ToUnicodeCMap | None = None
        to_unicode = self.document.resolver.resolve(font.get("ToUnicode"))
        if isinstance(to_unicode, PdfStream):
            data = pypdf_data(self.document.resolver.resolve_stream(to_unicode))
            scan_to_unicode(data)
            try:
                cmap = ToUnicodeCMap(data)
            except ValueError:
                cmap = None
        if subtype not in {"Type1", "MMType1", "TrueType", "Type3"} and isinstance(
            descendants, (list, tuple)
        ):
            reader = self.options.reader
            walked: dict[int, float] = {}
            irregular = False
            for descendant in descendants:
                resolved = resolve(descendant)
                if isinstance(resolved, dict):
                    irregular |= scan_cid_widths(
                        resolved, resolve, lambda value: to_generic(value, reader), walked
                    )
            # A malformed /W is read as pypdf walks it, which core-pdf does differently.
            reference_widths = walked if irregular else None
        else:
            reference_widths = None
        encoding_table, encoding_codec, character_map = self.legacy_encoding(font, decoder)
        if encoding_table is not None and cmap is not None:
            # pypdf's character map is the ToUnicode CMap, keyed by each code read as text,
            # and its encoding maps each code the CMap maps (up to 255) to the code itself.
            table = list(encoding_table)
            for code in cmap.mappings:
                number = int.from_bytes(code, "big")
                if number <= 255:
                    table[number] = chr(number)
            encoding_table = tuple(table)
            character_map = {
                cmap_key_character(code): value for code, value in cmap.mappings.items()
            }
        raw_encoding = self.document.resolver.resolve(font.get("Encoding"))
        width_uses_source_code = decoder.is_cid_font and isinstance(raw_encoding, PdfStream)
        encoding_is_mapping = self.encoding_is_mapping(font)
        space_code = (
            self.resolve_cid_space_code(cmap)
            if decoder.is_cid_font
            else self.resolve_space_code(character_map, encoding_table, encoding_is_mapping)
        )
        if not decoder.is_cid_font and encoding_table is not None:
            reference_widths = self.pypdf_simple_widths(font, list(encoding_table))
        widths, default_width, space_width, fixed_pitch = self.font_widths(
            font, decoder, cmap, space_code, reference_widths
        )
        # pypdf overrides a zero space width for plain extraction only.
        raw_space = widths.get(space_code) if space_code is not None else None
        space_is_default = not (raw_space if decoder.is_cid_font else int(raw_space or 0))
        natural_space_width = space_width
        if space_width == DEFAULT_SPACE_WIDTH:
            natural_space_width = default_width if fixed_pitch else float(default_width // 2)
        if decoder.is_cid_font:
            space_code_bytes = next(
                (
                    code
                    for code, mapped in (cmap.mappings.items() if cmap is not None else ())
                    if mapped == " "
                ),
                b"\x00 " if encoding_codec == "utf-16-be" else b" ",
            )
        else:
            space_code_bytes = bytes((space_code,)) if space_code is not None else b""
        synthetic_space_width = self.resolve_synthetic_space_width(
            space_code, widths, default_width, space_width, cid=decoder.is_cid_font
        )
        return LegacyFont(
            decoder,
            cmap,
            widths,
            default_width,
            space_width,
            natural_space_width,
            synthetic_space_width,
            space_code_bytes,
            encoding_table,
            encoding_codec,
            character_map,
            self.difference_fallbacks(font),
            width_uses_source_code,
            self.interpretable(font, subtype),
            space_is_default=space_is_default,
            synthetic_is_space=space_code == 32,
        )

    def read_font_programs(self, font: dict[object, object], subtype: str | None) -> None:
        """Read the font programs as pypdf's Font.from_font_resource reads them.

        pypdf gets each /FontFile* object of the font's descriptors (the descendants' for a
        composite font), so an object its reader cannot read fails the extraction, and a
        descriptor with two programs fails it with PdfReadError.
        """
        resolve = self.document.resolver.resolve
        if subtype in {"Type1", "MMType1", "TrueType", "Type3"}:
            if not self.interpretable(font, subtype):
                return
            holders: list[object] = [font]
        else:
            descendants = resolve(font.get("DescendantFonts"))
            holders = list(descendants) if isinstance(descendants, (list, tuple)) else []
        for holder in holders:
            resolved = resolve(holder)
            descriptor = (
                resolve(resolved.get("FontDescriptor")) if isinstance(resolved, dict) else None
            )
            if isinstance(descriptor, dict):
                self.read_descriptor_programs(descriptor)

    def read_descriptor_programs(self, descriptor: dict[object, object]) -> None:
        reader = self.options.reader
        found = False
        for key in ("FontFile", "FontFile2", "FontFile3"):
            if key not in descriptor:
                continue
            if found:
                shown = to_generic(descriptor, reader) if reader is not None else descriptor
                raise PdfReadError(f"More than one /FontFile found in {shown}")
            value = descriptor[key]
            if reader is not None and isinstance(value, PdfReference):
                try:
                    reader.get_object(
                        IndirectObject(value.object_number, value.generation_number, reader)
                    )
                except PdfReadError:
                    # pypdf warns and reads the font without its program.
                    continue
            found = True

    def interpretable(self, font: dict[object, object], subtype: str | None) -> bool:
        """pypdf's test: a Type3 font without /ToUnicode needs only glyph names it knows."""
        if subtype != "Type3" or "ToUnicode" in font:
            return True
        char_procs = self.document.resolver.resolve(font.get("CharProcs"))
        if not isinstance(char_procs, dict):
            return True
        return all(
            self.legacy_glyph_name(recover_pdf_name(name) or str(name), unknown="")
            for name in char_procs
        )

    @staticmethod
    def resolve_synthetic_space_width(
        space_code: int | None,
        widths: Mapping[int, float],
        default_width: float,
        space_width: float,
        *,
        cid: bool,
    ) -> float:
        # pypdf inserts a literal " ": it measures as the font's space only
        # when that is code 32, and otherwise as the width of code 32.
        if space_code == 32:
            return space_width
        width = widths.get(32, default_width)
        return float(width if cid else int(width))

    @staticmethod
    def resolve_cid_space_code(cmap: ToUnicodeCMap | None) -> int:
        # pypdf's space is the first ToUnicode entry for one, else code 32.
        mapped = next(
            (
                code
                for code, value in (cmap.mappings.items() if cmap is not None else ())
                if value == " "
            ),
            None,
        )
        return int.from_bytes(mapped, "big") if mapped is not None else 32

    @staticmethod
    def resolve_space_code(
        character_map: Mapping[str, str],
        encoding_table: tuple[str, ...] | None,
        encoding_is_mapping: bool,
    ) -> int | None:
        # pypdf takes the first entry for a space in its character map (the ToUnicode CMap,
        # or else the map read from a Type1 font program), then the first code its encoding
        # maps to a space.
        key = next((key for key, value in character_map.items() if value == " "), None)
        if key is not None:
            # Simple fonts compare the key with single-byte codes.
            return ord(key) if len(key) == 1 and ord(key) < 256 else None
        if encoding_is_mapping and encoding_table is not None:
            encoded = next(
                (code for code, value in enumerate(encoding_table) if value == " "), None
            )
            if encoded is not None:
                return encoded
        return 32

    def encoding_is_mapping(self, font: dict[object, object]) -> bool:
        """Whether pypdf's encoding of the simple font is a table (else a codec name)."""
        encoding = self.document.resolver.resolve(font.get("Encoding"))
        if isinstance(encoding, PdfName):
            # Only a predefined CMap's name is a codec; any other name a table.
            name = recover_pdf_name(encoding) or ""
            return name in PYPDF_CHARSET_NAMES or predefined_encoding_codec(name) is None
        if isinstance(encoding, PdfString):
            return b"-UCS2-" not in bytes(encoding.data)
        # Without /Encoding, a dictionary or anything else, it is a table.
        return True

    def legacy_encoding(
        self, font: dict[object, object], decoder: FontDecoder
    ) -> tuple[tuple[str, ...] | None, str | None, dict[str, str]]:
        if decoder.is_cid_font:
            encoding = self.document.resolver.resolve(font.get("Encoding"))
            encoding_name = recover_pdf_name(encoding) if isinstance(encoding, PdfName) else None
            codec = predefined_encoding_codec(encoding_name or "")
            if codec is None and encoding_name is not None:
                # pypdf decodes a composite font with an encoding name it lacks as UTF-16BE.
                codec = "utf-16-be"
            return None, codec, {}
        table = self.base_table(font)
        character_map: dict[str, str] = {}

        for code, name in decoder.encoding.differences.items():
            if 0 <= code <= 255:
                table[code] = self.glyph_name_to_unicode(name) or f"/{name}"

        subtype = recover_pdf_name(font.get("Subtype") or "")
        descriptor = self.document.resolver.resolve(font.get("FontDescriptor"))
        if subtype == "Type1" and font.get("ToUnicode") is None and isinstance(descriptor, dict):
            character_map.update(self.font_file_character_map(descriptor))
            for character in character_map:
                table[ord(character)] = character
        return tuple(table), None, character_map

    def base_table(self, font: dict[object, object]) -> list[str]:
        """The table pypdf's _parse_encoding starts a simple font from, before /Differences."""
        resolve = self.document.resolver.resolve
        encoding = resolve(font.get("Encoding"))
        if encoding is None:
            # Without /Encoding, a font named after one of pypdf's encodings (Symbol,
            # ZapfDingbats) uses it, and any other StandardEncoding.
            base_font = recover_pdf_name(font.get("BaseFont") or "")
            if base_font in PYPDF_CHARSET_NAMES:
                return pypdf_charset(str(base_font))
            return pypdf_charset("StandardEncoding")
        if isinstance(encoding, PdfName):
            name = recover_pdf_name(encoding)
            if name in PYPDF_CHARSET_NAMES:
                return pypdf_charset(str(name))
            # A name pypdf has no table for gets StandardEncoding.
            return pypdf_charset("StandardEncoding")
        base = resolve(encoding.get("BaseEncoding")) if isinstance(encoding, dict) else None
        name = recover_pdf_name(base) if isinstance(base, PdfName) else None
        return pypdf_charset(str(name) if name in PYPDF_CHARSET_NAMES else "StandardEncoding")

    def font_file_character_map(self, descriptor: dict[object, object]) -> dict[str, str]:
        # pypdf reads the built-in encoding of the first of a /FontFile (Type 1) program and
        # a /FontFile3 of subtype Type1C (CFF, with fontTools) that is a stream.
        resolve = self.document.resolver.resolve
        font_file = resolve(descriptor.get("FontFile"))
        if isinstance(font_file, PdfStream):
            return self.type1_character_map(font_file)
        font_file = resolve(descriptor.get("FontFile3"))
        if (
            isinstance(font_file, PdfStream)
            and recover_pdf_name(font_file.dictionary.get("Subtype") or "") == "Type1C"
            and reference_reads_cff_encodings()
        ):
            return self.cff_character_map(font_file)
        return {}

    def cff_character_map(self, font_file: PdfStream) -> dict[str, str]:
        encoding = reference_cff_encoding(self.document.resolver.resolve_stream(font_file).data)
        result: dict[str, str] = {}
        for code, name in sorted(encoding.items()):
            if not name or name == ".notdef":
                continue
            mapped = self.glyph_name_to_unicode(name)
            if mapped:
                result[chr(code)] = mapped
        return result

    def type1_character_map(self, font_file: PdfStream) -> dict[str, str]:
        data = self.document.resolver.resolve_stream(font_file).data
        clear_text = data.split(b"eexec\n", 1)[0]
        encoding_parts = clear_text.split(b"/Encoding")
        if len(encoding_parts) < 2:
            return {}
        result: dict[str, str] = {}
        for code, name in type1_encoding_entries(encoding_parts[1]):
            mapped = self.glyph_name_to_unicode(name)
            if mapped:
                result[chr(code)] = mapped
        return result

    @classmethod
    def glyph_name_to_unicode(cls, name: str) -> str | None:
        """pypdf's _glyph_name_to_unicode: the glyph list's character, or a uniXXXX or uXXXX
        name's code point."""
        mapped = cls.legacy_glyph_name(name, unknown="")
        if mapped:
            return mapped
        if name.startswith("uni"):
            code_point = name[3:]
        elif name.startswith("u"):
            code_point = name[1:]
        else:
            return None
        try:
            return chr(int(code_point, 16))
        except ValueError:
            return None

    @staticmethod
    def legacy_glyph_name(name: str, *, unknown: str | None = None) -> str:
        # pypdf's adobe_glyphs: the Adobe Glyph List and its additions.
        if name == ".notdef":
            return "□"
        if name.startswith("a") and name[1:].isdecimal():
            code = int(name[1:])
            if 0 <= code <= 255:
                return chr(code)
        mapped = extra_glyphs().get(name)
        if mapped is None:
            mapped = GLYPH_DATA.get(name)
        if mapped is not None:
            return mapped
        return f"/{name}" if unknown is None else unknown

    def difference_fallbacks(self, font: dict[object, object]) -> dict[bytes, str]:
        encoding = self.document.resolver.resolve(font.get("Encoding"))
        differences = (
            self.document.resolver.resolve(encoding.get("Differences"))
            if isinstance(encoding, dict)
            else None
        )
        if not isinstance(differences, (list, tuple)):
            return {}
        result: dict[bytes, str] = {}
        code: int | None = None
        for item in differences:
            if isinstance(item, (int, float)):
                code = int(item)
                continue
            if code is None or not 0 <= code <= 255:
                continue
            name = str(item)
            if name.isdecimal():
                result[bytes((code,))] = f"/{name}"
            code += 1
        return result

    def font_widths(
        self,
        font: dict[object, object],
        decoder: FontDecoder,
        cmap: ToUnicodeCMap | None,
        space_code: int | None,
        reference_widths: Mapping[int, float] | None = None,
    ) -> tuple[Mapping[int, float], float, float, bool]:
        widths = decoder.metrics.widths if reference_widths is None else reference_widths
        fixed_pitch = False
        if decoder.is_type3:
            char_procs = self.document.resolver.resolve(font.get("CharProcs"))
            if (
                cmap is None
                and isinstance(char_procs, dict)
                and any(
                    not self.legacy_glyph_name(recover_pdf_name(name) or str(name), unknown="")
                    for name in char_procs
                )
            ):
                return {}, 500.0, DEFAULT_SPACE_WIDTH, False
            # pypdf uses the raw /Widths of a Type3 font, unscaled by /FontMatrix.

        default_width = decoder.metrics.default_width
        if not decoder.is_cid_font:
            descriptor = self.document.resolver.resolve(font.get("FontDescriptor"))
            missing_width = (
                self.document.resolver.resolve(descriptor.get("MissingWidth"))
                if isinstance(descriptor, dict)
                else None
            )
            if isinstance(descriptor, dict):
                flags = self.document.resolver.resolve(descriptor.get("Flags"))
            else:
                base_font = recover_pdf_name(font.get("BaseFont") or "")
                fixed = font.get("Widths") is None and base_font in REFERENCE_FIXED_PITCH_CORE_FONTS
                flags = 1 if fixed else 0
            fixed_pitch = bool(int(flags or 0) & 1)
            positive_widths = [int(width) for _, width in widths.items() if int(width) > 0]
            raw_space = widths.get(space_code) if space_code is not None else None
            space = int(raw_space) if raw_space is not None else 0
            if isinstance(missing_width, (int, float)) and missing_width:
                default_width = float(int(missing_width))
            elif space:
                default_width = float(space if fixed_pitch else 2 * space)
            elif positive_widths:
                default_width = float(sum(positive_widths) // len(positive_widths))
            else:
                default_width = 500.0

        if decoder.is_cid_font and space_code is not None:
            default_width = self.cid_default_width(font, widths, space_code)
        if decoder.is_cid_font:
            fixed_pitch = self.cid_fixed_pitch(font)
        width = widths.get(space_code) if space_code is not None else None
        legacy_width = width if decoder.is_cid_font else int(width or 0)
        if legacy_width:
            return widths, default_width, float(legacy_width), fixed_pitch
        return widths, default_width, DEFAULT_SPACE_WIDTH, fixed_pitch

    def pypdf_simple_widths(self, font: dict[object, object], table: list[str]) -> dict[int, float]:
        """A simple font's widths as pypdf reads them: its /Widths, else those of the core font
        it names, by the characters its encoding gives; keyed by character code.
        """
        if font.get("Widths") is not None:
            return self.raw_simple_widths(font)
        core = core_font_widths(recover_pdf_name(font.get("BaseFont") or "") or "")
        if core is None:
            return {}
        return {
            code: float(core[character])
            for code, character in enumerate(table)
            if character in core
        }

    def raw_simple_widths(self, font: dict[object, object]) -> dict[int, float]:
        resolve = self.document.resolver.resolve
        raw_widths = resolve(font.get("Widths"))
        first_char = resolve(font.get("FirstChar", 0))
        if (
            not isinstance(raw_widths, (list, tuple))
            or isinstance(first_char, bool)
            or not isinstance(first_char, (int, float))
            or first_char < 0
        ):
            return {}
        widths: dict[int, float] = {}
        for code, raw_width in enumerate(raw_widths, start=int(first_char)):
            if code > 255:
                break  # A simple font's codes are single bytes.
            width = resolve(raw_width)
            if isinstance(width, (int, float)) and not isinstance(width, bool):
                widths[code] = float(int(width))
        return widths

    def cid_fixed_pitch(self, font: dict[object, object]) -> bool:
        """pypdf's fixed pitch flag of a composite font: its last descendant's descriptor's."""
        resolve = self.document.resolver.resolve
        descendants = resolve(font.get("DescendantFonts"))
        flags: object = 32
        for descendant in descendants if isinstance(descendants, (list, tuple)) else ():
            resolved = resolve(descendant)
            descriptor = (
                resolve(resolved.get("FontDescriptor")) if isinstance(resolved, dict) else None
            )
            flags = resolve(descriptor.get("Flags", 32)) if isinstance(descriptor, dict) else 32
        return isinstance(flags, int) and bool(flags & 1)

    def cid_default_width(
        self, font: dict[object, object], widths: Mapping[int, float], space_code: int
    ) -> float:
        # pypdf takes a nonzero /DW, else derives the default from the space
        # width (doubled unless fixed pitch) or the average width.
        resolve = self.document.resolver.resolve
        descendants = resolve(font.get("DescendantFonts"))
        descendant = (
            self.document.resolver.as_dict(descendants[0])
            if isinstance(descendants, (list, tuple)) and descendants
            else None
        )
        if descendant is None:
            return 500.0
        default = resolve(descendant.get("DW"))
        if isinstance(default, (int, float)) and not isinstance(default, bool) and default:
            return float(default)
        if not widths:
            return 500.0
        descriptor = resolve(descendant.get("FontDescriptor"))
        flags = resolve(descriptor.get("Flags")) if isinstance(descriptor, dict) else 0
        space = widths.get(space_code, 0)
        if space:
            return float(space if int(flags or 0) & 1 else int(2 * space))
        positive = [width for width in widths.values() if width > 0]
        return float(sum(positive) // len(positive)) if positive else 500.0

    def font_resource(self) -> Any:
        """The current font as pypdf's dictionary, which visitors receive."""
        if self.font_name is None:
            return None
        resolver = self.document.resolver
        resources = resolver.as_dict(self.resources)
        fonts = None if resources is None else resolver.dict_at(resources, "Font")
        font = None if fonts is None else resolver.as_dict(fonts.get(self.font_name))
        return to_generic(font, self.options.reader) if font is not None else None

    def visit(
        self, text: str, cm: list[float] | None = None, tm: list[float] | None = None
    ) -> None:
        visitor = self.options.visitor_text
        if visitor is not None:
            cm, tm = cm or self.memo_cm, tm or self.memo_tm
            visitor(text, cm, tm, self.font_resource(), self.font_size)

    def remember_position(self) -> None:
        if self.options.visitor_text is not None:
            self.memo_cm = self.cm.copy()
            self.memo_tm = self.tm.copy()

    def flush(self) -> None:
        self.visit(self.text)
        super().flush()
        self.remember_position()

    def add_directional(self, value: str) -> None:
        pending = self.text
        rtl = self.rtl
        super().add_directional(value)
        if self.rtl != rtl:
            self.visit(pending, self.cm, self.tm)

    def visible(self) -> bool:
        current = multiply_affine(self.tm, self.cm)
        return orientation(current) in self.options.orientations

    def positioned(self, string_width: float, *, known_visible: bool = False) -> None:
        if not known_visible and not self.visible():
            return
        text, parts = self.text, len(self.output_parts)
        super().positioned(string_width)
        if len(self.output_parts) > parts:
            self.visit(text + "\n")
        if not text or not self.text:
            self.remember_position()

    def show(self, data: bytes, *, known_visible: bool = False) -> None:
        if not known_visible and not self.visible():
            self.actual_height = self.font_size
            return
        if self.font is None:
            parts, width = tuple(data.decode("latin-1")), len(data) * 500.0
        else:
            parts, width = self.font.decode_parts(data)
        self.add_directional_parts(parts)
        self.accumulated_width += width * self.font_size
        self.actual_height = self.font_size
        self.positioned(0.0, known_visible=True)

    def show_name(self, name: PdfName) -> None:
        """pypdf shows a name operand as its own text, slash included, without the font."""
        if not self.visible():
            self.actual_height = self.font_size
            return
        text = "/" + (recover_pdf_name(name) or "")
        width = 0.0
        if self.font is None:
            width = len(text) * 500.0
        else:
            font = self.font
            space = font.space_code_bytes.decode("latin-1")
            width = sum(
                font.space_width
                if character == space
                else float(int(font.widths.get(ord(character), font.default_width)))
                for character in text
            )
        self.text += text
        self.accumulated_width += width * self.font_size
        self.actual_height = self.font_size
        self.positioned(0.0, known_visible=True)

    def move_text(self, tx: float, ty: float) -> None:
        self.tm[4] += tx * self.tm[0] + ty * self.tm[2]
        self.tm[5] += tx * self.tm[1] + ty * self.tm[3]
        self.positioned(self.accumulated_width / 1000.0)
        self.accumulated_width = 0.0

    def process(self, operator: str, operands: tuple[object, ...]) -> None:
        if operator == "q":
            self.font_names.append(self.font_name)
        elif operator == "Q" and self.font_names:
            # pypdf's Q restores the font dictionary its visitors are given.
            self.font_name = self.font_names.pop()
        if self.apply_state_operator(operator, operands):
            if operator == "cm":
                # pypdf remembers the matrices again once cm has changed them.
                self.remember_position()
            return
        match operator:
            case "Tf":
                if self.text:
                    self.flush()
                else:
                    self.remember_position()
                font = self.fonts.get(str(operands[0])) if operands else None
                # pypdf shows the text of a font it cannot find with its "Unknown" font.
                self.font = UNKNOWN_FONT if font is None else font
                self.font_name = str(operands[0]) if font is not None else None
                self.half_space_width = self.font.space_width / 2.0
                with suppress(IndexError, TypeError, ValueError):
                    self.font_size = float(operands[1])  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            case "Td":
                self.move_text(number_operand(operands, 0, 0.0), number_operand(operands, 1, 0.0))
            case "TD" if len(operands) >= 2:
                # A non-numeric ty leaves the leading as it is.
                ty = operands[1]
                if isinstance(ty, (int, float)) and not isinstance(ty, bool):
                    self.process("TL", (-ty,))
                self.process("Td", operands)
            case "Tm":
                try:
                    values = [float(value) for value in operands[:6]]  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
                except TypeError, ValueError:
                    values = []
                self.tm = values if len(values) == 6 else list(IDENTITY_MATRIX)
                self.positioned(self.accumulated_width / 1000.0)
                self.accumulated_width = 0.0
            case "T*":
                self.move_text(0.0, -self.leading)
            case "Tj":
                value = operands[0] if operands else None
                if isinstance(value, PdfString):
                    self.show(bytes(value.data))
                elif isinstance(value, PdfName):
                    self.show_name(value)
                else:
                    # pypdf shows nothing for a missing or non-string operand
                    # but still applies its positioning check.
                    self.positioned(0.0)
            case "TJ" if operands and isinstance(operands[0], list):
                threshold = self.half_space_width * 0.95
                is_visible: bool | None = None
                for item in operands[0]:
                    match item:
                        case PdfString(data=data):
                            if is_visible is None:
                                is_visible = self.visible()
                            if is_visible:
                                self.show(
                                    data if type(data) is bytes else bytes(data), known_visible=True
                                )
                            else:
                                self.actual_height = self.font_size
                        case bool():
                            pass
                        case int() | float() if (
                            abs(float(item)) >= threshold
                            and self.text
                            and not self.text.endswith(" ")
                        ):
                            # pypdf shows a str " ", which it appends whatever the direction.
                            if is_visible is None:
                                is_visible = self.visible()
                            if is_visible:
                                self.text += " "
                                self.accumulated_width += (
                                    self.font.synthetic_space_width
                                    if self.font is not None
                                    else 250.0
                                ) * self.font_size
                                self.actual_height = self.font_size
                                self.positioned(0.0, known_visible=True)
                            else:
                                self.actual_height = self.font_size
            case "'":
                self.process("T*", ())
                self.process("Tj", operands)
            case '"' if len(operands) >= 3:
                self.process("T*", ())
                self.process("Tj", operands[2:3])

    def extract(
        self, streams: tuple[PdfStream, ...] | None = None, data: bytes | None = None
    ) -> str:
        if data is None:
            content_streams = streams if streams is not None else self.page.content_streams
            data = b"\n".join(pypdf_data(stream) for stream in content_streams)
        if not self.options.has_visitor:
            return self.extract_unvisited(data)
        parsed = list(content_operations(data))
        before, after = self.options.visitor_operand_before, self.options.visitor_operand_after
        for operator, operands in parsed:
            if before is not None or after is not None:
                visited_operator, visited_operands = visited_operation(operator, operands)
            if before is not None:
                before(visited_operator, visited_operands, self.cm, self.tm)
            self.apply(operator, operands)
            if after is not None:
                after(visited_operator, visited_operands, self.cm, self.tm)
        if self.text:
            self.flush()
        return "".join(self.output_parts)

    def extract_unvisited(self, data: bytes) -> str:
        """extract() with the compiled loop, which calls no visitor."""
        walker = PypdfTextWalker(
            self, self.options.orientations, self.find_font, character_direction
        )
        parts = content_parts(data)
        for index, part in enumerate(parts):
            check_number_lengths(part)
            position = walker.walk(part, OperationReader(part), self.apply)
            if position is not None:
                for operator, operands in remaining_operations(parts[index:], position):
                    self.apply(operator, operands)
                break
        self.flush()
        return "".join(self.output_parts)

    def find_font(self, name: str) -> LegacyFont | UnknownFont:
        # pypdf shows the text of a font it cannot find with its "Unknown" font.
        font = self.fonts.get(name)
        return UNKNOWN_FONT if font is None else font

    def apply(self, operator: str, operands: tuple[object, ...]) -> None:
        if operator != "Do" or not operands:
            self.process(operator, operands)
            return
        # pypdf gives the line break the matrices it gave the text before it: it remembers
        # them again only once the form is done.
        memo_cm, memo_tm = self.memo_cm, self.memo_tm
        self.flush()
        previous = self.output_last
        self.output_last = ensure_line_break(self.output_parts, self.output_last)
        if self.output_last != previous:
            self.visit("\n", memo_cm, memo_tm)
        self.paint_form_xobject(operands)
        self.text = ""
        self.remember_position()

    def paint_form_xobject(self, operands: tuple[object, ...]) -> None:
        if not operands:
            return
        resources = self.document.resolver.as_dict(self.resources)
        if resources is None:
            return
        xobjects = self.document.resolver.dict_at(resources, "XObject")
        if xobjects is None:
            return
        xobject = self.document.resolver.resolve(xobjects.get(operands[0]))
        if not isinstance(xobject, PdfStream):
            return
        if str(xobject.dictionary.get("Subtype")) == "Image":
            return
        form_id = id(xobject)
        if form_id in self.known_forms:
            logger.warning(
                "Detected cyclic form XObject reference, skipping /%s.",
                recover_pdf_name(operands[0]),
            )
            return
        limit = get_configuration().xform_maximum_invocations_per_extraction
        if self.invocations.count >= limit:
            if not self.invocations.has_logged:
                self.invocations.has_logged = True
                logger.warning(
                    "Exceeded %d form XObject invocations while extracting text; "
                    "further form content is skipped.",
                    limit,
                )
            return
        self.invocations.count += 1
        top_level = not self.known_forms
        form_resources = xobject.dictionary.get("Resources")
        resolved_resources = self.document.resolver.resolve(form_resources)
        if not isinstance(resolved_resources, dict):
            if resolved_resources is not None:
                logger.warning(
                    "Page resources are not a dictionary: %s",
                    to_generic(resolved_resources, self.options.reader),
                )
            return
        if not resolved_resources:
            # pypdf reads no text, and visits no operator, in a form without resources.
            return
        top_level = top_level and self.options.is_plain
        cached = self.caches.forms.get(form_id) if top_level else None
        if cached is not None:
            child_text = cached[1]
        else:
            stream = self.document.resolver.resolve_stream(xobject)
            self.known_forms.add(form_id)
            try:
                child = LegacyTextExtractor(
                    self.page,
                    form_resources,
                    self.known_forms,
                    self.caches,
                    self.invocations,
                    self.options,
                )
                child_text = child.extract((stream,))
            finally:
                self.known_forms.discard(form_id)
            if top_level:
                self.caches.forms[form_id] = (xobject, child_text)
        if child_text:
            self.output_parts.append(child_text)
            self.output_last = child_text[-1]
        # The visitor saw each piece of the form's text while it was extracted.


@contextmanager
def irregular_dictionaries_reported(reader: Any) -> Generator[None]:
    """Read as pypdf the objects with an irregular dictionary core first parsed in the block.

    pypdf reads the objects it extracts text from through its parser, which warns about a
    repeated key or a broken entry; core-pdf's text extraction reads them itself, so they
    are read again here.
    """
    resolver = getattr(getattr(reader, "_pdf", None), "resolver", None)
    noted = getattr(resolver, "irregular_dictionaries", None)
    before = frozenset(noted) if noted else frozenset()
    yield
    if not noted or len(noted) == len(before):
        return
    from core_pdf_compat.pypdf.generic import IndirectObject  # noqa: PLC0415

    for number, generation in sorted(noted - before):
        if (generation, number) not in reader.resolved_objects:
            with suppress(Exception):
                reader.get_object(IndirectObject(number, generation, reader))


def irregular_contents(page: Any, reader: Any, source: Any) -> bool:
    """Whether core noted an irregular dictionary among the page's content streams.

    pypdf reads those with its parser, which can find something other than a stream there,
    so their data is then taken as pypdf's page reads it.
    """
    resolver = getattr(getattr(reader, "_pdf", None), "resolver", None)
    noted = getattr(resolver, "irregular_dictionaries", None)
    if noted is None:
        return False
    core_streams = source.content_streams  # Core reads them, and notes what is irregular.
    contents = page.get("/Contents")
    if contents is not None and not core_streams:
        # Core could not read a content stream that pypdf's reader repairs.
        resolved = contents.get_object()
        if isinstance(resolved, list) or hasattr(resolved, "get_data"):
            return True
    if not noted:
        return False
    references = list(contents) if isinstance(contents, list) else [contents]
    if hasattr(contents, "idnum"):
        resolved = contents.get_object()
        if isinstance(resolved, list):
            references.extend(resolved)
    return any(
        (reference.idnum, reference.generation) in noted
        for reference in references
        if hasattr(reference, "idnum")
    )


def extract_legacy_text(
    page: Any,
    caches: LegacyTextCaches | None = None,
    options: TextOptions | None = None,
    data: bytes | None = None,
) -> str:
    return LegacyTextExtractor(page, caches=caches, options=options).extract(data=data)


def extract_form_text(
    page: Any, form: PdfStream, caches: LegacyTextCaches, options: TextOptions
) -> str:
    resources = form.dictionary.get("Resources")
    extractor = LegacyTextExtractor(page, resources, caches=caches, options=options)
    return extractor.extract((page.document.resolver.resolve_stream(form),))


def extract_layout_text(
    page: Any,
    caches: LegacyTextCaches,
    data: bytes | None = None,
    reader: Any = None,
    **arguments: Any,
) -> str:
    options = TextOptions(reader=reader, layout=True)
    fonts = LegacyTextExtractor(page, caches=caches, options=options).fonts
    if data is None:
        data = b"\n".join(pypdf_data(stream) for stream in page.content_streams)
    return layout_text(content_operations(data), fonts, **arguments)
