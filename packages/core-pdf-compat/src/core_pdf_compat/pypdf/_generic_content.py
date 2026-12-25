# ContentStream's attributes, messages and limits are ported from pypdf,
# Copyright (c) 2006-2008, Mathieu Fenniak, under its BSD-style license. Its parsing
# and writing are core_pdf.impl.spec's, except inline images: where their data ends, and how
# they are written, follow pypdf.
"""pypdf's content stream object, and stream decoding through core-pdf's filters."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from io import BytesIO
from typing import IO, Any, cast

from core_pdf.impl.base.types import PdfName, PdfString
from core_pdf.impl.capture.recovery import KEYWORD_TOKENS
from core_pdf.impl.spec.exceptions import PdfParseError
from core_pdf.impl.spec.s_07_content.inline_images import InlineImage, parse_inline_image_dictionary
from core_pdf.impl.spec.s_07_content.operations import (
    parse_content_token,
    serialize_content_operation,
)
from core_pdf.impl.spec.s_07_syntax.lexer import PdfLexer
from core_pdf_compat.pypdf._configuration import get_configuration
from core_pdf_compat.pypdf._deprecation import deprecate_no_replacement
from core_pdf_compat.pypdf._generic_read import read_array
from core_pdf_compat.pypdf._image_inline import read_inline_image_data
from core_pdf_compat.pypdf.errors import LimitReachedError, PdfReadError
from core_pdf_compat.pypdf.generic import (
    ArrayObject,
    ByteStringObject,
    DecodedStreamObject,
    DictionaryObject,
    FloatObject,
    NullObject,
    NumberObject,
    StreamObject,
    TextStringObject,
    _generic_key,
    create_string_object,
    to_core,
    to_generic,
)
lazy from core_pdf_cythonized._content import OPERANDS_KEPT, ContentScanner

logger = logging.getLogger(__name__)

CONTENT_STREAM_ARRAY_MAX_LENGTH = 10_000
MAX_ARRAY_BASED_STREAM_OUTPUT_LENGTH = 75_000_000
INLINE_IMAGE = b"INLINE IMAGE"


def decode_stream(stream: StreamObject) -> bytes:
    from core_pdf_compat.pypdf.filters import decode_stream_data

    try:
        return decode_stream_data(stream)
    except ValueError as error:
        raise PdfReadError(str(error)) from error


class _ContentText(TextStringObject):
    source: PdfString


class _ContentBytes(ByteStringObject):
    source: PdfString


def _content_string(value: PdfString) -> Any:
    # Text decoding loses a string's bytes and form, and those select glyphs here, so the
    # parsed string is kept and written back as it was read.
    text = create_string_object(value.data)
    string: Any = _ContentText(text) if isinstance(text, str) else _ContentBytes(text)
    string.source = value
    return string


def _generic_operand(value: Any) -> Any:
    if isinstance(value, PdfString):
        return _content_string(value)
    if isinstance(value, (list, tuple)):
        array = ArrayObject()
        array.extend(_generic_operand(item) for item in value)
        return array
    if isinstance(value, Mapping):
        dictionary = DictionaryObject()
        for key, item in value.items():
            dict.__setitem__(dictionary, _generic_key(key), _generic_operand(item))
        return dictionary
    return to_generic(value)


def _core_operand(value: Any) -> Any:
    if isinstance(value, (_ContentText, _ContentBytes)):
        return value.source
    if isinstance(value, list):
        return [_core_operand(item) for item in value]
    if isinstance(value, dict) and not isinstance(value, StreamObject):
        return {key[1:]: _core_operand(item) for key, item in dict.items(value)}
    return to_core(value)


def _operator_limit_error(available: int, limit: int) -> LimitReachedError:
    # pypdf reports how far it had read, in chunks of 16 bytes that double in size.
    read = chunk = 16
    while read < limit:
        chunk *= 2
        read += chunk
    return LimitReachedError(
        f"Read stream length of {min(read, available)} exceeds maximum allowed length of {limit}."
    )


class _ParsingWork:
    """pypdf 7.0.0's stream parsing budget, charged for each value core-pdf parsed.

    pypdf charges one unit per operator and top-level operand, two per inline image, and
    inside values one per array element and two per dictionary entry, checking the array
    and dictionary element limits as it goes. The values are walked in reading order, so
    the first limit reached is the one pypdf reports.
    """

    def __init__(self) -> None:
        configuration = get_configuration()
        self.remaining = configuration.stream_parsing_work_maximum_count
        self.array_limit = configuration.array_maximum_element_count
        self.dictionary_limit = configuration.dictionary_maximum_element_count

    def top_level(self, amount: int) -> None:
        self.remaining -= amount
        if self.remaining < 0:
            raise LimitReachedError("Reached maximum number of tokens per stream.")

    def _nested(self, amount: int) -> None:
        self.remaining -= amount
        if self.remaining < 0:
            raise LimitReachedError("Reached maximum number of tokens.")

    def value(self, value: Any) -> None:
        if isinstance(value, list):
            for index, item in enumerate(value):
                if index >= self.array_limit:
                    raise LimitReachedError("Reached maximum array element count.")
                self._nested(1)
                self.value(item)
        elif isinstance(value, Mapping):
            for index, item in enumerate(value.values()):
                if index >= self.dictionary_limit:
                    raise LimitReachedError("Reached maximum number of dictionary entries.")
                self._nested(2)
                self.value(item)

    def tokens(self, operands: Sequence[Any], operator: bool) -> None:
        """Charge for top-level operands, and for an operator after them."""
        for operand in operands:
            if isinstance(operand, (list, dict)):
                break
        else:
            self.top_level(len(operands) + operator)
            return
        for operand in operands:
            self.top_level(1)
            self.value(operand)
        self.top_level(operator)

    def inline_image_settings(self, settings: Mapping[Any, Any]) -> None:
        for index, item in enumerate(settings.values()):
            if index >= self.dictionary_limit:
                raise LimitReachedError("Reached maximum number of tokens.")
            self.top_level(2)
            self.value(item)


def _at_inline_image(lexer: PdfLexer) -> bool:
    data, position = lexer.raw_data, lexer.pos
    if bytes(data[position : position + 2]) != b"BI":
        return False
    after = position + 2
    return after == lexer.data_len or bool(lexer.lexical_rules.separator_table[data[after]])


def _inline_image_parts(
    lexer: PdfLexer,
    stream: IO[bytes],
    offset: int,
    work: _ParsingWork | None = None,
    *,
    data_length: int,
) -> tuple[Any, DictionaryObject, bytes]:
    try:
        settings = parse_inline_image_dictionary(lexer)
    except PdfParseError as error:
        raise PdfReadError("Unexpected end of stream.") from error
    if work is not None:
        work.inline_image_settings(settings)
    generic = _generic_operand(settings)
    # pypdf reads ID and the byte after it.
    stream.seek(offset + lexer.pos + 1)
    data = read_inline_image_data(stream, generic, data_length)
    lexer.pos = stream.tell() - offset
    return settings, generic, data


def _inline_image(
    lexer: PdfLexer,
    stream: IO[bytes],
    offset: int = 0,
    work: _ParsingWork | None = None,
    *,
    data_length: int,
) -> dict[str, Any]:
    """Read an image from just after its BI. ``stream`` holds the lexer's data from ``offset``.

    core-pdf reads the dictionary; the data ends where pypdf's search ends it.
    ``data_length`` is the length of the data the content stream holds, which pypdf
    compares an unfiltered image's samples with.
    """
    _, settings, data = _inline_image_parts(lexer, stream, offset, work, data_length=data_length)
    return {"settings": settings, "data": data}


MALFORMED_NUMBER = re.compile(rb"[+.0-9-][+,.0-9-]*")


class _ArrayBudget:
    """The work left to an array that read_array reads."""

    def __init__(self, remaining: int) -> None:
        self.remaining_budget = remaining


class _ImageScanLexer(PdfLexer):
    """ContentStream's lexer, but a malformed number in an array or dictionary is pypdf's."""

    __slots__ = ()

    def parse_keyword(self, value: memoryview | bytes) -> Any:
        if MALFORMED_NUMBER.fullmatch(value):
            number = bytes(value)
            return FloatObject(number) if b"." in number else NumberObject(number)
        return super().parse_keyword(value)


def _operands_between(lexer: PdfLexer, start: int, end: int, most: int) -> list[Any]:
    """Every operand from ``start`` to ``end``, the ones the scanner dropped included, but no
    further than one past ``most``, the work left to charge them to."""
    operands: list[Any] = []
    lexer.pos = start
    while len(operands) <= most and lexer.skip_ignored_at(lexer.pos) < end:
        token = parse_content_token(lexer)
        if token is not None and not token.is_operator:
            operands.append(token.value)
    return operands


def _scanned_operations(
    data: bytes, work: _ParsingWork | None = None
) -> Iterator[tuple[str, tuple[Any, ...]]]:
    """What ContentStream.operations parses, read by core-pdf's compiled scanner.

    The parser ContentStream uses takes each token the scanner hands back. Operands are
    core-pdf's: its scanner keeps the last OPERANDS_KEPT of an operation's operands, and
    drops those before them. The operands of an inline image's BI are
    its start, its end after the EI, its dictionary as written and as pypdf's, and its data.
    """
    stream = BytesIO(data)
    lexer = PdfLexer(data) if work is None else _ImageScanLexer(data)
    # No word is one of core-pdf's object keywords, which its scanner drops with their
    # operands: pypdf reads R or obj in a content stream as an operator, and charges for it.
    scanner = ContentScanner(lexer.raw_data, KEYWORD_TOKENS, frozenset(), PdfName.of)
    limit = ContentStream._OPERATOR_LENGTH_LIMIT
    # A unit of work is at least a byte of the stream, so a stream shorter than the budget
    # needs only its longest arrays counted.
    uncounted = 0
    if work is not None and len(data) <= work.remaining:
        uncounted = min(work.array_limit, work.dictionary_limit)
    # The scanner reads plain dictionaries up to the next operator before any is charged.
    # A stream shorter than the budget cannot use it up, so that work is no more than the
    # stream's length; a longer one gets each dictionary back, charged before the next is
    # read, as pypdf charges it.
    scanner.enable_strings(
        PdfString, fill_slots=True, dictionaries=work is None or len(data) <= work.remaining
    )
    operands = scanner.operands
    while True:
        start = scanner.pos = lexer.pos
        charged = len(operands)
        result = scanner.next_operation()
        operation = result if isinstance(result, tuple) else None
        if work is not None and scanner.pos - start > uncounted:
            values: Sequence[Any] = operands if operation is None else operation[1]
            if len(values) == OPERANDS_KEPT:
                values = _operands_between(lexer, start, scanner.pos, work.remaining)
            elif charged:
                values = values[charged:]
            work.tokens(values, operation is not None)
        lexer.pos = scanner.pos
        if operation is not None:
            length = len(operation[0])
            if length >= limit and work is not None:
                raise _operator_limit_error(lexer.data_len - lexer.pos + length, limit)
            yield operation
            continue
        start = lexer.pos
        if _at_inline_image(lexer):
            if operands:
                raise PdfParseError(BI_AFTER_OPERANDS)
            lexer.advance(2)
            if work is not None:
                work.top_level(2)
            image = _inline_image_parts(lexer, stream, 0, work, data_length=len(data))
            yield "BI", (start, lexer.pos, *image)
            continue
        try:
            token = parse_content_token(lexer)
        except PdfParseError as error:
            if str(error) == "unterminated array" and b"<<" not in data[start:]:
                # pypdf ends an array where the data ends, and limits it like any other.
                if work is not None and len(data) - start > uncounted:
                    work.top_level(1)
                    stream.seek(start)
                    read_array(stream, None, parsing_budget=_ArrayBudget(work.remaining))
                return
            if data[start] in b")]>":
                before = max(0, start - 20)
                raise PdfParseError(
                    f"Invalid Elementary Object starting with {data[start : start + 1]!r} "
                    f"@{start}: {data[before : before + 80]!r}"
                ) from error
            raise
        if token is None:
            return
        if token.is_operator:
            # A malformed number, which core-pdf reads as an operator.
            operands.clear()
            if work is not None:
                work.tokens((), True)
                if lexer.pos - start >= limit:
                    raise _operator_limit_error(lexer.data_len - start, limit)
            continue
        if work is not None and lexer.pos - start > uncounted:
            work.tokens((token.value,), False)
        if len(operands) >= OPERANDS_KEPT:
            del operands[0]
        operands.append(token.value)


def inline_image_spans(data: bytes) -> list[tuple[int, int, InlineImage]]:
    """Each inline image's start at its BI and end after its EI, with its dictionary as
    written and its data, found as ContentStream.operations finds them.

    An image pypdf cannot read raises its error. A malformed token before the next image
    ends the search, leaving the rest to core-pdf's tolerant parser.
    """
    spans: list[tuple[int, int, InlineImage]] = []
    with suppress(PdfParseError):
        for operator, operands in _scanned_operations(data):
            if operator == "BI":
                start, end, settings, _, image_data = operands
                spans.append((start, end, InlineImage(settings, image_data)))
    return spans


def _visited_operand(value: Any, *, as_bytes: bool = True) -> Any:
    if isinstance(value, PdfString):
        return ByteStringObject(value.data) if as_bytes else create_string_object(value.data)
    if isinstance(value, (list, tuple)):
        array = ArrayObject()
        array.extend(_visited_operand(item, as_bytes=as_bytes) for item in value)
        return array
    if isinstance(value, Mapping):
        dictionary = DictionaryObject()
        for key, item in value.items():
            visited = _visited_operand(item, as_bytes=as_bytes)
            dict.__setitem__(dictionary, _generic_key(key), visited)
        return dictionary
    return to_generic(value)


def visited_operation(operator: str, operands: tuple[object, ...]) -> tuple[bytes, Any]:
    """An operation of core-pdf's as a text extraction's visitors are given it.

    pypdf parses the content for an extraction with its encoding forced to bytes, so every
    string is a ByteStringObject, in an array or a dictionary too; an inline image is one
    operation of its own, its dictionary (read without that encoding) and its data.
    """
    image = operands[0] if operator == "BI" and operands else None
    if isinstance(image, InlineImage):
        settings = _visited_operand(image.dictionary, as_bytes=False)
        return INLINE_IMAGE, {"settings": settings, "data": image.data}
    return operator.encode("latin-1"), [_visited_operand(operand) for operand in operands]


def image_operations(content: ContentStream) -> Iterator[tuple[Any, bytes]]:
    """The Do and INLINE IMAGE entries of ``content.operations``, without parsing the rest
    for pypdf. A Do keeps its first operand only.
    """
    if content._operations:
        yield from content.operations  # Parsed or set already, so there is no data.
        return
    try:
        for operator, operands in _scanned_operations(content.get_data(), _ParsingWork()):
            if operator == "Do":
                yield [_generic_operand(operand) for operand in operands[:1]], b"Do"
            elif operator == "BI":
                yield {"settings": operands[3], "data": operands[4]}, INLINE_IMAGE
    except PdfParseError as error:
        raise PdfReadError(str(error)) from error


BI_AFTER_OPERANDS = "Inline image operator BI must not be preceded by operands."


class ContentStream(DecodedStreamObject):
    """Holds raw data or parsed operations, and rebuilds whichever one is asked for.

    Reading .operations parses ._data and clears it, setting them clears ._data, and
    set_data clears ._operations. get_data writes the operations back.
    """

    _OPERATOR_LENGTH_LIMIT = 128

    def __init__(self, stream: Any, pdf: Any, forced_encoding: Any = None) -> None:
        super().__init__()
        self.pdf = pdf
        self.forced_encoding = forced_encoding
        self._operations: list[tuple[Any, bytes]] = []
        if stream is None:
            return
        stream = stream.get_object()
        self._data = (
            self._joined(stream)
            if isinstance(stream, ArrayObject)
            else stream._get_data_without_caching()
        )

    def write_to_stream(self, stream: Any, encryption_key: object = None) -> None:
        # pypdf 7.0.0 dropped the parameter everywhere else; ContentStream still takes and
        # ignores it, and since 7.2.0 warns that it will go.
        if encryption_key is not None:
            deprecate_no_replacement(
                "The encryption_key parameter of ContentStream.write_to_stream()", "8.0.0"
            )
        super().write_to_stream(stream)

    @staticmethod
    def _joined(streams: ArrayObject) -> bytes:
        if (count := len(streams)) > CONTENT_STREAM_ARRAY_MAX_LENGTH:
            raise LimitReachedError(
                f"Array-based stream has {count} > {CONTENT_STREAM_ARRAY_MAX_LENGTH} elements."
            )
        data = bytearray()
        for item in streams:
            resolved = item.get_object()
            if isinstance(resolved, NullObject):
                continue
            if isinstance(resolved, StreamObject):
                data += resolved._get_data_without_caching()
                limit = get_configuration().array_based_stream_maximum_output_length
                if len(data) > limit:
                    raise LimitReachedError(
                        f"Array-based stream has at least {len(data)} > {limit} output bytes."
                    )
            else:
                logger.warning(
                    "Expected StreamObject, got %s instead. Data might be wrong.",
                    type(resolved).__name__,
                )
            if data[-1:] != b"\n":
                data += b"\n"
        return bytes(data)

    def _parse_content_stream(self, stream: Any) -> None:
        stream.seek(0, 0)
        lexer = PdfLexer(stream.read())
        operands: list[Any] = []
        work = _ParsingWork()
        try:
            while True:
                lexer.skip_ignored()
                if _at_inline_image(lexer):
                    if operands:
                        raise PdfReadError(BI_AFTER_OPERANDS)
                    lexer.advance(2)
                    work.top_level(2)
                    image = _inline_image(lexer, stream, 0, work, data_length=len(self._data))
                    self._operations.append((image, INLINE_IMAGE))
                    continue
                token = parse_content_token(lexer)
                if token is None:
                    return
                work.top_level(1)
                if not token.is_operator:
                    work.value(token.value)
                    operands.append(_generic_operand(token.value))
                    continue
                operator = str(token.value).encode("latin-1")
                if len(operator) >= self._OPERATOR_LENGTH_LIMIT:
                    available = lexer.data_len - token.start
                    raise _operator_limit_error(available, self._OPERATOR_LENGTH_LIMIT)
                self._operations.append((operands, operator))
                operands = []
        except PdfParseError as error:
            raise PdfReadError(str(error)) from error
        finally:
            lexer.close()

    def _read_inline_image(self, stream: Any) -> dict[str, Any]:
        """Read an image from just after its BI, as pypdf does."""
        start = stream.tell()
        lexer = PdfLexer(stream.read())
        try:
            image = _inline_image(lexer, stream, start, data_length=len(self._data))
        finally:
            lexer.close()
        return image

    def replicate(self, pdf_dest: Any) -> ContentStream:
        copy = self._reference_clone(self.__class__(None, None), pdf_dest, False)
        self._replicate_decoded(pdf_dest)
        for key, value in dict.items(self):
            copy[key.replicate(pdf_dest)] = (
                value.replicate(pdf_dest) if hasattr(value, "replicate") else value
            )
        copy._clone(self, pdf_dest, False, (), set())
        return copy

    def clone(
        self,
        pdf_dest: Any,
        force_duplicate: bool = False,
        ignore_fields: Sequence[str | int] | None = (),
    ) -> ContentStream:
        reference = getattr(self, "indirect_reference", None)
        if not force_duplicate and reference is not None and reference.pdf == pdf_dest:
            return self
        copy = self._reference_clone(self.__class__(None, None), pdf_dest, force_duplicate)
        copy._clone(self, pdf_dest, force_duplicate, ignore_fields or [], set())
        return copy

    def _clone(
        self,
        src: DictionaryObject,
        pdf_dest: Any,
        force_duplicate: bool,
        ignore_fields: Any,
        visited: set[tuple[int, int]],
    ) -> None:
        del force_duplicate, ignore_fields, visited
        # As in pypdf, a content stream's dictionary entries are not cloned.
        source = cast("ContentStream", src)
        self._data = source._data
        self.pdf = pdf_dest
        self._operations = list(source._operations)
        self.forced_encoding = source.forced_encoding

    def get_data(self) -> bytes:
        if not self._data:
            self._data = b"".join(map(_serialize_operation, self._operations))
        return self._data

    def set_data(self, data: bytes) -> None:
        self._data = data
        self._operations = []

    def _stored_data(self) -> bytes:
        return self.get_data()

    @property
    def operations(self) -> list[tuple[Any, bytes]]:
        if not self._operations and self._data:
            self._parse_content_stream(BytesIO(self._data))
            self._data = b""
        return self._operations

    @operations.setter
    def operations(self, operations: list[tuple[Any, bytes]]) -> None:
        self._operations = operations
        self._data = b""

    def isolate_graphics_state(self) -> None:
        if self._operations:
            self._operations.insert(0, ([], b"q"))
            self._operations.append(([], b"Q"))
        elif self._data:
            self._data = b"q\n" + self._data + b"\nQ\n"


def _serialize_operation(operation: tuple[Any, bytes]) -> bytes:
    operands, operator = operation
    if operator == INLINE_IMAGE:
        # Written as pypdf writes it, so the data is read back as it was.
        settings = BytesIO()
        operands["settings"].write_to_stream(settings)
        return b"BI" + settings.getvalue()[2:-2] + b"ID " + operands["data"] + b"EI\n"
    return serialize_content_operation(operator, [_core_operand(item) for item in operands])
