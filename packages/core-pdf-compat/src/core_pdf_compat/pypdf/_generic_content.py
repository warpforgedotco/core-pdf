# ContentStream is ported from pypdf.generic._data_structures of pypdf 7.4.2,
# Copyright (c) 2006-2008, Mathieu Fenniak, under its BSD-style license: its parsing, its
# limits and its writing are pypdf's, step by step, so that an operand is the object pypdf
# gives, with the bytes it was read from, and is written back as pypdf writes it. The image
# scan below it is core_pdf.impl.spec's, for the callers that only look for images.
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
from core_pdf.impl.spec.s_07_content.operations import parse_content_token
from core_pdf.impl.spec.s_07_syntax.lexer import PdfLexer
from core_pdf_compat.pypdf._configuration import get_configuration
from core_pdf_compat.pypdf._deprecation import deprecate_no_replacement
from core_pdf_compat.pypdf._generic_read import read_non_whitespace, read_object, read_until_regex
from core_pdf_compat.pypdf._image_inline import (
    read_inline_image,
    read_inline_image_data,
    read_settings_dictionary,
)
from core_pdf_compat.pypdf.errors import LimitReachedError, PdfReadError
from core_pdf_compat.pypdf.generic import (
    ArrayObject,
    ByteStringObject,
    DecodedStreamObject,
    DictionaryObject,
    FloatObject,
    NameObject,
    NullObject,
    NumberObject,
    StreamObject,
    StreamParsingBudget,
    _generic_key,
    logger_warning,
    string_from_core,
    to_generic,
)
lazy from core_pdf_cythonized._content import OPERANDS_KEPT, ContentScanner
lazy from core_pdf_cythonized._pypdf_text import irregular_strings

logger = logging.getLogger(__name__)

CONTENT_STREAM_ARRAY_MAX_LENGTH = 10_000
MAX_ARRAY_BASED_STREAM_OUTPUT_LENGTH = 75_000_000
INLINE_IMAGE = b"INLINE IMAGE"

# Most tokens of a content stream are numbers, names and operators, which pypdf matches at
# once and leaves everything else to its generic parsing. The lengths are those up to which
# that parsing never raises, whatever follows the token.
_CONTENT_STREAM_SIMPLE_TOKEN = re.compile(
    # Skip the whitespace before the token, like read_non_whitespace() does.
    rb"[\x00\t\n\f\r ]*"
    rb"(?:"
    # A number, which the generic parsing reads up to the first character
    # NumberObject.NumberPattern matches. The lookahead limits this run of
    # characters to 47 bytes.
    rb"(?=[+,\-.0-9]{1,47}(?![+,\-.0-9]))"
    rb"(?:"
    # A decimal number with an optional sign, like 1.5, -1. or .5. The
    # lookahead rejects runs going on with more characters, like 1.2.3, 1,5 or
    # 1-2, which the generic parsing reads differently.
    rb"(?P<float>[+-]?(?:\d+\.\d*|\.\d+))(?![+,\-.0-9])"
    # An integer with an optional sign. The second lookahead rejects the object
    # number of what looks like an indirect reference, like "1 0 R", which
    # read_object() reads instead.
    rb"|(?P<int>[+-]?\d+)(?![+,\-.0-9])(?!\s+\d+\s+R(?![a-zA-Z]))"
    rb")"
    # A name of at most 4,079 bytes after the slash, ending at whitespace, a
    # delimiter or the end of the data. Only printable ASCII characters without
    # # are matched, so that names with # escapes or other bytes are decoded by
    # NameObject.read_from_stream().
    rb"|(?P<name>/[^\x00-\x20\x7f-\xff()<>\[\]{}/%#]{0,4079})(?=[\s()<>\[\]{}/%]|\Z)"
    # An operator of at most 111 bytes, starting with a letter, ' or " like in
    # the generic parsing, and ending at whitespace, a delimiter or the end of
    # the data. BI is rejected, as an inline image follows it.
    rb"|(?P<operator>(?!BI(?:[\s()<>\[\]{}/%]|\Z))[A-Za-z'\"][^\s()<>\[\]{}/%]{0,110})(?=[\s()<>\[\]{}/%]|\Z)"
    rb")"
)


def decode_stream(stream: StreamObject) -> bytes:
    from core_pdf_compat.pypdf.filters import decode_stream_data

    try:
        return decode_stream_data(stream)
    except ValueError as error:
        raise PdfReadError(str(error)) from error


def _content_string(value: PdfString) -> Any:
    # As pypdf's read_object gives it: a text string keeps the bytes it was read from.
    return string_from_core(bytes(value.data))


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


def _settings_as_pypdf_reads(stream: IO[bytes], position: int) -> DictionaryObject | None:
    """An inline image's dictionary from the position after its BI, read by pypdf's reader,
    with its warnings and its error. None where it has a reference, which that reader reads
    only for a document."""
    stream.seek(position)
    budget = StreamParsingBudget(
        remaining_budget=get_configuration().stream_parsing_work_maximum_count
    )
    with suppress(AssertionError):
        return cast("DictionaryObject", read_settings_dictionary(stream, None, budget, None))
    return None


def _inline_image_parts(
    lexer: PdfLexer,
    stream: IO[bytes],
    offset: int,
    work: _ParsingWork | None = None,
    *,
    data_length: int,
) -> tuple[Any, DictionaryObject, bytes]:
    start = lexer.pos
    try:
        settings = parse_inline_image_dictionary(lexer)
    except PdfParseError as error:
        # pypdf's reader raises its own error for what it cannot read.
        _settings_as_pypdf_reads(stream, offset + start)
        raise PdfReadError("Unexpected end of stream.") from error
    if work is not None:
        work.inline_image_settings(settings)
    generic = _generic_operand(settings)
    if irregular_strings(bytes(lexer.raw_data[start : lexer.pos])):
        # A string pypdf's reader keeps otherwise than core's lexer, or refuses.
        generic = _settings_as_pypdf_reads(stream, offset + start) or generic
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
                    ArrayObject.read_from_stream(
                        stream, None, parsing_budget=cast(Any, _ArrayBudget(work.remaining))
                    )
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
        return ByteStringObject(value.data) if as_bytes else string_from_core(value.data)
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
    for pypdf. A Do keeps its first operand only. An ID or EI outside an image, which pypdf
    reads as an operator and refuses, comes too, without its operands.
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
            elif operator in {"ID", "EI"}:
                yield [], operator.encode("latin-1")
    except PdfParseError as error:
        raise PdfReadError(str(error)) from error


BI_AFTER_OPERANDS = "Inline image operator BI must not be preceded by operands."


class ContentStream(DecodedStreamObject):
    """Holds raw data or parsed operations, and rebuilds whichever one is asked for.

    Reading .operations parses ._data and clears it, setting them clears ._data, and
    set_data clears ._operations. get_data writes the operations back.
    """

    _OPERATOR_LENGTH_LIMIT = 128

    def __init__(
        self, stream: Any, pdf: Any, forced_encoding: str | list[str] | dict[int, str] | None = None
    ) -> None:
        self.pdf = pdf
        self._operations: list[tuple[Any, bytes]] = []
        if stream is None:
            super().set_data(b"")
        else:
            stream = stream.get_object()
            if isinstance(stream, ArrayObject):
                configuration = get_configuration()
                if (stream_length := len(stream)) > CONTENT_STREAM_ARRAY_MAX_LENGTH:
                    raise LimitReachedError(
                        f"Array-based stream has {stream_length} > "
                        f"{CONTENT_STREAM_ARRAY_MAX_LENGTH} elements."
                    )
                data = bytearray()
                length = 0
                for s in stream:
                    s_resolved = s.get_object()
                    if isinstance(s_resolved, NullObject):
                        continue
                    if not isinstance(s_resolved, StreamObject):
                        logger_warning(
                            (
                                "Expected StreamObject, got %(type_name)s instead. "
                                "Data might be wrong."
                            ),
                            source=__name__,
                            type_name=type(s_resolved).__name__,
                        )
                    else:
                        new_data = s_resolved._get_data_without_caching()
                        length += len(new_data)
                        if length > configuration.array_based_stream_maximum_output_length:
                            raise LimitReachedError(
                                f"Array-based stream has at least {length} > "
                                f"{configuration.array_based_stream_maximum_output_length} "
                                "output bytes."
                            )
                        data += new_data
                    if len(data) == 0 or data[-1:] != b"\n":
                        length += 1
                        data += b"\n"
                super().set_data(bytes(data))
            else:
                stream_data = stream._get_data_without_caching()
                assert stream_data is not None
                super().set_data(stream_data)
        self.forced_encoding = forced_encoding

    def write_to_stream(self, stream: Any, encryption_key: str | bytes | None = None) -> None:
        if encryption_key is not None:
            deprecate_no_replacement(
                "The encryption_key parameter of ContentStream.write_to_stream()", "8.0.0"
            )
        if not self._data and self._operations:
            self.get_data()
        super().write_to_stream(stream)

    @staticmethod
    def _check_limits(
        *, remaining_elements: int | None = None, parsing_budget: Any, token_decrement: int
    ) -> int | None:
        if remaining_elements is not None:
            remaining_elements -= 1
            if remaining_elements < 0:
                raise LimitReachedError("Reached maximum number of tokens.")
        parsing_budget.remaining_budget -= token_decrement
        if parsing_budget.remaining_budget < 0:
            raise LimitReachedError("Reached maximum number of tokens per stream.")
        return remaining_elements

    def _parse_content_stream(self, stream: Any) -> None:
        stream.seek(0, 0)
        data = stream.read()
        position = 0
        operands: list[Any] = []
        parsing_budget = StreamParsingBudget(
            remaining_budget=get_configuration().stream_parsing_work_maximum_count
        )
        while True:
            match = _CONTENT_STREAM_SIMPLE_TOKEN.match(data, position)
            if match is not None:
                self._check_limits(parsing_budget=parsing_budget, token_decrement=1)
                position = match.end()
                float_value, int_value, name, operator = match.groups()
                if operator is not None:
                    self._operations.append((operands, operator))
                    operands = []
                # Only valid numbers are matched, so the constructors' error handling,
                # which is costly for millions of numbers, is skipped.
                elif float_value is not None:
                    operands.append(float.__new__(FloatObject, float_value))
                elif int_value is not None:
                    operands.append(int.__new__(NumberObject, int_value))
                else:
                    operands.append(NameObject(name.decode()))
                continue

            stream.seek(position, 0)
            peek = read_non_whitespace(stream)
            if peek in (b"", 0):
                break
            stream.seek(-1, 1)
            if peek.isalpha() or peek in (b"'", b'"'):
                operator = read_until_regex(
                    stream, NameObject.delimiter_pattern, self._OPERATOR_LENGTH_LIMIT
                )
                if operator == b"BI":
                    # An inline image, which is parsed another way altogether.
                    if operands:
                        raise PdfReadError(BI_AFTER_OPERANDS)
                    self._check_limits(parsing_budget=parsing_budget, token_decrement=2)
                    image = read_inline_image(
                        content_stream=self, stream=stream, parsing_budget=parsing_budget
                    )
                    self._operations.append((image, INLINE_IMAGE))
                else:
                    self._check_limits(parsing_budget=parsing_budget, token_decrement=1)
                    self._operations.append((operands, operator))
                    operands = []
            elif peek == b"%":
                # read_object skips a comment before an object, but after this one an
                # operator may follow, so it is skipped here.
                while peek not in (b"\r", b"\n", b""):
                    peek = stream.read(1)
            else:
                self._check_limits(parsing_budget=parsing_budget, token_decrement=1)
                operands.append(
                    read_object(stream, None, self.forced_encoding, parsing_budget=parsing_budget)
                )
            position = stream.tell()

    def _read_inline_image(self, stream: Any) -> dict[str, Any]:
        """Read an image from just after its BI, as pypdf does."""
        budget = StreamParsingBudget(
            remaining_budget=get_configuration().stream_parsing_work_maximum_count
        )
        return read_inline_image(content_stream=self, stream=stream, parsing_budget=budget)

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
            new_data = BytesIO()
            for operands, operator in self._operations:
                if operator == INLINE_IMAGE:
                    new_data.write(b"BI")
                    dict_text = BytesIO()
                    operands["settings"].write_to_stream(dict_text)
                    new_data.write(dict_text.getvalue()[2:-2])
                    new_data.write(b"ID ")
                    new_data.write(operands["data"])
                    new_data.write(b"EI")
                else:
                    for op in operands:
                        op.write_to_stream(new_data)
                        new_data.write(b" ")
                    new_data.write(operator)
                new_data.write(b"\n")
            self._data = new_data.getvalue()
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
