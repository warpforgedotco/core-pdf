# Follows pypdf 7.4.2's pypdf._reader.PdfReader.read, Copyright (c) 2006, Mathieu Fenniak,
# under its BSD-style license.
"""pypdf's walk over a file's cross-reference data.

core-pdf resolves the objects. This walk gives a caller what pypdf's reader promises while
opening a file: the same strict errors, the same warnings for what it tolerates, and the
``xref`` tables it exposes. Nothing here changes how core-pdf reads the file.
"""

from __future__ import annotations

import logging
import re
import sys
from bisect import bisect_right
from collections.abc import Iterator
from io import BytesIO
from itertools import batched
from mmap import mmap
from operator import itemgetter
from typing import Any

from core_pdf.impl.spec.exceptions import PdfParseError
from core_pdf.impl.spec.s_07_syntax.lexer import PdfLexer
from core_pdf_compat.pypdf._configuration import get_configuration
from core_pdf_compat.pypdf._generic_read import (
    read_until_whitespace,
    skip_over_comment,
    skip_over_whitespace,
)
from core_pdf_compat.pypdf.generic import (
    DictionaryObject,
    EncodedStreamObject,
    IndirectObject,
    NameObject,
    StreamObject,
    read_object,
    to_generic,
)
lazy from core_pdf_compat.pypdf.errors import (
    STREAM_TRUNCATED_PREMATURELY,
    EmptyFileError,
    LimitReachedError,
    PdfReadError,
    PdfStreamError,
)
lazy from core_pdf_cythonized._xref_entries import pypdf_stream_entries, pypdf_table_entries

logger = logging.getLogger(__name__)

HEADER_SIZE = 8
STARTXREF_RECOVERY_LINES = 1000
LINE_SEARCH_WINDOW = 4096
TRUNCATED_EOF_MARKERS = (b"%%EO", b"%%E", b"%%", b"%")
WHITESPACE = b"\x00\t\n\f\r "
XREF_STREAM_TRAILER_KEYS = ("/Root", "/Encrypt", "/Info", "/ID", "/Size")
XREF_ENTRY_TYPE_COMPRESSED = 2
XREF_STREAM_FIELDS = 3
FREE_GENERATION = 65535
XREF_ENTRY_SIZE = 20
# The kernel takes object numbers up to this.
XREF_NUMBER_LIMIT = 1 << 46
VALID_STARTXREF = re.compile(rb"[+-]?[0-9]+(?:_[0-9]+)*")


def is_valid_startxref_value(value: bytes) -> bool:
    """Whether ``int(value)`` reads an offset, as pypdf checks before converting."""
    if VALID_STARTXREF.fullmatch(value) is None:
        return False
    # Python's limit on digits converted to an int, checked without converting.
    max_digits = sys.get_int_max_str_digits()
    digits = value.lstrip(b"+-").replace(b"_", b"")
    return not max_digits or len(digits) <= max_digits


def previous_line(data: bytes | mmap, position: int) -> tuple[bytes, int]:
    """The line ending at ``position``, and the position past the line breaks above it."""
    if position == 0:
        raise PdfStreamError(STREAM_TRUNCATED_PREMATURELY)
    # Search back in windows, so a file with no line breaks is not quadratic.
    line_break = -1
    start = end = position
    while start > 0:
        start = max(0, start - LINE_SEARCH_WINDOW)
        line_break = max(data.rfind(b"\n", start, end), data.rfind(b"\r", start, end))
        if line_break >= 0:
            break
        end = start
    line = data[line_break + 1 : position]
    while line_break >= 0 and data[line_break] in b"\r\n":
        line_break -= 1
    return line, line_break + 1


_SCAN_WHITESPACE = frozenset(b"\x00\t\n\f\r ")
_SCAN_DIGITS = frozenset(b"0123456789")
# pypdf 7.0.0 ignores a number of more than IndirectObject._MAXIMUM_PART_LENGTH digits.
_MAXIMUM_PART_LENGTH = 64


def find_objects(data: bytes) -> Iterator[tuple[int, int, int]]:
    """Each object number, generation and start offset, found by scanning for `` obj``
    and reading back from it, as pypdf's _find_pdf_objects does.
    """
    index = data.find(b" obj")
    while index != -1:
        before = index - 1
        while before >= 0 and data[before] in _SCAN_WHITESPACE:
            before -= 1
        generation_end = before + 1
        while before >= 0 and data[before] in _SCAN_DIGITS:
            before -= 1
        generation_start = before + 1
        while before >= 0 and data[before] in _SCAN_WHITESPACE:
            before -= 1
        object_end = before + 1
        while before >= 0 and data[before] in _SCAN_DIGITS:
            before -= 1
        object_start = before + 1
        if (
            object_start < object_end
            and object_end - object_start <= _MAXIMUM_PART_LENGTH
            and generation_start < generation_end
            and generation_end - generation_start <= _MAXIMUM_PART_LENGTH
        ):
            yield (
                int(data[object_start:object_end]),
                int(data[generation_start:generation_end]),
                object_start,
            )
        index = data.find(b" obj", index + 4)


OBJECT_HEADER = re.compile(rb"(?:%[^\r\n]*[\r\n]+)?[\x00\t\n\f\r ]*(\d+)[\x00\t\n\f\r ]+\d+")


def _skip_whitespace(stream: BytesIO) -> None:
    while (byte := stream.read(1)) and byte in WHITESPACE:
        pass
    if byte:
        stream.seek(-1, 1)


class XrefScan:
    def __init__(self, data: bytes, strict: bool, pdf: Any) -> None:
        self.data = data
        self.strict = strict
        self.pdf = pdf
        self.stream = BytesIO(data)
        self.lexer = PdfLexer(data)
        self.xref: dict[int, dict[int, int]] = {}
        self.xref_free_entry: dict[int, dict[int, bool]] = {}
        self.xref_objStm: dict[int, tuple[int, int]] = {}  # noqa: N815
        self.xref_index = 0
        self.startxref = 0
        self.trailer = DictionaryObject()
        self.xref_stream_entries = 0
        self.xref_stream_maximum_entries: int = getattr(
            pdf, "_xref_stream_maximum_entries", 2_000_000
        )
        self.xref_rebuild_maximum_entries: int = getattr(
            pdf, "_xref_rebuild_maximum_entries", 2_000_000
        )

    def read(self) -> None:
        self._check_header()
        position = self._find_eof_marker()
        startxref = self._find_startxref(position)
        if startxref < 0:
            # Repaired like a zero pointer, rather than seeking before the file.
            logger.warning("Negative startxref pointer (%d), treating it as zero.", startxref)
            startxref = 0
        self.startxref = startxref
        issue = self._xref_issue(startxref)
        if issue:
            if self.strict:
                raise PdfReadError("Broken xref table")
            logger.warning("incorrect startxref pointer(%d)", issue)
        self._read_tables(startxref, issue)
        if not self.strict:
            if self.xref_index:
                self._correct_shifted_table()
            self._drop_wrong_entries()

    def _object_number(self, offset: int) -> int:
        match = OBJECT_HEADER.match(self.data, offset)
        if match is not None:
            return int(match[1])
        # Anything else is read as pypdf's read_object_header reads it: two words that must
        # be integers, and three bytes after them that it does not look at, so "10 0 obx"
        # heads an object too.
        stream = BytesIO(self.data)
        stream.seek(offset)
        skip_over_comment(stream)
        skip_over_whitespace(stream)
        stream.seek(-1, 1)
        number = read_until_whitespace(stream, _MAXIMUM_PART_LENGTH, self.strict)
        skip_over_whitespace(stream)
        stream.seek(-1, 1)
        generation = read_until_whitespace(stream, _MAXIMUM_PART_LENGTH, self.strict)
        try:
            int(generation)
            return int(number)
        except (ValueError, OverflowError) as error:
            raise ValueError(
                f"Invalid indirect object reference ({number!r} {generation!r} R): {error}"
            ) from error

    def _correct_shifted_table(self) -> None:
        for generation, table in self.xref.items():
            if generation == FREE_GENERATION:
                continue
            for number in sorted(table):
                try:
                    found = self._object_number(table[number])
                except ValueError:
                    self._rebuild()
                    return
                # A table that does not start at zero may be off by its first number.
                if found == number - self.xref_index:
                    table[found] = table.pop(number)

    def _drop_wrong_entries(self) -> None:
        for generation, table in self.xref.items():
            if generation == FREE_GENERATION:
                continue
            for number, offset in list(table.items()):
                try:
                    self._object_number(offset)
                except ValueError:
                    logger.warning(
                        "Ignoring wrong pointing object %d %d (offset %d)",
                        number,
                        generation,
                        offset,
                    )
                    del table[number]

    def _check_header(self) -> None:
        header = self.data[:5]
        if header == b"":
            raise EmptyFileError("Cannot read an empty file")
        if header == b"%PDF-":
            return
        if self.strict:
            raise PdfReadError(f"PDF starts with '{header.decode('utf8')}', but '%PDF-' expected")
        logger.warning("invalid pdf header: %r", header)

    def _find_eof_marker(self) -> int:
        position = len(self.data)
        line = b""
        first = True
        # The bytes of `line` end here, so an inline %%EOF starts at end - len(line) + index.
        end = position
        while True:
            marker = line.find(b"%%EOF")
            if marker == 0:
                break
            if marker > 0 and first:
                # Only the last line may carry the marker after other text, so a %%EOF
                # inside stream data is not taken for the trailer (pypdf #4127).
                if line[:marker].lstrip(WHITESPACE):
                    logger.warning("EOF marker not at start of line")
                    return end - len(line) + marker
                break
            if line and first:
                if line.strip().endswith(TRUNCATED_EOF_MARKERS):
                    logger.warning("EOF marker seems truncated")
                    break
                first = False
            if b"startxref" in line:
                logger.warning(
                    "CAUTION: startxref found while searching for %%EOF. "
                    "The file might be truncated and some data might not be read."
                )
            if position < HEADER_SIZE:
                if self.strict:
                    raise PdfReadError("EOF marker not found")
                logger.warning("EOF marker not found")
            end = position
            line, position = previous_line(self.data, position)
        return position

    def _find_startxref(self, position: int) -> int:
        line, position = previous_line(self.data, position)
        # Further %%EOF markers below the last revision's are skipped (pypdf #4008).
        duplicates = 0
        while line.startswith(b"%%EOF") and position > 0:
            if duplicates == STARTXREF_RECOVERY_LINES:
                break
            line, position = previous_line(self.data, position)
            duplicates += 1
        if duplicates:
            logger.warning("Duplicate %%EOF marker(s) found, skipping them")
        try:
            return self._integer_then_keyword(int(line), position)
        except ValueError:
            pass
        if not line.startswith(b"startxref"):
            raise PdfReadError("startxref not found")
        value = line[9:].strip()
        if not is_valid_startxref_value(value):
            raise PdfReadError("startxref not found")
        startxref = int(value)
        logger.warning("startxref on same line as offset")
        return startxref

    def _integer_then_keyword(self, startxref: int, position: int) -> int:
        line, position = previous_line(self.data, position)
        if line.startswith(b"startxref"):
            return startxref
        # A broken update can leave a corrupt pointer after an intact one. Recovering
        # breaks the standard, so strict mode does not.
        if self.strict:
            raise PdfReadError("startxref not found")
        offset: int | None = None
        for _ in range(STARTXREF_RECOVERY_LINES):
            if position <= 0:
                break
            line, position = previous_line(self.data, position)
            if not line.startswith(b"startxref"):
                try:
                    offset = int(line)
                except ValueError:
                    offset = None
                continue
            if len(line) > 9:
                value = line[9:].strip()
                if not is_valid_startxref_value(value):
                    continue
                return int(value)
            if offset is not None:
                logger.warning(
                    "found startxref pointing to a previous revision after a corrupt one"
                )
                return offset
            break
        raise PdfReadError("startxref not found")

    def _xref_issue(self, startxref: int) -> int:
        if startxref == 0:
            return 4
        stream = self.stream
        stream.seek(startxref - 1, 0)
        byte = stream.read(1)
        if byte == b"j":
            byte = stream.read(1)
        if byte not in b"\r\n \t":
            return 1
        if stream.read(4) == b"xref":
            return 0
        byte = b""
        while byte in b"0123456789 \t":
            byte = stream.read(1)
            if byte == b"":
                return 2
        return 0 if (byte + stream.read(2)).lower() == b"obj" else 3

    def _read_tables(self, startxref: int | None, issue: int) -> None:
        stream = self.stream
        visited: set[int] = set()
        while startxref is not None:
            if startxref in visited:
                logger.warning("Circular xref chain detected at offset %d, stopping", startxref)
                break
            visited.add(startxref)
            stream.seek(startxref, 0)
            byte = stream.read(1)
            if byte in b"\r\n":
                byte = stream.read(1)
            if byte == b"x":
                startxref = self._read_table_and_trailer()
            elif issue:
                try:
                    self._rebuild()
                    break
                except PdfReadError, PdfParseError, ValueError:
                    issue = 0
            elif byte.isdigit():
                try:
                    dictionary = self._read_xref_stream()
                except Exception as error:  # noqa: BLE001 - as pypdf, whatever fails
                    if "/Root" in self.trailer:
                        logger.warning("Previous trailer cannot be read: %s", error.args)
                        break
                    raise PdfReadError(f"Trailer cannot be read: {error!s}") from error
                self._merge_xref_stream(dictionary)
                startxref = self._trailer_offset(dictionary, "/Prev")
            else:
                startxref = self._after_bad_xref_character(startxref)

    def _read_object(self) -> Any:
        self.lexer.rewind(self.stream.tell())
        try:
            value = self.lexer.parse_object()
        except PdfParseError as error:
            raise PdfReadError(str(error)) from error
        self.stream.seek(self.lexer.pos)
        return to_generic(value, self.pdf)

    def _read_table(self) -> None:
        stream = self.stream
        if stream.read(3) != b"ref":
            raise PdfReadError("xref table read error")
        _skip_whitespace(stream)
        first_time = True
        recovered: dict[int, tuple[int, int]] | None = None
        previous_position: int | None = None
        while True:
            number = read_object(stream, self.pdf)
            if not isinstance(number, int):
                if self.strict:
                    raise PdfReadError(
                        f"Invalid xref subsection header: expected an object number, got {number!r}"
                    )
                logger.warning(
                    "Invalid xref subsection header: expected an object number, got %s. "
                    "Rebuilding xref table.",
                    number,
                )
                self._rebuild()
                stream.read()
                return
            if first_time and number != 0:
                self.xref_index = number
                if self.strict:
                    logger.warning(
                        "Xref table not zero-indexed. ID numbers for objects will be corrected."
                    )
            first_time = False
            _skip_whitespace(stream)
            size = read_object(stream, self.pdf)
            if not isinstance(size, int):
                logger.warning("Invalid/Truncated xref table. Rebuilding it.")
                self._rebuild()
                stream.read()
                return
            if size > (size_limit := len(self.data) // XREF_ENTRY_SIZE):
                raise LimitReachedError(
                    f"Declared size {size} exceeds allowed limit of {size_limit}!"
                )
            _skip_whitespace(stream)
            if self._read_regular_entries(number, size):
                number += size
            else:
                for _ in range(size):
                    recovered = self._read_entry(number, recovered)
                    number += 1
            _skip_whitespace(stream)
            while stream.read(1) == b"%":
                stream.seek(-1, 1)
                stream.readline()
                _skip_whitespace(stream)
            stream.seek(-1, 1)
            tag = stream.read(7)
            if tag == b"trailer":
                return
            stream.seek(-7, 1)
            position = stream.tell()
            if position == previous_position:
                raise PdfReadError(f"Xref parsing stuck at position {position}: {tag!r}")
            previous_position = position

    def _read_regular_entries(self, number: int, size: int) -> bool:
        """_read_entry for each of size entries, if all have exactly the form of the standard.

        Otherwise False, with the stream where it was.
        """
        stream = self.stream
        position = stream.tell()
        rows = stream.read(XREF_ENTRY_SIZE * size)
        if len(rows) == XREF_ENTRY_SIZE * size and pypdf_table_entries(
            rows, number, self.xref, self.xref_free_entry
        ):
            return True
        stream.seek(position)
        return False

    def _read_entry(
        self, number: int, recovered: dict[int, tuple[int, int]] | None
    ) -> dict[int, tuple[int, int]] | None:
        stream = self.stream
        line = stream.read(20)
        if not line:
            raise PdfReadError("Unexpected empty line in Xref table.")
        # Entries are 20 bytes, but CRLF line ends make some 21.
        while line[0] in b"\r\n":
            stream.seek(-19, 1)
            line = stream.read(20)
            if len(line) != XREF_ENTRY_SIZE:
                raise PdfReadError("Unexpected EOF in Xref table.")
        # A single line end with no space before it bleeds into the next entry.
        if line[-1] in b"0123456789t":
            stream.seek(-1, 1)
        try:
            offset_text, generation_text = line[:16].split(b" ")
            kind = line[17:18]
            offset, generation = int(offset_text), int(generation_text)
            if offset < 0 and kind == b"n":
                raise ValueError(f"negative offset {offset}")
        except ValueError:
            if recovered is None:
                recovered = {}
                for found, found_generation, start in find_objects(self.data):
                    recovered.setdefault(found, (start, found_generation))
            if number in recovered:
                logger.warning("entry %d in Xref table invalid but object found", number)
                offset, generation = recovered[number]
                kind = b"n"
            else:
                logger.warning("entry %d in Xref table invalid; object not found", number)
                generation, offset, kind = 65535, -1, b"f"
        if generation not in self.xref:
            self.xref[generation] = {}
            self.xref_free_entry[generation] = {}
        table = self.xref[generation]
        if number not in table:  # Read backwards, so the newest table comes first.
            if kind == b"n":
                table[number] = offset
            # pypdf notes the entry under its generation and under 65535 too, each only
            # where a table has had that generation: a cross-reference stream adds none.
            for key in (generation, 65535):
                free = self.xref_free_entry.get(key)
                if free is not None:
                    free[number] = kind == b"f"
        return recovered

    def _read_table_and_trailer(self) -> int | None:
        stream = self.stream
        self._read_table()
        if stream.read(1) == b"":
            return None
        stream.seek(-1, 1)
        _skip_whitespace(stream)
        # Read as pypdf reads it: a trailer with something wrong in it gives the entries
        # before that, unless the reader is strict.
        trailer = read_object(stream, self.pdf)
        if not isinstance(trailer, DictionaryObject):
            raise PdfReadError(
                f"Expected a dictionary object in the trailer, got {trailer.__class__.__name__}"
            )
        for key, value in trailer.items():
            if key not in self.trailer:
                self.trailer[key] = value
        self._read_hybrid_stream(trailer)
        return self._trailer_offset(trailer, "/Prev")

    def _trailer_offset(self, trailer: DictionaryObject, key: str) -> int | None:
        """The byte offset a trailer gives under `key`, which must be a direct integer: the
        cross-reference data is not complete yet, so a reference is not followed."""
        if key not in trailer:
            return None
        value = trailer.raw_get(key)
        if isinstance(value, int):
            return value
        description = (
            f"{value.idnum} {value.generation} R"
            if isinstance(value, IndirectObject)
            else repr(value)
        )
        if self.strict:
            raise PdfReadError(f"{key} in the trailer is not an integer: {description}")
        logger.warning("%s in the trailer is not an integer: %s, ignoring it", key, description)
        return None

    def _read_hybrid_stream(self, trailer: DictionaryObject) -> None:
        """Read the cross-reference stream a trailer names under /XRefStm, if it can be."""
        offset = self._trailer_offset(trailer, "/XRefStm")
        if offset is None:
            return
        stream = self.stream
        position = stream.tell()
        try:
            stream.seek(offset + 1, 0)
            self._read_xref_stream()
        except LimitReachedError:
            # A limit ends the reading; it is not a table that cannot be read.
            raise
        except Exception:  # noqa: BLE001 - as pypdf, whatever else fails is reported
            logger.warning("XRef object at %d can not be read, some object may be missing", offset)
        stream.seek(position, 0)

    def _after_bad_xref_character(self, startxref: int) -> int | None:
        if startxref == 0:
            if self.strict:
                raise PdfReadError("/Prev=0 in the trailer (try opening with strict=False)")
            logger.warning("/Prev=0 in the trailer - assuming there is no previous xref table")
            return None
        # An off-by-one pointer is common, so look nearby.
        stream = self.stream
        stream.seek(-11, 1)
        nearby = stream.read(20).find(b"xref")
        if nearby != -1:
            return startxref - (10 - nearby)
        stream.seek(startxref, 0)
        for look in range(25):
            if stream.read(1).isdigit():
                return startxref + look
        if "/Root" in self.trailer and not self.strict:
            logger.warning("Invalid parent xref., rebuild xref")
            try:
                self._rebuild()
            except (PdfParseError, ValueError) as error:
                raise PdfReadError("Cannot rebuild xref") from error
            return None
        raise PdfReadError("Could not find xref table at specified location")

    def _read_indirect(self, position: int) -> Any:
        lexer = self.lexer
        lexer.rewind(position)
        lexer.read_indirect_header()
        return lexer.parse_object()

    def _read_xref_stream(self) -> DictionaryObject:
        # The stream is read as pypdf reads it, with its own parser, and kept in its cache of
        # read objects, where get_object finds it.
        stream = self.stream
        stream.seek(-1, 1)
        number, generation = self.pdf.read_object_header(stream)
        dictionary = read_object(stream, self.pdf)
        if dictionary["/Type"] != "/XRef":
            raise PdfReadError(f"Unexpected type {dictionary['/Type']!r}")
        self.pdf.cache_indirect_object(generation, number, dictionary)
        if "/Size" not in dictionary:
            raise PdfReadError(f"Size missing from XRef stream {dictionary!r}!")
        widths = dictionary.get("/W")
        if not isinstance(widths, list) or len(widths) < XREF_STREAM_FIELDS:
            raise PdfReadError(f"XRef stream /W must have at least 3 entries, got {widths!r}.")
        if self.strict and len(widths) > XREF_STREAM_FIELDS:
            raise PdfReadError(f"Too many entry sizes: {widths}")
        data = dictionary.get_data()
        # As pypdf: the stream stays in resolved_objects, without its decoded data.
        if isinstance(dictionary, EncodedStreamObject):
            dictionary.decoded_self = None
        pairs = self._sanitized_pairs(
            dictionary.get("/Index", [0, dictionary["/Size"]]), widths, len(data)
        )
        self.xref_stream_entries += sum(pairs[1::2])
        if self.xref_stream_entries > self.xref_stream_maximum_entries:
            raise LimitReachedError(
                f"Maximum XRef stream entry limit reached: "
                f"{self.xref_stream_entries} > {self.xref_stream_maximum_entries}."
            )
        self._read_subsections(pairs, widths, data)
        return dictionary

    def _sanitized_pairs(self, pairs: list[int], widths: list[int], length: int) -> list[int]:
        entry_bytes = sum(int(width) for width in widths[:3])
        if entry_bytes == 0:
            message = "Cross-reference stream encodes no entry data."
            if self.strict:
                raise PdfStreamError(message)
            logger.warning(message)
            return []
        maximum = length // entry_bytes + 1
        result: list[int] = []
        total = 0
        for index, value in enumerate(pairs):
            count = int(value)
            if index % 2:
                if count < 0:
                    if self.strict:
                        raise PdfStreamError(f"Negative XRef count {count}.")
                    logger.warning("Negative XRef count %d, using 0.", count)
                    count = 0
                if total + count > maximum:
                    if self.strict:
                        raise LimitReachedError(
                            f"Total XRef entries {total + count} exceed maximum "
                            f"allowed value {maximum}."
                        )
                    clamped = max(0, maximum - total)
                    logger.warning(
                        "Clamping XRef count from %d to %d to fit stream size.", count, clamped
                    )
                    count = clamped
                total += count
            result.append(count)
        return result

    def _read_subsections(self, pairs: list[int], widths: list[int], data: bytes) -> None:
        size = sum(pairs[1::2])
        # A width of 0 gives a field its default; a fourth field is never read.
        sizes = [int(width) for width in widths[:3]]
        if (
            size
            and len(sizes) == 3
            and all(0 <= width <= 8 for width in sizes)
            and len(data) >= sum(sizes) * size
            and all(
                -XREF_NUMBER_LIMIT <= first <= XREF_NUMBER_LIMIT - count
                for first, count in batched(pairs[: len(pairs) // 2 * 2], 2, strict=True)
            )
        ):
            kind = pypdf_stream_entries(
                data, sizes, pairs, self.xref, self.xref_objStm, bool(self.strict)
            )
            if kind is not None:
                raise PdfReadError(f"Unknown xref type: {kind}")
            return
        entries = self._stream_entries(size, widths, data)
        for index in range(0, len(pairs) - 1, 2):
            numbers = range(pairs[index], pairs[index] + pairs[index + 1])
            # numbers comes first: zip stops at its end without taking another entry.
            for number, (kind, first, second) in zip(numbers, entries):
                if kind == 1:
                    table = self.xref.setdefault(second, {})
                    if number not in table and number not in self.xref_objStm:
                        table[number] = first
                elif kind == XREF_ENTRY_TYPE_COMPRESSED:
                    if number not in self.xref.get(0, ()) and number not in self.xref_objStm:
                        self.xref_objStm[number] = (first, second)
                elif kind != 0 and self.strict:
                    raise PdfReadError(f"Unknown xref type: {kind}")

    @staticmethod
    def _stream_entries(
        size: int, widths: list[int], data: bytes
    ) -> Iterator[tuple[int, int, int]]:
        """The type and two fields of each of size entries of a cross-reference stream."""
        position = 0
        for _ in range(size):
            entry = []
            for index, default in enumerate((1, 0, 0)):
                width = widths[index]
                entry.append(
                    int.from_bytes(data[position : position + width]) if width else default
                )
                position += width
            yield entry[0], entry[1], entry[2]

    def _merge_xref_stream(self, dictionary: DictionaryObject) -> None:
        for key in XREF_STREAM_TRAILER_KEYS:
            if key in dictionary and key not in self.trailer:
                self.trailer[NameObject(key)] = dictionary.raw_get(key)
        self._read_hybrid_stream(dictionary)

    def _check_rebuild_entries(self, count: int) -> None:
        if count > self.xref_rebuild_maximum_entries:
            raise LimitReachedError(
                f"Maximum xref rebuild entry limit exceeded: "
                f"{count} > {self.xref_rebuild_maximum_entries}."
            )

    def _rebuild(self) -> None:
        self.xref = {}
        # The rebuild goes through the whole file, so the limit of a stream's length bounds it.
        maximum_length = get_configuration().maximum_declared_stream_length
        if len(self.data) > maximum_length:
            raise LimitReachedError(
                f"Maximum xref rebuild input length exceeded: {len(self.data)} > {maximum_length}."
            )
        objects: list[tuple[int, int, int]] = []
        for found in find_objects(self.data):
            objects.append(found)
            self._check_rebuild_entries(len(objects))
        objects.sort(key=itemgetter(2))
        for number, generation, start in objects:
            self.xref.setdefault(generation, {})[number] = start
        logger.warning("parsing for Object Streams")
        self._read_object_streams(objects)
        trailers = [*self._xref_stream_trailers(objects), *self._literal_trailers()]
        for _, trailer in sorted(trailers, key=itemgetter(0)):
            self.trailer.update(trailer)

    def _xref_stream_trailers(
        self, objects: list[tuple[int, int, int]]
    ) -> Iterator[tuple[int, DictionaryObject]]:
        starts = [start for _, _, start in objects]
        seen: set[int] = set()
        for match in re.finditer(rb"/XRef\b", self.data):
            index = bisect_right(starts, match.start()) - 1
            if index < 0 or starts[index] in seen:
                continue
            seen.add(starts[index])
            try:
                value = to_generic(self._read_indirect(starts[index]), self.pdf)
            except PdfParseError, ValueError:
                continue
            if isinstance(value, DictionaryObject) and value.get("/Type") == "/XRef":
                trailer = DictionaryObject()
                for key in XREF_STREAM_TRAILER_KEYS:
                    if key in value:
                        trailer[NameObject(key)] = value.raw_get(key)
                yield starts[index], trailer

    def _read_object_streams(self, objects: list[tuple[int, int, int]]) -> None:
        """Put the objects the file's object streams list into xref_objStm, as pypdf's
        rebuild does: under the stream's number and their offset in it. They count towards
        the rebuild's limit."""
        starts = [start for _, _, start in objects]
        count = len(objects)
        seen: set[int] = set()
        for match in re.finditer(rb"/ObjStm\b", self.data):
            index = bisect_right(starts, match.start()) - 1
            if index < 0 or starts[index] in seen:
                continue
            seen.add(starts[index])
            try:
                value = to_generic(self._read_indirect(starts[index]), self.pdf)
                if not isinstance(value, StreamObject) or value.get("/Type") != "/ObjStm":
                    continue
                header = BytesIO(value.get_data())
            except LimitReachedError:
                raise
            except Exception:  # noqa: BLE001, S112 - as pypdf, whatever fails is skipped
                continue
            # Pairs of object number and offset, up to the first word that is no number.
            # pypdf reads them a byte at a time, and the steps are kept: it reads on into
            # the objects where they start with digits, and at the end of the data it steps
            # back a byte, so a last number without an offset gets its own last digit.
            while True:
                number = read_until_whitespace(header, _MAXIMUM_PART_LENGTH, self.strict)
                if not number.isdigit():
                    break
                skip_over_whitespace(header)
                header.seek(-1, 1)
                offset = read_until_whitespace(header, _MAXIMUM_PART_LENGTH, self.strict)
                if not offset.isdigit():
                    break
                self.xref_objStm[int(number)] = (objects[index][0], int(offset))
                count += 1
                self._check_rebuild_entries(count)

    def _literal_trailers(self) -> Iterator[tuple[int, DictionaryObject]]:
        for match in re.finditer(rb"trailer[\x00\t\n\f\r ]*<<", self.data):
            position = match.end() - 2
            # pypdf's own parser, which keeps what it can of a damaged dictionary.
            self.stream.seek(position)
            yield position, read_object(self.stream, self.pdf)


# The end of a stream's dictionary and its keyword, with white-space or comments between.
STREAM_KEYWORD = re.compile(rb">>(?:[\x00\t\n\x0c\r ]|%[^\r\n]*)*stream")


def stream_keyword(data: bytes, offset: int) -> re.Match[bytes] | None:
    """The stream keyword of the object at `offset`, not one of a later object."""
    match = STREAM_KEYWORD.search(data, offset)
    if match is None or data.find(b"endobj", offset, match.start()) >= 0:
        return None
    return match


# pypdf ends a name at white-space or a delimiter, and its white-space leaves out NUL.
NAME_INTO_NUL = re.compile(rb"/[^\t\n\x0c\r ()<>\[\]{}/%\x00]*\x00")
# A string escape pypdf keeps its backslash for, where PDF drops it: an unknown escaped
# character, or an octal code above 255, after any escaped backslashes. Only a hint, as it
# can match outside a string too.
PYPDF_ONLY_ESCAPE = re.compile(rb"(?<!\\)(?:\\\\)*\\(?:[^nrtbf()\\0-7\r\n]|[4-7][0-7]{2})")
# Where an object's own values end: its stream keyword or its endobj.
OBJECT_VALUES_END = re.compile(rb"stream|endobj")
# A hexadecimal string with a byte that is neither a digit nor white-space, which pypdf
# refuses and PDF passes over.
HEX_WITH_OTHER = re.compile(
    rb"<(?!<)(?<!<<)[0-9A-Fa-f\x00\t\n\x0c\r ]*[^0-9A-Fa-f\x00\t\n\x0c\r >]"
)
# A carriage return in a literal string, which pypdf keeps and PDF reads as a line feed.
# Only a hint: a parenthesis with a carriage return before the next closing one.
STRING_ACROSS_CR = re.compile(rb"\([^)]*\r")


def plain_header(data: bytes, offset: int, number: int, generation: int) -> bool:
    """Whether `number generation obj` is what the file has at offset, which core and pypdf
    then read alike."""
    if data.startswith(b"%d %d obj" % (number, generation), offset):
        return True
    match = OBJECT_HEADER.match(data, offset)
    return match is not None and int(match[1]) == number and int(match[2]) == generation


INDIRECT_HEADER = re.compile(rb"[\x00\t\n\x0c\r ]*\d+[\x00\t\n\x0c\r ]+\d+[\x00\t\n\x0c\r ]+obj")
OBJECT_HEADER = re.compile(rb"[\x00\t\n\x0c\r ]*(\d+)[\x00\t\n\x0c\r ]+(\d+)[\x00\t\n\x0c\r ]+obj")
# A stream's decoding entry holding a reference, at its top or nested, which core's resolver
# replaces. Only a hint: the dictionary is then read to find which.
DECODE_KEY_REFERENCE = re.compile(
    rb"/(?:Filter|DecodeParms|DP|FFilter|FDecodeParms)\b[^/]*?"
    rb"\d+[\x00\t\n\x0c\r ]+\d+[\x00\t\n\x0c\r ]+R"
    rb"|/(?:DecodeParms|DP|FDecodeParms)[\x00\t\n\x0c\r ]*<<"
)
PDF_WHITESPACE = b"\x00\t\n\x0c\r "


def stream_framed_plainly(data: bytes, offset: int, declared: int) -> bool:
    """Whether the stream object at `offset` is laid out as pypdf's reader takes without a
    second look: its keyword right after the dictionary, any spaces and one line end, `declared`
    bytes, and `endstream` after any white-space. Anything else pypdf reads in its own ways,
    or refuses.
    """
    keyword = stream_keyword(data, offset)
    if keyword is None or b"%" in keyword[0]:
        # A comment before the keyword: pypdf reads the dictionary and no stream.
        return False
    start = keyword.end()
    while data[start : start + 1] == b" ":
        start += 1
    line_end = data[start : start + 1]
    if line_end == b"\r":
        start += 2 if data[start + 1 : start + 2] == b"\n" else 1
    elif line_end == b"\n":
        start += 1
    else:
        return False
    after = start + declared
    size = len(data)
    if after > size:
        return False
    while after < size and data[after] in PDF_WHITESPACE:
        after += 1
    return data.startswith(b"endstream", after)
