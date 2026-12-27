# Ported from pypdf 7.4.2, Copyright (c) 2006, Mathieu Fenniak, under its BSD-style license.
"""pypdf's object reading: read_object and the stream helpers under it.

A file goes through core-pdf's parser where that reads what pypdf reads; these, with the
read_from_stream methods of ``generic``, are pypdf's own parser, with its calls, positions,
limits and error messages. ``generic`` imports this module near its end, so these names see
a complete ``generic``.
"""

from __future__ import annotations

import logging
import re
import sys
from typing import Any

from core_pdf_compat.pypdf.generic import (
    WHITESPACES,
    ArrayObject,
    BooleanObject,
    DictionaryObject,
    FloatObject,
    IndirectObject,
    NameObject,
    NullObject,
    NumberObject,
    logger_warning,
)
lazy from core_pdf_compat.pypdf.errors import LimitReachedError, PdfReadError, PdfStreamError

logger = logging.getLogger(__name__)

# Bounds comment scanning in read_object without consuming Python recursion depth.
_MAX_LEADING_COMMENTS = 1000
INDIRECT_PATTERN = re.compile(rb"[+-]?(\d+)\s+(\d+)\s+R[^a-zA-Z]")


def read_until_regex(stream: Any, regex: re.Pattern[bytes], length: int = sys.maxsize) -> bytes:
    """Read up to a match, or to the end of the stream. The limit is checked per chunk."""
    data = bytearray()
    chunk_size = 16
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            return bytes(data)
        if (total := len(data) + len(chunk)) >= length:
            raise LimitReachedError(
                f"Read stream length of {total} exceeds maximum allowed length of {length}."
            )
        # Reread the tail, so a match can span two chunks.
        searched_from = max(0, len(data) - 16)
        data += chunk
        match = regex.search(data, searched_from)
        if match is not None:
            stream.seek(match.start() - total, 1)
            return bytes(data[: match.start()])
        if chunk_size < 8192:
            chunk_size <<= 1


def read_non_whitespace(stream: Any) -> bytes:
    token = stream.read(1)
    while token in WHITESPACES:
        token = stream.read(1)
    return token


def skip_over_comment(stream: Any) -> None:
    token = stream.read(1)
    stream.seek(-1, 1)
    if token == b"%":
        while token not in (b"\n", b"\r"):
            token = stream.read(1)
            if token == b"":
                raise PdfStreamError("File ended unexpectedly.")


def read_until_whitespace(stream: Any, max_bytes: int | None = None, strict: bool = False) -> bytes:
    text = bytearray()
    while True:
        token = stream.read(1)
        if token.isspace() or token in WHITESPACES or not token:
            break
        if max_bytes is not None and len(text) >= max_bytes:
            if strict:
                raise LimitReachedError(f"Token exceeds maximum length of {max_bytes} bytes.")
            logger_warning(
                "Token exceeds maximum length of %(max_bytes)d bytes.",
                source=__name__,
                max_bytes=max_bytes,
            )
            break
        text += token
    return bytes(text)


def skip_over_comments(stream: Any, *, limit: int | None = None) -> None:
    """Skip consecutive comments and the whitespace after each, at most ``limit`` of them."""
    token = stream.read(1)
    stream.seek(-len(token), 1)
    count = 0
    while token == b"%":
        if limit is not None and count >= limit:
            raise LimitReachedError(f"Maximum number of leading comments reached: {limit}.")
        skip_over_comment(stream)
        token = read_non_whitespace(stream)
        stream.seek(-1, 1)
        count += 1


def skip_over_whitespace(stream: Any) -> bool:
    token = stream.read(1)
    count = 0
    while token in WHITESPACES:
        count += 1
        token = stream.read(1)
    return count > 0


def read_object(  # noqa: PLR0911
    stream: Any, pdf: Any, forced_encoding: Any = None, *, parsing_budget: Any = None
) -> Any:
    from core_pdf_compat.pypdf._generic_trees import (  # noqa: PLC0415
        read_hex_string_from_stream,
        read_string_from_stream,
    )

    tok = stream.read(1)
    stream.seek(-1, 1)  # reset to start
    if tok == b"%":
        # Skip consecutive comments in a loop instead of recursing per comment.
        skip_over_comments(stream, limit=_MAX_LEADING_COMMENTS)
        tok = stream.read(1)
        stream.seek(-1, 1)  # reset to start
    if tok == b"/":
        return NameObject.read_from_stream(stream, pdf)
    if tok == b"<":
        # hexadecimal string OR dictionary
        peek = stream.read(2)
        stream.seek(-2, 1)  # reset to start
        if peek == b"<<":
            return DictionaryObject.read_from_stream(
                stream, pdf, forced_encoding, parsing_budget=parsing_budget
            )
        return read_hex_string_from_stream(stream, forced_encoding)
    if tok == b"[":
        return ArrayObject.read_from_stream(
            stream, pdf, forced_encoding, parsing_budget=parsing_budget
        )
    if tok in (b"t", b"f"):
        return BooleanObject.read_from_stream(stream)
    if tok == b"(":
        return read_string_from_stream(stream, forced_encoding)
    if tok == b"e" and stream.read(6) == b"endobj":
        return NullObject()
    if tok == b"n":
        return NullObject.read_from_stream(stream)
    if tok in b"0123456789+-.":
        # number object OR indirect reference
        peek = stream.read(20)
        match = INDIRECT_PATTERN.match(peek)
        if match is not None:
            assert pdf is not None, "mypy"
            # Continue after the "R", the match includes the character following it
            stream.seek(match.end() - 1 - len(peek), 1)
            # The object number includes an optional sign
            return IndirectObject(int(peek[: match.end(1)]), int(match[2]), pdf)
        number_end = NumberObject.NumberPattern.search(peek)
        if number_end is not None:
            # The whole number is in the peek, there is no need to read it again
            num = peek[: number_end.start()]
            stream.seek(len(num) - len(peek), 1)
            if b"." in num:
                return FloatObject(num)
            return NumberObject(num)
        stream.seek(-len(peek), 1)  # reset to start
        return NumberObject.read_from_stream(stream)
    pos = stream.tell()
    stream.seek(-20, 1)
    stream_extract = stream.read(80)
    stream.seek(pos)
    read_until_whitespace(stream)
    raise PdfReadError(
        f"Invalid Elementary Object starting with {tok!r} @{pos}: {stream_extract!r}"
    )
