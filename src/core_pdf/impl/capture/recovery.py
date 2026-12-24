# SPDX-License-Identifier: AGPL-3.0-only

from collections.abc import Callable, Iterator
from typing import Literal

from core_pdf.impl.base.diagnostics import report_error
from core_pdf.impl.base.exceptions import PdfParseError
from core_pdf.impl.base.types import PdfName
from core_pdf.impl.spec.exceptions import reading_input
from core_pdf.impl.spec.s_07_content.inline_images import (
    InlineImage,
    InlineImageDataLengthError,
    scan_inline_image_data,
)
from core_pdf.impl.spec.s_07_content.operations import (
    ContentOperand,
    ContentOperation,
    ContentToken,
    parse_content_token,
)
from core_pdf.impl.spec.s_07_syntax.lexer import PdfLexer
from core_pdf.impl.spec.s_07_syntax_primitives.tokens import WHITESPACE
from core_pdf.impl.spec.types import PdfString
lazy from core_pdf_cythonized._content import OPERANDS_KEPT, ContentScanner


def recover_inline_image_position(
    lexer: PdfLexer,
    position: int,
    is_valid_operator: Callable[[bytes], bool] | None = None,
    *,
    spaced: bool = True,
) -> int | None:
    """Where to read on after an inline image that cannot be read: after its EI, one with
    an operator after it. Unless spaced, the EI need not follow white space, and may end
    the stream."""
    data = lexer.raw_data
    data_len = lexer.data_len
    source_buffer = lexer.source_buffer
    source_bytes: bytes | None = source_buffer if type(source_buffer) is bytes else None
    search_data = source_bytes if source_bytes is not None else data.tobytes()
    pos = position
    while pos < data_len:
        marker = search_data.find(b"EI", pos)
        if marker < 0:
            return None
        after = marker + 2
        if not spaced and after == data_len:
            return after
        if (
            (not spaced or marker == 0 or data[marker - 1] in WHITESPACE)
            and after < data_len
            and data[after] in WHITESPACE
        ):
            next_pos = lexer.skip_ignored_at(after)
            word = lexer.scan_word_at(next_pos, skip_ignored=False)
            if word is None:
                return after
            token, ignored = word
            if (
                is_valid_operator(bytes(token))
                if is_valid_operator is not None
                else token in (b"BT", b"ET", b"q", b"Q", b"cm", b"Do", b"BI")
            ):
                return next_pos
        pos = marker + 1
    return None


def recover_inline_image_data(lexer: PdfLexer, error: InlineImageDataLengthError) -> InlineImage:
    data_end = error.data_start + error.expected_length
    marker = data_end
    while marker < lexer.data_len and lexer.raw_data[marker] in WHITESPACE:
        marker += 1
    if data_end <= lexer.data_len and lexer.raw_data[marker : marker + 2] == b"EI":
        lexer.pos = marker + 2
        return InlineImage(error.dictionary, bytes(lexer.raw_data[error.data_start : data_end]))
    return scan_inline_image_data(lexer, error.dictionary, error.data_start)


class CaptureRecovery:
    def resume(
        self,
        lexer: PdfLexer,
        error: PdfParseError,
        kind: str,
        start: int,
        is_operator: Callable[[bytes], bool] | None = None,
    ) -> int | None:
        message = str(error)
        if kind == "inline-image":
            if message not in {
                "unterminated inline image",
                "unterminated inline image data",
                "inline image keys must be names",
                "expected inline image data separator",
            }:
                return None
            position = recover_inline_image_position(lexer, start, is_operator)
            if position is None and message == "unterminated inline image data":
                return lexer.data_len
            if position is None and message == "expected inline image data separator":
                # Nothing separates the image's data from its operators: the image is
                # lost, and what follows the EI its data runs into is read.
                position = recover_inline_image_position(lexer, start, is_operator, spaced=False)
            return position
        if kind == "array":
            if message == "unterminated array" and lexer.pos >= lexer.data_len:
                return lexer.data_len
        elif kind == "dictionary" and (
            lexer.pos >= lexer.data_len or message == "unexpected end of PDF input"
        ):
            return lexer.data_len
        return lexer.pos if lexer.pos > start else None


KEYWORD_TOKENS = frozenset((b"BI", b"true", b"false", b"null"))
OBJECT_KEYWORDS = frozenset(("R", "obj", "endobj", "stream", "endstream"))


def iter_content_operations(
    lexer: PdfLexer,
    *,
    recovery: CaptureRecovery | None = None,
    is_operator: Callable[[bytes], bool] | None = None,
    path_state: object | None = None,
) -> Iterator[ContentOperation]:
    scanner = content_scanner(lexer, path_state)
    step = ContentFallback(lexer, scanner.operands, recovery, is_operator)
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


def content_scanner(lexer: PdfLexer, path_state: object | None = None) -> ContentScanner:
    scanner = ContentScanner(lexer.raw_data, KEYWORD_TOKENS, OBJECT_KEYWORDS, PdfName.of)
    if lexer.decipher is None or lexer.current_obj_num is None:
        scanner.enable_strings(PdfString, fill_slots=True)
    if path_state is not None:
        scanner.set_path_state(path_state)
    return scanner


class ContentFallback:
    """Parses one token the scanner hands back, with the Python lexer and its recovery.

    Called with the scanner's stop position, it returns the next operation, False
    when scanning should resume, or None at the end of the stream.
    """

    __slots__ = ("lexer", "operands", "recovery", "is_operator", "dropped")

    def __init__(
        self,
        lexer: PdfLexer,
        operands: list[ContentOperand],
        recovery: CaptureRecovery | None,
        is_operator: Callable[[bytes], bool] | None,
    ) -> None:
        self.lexer = lexer
        self.operands = operands
        self.recovery = recovery if recovery is not None else CaptureRecovery()
        self.is_operator = is_operator
        # How many operands push dropped from a full stack, as the scanner counts its own.
        self.dropped = 0

    def push(self, value: ContentOperand) -> None:
        """Add an operand as the scanner does: to a full stack, in place of its oldest."""
        operands = self.operands
        if len(operands) >= OPERANDS_KEPT:
            del operands[0]
            self.dropped += 1
        operands.append(value)

    def __call__(self, cursor: int) -> ContentOperation | Literal[False] | None:
        lexer = self.lexer
        operands = self.operands
        lexer.pos = cursor
        try:
            # The conversion point for an operand the Python lexer reads: operands nested
            # past the interpreter's stack, say, are a PdfParseError like any other.
            with reading_input():
                try:
                    token = parse_content_token(lexer)
                except InlineImageDataLengthError as error:
                    start = lexer.skip_ignored_at(cursor)
                    token = ContentToken(start, recover_inline_image_data(lexer, error))
        except PdfParseError as error:
            start = lexer.skip_ignored_at(cursor)
            prefix = bytes(lexer.raw_data[start : start + 2])
            if str(error) == "unexpected delimiter in content stream":
                lexer.pos = start + (2 if prefix == b">>" else 1)
                return False
            kind = (
                "inline-image"
                if prefix == b"BI"
                else "dictionary"
                if prefix == b"<<"
                else "array"
                if prefix.startswith(b"[")
                else "token"
            )
            resumed = self.recovery.resume(lexer, error, kind, start, self.is_operator)
            if resumed is None:
                # Left at the token that cannot be read, wherever its parser stopped, so
                # that whoever catches this knows how far the stream was read.
                lexer.pos = start
                raise
            report_error("content-stream", error)
            lexer.pos = resumed
            if kind == "inline-image":
                operands.clear()
            return False
        if token is None:
            return None
        if isinstance(token.value, InlineImage):
            self.push(token.value)
            op_name = "BI"
        elif token.is_operator and isinstance(token.value, str):
            op_name = token.value
        else:
            self.push(token.value)
            return False
        operation = (op_name, tuple(operands))
        operands.clear()
        if op_name in OBJECT_KEYWORDS:
            return False
        return operation
