# SPDX-License-Identifier: AGPL-3.0-only

"""ISO 32000-2 7.3.3: integer and real number tokens."""

from __future__ import annotations

import math
from collections.abc import Iterable

from core_pdf.impl.spec.exceptions import PdfParseError


def is_integer_token(token: bytes | memoryview) -> bool:
    raw = token.tobytes() if isinstance(token, memoryview) else token
    return bool(raw) and (raw[1:].isdigit() if raw[0] in (43, 45) else raw.isdigit())


NUMBER_LEAD_BYTES = frozenset(b"+-.0123456789")


def is_number_token(token: bytes | memoryview) -> bool:
    raw = token.tobytes() if isinstance(token, memoryview) else token
    if not raw or raw[0] not in NUMBER_LEAD_BYTES:
        return False
    if raw.isdigit():
        return True
    digits = raw[1:] if raw[0] in (43, 45) else raw
    if digits.isdigit():
        return True
    before, dot, after = digits.partition(b".")
    return (
        bool(dot)
        and bool(before or after)
        and (not before or before.isdigit())
        and (not after or after.isdigit())
    )


def parse_integer_token(token: bytes | memoryview) -> int:
    raw = token.tobytes() if isinstance(token, memoryview) else token
    if not is_integer_token(raw):
        raise PdfParseError("invalid PDF integer")
    try:
        return int(raw)
    except ValueError as error:
        raise PdfParseError("PDF integer exceeds implementation limits") from error


# The largest real a PDF file is to hold (ISO 32000-1 Annex C, table C.1): the largest
# single-precision value. A tolerant reader reads a larger one as this, as MuPDF does.
MAX_REAL = 3.4028234663852886e38


def clamped_real(value: float) -> float:
    """value, or the real of its sign nearest it that a PDF file may hold. Raises
    ValueError for what is not a number."""
    if -MAX_REAL <= value <= MAX_REAL:
        return value
    if value != value:
        raise ValueError("not a number")
    return MAX_REAL if value > 0 else -MAX_REAL


def all_reals(values: Iterable[float]) -> bool:
    """Whether each of values is a real a PDF file may hold. The current matrix is kept to
    such elements, so that a number of the file times the matrix, and that product times
    a font's or a form's matrix, is still a number: matrices concatenated often enough
    would otherwise reach elements no coordinate can be multiplied by."""
    return all(-MAX_REAL <= value <= MAX_REAL for value in values)


def parse_real_token(token: bytes | memoryview) -> float:
    raw = token.tobytes() if isinstance(token, memoryview) else token
    if not is_number_token(raw):
        raise PdfParseError("invalid PDF real number")
    value = float(raw)
    if not math.isfinite(value):
        raise PdfParseError("PDF real number exceeds implementation limits")
    return value


def parse_identifier_tokens(
    object_token: bytes | memoryview,
    generation_token: bytes | memoryview,
    *,
    canonical: bool = True,
) -> tuple[int, int]:
    if canonical:
        for token in (object_token, generation_token):
            raw = token.tobytes() if isinstance(token, memoryview) else token
            if not raw.isdigit() or (len(raw) > 1 and raw[0] == 48):
                raise PdfParseError("invalid indirect object identifier")
    object_number = parse_integer_token(object_token)
    generation = parse_integer_token(generation_token)
    if object_number <= 0 or not 0 <= generation <= 65535:
        raise PdfParseError("invalid indirect object identifier")
    return object_number, generation


__all__ = (
    "is_integer_token",
    "is_number_token",
    "parse_identifier_tokens",
    "parse_integer_token",
    "parse_real_token",
)
