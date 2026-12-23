# SPDX-License-Identifier: AGPL-3.0-only

"""ISO 32000-2 7: the errors raised for a file that breaks the syntax or cannot be read."""

from __future__ import annotations

import struct


class PdfError(Exception):
    pass


class PdfParseError(PdfError, ValueError):
    """The file is malformed. It is a ValueError too, so that code written to tolerate the
    ValueError a parser used to raise tolerates this."""


class PdfDecryptionError(PdfError):
    pass


class PdfInvalidPermissionsError(PdfDecryptionError):
    """The password is right, but /Perms does not match /P, so the file was altered."""

    def __init__(self, message: str, password_kind: str) -> None:
        super().__init__(message)
        self.password_kind = password_kind


class PdfUnsupportedError(PdfError):
    pass


class PdfPasswordError(PdfUnsupportedError): ...


# What Python raises from arithmetic, indexing, unpacking and conversion on values a file
# supplied. A parser of untrusted bytes that lets one of these out has met input it did
# not expect, whatever the line that raised it.
INPUT_ERRORS: tuple[type[Exception], ...] = (
    ValueError,
    TypeError,
    LookupError,
    ArithmeticError,
    AttributeError,
    EOFError,
    RecursionError,
    struct.error,
)


def as_parse_error(error: BaseException, what: str = "") -> PdfParseError | None:
    """error as the one error that means a malformed file, or None when it is not about the
    file and must reach the caller: a PdfParseError is returned as it is, one of
    INPUT_ERRORS becomes a PdfParseError with error as its cause, naming what was being
    read, and any other PdfError (an unsupported feature, a failed decryption, a closed
    document, a caller's mistake) or exception (a cancellation, MemoryError) gives None."""
    if isinstance(error, PdfParseError):
        return error
    if isinstance(error, PdfError) or not isinstance(error, INPUT_ERRORS):
        return None
    detail = str(error) or type(error).__name__
    failure = PdfParseError(f"invalid {what}: {detail}" if what else detail)
    failure.__cause__ = error
    return failure


class reading_input:  # noqa: N801
    """The conversion point around a parser of untrusted bytes: inside it, whatever
    as_parse_error takes as malformed input is raised as a PdfParseError naming what was
    being read, and everything else passes unchanged.

        with reading_input("CFF font"):
            return parse_cff(data)
    """

    __slots__ = ("what",)

    def __init__(self, what: str = "") -> None:
        self.what = what

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind: object, error: BaseException | None, traceback: object) -> None:
        if error is not None:
            failure = as_parse_error(error, self.what)
            if failure is not None and failure is not error:
                raise failure from error


__all__ = (
    "INPUT_ERRORS",
    "PdfDecryptionError",
    "PdfError",
    "PdfInvalidPermissionsError",
    "PdfParseError",
    "PdfPasswordError",
    "PdfUnsupportedError",
    "as_parse_error",
    "reading_input",
)
