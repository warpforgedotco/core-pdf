# SPDX-License-Identifier: AGPL-3.0-only

"""What a document was read around.

A file with a malformed object, a stream that cannot be decoded or content past one of this
reader's limits is still read: the object is declined and the rest kept. Diagnostics is the
record of what was declined, one per document, so that a caller can tell a page that is
empty from a page that could not be read.

A layer that holds the document records through its Recovery. A layer that does not (a font
program reader, an image decoder, the rasteriser) calls report(), which records on the
document whose page is being read: capture, composition and extraction of a page run
inside that document's recording().
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar, Token
from dataclasses import dataclass
from functools import wraps
from typing import Literal

from core_pdf.impl.spec.exceptions import PdfUnsupportedError
from core_pdf.impl.spec.limits import DEFAULT_LIMITS, Limits, current_limits, within
from core_pdf.impl.spec.s_07_filters.errors import FilterLimitError, FilterUnsupportedError

type DiagnosticKind = Literal["malformed", "limit", "unreadable"]

# The file breaks a rule of its format, and was read without what broke it.
MALFORMED: DiagnosticKind = "malformed"
# Something is past a limit of this reader, and was left out or simplified.
LIMIT: DiagnosticKind = "limit"
# A stream, image or font this reader cannot decode, damaged or not implemented.
UNREADABLE: DiagnosticKind = "unreadable"

# The distinct diagnostics one document keeps. A stream of garbage can break a rule at every
# token: the same diagnostic is counted rather than repeated, and those past this many are
# counted in Diagnostics.dropped.
MAX_DIAGNOSTICS = 1024
MAX_MESSAGE_LENGTH = 240


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """One thing a document was read around.

    context names what was being read (content-stream, image, font, xref, ...), page is
    the number of the page it was met on, from 1, or None when it was met outside a page,
    and count is how many times it was met.
    """

    kind: DiagnosticKind
    context: str
    message: str
    page: int | None = None
    count: int = 1


class Recording:
    """The time a page of a document is being read: report() records on that document, and
    what is decoded is decoded under the document's limits."""

    __slots__ = ("diagnostics", "limits", "page", "token")

    def __init__(self, diagnostics: Diagnostics, page: int | None) -> None:
        self.diagnostics = diagnostics
        self.page = page
        # The document's limits hold for the same time: what is read is read under them.
        self.limits = within(diagnostics.limits)
        self.token: Token[Recording | None] | None = None

    def __enter__(self) -> Recording:
        self.token = RECORDING.set(self)
        self.limits.__enter__()
        return self

    def __exit__(self, *args: object) -> None:
        token = self.token
        if token is not None:
            self.token = None
            self.limits.__exit__()
            RECORDING.reset(token)


RECORDING: ContextVar[Recording | None] = ContextVar("core_pdf_recording", default=None)


class Diagnostics:
    __slots__ = ("counts", "dropped", "limits", "recorded")

    def __init__(self, limits: Limits = DEFAULT_LIMITS) -> None:
        # The limits of the document these are the diagnostics of.
        self.limits = limits
        self.counts: dict[tuple[DiagnosticKind, str, str, int | None], int] = {}
        self.dropped = 0
        # Every diagnostic recorded, repeats and dropped ones included.
        self.recorded = 0

    def record(self, kind: DiagnosticKind, context: str, message: str) -> None:
        """Record a diagnostic, on the page being read if one of this document is."""
        recording = RECORDING.get()
        page = recording.page if recording is not None and recording.diagnostics is self else None
        self.add(kind, context, message, page)

    def add(self, kind: DiagnosticKind, context: str, message: str, page: int | None) -> None:
        key = (kind, context, message[:MAX_MESSAGE_LENGTH], page)
        self.recorded += 1
        counts = self.counts
        count = counts.get(key)
        if count is not None:
            counts[key] = count + 1
        elif len(counts) < MAX_DIAGNOSTICS:
            counts[key] = 1
        else:
            self.dropped += 1

    def entries(self) -> tuple[Diagnostic, ...]:
        """The diagnostics in the order each was first met."""
        entries = [
            Diagnostic(kind, context, message, page, count)
            for (kind, context, message, page), count in tuple(self.counts.items())
        ]
        if self.dropped:
            entries.append(
                Diagnostic(
                    LIMIT,
                    "diagnostics",
                    f"only the first {MAX_DIAGNOSTICS} distinct diagnostics are kept",
                    None,
                    self.dropped,
                )
            )
        return tuple(entries)

    def recording(self, page: int | None = None) -> Recording:
        return Recording(self, page)


def report(kind: DiagnosticKind, context: str, message: str) -> None:
    """Record a diagnostic on the document whose page is being read, if one is."""
    recording = RECORDING.get()
    if recording is not None:
        recording.diagnostics.add(kind, context, message, recording.page)


def reported() -> int:
    """How many diagnostics the document whose page is being read has recorded. Two values
    that are equal say nothing was reported between them: what leaves something out for a
    reason it cannot tell reports that, unless whatever failed below it already did."""
    recording = RECORDING.get()
    return 0 if recording is None else recording.diagnostics.recorded


def replay(notes: Iterable[tuple[DiagnosticKind, str, str]]) -> None:
    """Report again what was reported when something now reused was first read: a font
    program or a CMap kept for the documents after the one that parsed it."""
    recording = RECORDING.get()
    if recording is not None:
        for kind, context, message in notes:
            recording.diagnostics.add(kind, context, message, recording.page)


def captured() -> tuple[Recording, Diagnostics]:
    """A recording that keeps what is reported inside it from the document being read, and
    the diagnostics it keeps them in: for parsing what is cached for other documents,
    which are each told what was reported by replay()."""
    diagnostics = Diagnostics(current_limits())
    return diagnostics.recording(), diagnostics


def report_unreported(before: int, kind: DiagnosticKind, context: str, message: str) -> None:
    """report(kind, context, message), unless something was reported since reported()
    gave before: what failed below has then said why already."""
    recording = RECORDING.get()
    if recording is not None and recording.diagnostics.recorded == before:
        recording.diagnostics.add(kind, context, message, recording.page)


def error_kind(error: BaseException) -> DiagnosticKind:
    """The kind of diagnostic an error that was read around makes."""
    if isinstance(error, FilterLimitError):
        return LIMIT
    if isinstance(error, (FilterUnsupportedError, PdfUnsupportedError)):
        return UNREADABLE
    return MALFORMED


def report_error(context: str, error: BaseException, before: int | None = None) -> None:
    """Record an error that was read around, as the kind of diagnostic it makes. before:
    what reported() gave before the failing call, for an error whose cause may have been
    reported where it was met; nothing is recorded then."""
    recording = RECORDING.get()
    if recording is not None and before in (None, recording.diagnostics.recorded):
        message = str(error) or type(error).__name__
        recording.diagnostics.add(error_kind(error), context, message, recording.page)


def recording_of(subject: object) -> AbstractContextManager[object]:
    """The recording of subject, a page or a rendered page, or nothing for an object that
    keeps no diagnostics."""
    recording = getattr(subject, "recording", None)
    return nullcontext() if recording is None else recording()


def records[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Run function, whose first argument is a page or a rendered page, inside that page's
    recording, so that report() anywhere below it records on the page's document."""

    @wraps(function)
    def recorded(*args: P.args, **kwargs: P.kwargs) -> R:
        with recording_of(args[0] if args else None):
            return function(*args, **kwargs)

    return recorded


__all__ = (
    "LIMIT",
    "MALFORMED",
    "MAX_DIAGNOSTICS",
    "UNREADABLE",
    "Diagnostic",
    "DiagnosticKind",
    "Diagnostics",
    "Recording",
    "captured",
    "error_kind",
    "recording_of",
    "replay",
    "records",
    "report",
    "report_error",
    "report_unreported",
    "reported",
)
