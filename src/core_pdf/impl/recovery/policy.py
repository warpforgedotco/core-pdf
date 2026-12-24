# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from core_pdf.impl.base.diagnostics import LIMIT, MALFORMED, Diagnostics, error_kind
lazy from core_pdf.impl.spec.s_07_syntax.trees import MalformedFn, raise_malformed


class Recovery:
    """How a malformed object is met: declined and read around when enabled, raised when
    not. A document's own Recovery records what it declines in diagnostics."""

    __slots__ = ("enabled", "diagnostics")

    enabled: bool
    diagnostics: Diagnostics | None

    def __init__(self, enabled: bool, diagnostics: Diagnostics | None = None) -> None:
        self.enabled = enabled
        self.diagnostics = diagnostics

    def malformed(self, message: str, context: str = "object") -> None:
        if not self.enabled:
            raise_malformed(message)
        if self.diagnostics is not None:
            self.diagnostics.record(MALFORMED, context, message)

    def reject[T](self, error: BaseException, context: str, fallback: T) -> T:
        if not self.enabled:
            raise error
        if self.diagnostics is not None:
            self.diagnostics.record(error_kind(error), context, str(error))
        return fallback

    def limit(self, context: str, message: str) -> None:
        """Record that something past a limit of this reader was left out or simplified."""
        if self.diagnostics is not None:
            self.diagnostics.record(LIMIT, context, message)


STRICT = Recovery(False)
LENIENT = Recovery(True)


@dataclass(frozen=True, slots=True)
class RecoveryMode:
    objects: bool
    dictionary_structure: bool
    # Whether an indirect object's dictionary, array or stream is kept when something other
    # than endobj follows it. On where a cross-reference table has named the object, so
    # that one stray token does not lose it, and in the scan that rebuilds a table, which
    # keeps one whose header starts a line; off where a section or a trailer is read.
    unterminated: bool = False

    STRICT: ClassVar[RecoveryMode]
    TOLERANT: ClassVar[RecoveryMode]
    RESOLVING: ClassVar[RecoveryMode]

    @property
    def dictionaries(self) -> bool:
        return self.objects and self.dictionary_structure


RecoveryMode.STRICT = RecoveryMode(False, False)
RecoveryMode.TOLERANT = RecoveryMode(True, True)
RecoveryMode.RESOLVING = RecoveryMode(True, True, True)


def recovery_policy(recover: bool | Recovery) -> Recovery:
    if isinstance(recover, Recovery):
        return recover
    return LENIENT if recover else STRICT


__all__ = ("LENIENT", "STRICT", "MalformedFn", "Recovery", "RecoveryMode", "recovery_policy")
