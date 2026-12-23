# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

lazy from core_pdf.impl.spec.s_07_syntax.trees import MalformedFn, raise_malformed


class Recovery:
    __slots__ = ("enabled",)

    enabled: bool

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def malformed(self, message: str) -> None:
        if not self.enabled:
            raise_malformed(message)

    def reject[T](self, error: BaseException, context: str, fallback: T) -> T:  # noqa: ARG002
        if not self.enabled:
            raise error
        return fallback


STRICT = Recovery(False)
LENIENT = Recovery(True)


@dataclass(frozen=True, slots=True)
class RecoveryMode:
    objects: bool
    dictionary_structure: bool
    # Whether an indirect object's dictionary, array or stream is kept when something other
    # than endobj follows it. On where a cross-reference table has named the object, so
    # that one stray token does not lose it; off where objects are candidates being told
    # apart, as in the scan that rebuilds a table, which takes those that end cleanly.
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
