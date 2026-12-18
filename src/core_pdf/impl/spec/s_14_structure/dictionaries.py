"""ISO 32000-2 14.7: structure role maps, attributes and marked-content identifiers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

from core_pdf.impl.spec.s_07_syntax.stream import PdfStream
from core_pdf.impl.spec.s_07_syntax.types import PdfDict
from core_pdf.impl.spec.types import MISSING


def parse_role_map(
    entries: Iterable[tuple[str, object]], resolve_name: Callable[[object], str | None]
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for name, value in entries:
        mapped = resolve_name(value)
        if mapped is None:
            raise ValueError("invalid role map entry")
        mapping[name] = mapped
    return mapping


@dataclass(frozen=True, slots=True)
class StructureAttribute:
    value: PdfDict | PdfStream
    revision: int
    explicit_revision: bool


def attribute_entries(
    entries: Sequence[object],
    *,
    resolve: Callable[[object], object],
    resolve_revision: Callable[[object], int | None],
) -> Iterator[StructureAttribute]:
    index = 0
    pending: object = MISSING
    while index < len(entries):
        attribute = resolve(entries[index]) if pending is MISSING else pending
        pending = MISSING
        if not isinstance(attribute, (dict, PdfStream)):
            raise ValueError("invalid structure attribute entry")
        index += 1
        revision = 0
        explicit_revision = False
        if index < len(entries):
            candidate = resolve(entries[index])
            if isinstance(candidate, (dict, PdfStream)):
                pending = candidate
            else:
                parsed = resolve_revision(candidate)
                if parsed is None:
                    raise ValueError("invalid structure attribute revision")
                revision = parsed
                explicit_revision = True
                index += 1
        yield StructureAttribute(attribute, revision, explicit_revision)


def marked_content_id(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("invalid structure content mcid")
    return value


__all__ = ("parse_role_map", "StructureAttribute", "attribute_entries", "marked_content_id")
