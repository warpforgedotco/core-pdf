# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from dataclasses import dataclass, field

from core_pdf.impl.base.types import PdfString, Rectangle
from core_pdf.impl.base.values import decode_pdf_text_string
from core_pdf.impl.spec.s_07_syntax.types import PdfArray, PdfDict, PdfObject


@dataclass(eq=False, slots=True)
class RawOutlineItem:
    title: str
    level: int
    dest: PdfObject | str | None
    page_index: int | None
    count: int


@dataclass(eq=False, slots=True)
class RawNamedDestination:
    page_index: int | None
    type: str | None
    args: PdfArray
    raw: PdfObject | str


@dataclass(eq=False, slots=True)
class RawAnnotation:
    subtype: str | None
    rect: Rectangle | None
    contents: str
    dict: PdfDict
    dest: PdfObject | None = None
    action: PdfDict | None = None


@dataclass(eq=False, slots=True)
class RawLink:
    bbox: Rectangle
    page_number: int
    url: str | None = None
    link_type: str | None = None
    dict: PdfDict | None = None


@dataclass(eq=False, slots=True)
class RawFormField:
    name: str
    type: str
    value: object
    value_text: str
    rect: Rectangle | None
    dict: PdfDict
    kids: PdfArray = field(default_factory=list)
    widget: PdfDict | None = None
    # Q, the field's or the nearest ancestor's down the Kids, as stored; None if none.
    quadding: object = None
    # Ff and Opt, each the field's or the nearest ancestor's down the Kids, with the
    # references to them and in them followed; None if none.
    flag_bits: object = None
    option_array: object = None

    @property
    def flags(self) -> int:
        value = self.flag_bits
        return int(value) if isinstance(value, int) else 0

    @property
    def is_read_only(self) -> bool:
        return bool(self.flags & 1)

    @property
    def is_required(self) -> bool:
        return bool(self.flags & 2)

    @property
    def no_export(self) -> bool:
        return bool(self.flags & 4)

    @property
    def options(self) -> tuple[str, ...]:
        """The options as a reader shows them. ISO 32000-2 12.7.5.4: an option is a text
        string, or an array of its export value and the text displayed for it."""
        value = self.option_array
        if not isinstance(value, list):
            return ()
        result: list[str] = []
        for item in value:
            if isinstance(item, list) and item:
                item = item[-1]
            if isinstance(item, PdfString):
                try:
                    result.append(decode_pdf_text_string(item.data))
                except ValueError:
                    result.append(item.data.decode("utf-8", errors="replace"))
            elif isinstance(item, str):
                result.append(item)
        return tuple(result)


__all__ = ("RawAnnotation", "RawFormField", "RawLink", "RawNamedDestination", "RawOutlineItem")
