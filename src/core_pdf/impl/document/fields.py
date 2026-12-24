# SPDX-License-Identifier: AGPL-3.0-only

"""The interactive form: field records, and fields grouped by page.

The PdfDocument methods here are functions taking the document as self;
PdfDocument lists them as its methods.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias

from core_pdf.impl.base.diagnostics import MALFORMED, records, report
from core_pdf.impl.base.raw_records import RawFormField
from core_pdf.impl.base.types import PdfName, PdfString
from core_pdf.impl.base.values import parse_text_string
from core_pdf.impl.document.pdf_page import PdfPage
from core_pdf.impl.recovery.policy import MalformedFn
from core_pdf.impl.spec.s_07_syntax.inherited_values import inherited_dictionary_value
from core_pdf.impl.spec.s_07_syntax.types import PdfDict, PdfValueResolver
lazy from core_pdf.impl.spec.s_07_document.fields import field_children, qualified_field_name

if TYPE_CHECKING:
    from core_pdf.impl.document.pdf_document import PageT, PdfDocument


class FieldResolver(PdfValueResolver, Protocol):
    def resolve_name_or_text(self, value: object, *, name_like: bool = False) -> str | None: ...

    def as_dict(self, value: object) -> PdfDict | None: ...


# What a field hands down its Kids: its V, Q, Ff and Opt, or those it was handed.
InheritedFieldValues: TypeAlias = tuple[object, object, object, object]
NO_FIELD_VALUES: InheritedFieldValues = (None, None, None, None)

FieldTraversalNode: TypeAlias = tuple[Literal["node"], object, str, str, InheritedFieldValues, int]


FieldTraversalRecord: TypeAlias = tuple[Literal["record"], RawFormField]


FieldTraversalEntry: TypeAlias = FieldTraversalNode | FieldTraversalRecord


def field_value_text(resolver: FieldResolver, value: object) -> str:
    parts: list[str] = []
    stack: list[object] = [value]
    # An array is read once: one that holds itself, or that several arrays hold, would
    # otherwise be read without end.
    expanded: set[int] = set()
    while stack:
        current = stack.pop()
        current = resolver.resolve(current)
        match current:
            case None:
                continue
            case list() | tuple():
                if id(current) not in expanded:
                    expanded.add(id(current))
                    stack.extend(reversed(current))
                else:
                    report(MALFORMED, "field", "a field's value holds an array twice: read once")
                continue
            case PdfName(value=item_text):
                pass
            case PdfString() | bytes() | str():
                item_text = (parse_text_string(current) or "").strip()
            case int() | float() if type(current) is not bool:
                item_text = str(current)
            case _:
                continue
        if item_text:
            parts.append(item_text)
    return "\n".join(parts)


def field_options(resolver: FieldResolver, value: object) -> object:
    """An Opt array with its references followed: each option a text string, or an array of
    an export value and the text displayed (ISO 32000-2 12.7.5.4). None if it is no array."""
    options = resolver.resolve(value)
    if not isinstance(options, list):
        return None
    followed: list[object] = []
    for option in options:
        option = resolver.resolve(option)
        if isinstance(option, list):
            option = [resolver.resolve(part) for part in option]
        followed.append(option)
    return followed


def inherited_field_values(
    resolver: FieldResolver, node: PdfDict, parent: InheritedFieldValues
) -> InheritedFieldValues:
    """A field's V and Q as stored, and its Ff and Opt with their references followed, each
    the parent's where the field has none. Ff and V are inheritable as FT is (ISO 32000-2
    12.7.4.1), Q is (12.7.4.3), and so is the Opt of check boxes and radio buttons
    (12.7.5.2.3); a choice field's Opt comes down to its widgets the same way."""
    value = inherited_dictionary_value(node, "V", parent[0], resolver.resolve)
    quadding = inherited_dictionary_value(node, "Q", parent[1], resolver.resolve)
    flags = resolver.resolve(node.get("Ff"))
    options = field_options(resolver, node.get("Opt"))
    return (
        value,
        quadding,
        parent[2] if flags is None else flags,
        parent[3] if options is None else options,
    )


def field_record(
    resolver: FieldResolver,
    node: PdfDict,
    parent_name: str,
    parent_type: str,
    parent_values: InheritedFieldValues,
    malformed: MalformedFn,
    *,
    terminal_widget: bool = False,
) -> RawFormField:
    title = resolver.resolve_str(node.get("T"))
    name = qualified_field_name(parent_name, title)
    field_type = resolver.resolve_name_or_text(node.get("FT"), name_like=True) or parent_type
    value, quadding, flags, options = inherited_field_values(resolver, node, parent_values)
    value_text = field_value_text(resolver, value)
    try:
        kids = field_children(None if terminal_widget else resolver.resolve(node.get("Kids")))
    except ValueError as error:
        malformed(str(error))
        kids = []
    is_widget = terminal_widget or resolver.resolve_name_or_text(node.get("Subtype")) == "Widget"
    return RawFormField(
        name,
        field_type,
        value,
        value_text,
        resolver.resolve_box(node.get("Rect")) if is_widget else None,
        node,
        kids=kids,
        widget=node if is_widget else None,
        quadding=quadding,
        flag_bits=flags,
        option_array=options,
    )


def handed_down(record: RawFormField) -> InheritedFieldValues:
    return record.value, record.quadding, record.flag_bits, record.option_array


def inherited_field_seed(
    resolver: FieldResolver, node: object
) -> tuple[str, str, InheritedFieldValues]:
    """What a field inherits from the ancestors its Parent entries name (ISO 32000-2
    12.7.4.1, 12.7.4.3): the qualified name they give, and their FT, V, Q, Ff and Opt, for
    a field the traversal starts at, as AcroForm's Fields can name a field that is not a
    root. Empty for a root field."""
    ancestors: list[PdfDict] = []
    seen: set[int] = set()
    current = resolver.as_dict(node)
    while current is not None and id(current) not in seen and len(ancestors) <= 50:
        seen.add(id(current))
        parent = resolver.as_dict(current.get("Parent"))
        if parent is None or id(parent) in seen:
            break
        ancestors.append(parent)
        current = parent
    name, field_type, values = "", "", NO_FIELD_VALUES
    for ancestor in reversed(ancestors):
        name = qualified_field_name(name, resolver.resolve_str(ancestor.get("T")))
        field_type = resolver.resolve_name_or_text(ancestor.get("FT"), name_like=True) or field_type
        values = inherited_field_values(resolver, ancestor, values)
    return name, field_type, values


def collect_field_records(
    resolver: FieldResolver, node: object, malformed: MalformedFn
) -> list[RawFormField]:
    seen: set[int] = set()
    records: list[RawFormField] = []
    name, field_type, values = inherited_field_seed(resolver, node)
    stack: list[FieldTraversalEntry] = [("node", node, name, field_type, values, 0)]
    while stack:
        entry = stack.pop()
        if entry[0] == "record":
            records.append(entry[1])
            continue
        _, current_node, parent_name, parent_type, parent_values, depth = entry
        if depth > 50:
            malformed("invalid AcroForm depth")
            continue
        current_node = resolver.as_dict(current_node)
        if current_node is None or id(current_node) in seen:
            malformed("invalid AcroForm field entry")
            continue
        seen.add(id(current_node))
        record = field_record(
            resolver, current_node, parent_name, parent_type, parent_values, malformed
        )
        records.append(record)
        for kid in reversed(record.kids):
            resolved_kid = resolver.as_dict(kid)
            if resolved_kid is None:
                malformed("invalid AcroForm kid entry")
                continue
            if resolver.resolve_name_or_text(resolved_kid.get("Subtype")) == "Widget":
                stack.append(
                    (
                        "record",
                        field_record(
                            resolver,
                            resolved_kid,
                            record.name,
                            record.type,
                            handed_down(record),
                            malformed,
                            terminal_widget=True,
                        ),
                    )
                )
            else:
                stack.append(
                    ("node", resolved_kid, record.name, record.type, handed_down(record), depth + 1)
                )
    return records


@records
def fields(self: PdfDocument[Any]) -> list[RawFormField]:
    af = self.acroform
    records: list[RawFormField] = []
    if af is not None:
        field_list = self.resolver.resolve(af.get("Fields"))
        if field_list is None:
            field_list = []
        elif not isinstance(field_list, list):
            self.malformed("invalid AcroForm Fields array")
            field_list = []
        for field in field_list:
            field_obj = self.resolver.resolve(field)
            records.extend(collect_field_records(self.resolver, field_obj, self.recovery.malformed))
    if not records or self.recovery_enabled:
        records.extend(self.discover_widget_field_records(records))
    return records


def fields_by_page(
    self: PdfDocument[PageT], pages: Sequence[PageT] | None = None
) -> dict[int, list[RawFormField]]:
    if pages is not None:
        return self.group_fields_by_page(tuple(pages))
    return {page_index: list(fields) for page_index, fields in self.cached_fields_by_page().items()}


def cached_fields_by_page(self: PdfDocument[Any]) -> dict[int, list[RawFormField]]:
    return self.caches.get("fields_by_page", self.group_all_fields_by_page)


def group_all_fields_by_page(self: PdfDocument[Any]) -> dict[int, list[RawFormField]]:
    return self.group_fields_by_page(self.pages)


def group_fields_by_page(
    self: PdfDocument[PageT], page_sequence: tuple[PageT, ...]
) -> dict[int, list[RawFormField]]:
    page_indexes_by_dict = {
        id(page.page_dict): page.page_number - 1
        for page in page_sequence
        if isinstance(page, PdfPage)
    }
    grouped: dict[int, list[RawFormField]] = {}
    annot_page_index: dict[int, int] | None = None

    def widget_page_index(widget: object) -> int | None:
        nonlocal annot_page_index
        pg_ref = widget.get("P") if isinstance(widget, dict) else None
        if pg_ref is not None:
            pg_obj = self.resolver.resolve(pg_ref)
            page_index = page_indexes_by_dict.get(id(pg_obj)) if isinstance(pg_obj, dict) else None
            if page_index is not None:
                return page_index
        # P is optional, and one left over from another file names no page of this one: the
        # widget is on the page whose Annots holds it.
        if annot_page_index is None:
            annot_page_index = {
                id(annot): page.page_number - 1
                for page in page_sequence
                if isinstance(page, PdfPage)
                for annot in page.annotation_dicts()
            }
        return annot_page_index.get(id(widget))

    for field in self.fields():
        page_indexes: set[int] = set()
        if field.widget:
            if not isinstance(field.widget, dict):
                raise ValueError("invalid field widget entry")
            page_index = widget_page_index(field.widget)
            if page_index is not None:
                page_indexes.add(page_index)
        elif field.kids:
            if not isinstance(field.kids, list):
                raise ValueError("invalid field kids array")
            for kid_ref in field.kids:
                kid = self.resolver.as_dict(kid_ref)
                if kid is not None and self.resolver.name_at(kid, "Subtype") == "Widget":
                    page_index = widget_page_index(kid)
                    if page_index is not None:
                        page_indexes.add(page_index)
        for page_index in page_indexes:
            grouped.setdefault(page_index, []).append(field)
    return grouped


def discover_widget_field_records(
    self: PdfDocument[Any], existing: list[RawFormField]
) -> list[RawFormField]:
    seen_widgets = {id(record.widget) for record in existing if isinstance(record.widget, dict)}
    records: list[RawFormField] = []
    for page in self.pages:
        for annot in page.annotation_dicts():
            if id(annot) in seen_widgets:
                continue
            subtype = self.resolver.resolve_name_or_text(annot.get("Subtype")) or ""
            if subtype != "Widget":
                continue
            root = self.widget_field_root(annot)
            if id(root) in seen_widgets:
                continue
            seen_widgets.add(id(root))
            seen_widgets.add(id(annot))
            records.extend(collect_field_records(self.resolver, root, self.recovery.malformed))
    return records


def widget_field_root(self: PdfDocument[Any], annot: PdfDict) -> PdfDict:
    node = annot
    seen = {id(node)}
    for _ in range(50):
        parent = self.resolver.dict_at(node, "Parent")
        if parent is None or id(parent) in seen:
            break
        seen.add(id(parent))
        node = parent
    return node
