# SPDX-License-Identifier: AGPL-3.0-only

"""ISO 32000-2 8.11: optional content, and whether what belongs to it is visible.

Content is made optional by the object it names: a marked-content sequence tagged OC names
a Properties resource, and an XObject or an annotation has an OC entry. Either is an
optional content group, or a membership dictionary over groups (8.11.2). A group is the
indirect object itself, whatever its Name says, so a group is told from another by the
reference to it (layer_key); two groups may share a Name, and a resource may be named
anything.

The groups that are off are the document's to say: its default configuration gives each
group listed in OCProperties its state (8.11.4.3), and content_hidden answers for a group
or a membership dictionary given those that are off.

Where the clauses leave a choice open, this resolves it so:

- A group that is no indirect object cannot be named again, so it is on.
- A group's Intent and Usage are not read: every group takes part, with the state its
  configuration gives it.
"""

from __future__ import annotations

from core_pdf.impl.spec.citations import cites
from core_pdf.impl.spec.s_07_syntax.types import PdfValueResolver
from core_pdf.impl.spec.types import PdfReference

# What tells one optional content group from another: its object and generation numbers.
LayerKey = tuple[int, int]

# How deep the arrays of a visibility expression are read (8.11.2.2 sets no limit; an
# expression nested deeper than any real one decides nothing).
MAX_EXPRESSION_DEPTH = 16


def layer_key(value: object) -> LayerKey | None:
    """The key of the optional content group value refers to, or None for a value that is
    no reference."""
    if isinstance(value, PdfReference):
        return (value.object_number, value.generation_number)
    return None


@cites(
    "ISO 32000-2",
    "8.11.2.2",
    introduced="1.6",
    rule="a visibility expression combines the states of groups with And, Or and Not",
)
def expression_visible(
    expression: object, hidden: frozenset[LayerKey], resolver: PdfValueResolver, depth: int = 0
) -> bool | None:
    """Whether a membership dictionary's VE array, or an operand of one, is true: an array
    is an operator and its operands, anything else a group, true when it is on. None for
    what is neither, which its operator leaves out."""
    key = layer_key(expression)
    resolved = resolver.resolve(expression)
    if isinstance(resolved, dict):
        return key not in hidden
    if not isinstance(resolved, (list, tuple)) or not resolved or depth >= MAX_EXPRESSION_DEPTH:
        return None
    operator = resolver.resolve_name(resolved[0])
    operands = [
        value
        for operand in resolved[1:]
        if (value := expression_visible(operand, hidden, resolver, depth + 1)) is not None
    ]
    if not operands:
        return None
    if operator == "Not":
        return not operands[0]
    if operator == "And":
        return all(operands)
    if operator == "Or":
        return any(operands)
    return None


@cites(
    "ISO 32000-2",
    "8.11.2.2",
    introduced="1.5",
    rule="a membership dictionary is visible by its policy P over the states of its OCGs",
)
def membership_visible(
    membership: dict, hidden: frozenset[LayerKey], resolver: PdfValueResolver
) -> bool:
    """Whether what belongs to a membership dictionary is visible: by its VE expression if
    it has one that can be read, else by P (AnyOn unless it says otherwise) over the groups
    of OCGs, which is one group or an array of them. Entries that are no dictionary are
    left out, and with no group left the dictionary hides nothing."""
    expression = membership.get("VE")
    if expression is not None:
        visible = expression_visible(expression, hidden, resolver)
        if visible is not None:
            return visible
    groups = membership.get("OCGs")
    resolved = resolver.resolve(groups)
    members = resolved if isinstance(resolved, (list, tuple)) else (groups,)
    states = [
        layer_key(member) not in hidden
        for member in members
        if isinstance(resolver.resolve(member), dict)
    ]
    if not states:
        return True
    policy = resolver.resolve_name(membership.get("P"))
    if policy == "AllOn":
        return all(states)
    if policy == "AnyOff":
        return not all(states)
    if policy == "AllOff":
        return not any(states)
    return any(states)


@cites(
    "ISO 32000-2",
    "8.11.3",
    introduced="1.5",
    rule="content belonging to a group that is off, or to a membership that is false, is hidden",
)
def content_hidden(value: object, hidden: frozenset[LayerKey], resolver: PdfValueResolver) -> bool:
    """Whether content belonging to value is hidden, value being what a Properties
    resource of an OC marked-content sequence or an OC entry holds: a membership
    dictionary (Type OCMD) by its groups, and anything else as a group, hidden when the
    reference to it is one of hidden."""
    resolved = resolver.resolve(value)
    if not isinstance(resolved, dict):
        return False
    if resolver.resolve_name(resolved.get("Type")) == "OCMD":
        return not membership_visible(resolved, hidden, resolver)
    return layer_key(value) in hidden


__all__ = (
    "MAX_EXPRESSION_DEPTH",
    "LayerKey",
    "content_hidden",
    "expression_visible",
    "layer_key",
    "membership_visible",
)
