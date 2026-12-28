# Follows pypdf._text_extraction._layout_mode of pypdf 7.4.2, Copyright (c) 2006, Mathieu
# Fenniak, under its BSD-style license.
"""pypdf's "layout" text extraction: a fixed-width page built from text positions."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Any

from core_pdf.impl.base.types import PdfName, PdfString
from core_pdf.impl.spec.s_08_graphics.matrix import IDENTITY_MATRIX, multiply_affine
from core_pdf_compat._text_state import orientation
from core_pdf_compat.pypdf.errors import PdfReadError
lazy from core_pdf_compat.pypdf.generic import to_generic

logger = logging.getLogger(__name__)

WHITESPACE_LIMIT = 10_000
NEWLINE_LIMIT = 1_000
NEW_GROUP_SPACE_WIDTHS = 5
CONTROL_CHARACTERS = str.maketrans(dict.fromkeys(range(14, 32), " "))

type Matrix = list[float]
type Operation = tuple[str, tuple[Any, ...]]


def _mult(left: Matrix, right: Matrix) -> Matrix:
    return list(multiply_affine(left, right))


@dataclass(frozen=True, slots=True)
class _Transform:
    matrix: tuple[float, ...]
    is_text: bool = False


class _FontView:
    """What layout needs from a font. ``font`` is None for one pypdf cannot read."""

    def __init__(self, font: Any) -> None:
        self.font = font
        self.interpretable = font is not None and font.interpretable
        self.space_width = 250.0 if font is None else font.space_width
        # The codes pypdf counts in the font's space, for Tc and Tw.
        self.space_counts = (1, 1) if font is None else font.space_spacing_counts()

    def counted(self, value: bytes) -> tuple[int, int]:
        """The codes pypdf counts in the bytes for Tc, and those it counts for Tw."""
        if self.font is None:
            return len(value), value.count(b" ")
        return self.font.spacing_counts(value)

    def shown(self, value: bytes) -> tuple[tuple[str, ...], float]:
        if self.font is None:
            # pypdf's placeholder font: every code 500 wide, but code 32, its space, 250.
            spaces = value.count(b" ")
            width = 500.0 * (len(value) - spaces) + 250.0 * spaces
            return tuple(value.decode("latin-1")), width
        return self.font.decode_parts(value)

    def name_width(self, text: str) -> float:
        """The width of a name shown as text, each character taken for a code."""
        if self.font is None:
            spaces = text.count(" ")
            return 500.0 * (len(text) - spaces) + 250.0 * spaces
        return self.font.name_width(text)

    def name_counted(self, text: str) -> tuple[int, int]:
        """The codes pypdf counts in a name shown as text, for Tc and for Tw."""
        if self.font is None:
            return len(text), text.count(" ")
        return self.font.name_spacing_counts(text)


class _TextState:
    def __init__(self) -> None:
        # The innermost transform is last. Above them all come the horizontal shifts of the
        # strings shown since the text matrix was set, which pypdf stacks as matrices too.
        self.stack = [_Transform(tuple(IDENTITY_MATRIX))]
        self.shifts: list[float] = []
        self.q_queue: Counter[int] = Counter()
        self.q_depth = [0]
        self.character_spacing = 0.0
        self.word_spacing = 0.0
        self.scaling = 100.0
        self.leading = 0.0
        self.rise = 0.0
        self.font_stack: list[tuple[_FontView | None, float]] = []
        self.font: _FontView | None = None
        self.font_size = 0.0

    def set_parameter(self, operator: str, operands: tuple[Any, ...]) -> None:
        # A missing or non-numeric operand leaves the parameter as it is.
        value = operands[0] if operands else None
        match operator:
            case "Tc":
                self.character_spacing = _as_float(value, self.character_spacing)
            case "Tw":
                self.word_spacing = _as_float(value, self.word_spacing)
            case "Tz":
                self.scaling = _as_float(value, self.scaling)
            case "TL":
                self.leading = _as_float(value, self.leading)
            case "Ts":
                self.rise = _as_float(value, self.rise)

    def set_font(self, font: _FontView, operands: tuple[Any, ...]) -> None:
        """pypdf's set_font_operation: a missing or non-numeric size keeps the current one."""
        self.font = font
        self.font_size = _as_float(operands[1] if len(operands) > 1 else None, self.font_size)

    def run(self, value: bytes | None = None, name: str | None = None) -> _Run:
        if self.font is None:
            raise PdfReadError("font not set: is PDF missing a Tf operator?")
        return _Run(self, self.font, value, self.effective_transform(), name)

    def shown(self, operand: PdfString | PdfName) -> _Run:
        """The run of a Tj operand. A name is a str to pypdf, which shows it as the text it
        is and moves by its characters, each taken for a code."""
        if type(operand) is PdfString:
            return self.run(bytes(operand.data))
        text = str(to_generic(operand))
        return self.run(text.encode("latin-1", "replace"), text)

    def reset_text(self) -> None:
        self.shifts.clear()
        while self.stack[-1].is_text:
            self.stack.pop()

    def reset_render(self) -> None:
        self.shifts.clear()

    def add_q(self) -> None:
        self.font_stack.append((self.font, self.font_size))
        self.q_depth.append(len(self.q_depth))

    def remove_q(self) -> None:
        self.font, self.font_size = self.font_stack.pop()
        self.reset_text()
        for _ in range(self.q_queue.pop(self.q_depth.pop(), 0)):
            self.stack.pop()

    def add_cm(self, operands: tuple[float, ...]) -> None:
        self.reset_text()
        self.q_queue.update(self.q_depth[-1:])
        # pypdf 7.0.0 passes the 6 operands nearest to the operator to new_transform.
        self.stack.append(_Transform(_padded(operands[-6:])))

    def add_tm(self, operands: list[float]) -> None:
        """Set the text matrix, after reset_render or reset_text."""
        matrix = _complete(operands)
        if self.stack[-1].is_text:
            # pypdf folds a text matrix into the one on top when that renders nothing.
            matrix = tuple(_mult(list(matrix), list(self.stack.pop().matrix)))
        self.stack.append(_Transform(matrix, is_text=True))

    def effective_transform(self) -> Matrix:
        # The product of pypdf's matrices from the innermost out. The shifts come first and
        # multiply to the shift by their sum, added in that order to round as pypdf does.
        shift = 0.0
        for value in reversed(self.shifts):
            shift += value
        a, b, c, d, e, f = 1.0, 0.0, 0.0, 1.0, shift, 0.0
        for transform in reversed(self.stack):
            ra, rb, rc, rd, re, rf = transform.matrix
            a, b, c, d, e, f = (
                a * ra + b * rc,
                a * rb + b * rd,
                c * ra + d * rc,
                c * rb + d * rd,
                e * ra + f * rc + re,
                e * rb + f * rd + rf,
            )
        return [a, b, c, d, e, f]


def _as_float(value: object, default: float) -> float:
    """pypdf's TextStateManager._as_float: an operand as a float, else the default."""
    if isinstance(value, bool):
        return default  # pypdf's BooleanObject is no number.
    try:
        return float(value)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    except TypeError, ValueError:
        return default


def _padded(operands: Any) -> tuple[float, ...]:
    """pypdf's raw_transform: the numbers given, and the identity's for the rest."""
    values = (*operands, *IDENTITY_MATRIX[len(operands) :])
    return tuple(_as_float(value, default) for value, default in zip(values, IDENTITY_MATRIX))


def _complete(operands: list[float]) -> tuple[float, ...]:
    if len(operands) == 2:
        return _padded([1.0, 0.0, 0.0, 1.0, *operands])
    # pypdf 7.0.0 keeps the 6 operands nearest to the operator.
    return _padded(operands[-6:])


class _Run:
    """A string shown with one text state."""

    def __init__(
        self,
        state: _TextState,
        font: _FontView,
        value: bytes | None,
        transform: Matrix,
        name: str | None = None,
    ) -> None:
        self.font = font
        self.value = value
        self.font_size = state.font_size
        self.character_spacing = state.character_spacing
        self.word_spacing = state.word_spacing
        self.scaling = state.scaling
        self.rise = state.rise
        if name is not None:
            self.parts, self.width = tuple(name), font.name_width(name)
            self.characters, self.spaces = font.name_counted(name)
        else:
            self.parts, self.width = font.shown(value) if value else ((), 0.0)
            self.characters, self.spaces = font.counted(value) if value else (0, 0)
        self.text = "".join(self.parts)
        self.transform = transform
        self.rotated = False
        if orientation(self.transform) in (90, 270):
            self.transform = _mult(
                [1.0, -self.transform[1], -self.transform[2], 1.0, 0.0, 0.0], self.transform
            )
            self.rotated = True
        if orientation(self.transform) == 180 and self.transform[0] < -1e-6:
            self.transform = _mult([-1.0, 0.0, 0.0, -1.0, 0.0, 0.0], self.transform)
            self.rotated = True
        self.tx = self.transform[4]
        self.displaced_tx = self.displacement() * self.transform[0] + self.tx
        self.ty = self.rise * self.transform[3] + self.transform[5]
        # The unit gaps between shown strings are counted in: the space as drawn, but never
        # narrower than the space glyph.
        space_glyph_tx = font.space_width * self.font_size * (self.scaling / 100.0) / 1000.0
        self.space_tx = round(
            max(space_glyph_tx, self._advance(font.space_width, *font.space_counts)), 3
        )
        self.font_height = self.font_size * math.hypot(self.transform[1], self.transform[3])
        self.flip_vertical = self.transform[3] < -1e-6

    def _advance(self, width: float, characters: int, spaces: int, offset: float = 0.0) -> float:
        """pypdf's word_tx: each code moves the text position by (w0 * Tfs + Tc + Tw) * Th
        (ISO 32000-2:2020, 9.4.4), and a TJ array's number moves it back."""
        scaling = self.scaling / 100.0
        spacing = self.character_spacing * characters + self.word_spacing * spaces
        advance = (width * self.font_size + spacing * 1000) * scaling
        return (advance - offset * self.font_size * scaling) / 1000.0

    def displacement(self, offset: float = 0.0) -> float:
        """How far the run moves the text position along the line."""
        return self._advance(self.width, self.characters, self.spaces, offset)

    def to_dict(self) -> dict[str, Any]:
        """The fields of pypdf's TextStateParams.to_dict, for layout_mode_debug_path."""
        value = b"" if self.value is None else self.value
        return {
            "value": value,
            "font_size": self.font_size,
            "Tc": self.character_spacing,
            "Tw": self.word_spacing,
            "Tz": self.scaling,
            "TL": 0.0,
            "Ts": self.rise,
            "transform": list(self.transform),
            "tx": self.tx,
            "ty": self.ty,
            "displaced_tx": self.displaced_tx,
            "space_tx": self.space_tx,
            "font_height": self.font_height,
            "flip_vertical": self.flip_vertical,
            "rotated": self.rotated,
            "text": self.text,
            "_raw_chars": "".join(map(chr, value)),
        }


def _bt_group(run: _Run, text: str, displaced_tx: float) -> dict[str, Any]:
    return {
        "tx": run.tx,
        "ty": run.ty,
        "font_size": run.font_size,
        "font_height": run.font_height,
        "text": text,
        "displaced_tx": displaced_tx,
        "flip_sort": -1 if run.flip_vertical else 1,
    }


def _spaces(actual: int) -> int:
    if actual > WHITESPACE_LIMIT:
        logger.warning(
            "Limiting excessive whitespace from %d to %d characters.", actual, WHITESPACE_LIMIT
        )
        return WHITESPACE_LIMIT
    return actual


def _close_text_object(runs: list[_Run], strip_rotated: bool) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    text = ""
    first = 0
    last_displaced_tx = runs[0].displaced_tx
    last_ty = runs[0].ty
    for index, run in enumerate(runs):
        if (strip_rotated and run.rotated) or not run.font.interpretable:
            continue
        # A jump of more than the font height starts a new line.
        if abs(run.ty - last_ty) > run.font_height:
            if text.strip():
                groups.append(_bt_group(runs[first], text, last_displaced_tx))
            first = index
            text = ""
        # A jump back of more than a few spaces starts a new group.
        if last_displaced_tx - run.tx > run.space_tx * NEW_GROUP_SPACE_WIDTHS:
            if text.strip():
                groups.append(_bt_group(runs[first], text, last_displaced_tx))
            first = index
            last_displaced_tx = run.displaced_tx
            text = ""
        excess_tx = round(run.tx - last_displaced_tx, 3) * (index != first)
        # space_tx is in text space and excess_tx in page space: pypdf scales the space width
        # by the horizontal transform, which is 0 for text with no width.
        page_space_tx = run.space_tx * abs(run.transform[0])
        spaces = _spaces(round(excess_tx / page_space_tx) if excess_tx > 0 and page_space_tx else 0)
        last_ty = run.ty
        text = f"{text}{' ' * spaces}{run.text}"
        last_displaced_tx = run.displaced_tx
    if text:
        groups.append(_bt_group(runs[first], text, last_displaced_tx))
    return groups


class _Walker:
    def __init__(self, operations: Iterator[Operation], fonts: Mapping[str, Any]) -> None:
        self.operations = operations
        self.fonts = fonts
        self.state = _TextState()
        self.strip_rotated = True
        self.views: dict[str, _FontView] = {}

    def resolve_font(self, name: object) -> _FontView:
        key = str(name)
        view = self.views.get(key)
        if view is not None:
            return view
        if key in self.fonts:
            view = self.views[key] = _FontView(self.fonts[key])
            return view
        logger.warning("Font /%s is not in the page resources.", name)
        return _FontView(None)

    def walk(self, end_target: str) -> tuple[list[dict[str, Any]], list[_Run]]:
        state = self.state
        groups: list[dict[str, Any]] = []
        runs: list[_Run] = []
        if end_target == "Q":
            state.add_q()
        for operator, operands in self.operations:
            if operator == end_target:
                if operator == "Q":
                    state.remove_q()
                elif runs:
                    groups.extend(_close_text_object(runs, self.strip_rotated))
                    state.reset_text()
                return groups, runs
            self._step(operator, operands, groups, runs, end_target)
        logger.warning("Unbalanced target operations, expected %r.", end_target.encode())
        return groups, runs

    def _step(
        self,
        operator: str,
        operands: tuple[Any, ...],
        groups: list[dict[str, Any]],
        runs: list[_Run],
        end_target: str,
    ) -> None:
        state = self.state
        match operator:
            case "q":
                inner_groups, inner_runs = self.walk("Q")
                groups.extend(inner_groups)
                runs.extend(inner_runs)
            case "BT" if end_target == "Q":
                inner_groups, inner_runs = self.walk("ET")
                groups.extend(inner_groups)
                runs.extend(inner_runs)
            case "BT":
                # Text objects do not nest and end at the first ET: a BT inside one only
                # resets the text matrix.
                state.reset_text()
            case "cm":
                state.add_cm(operands)
            case "Tj" if operands and isinstance(operands[0], (PdfString, PdfName)):
                runs.append(state.shown(operands[0]))
            case "TJ" if operands and isinstance(operands[0], list):
                run = state.run()
                # Only strings and numbers are TJ array items.
                for item in operands[0]:
                    if isinstance(item, PdfString):
                        run = state.run(bytes(item.data))
                        runs.append(run)
                    elif _is_number(item):
                        state.shifts.append(run.displacement(item))
            case "'":
                state.reset_render()
                state.add_tm([0, -state.leading])
                self._show_operand(operands, 0, runs)
            case '"' if len(operands) >= 3:
                state.reset_render()
                state.set_parameter("Tw", operands[0:1])
                state.set_parameter("Tc", operands[1:2])
                state.add_tm([0, -state.leading])
                self._show_operand(operands, 2, runs)
            case "Td" | "Tm" | "TD" | "T*":
                state.reset_render()
                if operator == "Tm":
                    state.reset_text()
                elif operator == "TD" and len(operands) >= 2 and _is_number(operands[1]):
                    # A missing or non-numeric ty leaves the leading as it is.
                    state.leading = -operands[1]
                matrix = [0, -state.leading] if operator == "T*" else list(operands)
                state.add_tm(matrix)
            case "Tf":
                state.set_font(self.resolve_font(operands[0] if operands else ""), operands)
            case _:
                state.set_parameter(operator, operands)

    def _show_operand(self, operands: tuple[Any, ...], index: int, runs: list[_Run]) -> None:
        """Show the operand like Tj if it is a string; anything else shows no text."""
        value = operands[index] if index < len(operands) else None
        if isinstance(value, (PdfString, PdfName)):
            runs.append(self.state.shown(value))


def _jsonable(value: object, depth: int = 0) -> Any:
    """A font for fonts.json: its public fields, with text keys, else its text."""
    if depth > 8:
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item, depth + 1) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
    else:
        fields = getattr(value, "__dict__", None) or {}
    if not fields:
        return str(value)
    return {
        key: _jsonable(item, depth + 1) for key, item in fields.items() if not key.startswith("_")
    }


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def text_show_operations(
    operations: Iterator[Operation],
    fonts: Mapping[str, Any],
    strip_rotated: bool,
    debug_path: Path | None = None,
) -> list[dict[str, Any]]:
    walker = _Walker(operations, fonts)
    walker.strip_rotated = strip_rotated
    state = walker.state
    groups: list[dict[str, Any]] = []
    runs: list[_Run] = []
    for operator, operands in operations:
        if operator in {"BT", "q"}:
            inner_groups, inner_runs = walker.walk("ET" if operator == "BT" else "Q")
            groups.extend(inner_groups)
            runs.extend(inner_runs)
        elif operator == "Tf":
            state.set_font(walker.resolve_font(operands[0] if operands else ""), operands)
        else:
            state.set_parameter(operator, operands)
    if any(run.rotated for run in runs):
        outcome = "Output will be incomplete" if strip_rotated else "Layout will be degraded"
        logger.warning("Rotated text discovered. %s.", outcome)
    if not all(run.font.interpretable for run in runs):
        logger.warning("PDF contains an uninterpretable font. Output will be incomplete.")
    left = min((group["tx"] for group in groups), default=0.0)
    ordered = sorted(
        groups, key=lambda group: (group["ty"] * group["flip_sort"], -group["tx"]), reverse=True
    )
    shifted = [
        {**group, "tx": group["tx"] - left, "displaced_tx": group["displaced_tx"] - left}
        for group in ordered
    ]
    if debug_path:
        debug_path.joinpath("bts.json").write_text(
            json.dumps(shifted, indent=2, default=str), "utf-8"
        )
        debug_path.joinpath("tjs.json").write_text(
            json.dumps(runs, indent=2, default=lambda x: getattr(x, "to_dict", lambda: str(x))()),
            "utf-8",
        )
    return shifted


def y_coordinate_groups(
    groups: list[dict[str, Any]], debug_path: Path | None = None
) -> dict[int, list[dict[str, Any]]]:
    by_line = {
        ty: sorted(line, key=lambda group: group["tx"])
        for ty, line in groupby(groups, key=lambda group: int(group["ty"] * group["flip_sort"]))
    }
    last_ty = next(iter(by_line))
    last_txs = {int(group["tx"]) for group in by_line[last_ty] if group["text"].strip()}
    for ty in list(by_line)[1:]:
        font_height = min(by_line[key][0]["font_height"] for key in (ty, last_ty))
        txs = {int(group["tx"]) for group in by_line[ty] if group["text"].strip()}
        if not txs & last_txs and abs(ty - last_ty) < font_height:
            by_line[last_ty] = sorted(
                by_line.pop(ty) + by_line[last_ty], key=lambda group: group["tx"]
            )
            last_txs |= txs
        else:
            last_ty = ty
            last_txs = txs
    if debug_path:
        debug_path.joinpath("bt_groups.json").write_text(
            json.dumps(by_line, indent=2, default=str), "utf-8"
        )
    return by_line


def fixed_char_width(groups: list[dict[str, Any]], scale_weight: float) -> float:
    samples = []
    for group in groups:
        length = len(group["text"]) * scale_weight
        samples.append(((group["displaced_tx"] - group["tx"]) / length, length))
    return sum(width * length for width, length in samples) / sum(length for _, length in samples)


def _blank_lines(gap: int, font_height: float, weight: float) -> int:
    if font_height == 0:
        return 0
    blank_lines = int(abs(gap) / (font_height * weight)) - 1
    if blank_lines > NEWLINE_LIMIT:
        logger.warning("Limiting excessive newlines from %d to %d.", blank_lines, NEWLINE_LIMIT)
        return NEWLINE_LIMIT
    return blank_lines


def fixed_width_page(
    by_line: dict[int, list[dict[str, Any]]],
    char_width: float,
    space_vertically: bool,
    font_height_weight: float,
) -> str:
    lines: list[str] = []
    last_y = 0
    for y, line in by_line.items():
        if space_vertically and lines:
            gap = y - last_y
            lines.extend([""] * _blank_lines(gap, line[0]["font_height"], font_height_weight))
        parts: list[str] = []
        length = 0
        last_displaced = 0.0
        for group in line:
            tx = group["tx"]
            # Text drawn with no width has no column to align to.
            needed = (int(tx // char_width) if char_width else length) - length
            if needed > 0 and math.ceil(last_displaced) < int(tx):
                needed = _spaces(needed)
                parts.append(" " * needed)
                length += needed
            text = group["text"].translate(CONTROL_CHARACTERS)
            parts.append(text)
            length += len(text)
            last_displaced = group["displaced_tx"]
        full_line = "".join(parts).rstrip()
        if full_line.strip() or (space_vertically and lines):
            lines.append(full_line)
        last_y = y
    return "\n".join(lines)


def layout_text(
    operations: Iterator[Operation],
    fonts: Mapping[str, Any],
    *,
    space_vertically: bool,
    scale_weight: float,
    strip_rotated: bool,
    font_height_weight: float,
    debug_path: Path | None = None,
) -> str:
    """pypdf's _layout_mode_text. With debug_path, it writes pypdf's four debug files there;
    fonts.json and tjs.json hold the facade's view of the fonts and text runs.
    """
    if debug_path:
        debug_path.joinpath("fonts.json").write_text(
            json.dumps(_jsonable(dict(fonts)), indent=2, default=str), "utf-8"
        )
    groups = text_show_operations(operations, fonts, strip_rotated, debug_path)
    if not groups:
        return ""
    by_line = y_coordinate_groups(groups, debug_path)
    char_width = fixed_char_width(groups, scale_weight)
    return fixed_width_page(by_line, char_width, space_vertically, font_height_weight)
