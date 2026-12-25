from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence

from core_pdf.impl.base.text import is_rtl_character
from core_pdf.impl.fonts.helpers import build_decode_table
from core_pdf.impl.spec.s_08_graphics.matrix import IDENTITY_MATRIX, multiply_affine

PREDEFINED_ENCODING_CODECS = {
    "Identity-H": "utf-16-be",
    "Identity-V": "utf-16-be",
    "GB-EUC-H": "gbk",
    "GB-EUC-V": "gbk",
    "GBpc-EUC-H": "gb2312",
    "GBpc-EUC-V": "gb2312",
    "GBK-EUC-H": "gbk",
    "GBK-EUC-V": "gbk",
    "GBK2K-H": "gb18030",
    "GBK2K-V": "gb18030",
    "ETen-B5-H": "cp950",
    "ETen-B5-V": "cp950",
    "ETenms-B5-H": "cp950",
    "ETenms-B5-V": "cp950",
    "UniCNS-UTF16-H": "utf-16-be",
    "UniCNS-UTF16-V": "utf-16-be",
    # UniGB covers the GB18030 character set, but its codes are UTF-16BE
    # (ISO 32000-2:2020, 9.7.5.2).
    "UniGB-UTF16-H": "utf-16-be",
    "UniGB-UTF16-V": "utf-16-be",
    "90ms-RKSJ-H": "cp932",
    "90ms-RKSJ-V": "cp932",
    "UniJIS-UTF16-H": "utf-16-be",
    "UniJIS-UTF16-V": "utf-16-be",
}


def predefined_encoding_codec(name: str) -> str | None:
    codec = PREDEFINED_ENCODING_CODECS.get(name)
    if codec is None and "-UCS2-" in name:
        return "utf-16-be"
    return codec


def number_operand(operands: Sequence[object], index: int, default: float) -> float:
    if index < len(operands):
        value = operands[index]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return default


def orientation(matrix: Sequence[float]) -> int:
    if matrix[3] > 1e-6:
        return 0
    if matrix[3] < -1e-6:
        return 180
    return 90 if matrix[1] > 0 else 270


def legacy_base_table(name: str) -> list[str]:
    table = list(build_decode_table(name, ()))
    if name == "StandardEncoding":
        table = [value or chr(code) for code, value in enumerate(table)]
        table[174] = "ﬁ"
        table[175] = "ﬂ"
    elif name == "WinAnsiEncoding":
        for code in (127, 129, 141, 143, 144, 157):
            table[code] = chr(code)
        table[160] = "\xa0"
        table[173] = "\xad"
    elif name == "MacRomanEncoding":
        table[127] = "\x7f"
        table[202] = "\xa0"
        table[219] = "€"
        table[222] = "ﬁ"
        table[223] = "ﬂ"
        table[240] = "\uf8ff"
    return table


def flush_text(output_parts: list[str], text: str, output_last: str) -> tuple[str, str]:
    if text:
        output_parts.append(text)
        return "", text[-1]
    return text, output_last


# pypdf's neutral characters, which keep the current insertion order.
NEUTRAL_CHARACTER_RANGES = (
    ("\x00", "\x2f"),
    ("\x3a", "\x40"),
    ("\u0660", "\u066d"),  # Arabic-Indic digits and Arabic numeric separators
    ("\u06f0", "\u06f9"),  # Extended Arabic-Indic (Persian) digits
    ("\u2000", "\u206f"),
    ("\u20a0", "\u21ff"),
)


def is_neutral_character(character: str) -> bool:
    return any(start <= character <= end for start, end in NEUTRAL_CHARACTER_RANGES)


def character_direction(character: str) -> int:
    """1 for a right-to-left character, -1 for a left-to-right one, 0 for a neutral one."""
    if is_neutral_character(character):
        return 0
    return 1 if is_rtl_character(character) else -1


def append_directional_text(text: str, rtl: bool, value: str) -> tuple[str, bool, str]:
    """Add ``value`` to the run ``text`` in display order.

    Returns the run, its direction, and the run a direction change completed
    ("" when the direction did not change).
    """
    if len(value) != 1 or is_neutral_character(value):
        return (value + text if rtl else text + value), rtl, ""
    if is_rtl_character(value):
        return (value + text, True, "") if rtl else (value, True, text)
    return (value, False, text) if rtl else (text + value, False, "")


type LineSpan = tuple[int, float, float] | None


def positioned_text(
    output_parts: list[str],
    text: str,
    output_last: str,
    *,
    previous_text_matrix: Sequence[float],
    previous_current_matrix: Sequence[float],
    text_matrix: Sequence[float],
    current_matrix: Sequence[float],
    line_height: float,
    font_size: float,
    space_width: float,
    string_width: float,
    line_span: LineSpan = None,
) -> tuple[str, str, LineSpan]:
    """pypdf's crlf_space_check: a newline for a move across lines, a space for a gap.

    ``line_span`` is (axis index, lowest, highest) of the baselines kept on the current line,
    which a move is measured against: a centred label between the two baselines of a wrapped
    cell stays on its line.
    """
    trailing = text[-1:] or output_last[-1:]
    if previous_text_matrix == text_matrix and previous_current_matrix == current_matrix:
        if (
            line_span is not None
            and (trailing not in ("", "\n") or line_span[1] == line_span[2])
            and line_height >= 0.0
            and font_size > 0.0
            and space_width > 0.0
            and string_width >= 0.0
            and (
                text_matrix[0] * current_matrix[0] + text_matrix[1] * current_matrix[2] != 0.0
                or text_matrix[0] * current_matrix[1] + text_matrix[1] * current_matrix[3] != 0.0
            )
        ):
            return text, output_last, line_span
        current = previous = multiply_affine(text_matrix, current_matrix)
        delta_x = 0.0
        delta_y = 0.0
        previous_scale_x = math.hypot(current[0], current[1])
        previous_scale_y = current_scale_y = math.hypot(current[2], current[3])
    else:
        previous = multiply_affine(previous_text_matrix, previous_current_matrix)
        current = multiply_affine(text_matrix, current_matrix)
        delta_x = current[4] - previous[4]
        delta_y = current[5] - previous[5]
        # The deltas are in the space of the text matrix times the CTM, so are the scales.
        previous_scale_x = math.hypot(previous[0], previous[1])
        previous_scale_y = math.hypot(previous[2], previous[3])
        current_scale_y = math.hypot(current[2], current[3])
    horizontal = orientation(current) in (0, 180)
    moved_height, moved_width = (delta_y, delta_x) if horizontal else (delta_x, delta_y)
    axis_index = 5 if horizontal else 4
    axis = current[axis_index]
    if line_span is None or line_span[0] != axis_index:
        distance = abs(moved_height)
    else:
        lower, upper = line_span[1], line_span[2]
        distance = 0.0 if lower <= axis <= upper else min(abs(axis - lower), abs(axis - upper))
    threshold = 0.8 * min(line_height * previous_scale_y, font_size * current_scale_y)
    if distance > threshold:
        if trailing not in ("", "\n"):
            output_parts.append(text + "\n")
            text, output_last = "", "\n"
        return text, output_last, (axis_index, axis, axis)
    # pypdf 7.0.0: a fragment kept on the line only by the line span moved to another
    # baseline, so it is a new word whatever its horizontal gap (#4254).
    moved_to_other_baseline = abs(moved_height) > threshold
    if (
        moved_to_other_baseline
        or moved_width >= (font_size * space_width / 1000.0 + string_width) * previous_scale_x
    ) and trailing not in ("", " "):
        text += " "
    if trailing in ("", "\n") or line_span is None or line_span[0] != axis_index:
        return text, output_last, (axis_index, axis, axis)
    return text, output_last, (axis_index, min(line_span[1], axis), max(line_span[2], axis))


def ensure_line_break(output_parts: list[str], output_last: str) -> str:
    if output_last and output_last != "\n":
        output_parts.append("\n")
        return "\n"
    return output_last


def type1_encoding_entries(segment: bytes) -> Iterator[tuple[int, str]]:
    """The (code, glyph name) pairs pypdf reads from a Type 1 font program's encoding."""
    for line in segment.replace(b"\r", b"\n").split(b"\n"):
        # A line of the form "dup 63 /question put".
        if not line.startswith(b"dup"):
            continue
        words = line.replace(b"/", b" /").split()
        if len(words) < 4 or words[3] != b"put":
            continue
        try:
            code = int(words[1])
        except ValueError:
            continue
        if 0 <= code <= 255 and words[2].startswith(b"/"):
            yield code, words[2][1:].decode("latin-1")


class TextMachine[FontT]:
    def __init__(self, fonts: Mapping[str, FontT]) -> None:
        self.fonts = fonts
        self.font: FontT | None = None
        self.font_size = 12.0
        # pypdf's threshold between kerning and a word gap, 0.475 of the font's space width;
        # it starts at 119 before any Tf.
        self.space_threshold = 119.0
        # The threshold from before the last Tf that had text to move to the output, until
        # a string is shown.
        self.previous_threshold: float | None = None
        self.char_scale = 1.0
        self.char_spacing = 0.0
        self.word_spacing = 0.0
        self.leading = 0.0
        self.cm = list(IDENTITY_MATRIX)
        self.tm = list(IDENTITY_MATRIX)
        self.previous_cm = self.cm.copy()
        self.previous_tm = self.tm.copy()
        self.stack: list[tuple[list[float], FontT | None, float, float, float, float, float]] = []
        self.text = ""
        self.output_parts: list[str] = []
        self.output_last = ""
        self.rtl = False
        self.accumulated_width = 0.0
        self.actual_height = 0.0
        self.line_span: LineSpan = None
        # A Td, Tm or T* no text has been shown after yet: the width of the text shown before
        # the first of them, and the font size, threshold and text height it had. A move
        # counts only once text is shown from where it leads.
        self.pending_move: list[float] | None = None

    def check_threshold(self) -> float:
        """The threshold a line and word-gap check uses: the lower one across a font change."""
        previous = self.previous_threshold
        if previous is not None and previous < self.space_threshold:
            return previous
        return self.space_threshold

    def moved(self) -> None:
        """What Td, Tm and T* do once they have set the text matrix."""
        width = self.accumulated_width / 1000.0
        self.accumulated_width = 0.0
        pending = self.pending_move
        if pending is None:
            self.pending_move = [width, self.font_size, self.check_threshold(), self.actual_height]
        else:
            pending[0] += width

    def flush(self) -> None:
        self.text, self.output_last = flush_text(self.output_parts, self.text, self.output_last)

    def add_directional_parts(self, parts: Sequence[str]) -> None:
        """add_directional for each part, in order.

        In a left-to-right run every part goes to its end but a lone right-to-left
        character, which turns the run, so the parts up to one are appended at once.
        """
        index = 0
        count = len(parts)
        while index < count:
            if not self.rtl:
                end = index
                while end < count:
                    part = parts[end]
                    if (
                        len(part) == 1
                        and part >= "\u0590"
                        and not is_neutral_character(part)
                        and is_rtl_character(part)
                    ):
                        break
                    end += 1
                if end > index:
                    self.text += parts[index] if end == index + 1 else "".join(parts[index:end])
                    index = end
                    continue
            self.add_directional(parts[index])
            index += 1

    def add_directional(self, value: str) -> None:
        # The run a direction change completes goes to the output, before the new run.
        self.text, self.rtl, completed = append_directional_text(self.text, self.rtl, value)
        if completed:
            self.output_parts.append(completed)
            self.output_last = completed[-1]

    def positioned(
        self,
        string_width: float,
        font_size: float | None = None,
        threshold: float | None = None,
        line_height: float | None = None,
    ) -> None:
        """pypdf's check of the text position, with the font values of a pending move if given."""
        self.text, self.output_last, self.line_span = positioned_text(
            self.output_parts,
            self.text,
            self.output_last,
            previous_text_matrix=self.previous_tm,
            previous_current_matrix=self.previous_cm,
            text_matrix=self.tm,
            current_matrix=self.cm,
            line_height=self.actual_height if line_height is None else line_height,
            font_size=self.font_size if font_size is None else font_size,
            space_width=self.check_threshold() if threshold is None else threshold,
            string_width=string_width,
            line_span=self.line_span,
        )
        if self.previous_tm != self.tm:
            self.previous_tm = self.tm.copy()
        if self.previous_cm != self.cm:
            self.previous_cm = self.cm.copy()

    def apply_state_operator(self, operator: str, operands: Sequence[object]) -> bool:
        match operator:
            case "BT":
                self.tm = list(IDENTITY_MATRIX)
                self.flush()
            case "ET":
                self.flush()
            case "q":
                self.stack.append(
                    (
                        self.cm.copy(),
                        self.font,
                        self.font_size,
                        self.char_scale,
                        self.char_spacing,
                        self.word_spacing,
                        self.leading,
                    )
                )
            case "Q":
                if self.stack:
                    (
                        self.cm,
                        self.font,
                        self.font_size,
                        self.char_scale,
                        self.char_spacing,
                        self.word_spacing,
                        self.leading,
                    ) = self.stack.pop()
                else:
                    self.cm = list(IDENTITY_MATRIX)
            case "cm":
                self.flush()
                try:
                    values = [float(value) for value in operands[:6]]  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
                except TypeError, ValueError:
                    values = []
                self.cm = (
                    list(multiply_affine(values, self.cm))
                    if len(values) == 6
                    else list(IDENTITY_MATRIX)
                )
            case "TL":
                # The leading is in unscaled text space units; T* applies the text matrix.
                self.leading = number_operand(operands, 0, 0.0)
            case "Tz":
                self.char_scale = number_operand(operands, 0, 100.0) / 100
            case "Tc":
                self.char_spacing = number_operand(operands, 0, 0.0)
            case "Tw":
                self.word_spacing = number_operand(operands, 0, 0.0)
            case _:
                return False
        return True
