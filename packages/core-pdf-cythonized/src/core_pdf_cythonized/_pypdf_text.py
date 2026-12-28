# SPDX-License-Identifier: AGPL-3.0-only

"""The pypdf facade's text extraction loop, in C.

PypdfTextWalker reads a content stream's operations and applies them to a LegacyTextExtractor's
state as its process() does: core_pdf_compat's TextMachine, positioned_text and
append_directional_text say what each step means, and scripts/check_pypdf_text_kernel.py holds
the two to the same text, warnings and errors. What is not read here exactly as core's scanner
and lexer read it goes back to them, an operation at a time.
"""

import typing
from math import hypot as math_hypot

import cython
from cython.cimports.core_pdf_cythonized._pymath import py_max, py_min
from cython.cimports.core_pdf_cythonized._pypdf_text import (
    ARRAY,
    DICTIONARY,
    ESCAPED,
    HEX,
    ITEM_CAPACITY,
    LITERAL,
    NAME,
    NUMBER,
    OP_B,
    OP_B_STAR,
    OP_BDC,
    OP_BMC,
    OP_BT,
    OP_BX,
    OP_CS,
    OP_DP,
    OP_EMC,
    OP_ET,
    OP_EX,
    OP_F,
    OP_G,
    OP_J,
    OP_K,
    OP_M,
    OP_MP,
    OP_Q,
    OP_RG,
    OP_S,
    OP_SC,
    OP_SCN,
    OP_T_STAR,
    OP_TD,
    OP_TJ,
    OP_TL,
    OP_W,
    OP_W_STAR,
    OPERAND_CAPACITY,
    OP_b,
    OP_b_STAR,
    OP_c,
    OP_cm,
    OP_cs,
    OP_d,
    OP_d0,
    OP_d1,
    OP_f,
    OP_f_STAR,
    OP_g,
    OP_gs,
    OP_h,
    OP_i,
    OP_j,
    OP_k,
    OP_l,
    OP_m,
    OP_n,
    OP_q,
    OP_re,
    OP_rg,
    OP_ri,
    OP_s,
    OP_sc,
    OP_scn,
    OP_sh,
    OP_Tc,
    OP_Td,
    OP_Tf,
    OP_Tj,
    OP_Tm,
    OP_Tr,
    OP_Ts,
    OP_Tw,
    OP_Tz,
    OP_v,
    OP_w,
    OP_y,
)
from cython.cimports.cpython.bytes import PyBytes_AS_STRING, PyBytes_FromStringAndSize
from cython.cimports.libc.math import fabs

OPERAND_LIMIT = cython.declare(cython.int, OPERAND_CAPACITY)
ITEM_LIMIT = cython.declare(cython.int, ITEM_CAPACITY)
# A shorter number's digits and its power of ten are both exact in a double, so that one
# division rounds it as strtod does.
NUMBER_LIMIT = cython.declare(cython.Py_ssize_t, 16)
# Text shown again is most often short; LegacyFont.decode_parts keeps the same lengths.
CACHED_LENGTH = cython.declare(cython.Py_ssize_t, 16)
CACHED_STRINGS = cython.declare(cython.Py_ssize_t, 4096)

# The operators process() does something for.
TEXT_OPERATORS = cython.declare(
    frozenset,
    frozenset(
        (
            *("BT", "ET", "q", "Q", "cm", "TL", "Tz", "Tc", "Tw", "Tf", "Td", "TD", "Tm", "T*"),
            *("Tj", "TJ", "'", '"', "Do"),
        )
    ),
)

IS_SPACE = cython.declare(cython.bint[256])
IS_DELIM = cython.declare(cython.bint[256])
HEX_NIBBLE = cython.declare(cython.uchar[256])
POWER_OF_TEN = cython.declare(cython.double[17])

_i = cython.declare(cython.int)
for _i in range(256):
    IS_SPACE[_i] = 0
    IS_DELIM[_i] = 0
    HEX_NIBBLE[_i] = 255
for _i in (0x00, 0x09, 0x0A, 0x0C, 0x0D, 0x20):
    IS_SPACE[_i] = 1
    IS_DELIM[_i] = 1
for _i in (0x28, 0x29, 0x3C, 0x3E, 0x5B, 0x5D, 0x2F, 0x25):
    IS_DELIM[_i] = 1
for _i in range(10):
    HEX_NIBBLE[0x30 + _i] = _i
for _i in range(6):
    HEX_NIBBLE[0x41 + _i] = 10 + _i
    HEX_NIBBLE[0x61 + _i] = 10 + _i
# The characters pypdf's read_string_from_stream knows after a backslash. Each gives what
# core's lexer gives, which drops the backslash before any character it does not know.
PYPDF_ESCAPE = cython.declare(cython.bint[256])
for _i in range(256):
    PYPDF_ESCAPE[_i] = 0
for _i in b"nrtbf()/\\ %<>[]#_&$":
    PYPDF_ESCAPE[_i] = 1
POWER_OF_TEN[0] = 1.0
for _i in range(1, 17):
    POWER_OF_TEN[_i] = POWER_OF_TEN[_i - 1] * 10.0

# number is a NUMBER's value; start and end bound the bytes between a string's delimiters
# and after a name's slash.
Token = cython.struct(
    kind=cython.int, number=cython.double, start=cython.Py_ssize_t, end=cython.Py_ssize_t
)


@cython.cfunc
@cython.inline
@cython.nogil
@cython.exceptval(check=False)
def is_digit(c: cython.uchar) -> cython.bint:
    return 0x30 <= c <= 0x39


@cython.cfunc
@cython.inline
@cython.nogil
@cython.exceptval(check=False)
def is_keyword(b: cython.p_const_uchar, p: cython.Py_ssize_t, n: cython.Py_ssize_t) -> cython.bint:
    """Whether the token at p is true, false or null."""
    length: cython.Py_ssize_t
    c: cython.uchar = b[p]
    if c == 0x74 and p + 4 <= n and b[p + 1] == 0x72 and b[p + 2] == 0x75 and b[p + 3] == 0x65:
        length = 4
    elif c == 0x6E and p + 4 <= n and b[p + 1] == 0x75 and b[p + 2] == 0x6C and b[p + 3] == 0x6C:
        length = 4
    elif (
        c == 0x66
        and p + 5 <= n
        and b[p + 1] == 0x61
        and b[p + 2] == 0x6C
        and b[p + 3] == 0x73
        and b[p + 4] == 0x65
    ):
        length = 5
    else:
        return False
    return p + length >= n or IS_DELIM[b[p + length]]


def irregular_strings(data: bytes) -> bool:
    """Whether pypdf's parser reads this content otherwise than core's lexer.

    True for a literal string with a carriage return, a backslash before a character pypdf
    has no escape for or before an octal code above 255, a backslash before a line end that
    another line end follows, for a hexadecimal string with a character that is neither a
    digit nor white-space, for data that ends inside a string, an array or a dictionary, for
    a delimiter that closes nothing, for a token starting with a character that starts no
    operator, number or name, for a word other than true, false and null or a malformed
    number in an array or a dictionary, for one of those three words between operators, and
    for the R of a reference. pypdf keeps the carriage return and those backslashes, drops
    any two line ends after a backslash where core drops one line end, reads the three
    words between operators as operators, and raises for the others; core reads all of them
    by ISO 32000-2 7.2 and 7.3.4. It may be True for content both read alike: an inline
    image's data has any bytes.
    """
    b: cython.p_const_uchar = cython.cast(cython.p_const_uchar, PyBytes_AS_STRING(data))
    n: cython.Py_ssize_t = len(data)
    p: cython.Py_ssize_t = 0
    depth: cython.Py_ssize_t
    arrays: cython.Py_ssize_t = 0
    dictionaries: cython.Py_ssize_t = 0
    inside: cython.bint = False
    digits: cython.bint
    dots: cython.bint
    c: cython.uchar
    while p < n:
        c = b[p]
        p += 1
        if not IS_DELIM[c]:
            # A token starts with a letter, a quote, or what a number starts with.
            if not inside and not (
                0x41 <= c <= 0x5A
                or 0x61 <= c <= 0x7A
                or is_digit(c)
                or c == 0x27
                or c == 0x22
                or c == 0x2B
                or c == 0x2D
                or c == 0x2E
            ):
                return True
            if not inside:
                if 0x41 <= c <= 0x5A or 0x61 <= c <= 0x7A or c == 0x27 or c == 0x22:
                    if arrays or dictionaries:
                        # In an array or a dictionary pypdf reads true, false and null,
                        # and raises for another word.
                        if not is_keyword(b, p - 1, n):
                            return True
                    elif is_keyword(b, p - 1, n):
                        # Between operators the three are operators to pypdf.
                        return True
                    elif c == 0x52 and (p >= n or IS_DELIM[b[p]]):
                        # The R of a reference, which pypdf cannot read in content.
                        return True
                elif arrays or dictionaries:
                    # A number: pypdf takes the run of its characters, warns of one Python
                    # cannot convert, and raises for a letter right after it.
                    digits = is_digit(c)
                    dots = c == 0x2E
                    while p < n:
                        c = b[p]
                        if is_digit(c):
                            digits = True
                        elif c == 0x2E:
                            if dots:
                                return True
                            dots = True
                        elif c == 0x2B or c == 0x2D or not IS_DELIM[c]:
                            return True
                        else:
                            break
                        p += 1
                    if not digits:
                        return True
                    continue
            inside = True
            continue
        inside = False
        if c == 0x28:
            depth = 1
            while depth:
                if p >= n:
                    return True
                c = b[p]
                p += 1
                if c == 0x29:
                    depth -= 1
                elif c == 0x28:
                    depth += 1
                elif c == 0x0D:
                    return True
                elif c == 0x5C:
                    if p >= n:
                        return True
                    c = b[p]
                    p += 1
                    if 0x30 <= c <= 0x37:
                        if (
                            c >= 0x34
                            and p + 1 < n
                            and 0x30 <= b[p] <= 0x37
                            and 0x30 <= b[p + 1] <= 0x37
                        ):
                            return True
                    elif c == 0x0A or c == 0x0D:
                        # An escaped line end: both drop it, and a line feed after a
                        # carriage return. pypdf also drops any other line end character.
                        if p < n and b[p] == 0x0A and c == 0x0D:
                            p += 1
                        elif p < n and (b[p] == 0x0A or b[p] == 0x0D):
                            return True
                    elif not PYPDF_ESCAPE[c]:
                        return True
        elif c == 0x3C:
            if p < n and b[p] == 0x3C:
                dictionaries += 1
                p += 1
                continue
            while p < n and (HEX_NIBBLE[b[p]] != 255 or IS_SPACE[b[p]]):
                p += 1
            if p >= n or b[p] != 0x3E:
                return True
            p += 1
        elif c == 0x3E:
            if p >= n or b[p] != 0x3E or not dictionaries:
                return True
            dictionaries -= 1
            p += 1
        elif c == 0x5B:
            arrays += 1
        elif c == 0x5D:
            if not arrays:
                return True
            arrays -= 1
        elif c == 0x29:
            return True
        elif c == 0x2F:
            # A name, to its end: its characters start no token.
            inside = True
        elif c == 0x25:
            while p < n and b[p] != 0x0A and b[p] != 0x0D:
                p += 1
    return arrays > 0 or dictionaries > 0


@cython.cfunc
@cython.inline
@cython.nogil
@cython.exceptval(check=False)
def multiply(left: cython.p_double, right: cython.p_double, out: cython.p_double) -> cython.void:
    # matrix.multiply_affine; out is neither operand.
    out[0] = left[0] * right[0] + left[1] * right[2]
    out[1] = left[0] * right[1] + left[1] * right[3]
    out[2] = left[2] * right[0] + left[3] * right[2]
    out[3] = left[2] * right[1] + left[3] * right[3]
    out[4] = left[4] * right[0] + left[5] * right[2] + right[4]
    out[5] = left[4] * right[1] + left[5] * right[3] + right[5]


@cython.cfunc
@cython.inline
@cython.nogil
@cython.exceptval(check=False)
def same_matrix(left: cython.p_double, right: cython.p_double) -> cython.bint:
    return (
        left[0] == right[0]
        and left[1] == right[1]
        and left[2] == right[2]
        and left[3] == right[3]
        and left[4] == right[4]
        and left[5] == right[5]
    )


@cython.cfunc
@cython.inline
@cython.nogil
@cython.exceptval(check=False)
def copy_matrix(source: cython.p_double, target: cython.p_double) -> cython.void:
    i: cython.int
    for i in range(6):
        target[i] = source[i]


@cython.cfunc
@cython.inline
@cython.nogil
@cython.exceptval(check=False)
def set_identity(matrix: cython.p_double) -> cython.void:
    matrix[0] = matrix[3] = 1.0
    matrix[1] = matrix[2] = matrix[4] = matrix[5] = 0.0


@cython.cfunc
@cython.inline
@cython.exceptval(-1, check=False)
def load_matrix(values: object, matrix: cython.p_double) -> cython.int:
    i: cython.int
    for i in range(6):
        matrix[i] = values[i]
    return 0


@cython.cfunc
@cython.inline
def matrix_list(matrix: cython.p_double) -> list:
    return [matrix[0], matrix[1], matrix[2], matrix[3], matrix[4], matrix[5]]


@cython.cfunc
@cython.inline
@cython.nogil
@cython.exceptval(check=False)
def quarter_turns(matrix: cython.p_double) -> cython.int:
    # _text_state.orientation, in quarter turns.
    if matrix[3] > 1e-6:
        return 0
    if matrix[3] < -1e-6:
        return 2
    return 1 if matrix[1] > 0.0 else 3


@cython.cfunc
@cython.inline
@cython.exceptval(-1.0, check=True)
def length(x: cython.double, y: cython.double) -> cython.double:
    # math.hypot, which rounds better than C's: they differ in the last bit.
    if y == 0.0:
        return fabs(x)
    if x == 0.0:
        return fabs(y)
    return math_hypot(x, y)


@cython.final
@cython.cclass
class PypdfGlyphs:
    """What a LegacyFont shows for each string: its text and width.

    byte_table is LegacyFont.get_simple_byte_table's for a simple font, else None; direction
    is _text_state.character_direction.
    """

    # (text, width) of each byte, text None where one turns the run; None without a table.
    table: list
    # (text, width) by string, text None as above.
    strings: dict

    def __init__(self, byte_table, direction):
        table: list = []
        self.strings = {}
        self.table = None
        if byte_table is None:
            return
        for parts, width in byte_table:
            # sum() adds such widths exactly, as the loop in shown() does; others round.
            if not (float(width).is_integer() and abs(width) < 1e9):
                return
            table.append((joined_parts(parts, direction), float(width)))
        self.table = table if len(table) == 256 else None

    @cython.cfunc
    def shown(self, font: object, data: bytes, direction: object) -> tuple:
        entry: object = self.strings.get(data)
        glyph: tuple
        pieces: list
        table: list = self.table
        values: cython.p_const_uchar
        count: cython.Py_ssize_t
        i: cython.Py_ssize_t
        width: cython.double
        if entry is not None:
            return entry
        count = len(data)
        if table is not None and count > 0:
            values = cython.cast(cython.p_const_uchar, PyBytes_AS_STRING(data))
            width = 0.0
            pieces = []
            for i in range(count):
                glyph = table[values[i]]
                if glyph[0] is None:
                    pieces = None
                    break
                pieces.append(glyph[0])
                width += cython.cast(cython.double, glyph[1])
            entry = (None, 0.0) if pieces is None else ("".join(pieces), width)
        else:
            parts, total = font.decode_parts(data)
            entry = (joined_parts(parts, direction), float(total))
        if count <= CACHED_LENGTH and len(self.strings) < CACHED_STRINGS:
            self.strings[data] = entry
        return entry


@cython.cfunc
def joined_parts(parts: object, direction: object) -> object:
    """The text of parts, or None when one is a right-to-left character: it turns the run."""
    for part in parts:
        if len(part) == 1 and part >= "֐" and direction(part) > 0:
            return None
    return "".join(parts)


@cython.final
@cython.cclass
class PypdfTextWalker:
    """Applies content streams to state, a LegacyTextExtractor without visitors.

    find_font gives the font a Tf's name selects, with pypdf's unknown font for a missing one.
    """

    state: object
    find_font: object
    direction: object
    shows: cython.bint[4]

    data: cython.p_const_uchar
    size: cython.Py_ssize_t
    operands: Token[OPERAND_CAPACITY]
    operand_count: cython.int
    items: Token[ITEM_CAPACITY]
    item_count: cython.int

    fonts: dict
    font: object
    glyphs: PypdfGlyphs
    font_size: cython.double
    # state.space_threshold, and state.previous_threshold where has_previous.
    space_threshold: cython.double
    previous_threshold: cython.double
    has_previous: cython.bint
    char_scale: cython.double
    char_spacing: cython.double
    word_spacing: cython.double
    leading: cython.double
    cm: cython.double[6]
    tm: cython.double[6]
    previous_cm: cython.double[6]
    previous_tm: cython.double[6]
    stack: list
    text: str
    output_parts: list
    output_last: str
    rtl: cython.bint
    accumulated_width: cython.double
    actual_height: cython.double
    # state.line_span; line_axis is 0 for None.
    line_axis: cython.int
    line_low: cython.double
    line_high: cython.double
    # state.pending_move, where has_pending.
    has_pending: cython.bint
    pending_width: cython.double
    pending_font_size: cython.double
    pending_threshold: cython.double
    pending_height: cython.double

    # Whether the text matrices' orientation is extracted, once visible() has worked it out.
    visible_known: cython.bint
    is_visible: cython.bint

    def __init__(self, state, orientations, find_font, direction):
        i: cython.int
        self.state = state
        self.find_font = find_font
        self.direction = direction
        self.fonts = {}
        shown: tuple = tuple(orientations)
        for i in range(4):
            self.shows[i] = i * 90 in shown

    @cython.cfunc
    @cython.exceptval(-1, check=False)
    def load(self) -> cython.int:
        state: object = self.state
        load_matrix(state.cm, self.cm)
        load_matrix(state.tm, self.tm)
        load_matrix(state.previous_cm, self.previous_cm)
        load_matrix(state.previous_tm, self.previous_tm)
        self.font_size = state.font_size
        self.space_threshold = state.space_threshold
        previous: object = state.previous_threshold
        self.has_previous = previous is not None
        if self.has_previous:
            self.previous_threshold = previous
        self.char_scale = state.char_scale
        self.char_spacing = state.char_spacing
        self.word_spacing = state.word_spacing
        pending: object = state.pending_move
        self.has_pending = pending is not None
        if self.has_pending:
            self.pending_width = pending[0]
            self.pending_font_size = pending[1]
            self.pending_threshold = pending[2]
            self.pending_height = pending[3]
        self.leading = state.leading
        self.accumulated_width = state.accumulated_width
        self.actual_height = state.actual_height
        self.stack = state.stack
        self.text = state.text
        self.output_parts = state.output_parts
        self.output_last = state.output_last
        self.rtl = state.rtl
        if state.line_span is None:
            self.line_axis = 0
        else:
            self.line_axis, self.line_low, self.line_high = state.line_span
        self.visible_known = False
        self.set_font(state.font)
        return 0

    @cython.cfunc
    @cython.exceptval(-1, check=False)
    def store(self) -> cython.int:
        state: object = self.state
        state.cm = matrix_list(self.cm)
        state.tm = matrix_list(self.tm)
        state.previous_cm = matrix_list(self.previous_cm)
        state.previous_tm = matrix_list(self.previous_tm)
        state.font = self.font
        state.font_size = self.font_size
        state.space_threshold = self.space_threshold
        state.previous_threshold = self.previous_threshold if self.has_previous else None
        state.char_scale = self.char_scale
        state.char_spacing = self.char_spacing
        state.word_spacing = self.word_spacing
        state.pending_move = (
            [
                self.pending_width,
                self.pending_font_size,
                self.pending_threshold,
                self.pending_height,
            ]
            if self.has_pending
            else None
        )
        state.leading = self.leading
        state.accumulated_width = self.accumulated_width
        state.actual_height = self.actual_height
        state.text = self.text
        state.output_last = self.output_last
        state.rtl = self.rtl
        state.line_span = (
            None if self.line_axis == 0 else (self.line_axis, self.line_low, self.line_high)
        )
        return 0

    @cython.cfunc
    @cython.inline
    @cython.exceptval(-1, check=False)
    def set_font(self, font: object) -> cython.int:
        if font is not self.font or self.glyphs is None:
            self.font = font
            self.glyphs = None if font is None else font.glyphs()
        return 0

    @cython.cfunc
    @cython.inline
    @cython.exceptval(-1, check=False)
    def flush(self) -> cython.int:
        if self.text:
            self.output_parts.append(self.text)
            self.output_last = self.text[len(self.text) - 1]
            self.text = ""
        return 0

    @cython.cfunc
    @cython.inline
    @cython.exceptval(check=False)
    def visible(self) -> cython.bint:
        current = cython.declare(cython.double[6])
        if not self.visible_known:
            multiply(self.tm, self.cm, current)
            self.is_visible = self.shows[quarter_turns(current)]
            self.visible_known = True
        return self.is_visible

    @cython.cfunc
    @cython.inline
    @cython.exceptval(check=False)
    def check_threshold(self) -> cython.double:
        # TextMachine.check_threshold.
        if self.has_previous and self.previous_threshold < self.space_threshold:
            return self.previous_threshold
        return self.space_threshold

    @cython.cfunc
    @cython.inline
    @cython.exceptval(-1, check=False)
    def check_now(self) -> cython.int:
        # The check a Tj ends with, for matrices that are visible().
        return self.positioned(0.0, self.font_size, self.check_threshold(), self.actual_height)

    @cython.cfunc
    @cython.exceptval(-1, check=False)
    def check_pending(self) -> cython.int:
        # LegacyTextExtractor.check_pending_move.
        if not self.has_pending:
            return 0
        self.has_pending = False
        if self.visible():
            self.positioned(
                self.pending_width,
                self.pending_font_size,
                self.pending_threshold,
                self.pending_height,
            )
        return 0

    @cython.cfunc
    @cython.exceptval(-1, check=False)
    def positioned(
        self,
        string_width: cython.double,
        font_size: cython.double,
        space_threshold: cython.double,
        line_height: cython.double,
    ) -> cython.int:
        # positioned_text, for matrices that are visible().
        current = cython.declare(cython.double[6])
        previous = cython.declare(cython.double[6])
        trailing: cython.int = -1
        delta_x: cython.double = 0.0
        delta_y: cython.double = 0.0
        previous_scale_x: cython.double
        previous_scale_y: cython.double
        current_scale_y: cython.double
        moved_height: cython.double
        moved_width: cython.double
        axis: cython.double
        axis_index: cython.int
        distance: cython.double
        threshold: cython.double
        if self.text:
            trailing = self.text[len(self.text) - 1]
        elif self.output_last:
            trailing = self.output_last[len(self.output_last) - 1]
        multiply(self.tm, self.cm, current)
        if same_matrix(self.previous_tm, self.tm) and same_matrix(self.previous_cm, self.cm):
            if (
                self.line_axis != 0
                and ((trailing != -1 and trailing != 0x0A) or self.line_low == self.line_high)
                and line_height >= 0.0
                and font_size > 0.0
                and space_threshold > 0.0
                and string_width >= 0.0
                and (current[0] != 0.0 or current[1] != 0.0)
            ):
                return 0
            previous_scale_x = length(current[0], current[1])
            previous_scale_y = current_scale_y = length(current[2], current[3])
        else:
            multiply(self.previous_tm, self.previous_cm, previous)
            delta_x = current[4] - previous[4]
            delta_y = current[5] - previous[5]
            previous_scale_x = length(previous[0], previous[1])
            previous_scale_y = length(previous[2], previous[3])
            current_scale_y = length(current[2], current[3])
            copy_matrix(self.tm, self.previous_tm)
            copy_matrix(self.cm, self.previous_cm)
        if quarter_turns(current) & 1:
            moved_height, moved_width, axis_index = delta_x, delta_y, 4
        else:
            moved_height, moved_width, axis_index = delta_y, delta_x, 5
        axis = current[axis_index]
        if self.line_axis != axis_index:
            distance = fabs(moved_height)
        elif self.line_low <= axis <= self.line_high:
            distance = 0.0
        else:
            distance = py_min(fabs(axis - self.line_low), fabs(axis - self.line_high))
        threshold = 0.8 * py_min(line_height * previous_scale_y, font_size * current_scale_y)
        if distance > threshold:
            if trailing != -1 and trailing != 0x0A:
                self.output_parts.append(self.text + "\n")
                self.text = ""
                self.output_last = "\n"
            self.line_axis = axis_index
            self.line_low = self.line_high = axis
            return 0
        if (
            (
                fabs(moved_height) > threshold
                or moved_width
                >= (font_size * space_threshold / 1000.0 + string_width) * previous_scale_x
            )
            and trailing != -1
            and trailing != 0x20
        ):
            self.text += " "
        if trailing == -1 or trailing == 0x0A or self.line_axis != axis_index:
            self.line_axis = axis_index
            self.line_low = self.line_high = axis
        else:
            self.line_low = py_min(self.line_low, axis)
            self.line_high = py_max(self.line_high, axis)
        return 0

    @cython.cfunc
    @cython.exceptval(-1, check=False)
    def add_directional_parts(self, parts: object) -> cython.int:
        # append_directional_text for each part: a direction change completes the run.
        turn: cython.int
        for part in parts:
            turn = self.direction(part) if len(part) == 1 else 0
            if turn == 0 or (turn > 0) == self.rtl:
                self.text = part + self.text if self.rtl else self.text + part
                continue
            if self.text:
                self.output_parts.append(self.text)
                self.output_last = self.text[len(self.text) - 1]
            self.text = part
            self.rtl = turn > 0
        return 0

    @cython.cfunc
    @cython.exceptval(-1, check=False)
    def show(self, data: bytes) -> cython.int:
        # LegacyTextExtractor.show.
        entry: tuple
        width: cython.double
        spacing: cython.double = 0.0
        count: cython.Py_ssize_t
        spaces: cython.Py_ssize_t
        i: cython.Py_ssize_t
        values: cython.p_const_uchar
        text: object = None
        self.check_pending()
        self.has_previous = False
        if not self.visible():
            self.actual_height = self.font_size
            return 0
        if not self.rtl:
            entry = self.glyphs.shown(self.font, data, self.direction)
            text = entry[0]
        if text is not None:
            self.text += cython.cast(str, text)
            width = entry[1]
        else:
            parts, width = self.font.decode_parts(data)
            self.add_directional_parts(parts)
        if self.char_spacing != 0.0 or self.word_spacing != 0.0:
            if self.glyphs.table is not None:
                # A simple font: every byte is a code, and code 32 takes the word spacing.
                count = len(data)
                spaces = 0
                values = cython.cast(cython.p_const_uchar, PyBytes_AS_STRING(data))
                for i in range(count):
                    if values[i] == 0x20:
                        spaces += 1
            else:
                count, spaces = self.font.spacing_counts(data)
            spacing = self.char_spacing * count + self.word_spacing * spaces
        self.accumulated_width += (width * self.font_size + spacing * 1000.0) * self.char_scale
        self.actual_height = self.font_size
        return self.check_now()

    @cython.cfunc
    @cython.exceptval(-1, check=False)
    def show_gap(self, offset: cython.double) -> cython.int:
        # LegacyTextExtractor.show_gap.
        width: cython.double = self.accumulated_width - offset * self.font_size * self.char_scale
        trailing: cython.int = -1
        if self.text:
            trailing = self.text[len(self.text) - 1]
        elif self.output_last:
            trailing = self.output_last[len(self.output_last) - 1]
        if (
            -offset >= self.space_threshold
            and trailing != -1
            and trailing != 0x20
            and trailing != 0x0A
        ):
            self.check_pending()
            self.has_previous = False
            self.actual_height = self.font_size
            if self.visible():
                self.text += " "
                self.check_now()
        self.accumulated_width = width
        return 0

    @cython.cfunc
    @cython.exceptval(-1, check=False)
    def show_array(self) -> cython.int:
        i: cython.int
        item: cython.pointer[Token]
        for i in range(self.item_count):
            item = cython.address(self.items[i])
            if item.kind != NUMBER:
                self.show(self.string(item))
            else:
                self.show_gap(item.number)
        return 0

    @cython.cfunc
    @cython.exceptval(-1, check=False)
    def moved(self) -> cython.int:
        # TextMachine.moved: what Td, Tm and T* do once they have set the text matrix.
        width: cython.double = self.accumulated_width / 1000.0
        self.visible_known = False
        self.accumulated_width = 0.0
        if self.has_pending:
            self.pending_width += width
        else:
            self.has_pending = True
            self.pending_width = width
            self.pending_font_size = self.font_size
            self.pending_threshold = self.check_threshold()
            self.pending_height = self.actual_height
        return 0

    @cython.cfunc
    @cython.exceptval(-1, check=False)
    def move_text(self, x: cython.double, y: cython.double) -> cython.int:
        self.tm[4] += x * self.tm[0] + y * self.tm[2]
        self.tm[5] += x * self.tm[1] + y * self.tm[3]
        return self.moved()

    @cython.cfunc
    @cython.exceptval(check=False)
    def scan_number(self, p: cython.Py_ssize_t, out: cython.p_double) -> cython.Py_ssize_t:
        """The end of the plain number at p, before more data, or -1."""
        b: cython.p_const_uchar = self.data
        n: cython.Py_ssize_t = self.size
        start: cython.Py_ssize_t = p
        digits: cython.int = 0
        decimals: cython.int = 0
        value: cython.longlong = 0
        if b[p] == 0x2B or b[p] == 0x2D:
            p += 1
        while p < n and is_digit(b[p]):
            # Longer numbers are declined below; only their overflow must be defined.
            if digits < NUMBER_LIMIT:
                value = value * 10 + (b[p] - 0x30)
            digits += 1
            p += 1
        if p < n and b[p] == 0x2E:
            p += 1
            while p < n and is_digit(b[p]):
                if digits + decimals < NUMBER_LIMIT:
                    value = value * 10 + (b[p] - 0x30)
                decimals += 1
                p += 1
        if digits + decimals == 0 or p >= n or p - start >= NUMBER_LIMIT:
            return -1
        out[0] = cython.cast(cython.double, value) / POWER_OF_TEN[decimals]
        if b[start] == 0x2D:
            out[0] = -out[0]
        return p

    @cython.cfunc
    @cython.exceptval(check=False)
    def scan_string(self, p: cython.Py_ssize_t, token: cython.pointer[Token]) -> cython.Py_ssize_t:
        """The end of the string at p, or -1: unterminated, or hex that is not plain pairs."""
        b: cython.p_const_uchar = self.data
        n: cython.Py_ssize_t = self.size
        q: cython.Py_ssize_t = p + 1
        depth: cython.int = 1
        token.start = q
        if b[p] == 0x3C:
            while q < n and HEX_NIBBLE[b[q]] != 255:
                q += 1
            if q >= n or b[q] != 0x3E or (q - p - 1) & 1:
                return -1
            token.kind = HEX
            token.end = q
            return q + 1
        token.kind = LITERAL
        while q < n:
            if b[q] == 0x29:
                depth -= 1
                if depth == 0:
                    token.end = q
                    return q + 1
            elif b[q] == 0x28:
                depth += 1
                token.kind = ESCAPED
            elif b[q] == 0x5C:
                q += 1
                token.kind = ESCAPED
            elif b[q] == 0x0D or b[q] == 0x0A:
                token.kind = ESCAPED
            q += 1
        return -1

    @cython.cfunc
    @cython.exceptval(check=False)
    def scan_name(self, p: cython.Py_ssize_t, token: cython.pointer[Token]) -> cython.Py_ssize_t:
        """The end of the name at p, before more data, or -1: at a # too, which may escape."""
        b: cython.p_const_uchar = self.data
        n: cython.Py_ssize_t = self.size
        token.kind = NAME
        token.start = p + 1
        p += 1
        while p < n and not IS_DELIM[b[p]]:
            if b[p] == 0x23:
                return -1
            p += 1
        token.end = p
        return p if p < n else -1

    @cython.cfunc
    @cython.exceptval(check=False)
    def scan_array(self, p: cython.Py_ssize_t) -> cython.Py_ssize_t:
        """The end of the array of numbers and strings at p, read into items, or -1."""
        b: cython.p_const_uchar = self.data
        n: cython.Py_ssize_t = self.size
        item: cython.pointer[Token]
        self.item_count = 0
        p += 1
        while True:
            while p < n and IS_SPACE[b[p]]:
                p += 1
            if p >= n:
                return -1
            if b[p] == 0x5D:
                return p + 1
            if self.item_count >= ITEM_LIMIT:
                return -1
            item = cython.address(self.items[self.item_count])
            if b[p] == 0x28 or b[p] == 0x3C:
                p = self.scan_string(p, item)
            elif is_digit(b[p]) or b[p] == 0x2D or b[p] == 0x2E or b[p] == 0x2B:
                item.kind = NUMBER
                p = self.scan_number(p, cython.address(item.number))
                if p >= 0 and not (IS_SPACE[b[p]] or b[p] == 0x5D or b[p] == 0x28 or b[p] == 0x3C):
                    return -1
            else:
                return -1
            if p < 0:
                return -1
            self.item_count += 1

    @cython.cfunc
    @cython.exceptval(check=False)
    def scan_dictionary(self, p: cython.Py_ssize_t) -> cython.Py_ssize_t:
        """The end of the dictionary at p, or -1 if a value is not a name, number or string.

        Marked content has these, as in /P <</MCID 4/Lang (en-US)>> BDC, and no operator
        that shows text reads one.
        """
        b: cython.p_const_uchar = self.data
        n: cython.Py_ssize_t = self.size
        entries: cython.int = 0
        token = cython.declare(Token)
        p += 2
        while True:
            while p < n and IS_SPACE[b[p]]:
                p += 1
            if p + 1 >= n:
                return -1
            if b[p] == 0x3E:
                return p + 2 if b[p + 1] == 0x3E and entries % 2 == 0 else -1
            if b[p] == 0x2F:
                p = self.scan_name(p, cython.address(token))
            elif entries % 2 == 0:
                return -1
            elif b[p] == 0x28 or (b[p] == 0x3C and b[p + 1] != 0x3C):
                p = self.scan_string(p, cython.address(token))
            elif is_digit(b[p]) or b[p] == 0x2D:
                p = self.scan_number(p, cython.address(token.number))
                if p >= 0 and not IS_DELIM[b[p]]:
                    return -1
            else:
                return -1
            if p < 0:
                return -1
            entries += 1

    @cython.cfunc
    def string(self, token: cython.pointer[Token]) -> bytes:
        b: cython.p_const_uchar = self.data
        size: cython.Py_ssize_t = token.end - token.start
        i: cython.Py_ssize_t
        value: bytes
        out: cython.p_char
        if token.kind == LITERAL:
            return PyBytes_FromStringAndSize(
                cython.cast(cython.p_const_char, b + token.start), size
            )
        if token.kind == ESCAPED:
            return self.unescaped(token.start, token.end)
        value = PyBytes_FromStringAndSize(cython.NULL, size // 2)
        out = PyBytes_AS_STRING(value)
        for i in range(size // 2):
            out[i] = cython.cast(
                cython.char,
                (HEX_NIBBLE[b[token.start + 2 * i]] << 4) | HEX_NIBBLE[b[token.start + 2 * i + 1]],
            )
        return value

    @cython.cfunc
    def unescaped(self, p: cython.Py_ssize_t, end: cython.Py_ssize_t) -> bytes:
        # adobe_fonts.cmap.lexical's read_literal_string, between the outer parentheses, with
        # the recovery lexer's line ends: CR LF and LF CR are each one, and 0x17 - c is the
        # other byte of such a pair.
        b: cython.p_const_uchar = self.data
        value: bytes = PyBytes_FromStringAndSize(cython.NULL, end - p)
        out: cython.p_uchar = cython.cast(cython.p_uchar, PyBytes_AS_STRING(value))
        size: cython.Py_ssize_t = 0
        code: cython.int
        digits: cython.int
        c: cython.uchar
        while p < end:
            c = b[p]
            p += 1
            if c == 0x5C:
                c = b[p]
                p += 1
                if 0x30 <= c <= 0x37:
                    code = c - 0x30
                    digits = 1
                    while digits < 3 and p < end and 0x30 <= b[p] <= 0x37:
                        code = (code << 3) | (b[p] - 0x30)
                        p += 1
                        digits += 1
                    c = cython.cast(cython.uchar, code & 0xFF)
                elif c == 0x0A or c == 0x0D:
                    if p < end and b[p] == 0x17 - c:
                        p += 1
                    continue
                elif c == 0x6E:
                    c = 0x0A
                elif c == 0x72:
                    c = 0x0D
                elif c == 0x74:
                    c = 0x09
                elif c == 0x62:
                    c = 0x08
                elif c == 0x66:
                    c = 0x0C
            elif c == 0x0A or c == 0x0D:
                if p < end and b[p] == 0x17 - c:
                    p += 1
                c = 0x0A
            out[size] = c
            size += 1
        return value[:size]

    @cython.cfunc
    @cython.inline
    @cython.exceptval(check=False)
    def numbers(self, count: cython.int) -> cython.bint:
        i: cython.int
        for i in range(count):
            if self.operands[i].kind != NUMBER:
                return False
        return True

    @cython.cfunc
    @cython.exceptval(-1, check=False)
    def apply(self, word: cython.p_const_uchar, size: cython.Py_ssize_t) -> cython.int:
        """Apply the operator to its operands; 0 leaves both to core's scanner and process()."""
        op: cython.int = 0
        i: cython.int
        count: cython.int = self.operand_count
        operands: cython.pointer[Token] = self.operands
        values = cython.declare(cython.double[6])
        product = cython.declare(cython.double[6])
        name: bytes
        selected: object
        saved: tuple
        if size > 3:
            return 0
        for i in range(size):
            op = (op << 8) | word[i]
        if op == OP_Tj:
            if count == 0 or self.font is None or not LITERAL <= operands[0].kind <= HEX:
                return 0
            self.show(self.string(operands))
        elif op == OP_TJ:
            if count != 1 or self.font is None or operands[0].kind != ARRAY:
                return 0
            self.show_array()
        elif op == OP_Td or op == OP_TD:
            if count < 2 or not self.numbers(2):
                return 0
            if op == OP_TD:
                self.leading = -operands[1].number
            self.move_text(operands[0].number, operands[1].number)
        elif op == OP_Tm:
            if count != 6 or not self.numbers(6):
                return 0
            for i in range(6):
                self.tm[i] = operands[i].number
            self.moved()
        elif op == OP_T_STAR:
            self.move_text(0.0, -self.leading)
        elif op == OP_TL:
            if count == 0 or operands[0].kind != NUMBER:
                return 0
            self.leading = operands[0].number
        elif op == OP_Tf:
            if count != 2 or operands[0].kind != NAME or operands[1].kind != NUMBER:
                return 0
            name = PyBytes_FromStringAndSize(
                cython.cast(cython.p_const_char, self.data + operands[0].start),
                operands[0].end - operands[0].start,
            )
            selected = self.fonts.get(name)
            if selected is None:
                selected = self.fonts[name] = self.find_font(name.decode("latin-1"))
            if self.text:
                self.has_previous = True
                self.previous_threshold = self.space_threshold
                self.flush()
            self.set_font(selected)
            self.space_threshold = 0.475 * cython.cast(cython.double, selected.space_width)
            self.font_size = operands[1].number
        elif op == OP_Tz or op == OP_Tc or op == OP_Tw:
            if count == 0 or operands[0].kind != NUMBER:
                return 0
            if op == OP_Tz:
                self.char_scale = operands[0].number / 100
            elif op == OP_Tc:
                self.char_spacing = operands[0].number
            else:
                self.word_spacing = operands[0].number
        elif op == OP_BT:
            set_identity(self.tm)
            self.visible_known = False
            self.flush()
        elif op == OP_ET:
            self.flush()
        elif op == OP_q:
            self.stack.append(
                (
                    matrix_list(self.cm),
                    self.font,
                    self.font_size,
                    self.char_scale,
                    self.char_spacing,
                    self.word_spacing,
                    self.leading,
                )
            )
        elif op == OP_Q:
            if self.stack:
                saved = self.stack.pop()
                load_matrix(saved[0], self.cm)
                self.set_font(saved[1])
                self.font_size = saved[2]
                self.char_scale = saved[3]
                self.char_spacing = saved[4]
                self.word_spacing = saved[5]
                self.leading = saved[6]
            else:
                set_identity(self.cm)
            self.visible_known = False
        elif op == OP_cm:
            if count != 6 or not self.numbers(6):
                return 0
            self.flush()
            for i in range(6):
                values[i] = operands[i].number
            multiply(values, self.cm, product)
            copy_matrix(product, self.cm)
            self.visible_known = False
        else:
            # The other operators of ISO 32000, which say nothing about the text.
            return (
                op == OP_re
                or op == OP_n
                or op == OP_W_STAR
                or op == OP_W
                or op == OP_g
                or op == OP_G
                or op == OP_BDC
                or op == OP_EMC
                or op == OP_BMC
                or op == OP_c
                or op == OP_l
                or op == OP_m
                or op == OP_h
                or op == OP_v
                or op == OP_y
                or op == OP_f
                or op == OP_f_STAR
                or op == OP_F
                or op == OP_S
                or op == OP_s
                or op == OP_B
                or op == OP_B_STAR
                or op == OP_b
                or op == OP_b_STAR
                or op == OP_w
                or op == OP_J
                or op == OP_j
                or op == OP_M
                or op == OP_d
                or op == OP_i
                or op == OP_ri
                or op == OP_gs
                or op == OP_Tr
                or op == OP_Ts
                or op == OP_rg
                or op == OP_RG
                or op == OP_k
                or op == OP_K
                or op == OP_cs
                or op == OP_CS
                or op == OP_sc
                or op == OP_SC
                or op == OP_scn
                or op == OP_SCN
                or op == OP_sh
                or op == OP_MP
                or op == OP_DP
                or op == OP_BX
                or op == OP_EX
                or op == OP_d0
                or op == OP_d1
            )
        return 1

    @cython.cfunc
    @cython.exceptval(-1, check=True)
    def scan_operation(self, p: cython.Py_ssize_t) -> cython.Py_ssize_t:
        """Read and apply the operation at p: where it ends, or -1 to leave it to core."""
        b: cython.p_const_uchar = self.data
        n: cython.Py_ssize_t = self.size
        q: cython.Py_ssize_t
        c: cython.uchar
        token: cython.pointer[Token]
        self.operand_count = 0
        while True:
            while p < n and IS_SPACE[b[p]]:
                p += 1
            if p >= n:
                return -1
            c = b[p]
            if not IS_DELIM[c] and not is_digit(c) and c != 0x2D and c != 0x2E and c != 0x2B:
                q = p + 1
                while q < n and not IS_DELIM[b[q]]:
                    q += 1
                return q if self.apply(b + p, q - p) else -1
            if self.operand_count >= OPERAND_LIMIT:
                return -1
            token = cython.address(self.operands[self.operand_count])
            if c == 0x2F:
                p = self.scan_name(p, token)
            elif c == 0x28:
                p = self.scan_string(p, token)
            elif c == 0x5B:
                token.kind = ARRAY
                p = self.scan_array(p)
            elif c == 0x3C and p + 1 < n and b[p + 1] == 0x3C:
                token.kind = DICTIONARY
                p = self.scan_dictionary(p)
            elif c == 0x3C:
                p = self.scan_string(p, token)
            elif IS_DELIM[c]:
                return -1
            else:
                token.kind = NUMBER
                p = self.scan_number(p, cython.address(token.number))
                if p >= 0 and not IS_DELIM[b[p]]:
                    return -1
            if p < 0:
                return -1
            self.operand_count += 1

    def walk(self, data: bytes, read, apply) -> typing.Optional[int]:
        """Apply the operations of data to the state.

        read(position) reads an operation there with core's scanner and lexer, as (operator,
        operands, end), or None at the end of the data; apply(operator, operands) is
        process(), with the state stored. An operator read as "" stops the walk: the position
        its operands start at is returned, for the caller to go on from.
        """
        position: cython.Py_ssize_t = 0
        end: cython.Py_ssize_t
        self.data = cython.cast(cython.p_const_uchar, PyBytes_AS_STRING(data))
        self.size = len(data)
        self.load()
        while True:
            while position < self.size and IS_SPACE[self.data[position]]:
                position += 1
            if position >= self.size:
                break
            end = self.scan_operation(position)
            if end >= 0:
                position = end
                continue
            operation = read(position)
            if operation is None:
                break
            operator, operands, end = operation
            if not operator:
                self.store()
                return position
            if operator in TEXT_OPERATORS:
                self.store()
                apply(operator, operands)
                self.load()
            position = end
        self.store()
        return None
