from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from core_pdf.impl.adobe_fonts.type1 import program
from core_pdf.impl.adobe_fonts.type1.program import binary_entries, eexec_ciphertext
from core_pdf.impl.base.diagnostics import MALFORMED, report, report_unreported, reported
from core_pdf.impl.base.types import Rectangle
from core_pdf.impl.fonts.outline_pens import (
    BoundsSink,
    Operation,
    Recording,
    Type1Outline,
    draw_decomposed,
)
from core_pdf.impl.fonts.program_base import GlyphNaming, GlyphProgram
from core_pdf.impl.fonts.program_truetype import recording_to_contours
from core_pdf.impl.fonts.raster_kernel import Contours, Point, transform_contours
lazy from core_pdf_cythonized._type1 import decrypt_type1, type1_glyph_bounds, type1_glyph_contours

LEN_IV_RE = re.compile(rb"/lenIV\s+(-?\d+)\s+def\b")
FONT_MATRIX_RE = re.compile(
    rb"/FontMatrix\s*\[\s*([-+.\dEe]+)\s+([-+.\dEe]+)\s+"
    rb"([-+.\dEe]+)\s+([-+.\dEe]+)\s+([-+.\dEe]+)\s+([-+.\dEe]+)\s*\]"
)
SUBR_RE = re.compile(rb"\bdup\s+(\d+)\s+(\d+)\s+(?:RD|-\|)[ \t\r\n]")
CHARSTRING_RE = re.compile(rb"/([^\s/]+)\s+(\d+)\s+(?:RD|-\|)[ \t\r\n]")
MAX_SUBROUTINES = 4096


# The glyphs one seac draws: its base and its accent.
SEAC_COMPONENTS = 2


def type1_charstring_data(encrypted: bytes, len_iv: int) -> bytes:
    if len_iv == -1:
        return encrypted
    return decrypt_type1(encrypted, 4330)[len_iv:]


def eexec_payload(data: bytes, length1: int | None) -> bytes:
    decrypted = decrypt_type1(eexec_ciphertext(data, length1, tolerant=True), 55665)
    if len(decrypted) < 4:
        raise ValueError("truncated Type 1 eexec section")
    return decrypted[4:]


class Type1FontProgram(GlyphProgram):
    __slots__ = (
        "builtin_encoding",
        "charstring_data",
        "font_matrix",
        "glyph_names",
        "glyph_name_to_id",
        "subr_data",
    )

    def __init__(self, data: bytes, *, length1: int | None = None) -> None:
        private = eexec_payload(data, length1)
        len_iv_match = LEN_IV_RE.search(private)
        len_iv = int(len_iv_match.group(1)) if len_iv_match is not None else 4
        if len_iv < -1 or len_iv > 32:
            raise ValueError("invalid Type 1 lenIV")

        subr_data = {
            int(index): payload
            for index, payload in binary_entries(private, SUBR_RE, skip_truncated=True)
        }
        subr_count = max(subr_data, default=-1) + 1
        if subr_count > MAX_SUBROUTINES:
            raise ValueError("Type 1 subroutine index exceeds decoder limit")
        # A subroutine the font does not define returns at once.
        decrypted_subrs = [b"\x0b"] * subr_count
        for index, encrypted in subr_data.items():
            decrypted_subrs[index] = type1_charstring_data(encrypted, len_iv)
        self.subr_data = tuple(decrypted_subrs)

        self.charstring_data = {
            name.decode("latin-1"): type1_charstring_data(payload, len_iv)
            for name, payload in binary_entries(private, CHARSTRING_RE, skip_truncated=True)
        }
        if not self.charstring_data:
            raise ValueError("Type 1 CharStrings are missing")
        self.glyph_names = tuple(self.charstring_data)
        self.glyph_name_to_id = {name: gid for gid, name in enumerate(self.glyph_names)}

        matrix_match = FONT_MATRIX_RE.search(data)
        self.font_matrix = (
            tuple(float(value) for value in matrix_match.groups())
            if matrix_match is not None
            else (0.001, 0.0, 0.0, 0.001, 0.0, 0.0)
        )
        self.builtin_encoding = parse_type1_font_program_encoding(data)

    def font_builtin_encoding(self) -> tuple[dict[int, str], bool]:
        encoding = self.builtin_encoding
        return encoding, bool(encoding)

    def glyph_id_for_name(self, glyph_name: str) -> int | None:
        glyph_id = self.glyph_name_to_id.get(glyph_name)
        if glyph_id is not None:
            return glyph_id
        return self.glyph_name_to_id.get(".notdef")

    def has_glyph_id(self, glyph_id: int) -> bool:
        return 0 <= glyph_id < len(self.glyph_names)

    def glyph_id_for_code(self, code: int, naming: GlyphNaming) -> int | None:
        return self.glyph_id_for_name(naming.glyph_name(code))

    def glyph_bbox_for_gid(self, glyph_id: int) -> Rectangle | None:
        try:
            if not self.has_glyph_id(glyph_id):
                return None
            glyph_name = self.glyph_names[glyph_id]
            if glyph_name not in self.charstring_data:
                glyph_name = ".notdef"
            if glyph_name not in self.charstring_data:
                return None
            a, b, c, d, e, f = self.font_matrix
            normalizing = (a * 1000.0, b * 1000.0, c * 1000.0, d * 1000.0, e * 1000.0, f * 1000.0)
            compiled = type1_glyph_bounds(
                self.charstring_data[glyph_name], self.subr_data, normalizing
            )
            if compiled is not None:
                return compiled or None
            sink = BoundsSink()
            self.draw(glyph_name, normalizing, sink)
            bounds = sink.bounds
            if bounds is None:
                return None
            x_min, y_min, x_max, y_max = bounds
            return (float(x_min), float(y_min), float(x_max), float(y_max))
        except Exception:
            return None

    def normalized_glyph_contours(self, glyph_id: int) -> Contours:
        if not self.has_glyph_id(glyph_id):
            return ()
        return self.glyph_contours(self.glyph_names[glyph_id])

    def record(self, glyph_name: str) -> Recording:
        return Type1Outline(self.subr_data).record(self.charstring_data[glyph_name])

    def draw(
        self, glyph_name: str, transform: Sequence[float] | None, emit: Callable[[Operation], None]
    ) -> None:
        """Draw a glyph through ``transform`` into ``emit``, the base and the accent of a
        ``seac`` in place (Adobe Type 1 Font Format, seac: the two glyphs StandardEncoding
        has at bchar and achar, the accent moved by adx - asb + the composite's side
        bearing and by ady). A component's own ``seac`` is not followed, as FreeType
        refuses one: glyphs that each name the next twice would run 2^depth charstrings.
        Only the glyph's first ``seac`` is drawn, as it ends a glyph for FreeType: a
        charstring of thousands, each of two long glyphs, would be drawn in full. So a
        glyph is at most three charstrings, each within its own operator limit.
        """
        top = True

        def record(name: str) -> Recording:
            nonlocal top
            recording = self.record(name)
            if top:
                top = False
                components = [
                    index
                    for index, operation in enumerate(recording)
                    if operation[0] == "addComponent"
                ]
                if len(components) > SEAC_COMPONENTS:
                    report(MALFORMED, "glyph", "a glyph has a second seac, which was not drawn")
                    first = components[SEAC_COMPONENTS]
                    recording = recording[:first] + [
                        operation
                        for operation in recording[first:]
                        if operation[0] != "addComponent"
                    ]
                return recording
            own = [operation for operation in recording if operation[0] != "addComponent"]
            if len(own) != len(recording):
                report(MALFORMED, "glyph", "a seac glyph names a seac glyph, which was not drawn")
            return own

        draw_decomposed(record, glyph_name, transform, emit, self.charstring_data.__contains__)

    def glyph_contours(self, glyph_name: str) -> tuple[tuple[Point, ...], ...]:
        if glyph_name not in self.charstring_data:
            glyph_name = ".notdef"
        if glyph_name not in self.charstring_data:
            return ()
        before = reported()
        try:
            compiled = type1_glyph_contours(
                self.charstring_data[glyph_name], self.subr_data, self.font_matrix
            )
            if compiled is not None:
                return compiled
            # The kernel declines a seac glyph: its base and accent are drawn here.
            recording: Recording = []
            self.draw(glyph_name, None, recording.append)
            contours = recording_to_contours(recording)
            return transform_contours(contours, self.font_matrix)
        except Exception:
            report_unreported(
                before, MALFORMED, "glyph", "a glyph's outline could not be read and was not drawn"
            )
            return ()


def parse_type1_font_program_encoding(font_program: bytes | memoryview) -> dict[int, str]:
    return program.parse_type1_font_program_encoding(font_program, skip_out_of_range=True)
