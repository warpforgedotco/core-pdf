# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from core_pdf.impl.base.diagnostics import UNREADABLE, report, report_error
from core_pdf.impl.base.exceptions import PdfParseError
from core_pdf.impl.base.types import PdfString
from core_pdf.impl.base.values import recover_pdf_name
from core_pdf.impl.fonts.cmap import CMapDecoder, resolve_cmap_decoder, resolve_cmap_resource
from core_pdf.impl.fonts.helpers import (
    build_decode_table,
    build_simple_encoding_glyph_names,
    glyph_name_to_unicode,
    recover_differences,
    recover_strip_subset_tag,
    unicode_for_glyph_name,
)
from core_pdf.impl.fonts.program import recover_descriptor, recover_font_file
from core_pdf.impl.fonts.program_base import GlyphProgram
from core_pdf.impl.fonts.widths import recover_descendant
from core_pdf.impl.spec.exceptions import reading_input
from core_pdf.impl.spec.s_07_syntax.stream import PdfStream
from core_pdf.impl.spec.s_09_fonts.descriptor_flags import (
    NO_DESCRIPTOR_STYLE,
    FontDescriptorStyle,
    descriptor_symbolic,
    standard_symbolic_font,
    truetype_uses_symbolic_cmap,
)
from core_pdf.impl.spec.s_09_fonts.helpers import BASE_ENCODING_GLYPH_NAMES
from core_pdf.impl.spec.standards import SemanticContext
lazy from core_pdf.impl.adobe_fonts.afm.core14 import BUILTIN_ENCODINGS
lazy from core_pdf.impl.fonts.program_type1 import parse_type1_font_program_encoding

TEX_MATH_GLYPH_OVERRIDES: dict[str, dict[str, str]] = {
    "TeX_Times_Math_Italic": {"C14": "δ"},
    "TeX_Times_Math_Symbol": {"C14": "°"},
}


COMPUTER_MODERN_MATH_PREFIXES = ("CMEX", "CMMI", "CMMIB", "CMSY")


LIGATURE_GLYPH_TEXT = {
    "ff": "ff",
    "fi": "fi",
    "fl": "fl",
    "ffi": "ffi",
    "ffl": "ffl",
    "f_f": "ff",
    "f_i": "fi",
    "f_l": "fl",
    "f_f_i": "ffi",
    "f_f_l": "ffl",
}


def normalized_base_font_name(base_font_name: str | None) -> str | None:
    if base_font_name is None:
        return None
    return recover_strip_subset_tag(base_font_name)


# TeX's T1 (Cork) encoding from code 13, where it is neither ASCII nor Latin-1. The compound
# word mark, 23, and the per mille part, 24, have no text of their own.
T1_CODE_NAMES: dict[int, str] = {
    **{
        13 + index: f"uni{ord(character):04X}"
        for index, character in enumerate(
            "\u201a\u2039\u203a\u201c\u201d\u201e\u00ab\u00bb\u2013\u2014"
        )
    },
    25: "dotlessi",
    26: "uni0237",
    27: "ff",
    28: "fi",
    29: "fl",
    30: "ffi",
    31: "ffl",
    127: "hyphen",
    **{
        128 + index: f"uni{ord(character):04X}"
        for index, character in enumerate(
            "ĂĄĆČĎĚĘĞĹĽŁŃŇŊŐŔŘŚŠŞŤŢŰŮŸŹŽŻĲİđ§ăąćčďěęğĺľłńňŋőŕřśšşťţűůÿźžżĳ¡¿£"
        )
    },
    215: "OE",
    223: "uni00530053",
    247: "oe",
    255: "germandbls",
}


def is_t1_encoded(codes: Collection[int]) -> bool:
    """Whether a TeX font's codes can only be T1's. The 7-bit encodings have no accented
    letters, Latin-1 has nothing from 16 to 31, and LY1, which has both, has its ligatures
    below 13, where T1 has accents a text does not use on their own."""
    return (
        any(code >= 192 for code in codes)
        and any(16 <= code < 32 for code in codes)
        and not any(code < 13 for code in codes)
    )


def is_ts1_bullet(codes: Collection[int]) -> bool:
    """Whether 136 is the bullet of TS1, the symbols LaTeX sets beside T1: its font has no
    letters, where one with T1's 136, Lacute, has others."""
    return 136 in codes and not any(
        65 <= code <= 90 or 97 <= code <= 122 or code >= 192 for code in codes
    )


def type3_text_names(differences: dict[int, str]) -> dict[int, str]:
    """A Type 3 font's differences with the names that stand for a character code replaced by
    a name of that character, for its text only: CharProcs is keyed by the real names.

    dvips, pdfTeX and others name a bitmap font's glyphs by their codes, a65 for A. The names
    a1 to a206 are also ITC Zapf Dingbats', but a Type 3 font is not that font. The codes are
    T1's where they show it, else Latin-1's, where others say nothing about their text."""
    numbers = {
        code: int(name[1:])
        for code, name in differences.items()
        if name[:1] == "a" and len(name) <= 4 and name[1:].isascii() and name[1:].isdecimal()
    }
    if not numbers:
        return differences
    if is_t1_encoded(numbers.values()):
        tex = T1_CODE_NAMES
    elif is_ts1_bullet(numbers.values()):
        tex = {136: "bullet"}
    else:
        tex = {}
    names = dict(differences)
    for code, number in numbers.items():
        printable = 32 <= number < 127 or 160 <= number < 256
        names[code] = tex.get(number) or (f"uni{number:04X}" if printable else ".notdef")
    return names


def build_glyph_decode_table(
    base_font_name: str | None, differences: dict[int, str]
) -> tuple[tuple[str, ...], bool] | None:
    normalized = normalized_base_font_name(base_font_name)
    if normalized is None:
        return None
    overrides = TEX_MATH_GLYPH_OVERRIDES.get(normalized, {})
    is_computer_modern_math = normalized.startswith(COMPUTER_MODERN_MATH_PREFIXES)
    if not overrides and not is_computer_modern_math and not differences:
        return None
    table: list[str | None] = [None] * 256
    has_mapping = False
    for code, glyph_name in differences.items():
        mapped = overrides.get(glyph_name)
        if mapped is None:
            mapped = LIGATURE_GLYPH_TEXT.get(glyph_name)
        if mapped is None:
            mapped = glyph_name_to_unicode(glyph_name)
            if mapped == glyph_name:
                mapped = None
        if mapped is not None and 0 <= code <= 255:
            table[code] = mapped
            has_mapping = True
    if not has_mapping:
        return None
    return tuple(ch or "" for ch in table), bool(overrides or is_computer_modern_math)


def cid_system_info_string(value: object) -> str | None:
    if isinstance(value, PdfString):
        return value.data.decode("latin-1")
    return recover_pdf_name(value)


def cid_system_info(font: dict[str, Any]) -> tuple[str | None, str | None]:
    descendant = recover_descendant(font)
    system_info = descendant.get("CIDSystemInfo") if descendant else None
    if not isinstance(system_info, dict):
        system_info = font.get("CIDSystemInfo")
    if not isinstance(system_info, dict):
        return None, None
    registry = cid_system_info_string(system_info.get("Registry"))
    ordering = cid_system_info_string(system_info.get("Ordering"))
    return registry, ordering


def named_cmap(base_encoding: str | None) -> CMapDecoder | None:
    if base_encoding is None:
        return None
    return resolve_cmap_decoder(base_encoding)


def builtin_font_encoding(
    font: dict[str, Any], program: GlyphProgram
) -> tuple[dict[int, str], bool]:
    builtin = program.font_builtin_encoding()
    if builtin is not None:
        return builtin
    font_file = recover_font_file(recover_descriptor(font.get("FontDescriptor")), "FontFile")
    if font_file is not None:
        try:
            with reading_input("Type 1 font encoding"):
                encoding = parse_type1_font_program_encoding(font_file.data)
                return encoding, bool(encoding)
        except PdfParseError:
            return {}, False
    return {}, False


FONT_FILE_KEYS = ("FontFile", "FontFile2", "FontFile3")


def font_is_embedded(font: dict[str, Any]) -> bool:
    descriptor = recover_descriptor(font.get("FontDescriptor"))
    return any(recover_font_file(descriptor, key) is not None for key in FONT_FILE_KEYS)


def encoding_entry(font: dict[str, Any]) -> object:
    """The font's Encoding as truetype_uses_symbolic_cmap takes it: None when absent, the
    name when a name, else the dictionary or stream."""
    value = font.get("Encoding")
    if value is None:
        return None
    name = recover_pdf_name(value)
    return name if name is not None else value


def parse_encoding(
    font: dict[str, Any],
    program: GlyphProgram,
    *,
    base_font_name: str | None = None,
    style: FontDescriptorStyle = NO_DESCRIPTOR_STYLE,
) -> tuple[CMapDecoder | None, str | None, dict[int, str], dict[int, str], bool]:
    cmap = None
    base_encoding = None
    base_encoding_explicit = False
    differences: dict[int, str] = {}
    subtype = recover_pdf_name(font.get("Subtype"))
    encoding_obj = font.get("Encoding")
    match encoding_obj:
        case PdfStream():
            try:
                with reading_input("embedded CMap"):
                    cmap = CMapDecoder(encoding_obj.data, usecmap_resolver=resolve_cmap_resource)
            except PdfParseError as error:
                report_error("encoding", error)
                cmap = None
        case dict():
            base_encoding = recover_pdf_name(encoding_obj.get("BaseEncoding"))
            if base_encoding is None:
                base_encoding = implicit_base_encoding(subtype, style)
            else:
                base_encoding_explicit = True
            differences_obj = encoding_obj.get("Differences")
            if differences_obj is not None and not isinstance(differences_obj, (list, tuple)):
                differences_obj = None
            differences = recover_differences(
                list(differences_obj) if isinstance(differences_obj, tuple) else differences_obj,
                recover_pdf_name,
            )
        case _:
            base_encoding = recover_pdf_name(encoding_obj)
            base_encoding_explicit = base_encoding is not None
            cmap = named_cmap(base_encoding)
            if cmap is None and base_encoding is not None and subtype == "Type0":
                report(UNREADABLE, "encoding", "a composite font names a CMap that is not known")
    if base_encoding is None and subtype == "Type3":
        base_encoding = "StandardEncoding"
    builtin: dict[int, str] = {}
    builtin_authoritative = False
    if subtype in ("Type1", "MMType1") and not base_encoding_explicit:
        builtin, builtin_authoritative = builtin_font_encoding(font, program)
    if (
        not builtin
        and not base_encoding_explicit
        and subtype in ("Type1", "MMType1", "TrueType")
        and not font_is_embedded(font)
    ):
        symbolic_font = standard_symbolic_font(base_font_name)
        if symbolic_font is not None:
            builtin, builtin_authoritative = dict(BUILTIN_ENCODINGS[symbolic_font]), True
    if base_encoding is None and subtype in ("Type1", "MMType1"):
        base_encoding = "StandardEncoding"
    return cmap, base_encoding, differences, builtin, builtin_authoritative


def implicit_base_encoding(subtype: str | None, style: FontDescriptorStyle) -> str:
    """The base encoding of an encoding dictionary without BaseEncoding, before a built-in
    encoding replaces it. For a TrueType font, 9.6.5.4 fills a nonsymbolic font's table from
    StandardEncoding; a symbolic one ignores the dictionary in choosing glyphs, and one without
    flags is unspecified, so both keep WinAnsiEncoding, the encoding such fonts are written
    in, for their text."""
    if subtype == "TrueType" and descriptor_symbolic(style) is not False:
        return "WinAnsiEncoding"
    return "StandardEncoding"


class FontEncoding:
    __slots__ = (
        "is_cid_font",
        "cmap",
        "base_encoding",
        "differences",
        "encoding_differences",
        "simple_encoding_glyph_names",
        "encoding_decode_table",
        "glyph_decode_table",
        "glyph_decode_table_authoritative",
        "cid_registry",
        "cid_ordering",
        "truetype_symbolic",
    )

    is_cid_font: bool
    cmap: CMapDecoder | None
    base_encoding: str | None
    differences: dict[int, str]
    encoding_differences: dict[int, str]
    simple_encoding_glyph_names: tuple[str, ...]
    encoding_decode_table: tuple[str, ...]
    glyph_decode_table: tuple[str, ...] | None
    glyph_decode_table_authoritative: bool
    cid_registry: str | None
    cid_ordering: str | None
    # Whether a simple TrueType font's codes select glyphs directly through its (3,0) or (1,0)
    # cmap subtable, not through glyph names (ISO 32000-2 9.6.5.4).
    truetype_symbolic: bool

    def __init__(
        self,
        font: dict[str, Any],
        program: GlyphProgram,
        *,
        is_cid_font: bool,
        is_type3: bool,
        base_font_name: str | None,
        semantic_context: SemanticContext | None,
        style: FontDescriptorStyle = NO_DESCRIPTOR_STYLE,
    ) -> None:
        (cmap, base_encoding, differences, builtin_encoding, builtin_encoding_authoritative) = (
            parse_encoding(font, program, base_font_name=base_font_name, style=style)
        )
        simple_encoding_glyph_names = build_simple_encoding_glyph_names(
            base_encoding if base_encoding in BASE_ENCODING_GLYPH_NAMES else "StandardEncoding",
            builtin_encoding,
            differences,
            authoritative_builtin=builtin_encoding_authoritative,
            context=semantic_context,
        )
        text_names = type3_text_names(differences) if is_type3 else differences
        if builtin_encoding_authoritative:
            encoding_decode_table = tuple(
                unicode_for_glyph_name(name) or "" for name in simple_encoding_glyph_names
            )
        else:
            key = base_encoding or ("Type3" if is_type3 else "")
            encoding_decode_table = build_decode_table(key, text_names, context=semantic_context)
        self.is_cid_font = is_cid_font
        self.truetype_symbolic = (
            not is_cid_font
            and recover_pdf_name(font.get("Subtype")) == "TrueType"
            and truetype_uses_symbolic_cmap(encoding_entry(font), descriptor_symbolic(style))
        )
        self.cmap = cmap
        self.cid_registry, self.cid_ordering = cid_system_info(font)
        self.base_encoding = base_encoding
        self.differences = differences
        self.encoding_differences = (
            {**builtin_encoding, **differences} if builtin_encoding else differences
        )
        self.simple_encoding_glyph_names = simple_encoding_glyph_names
        self.encoding_decode_table = encoding_decode_table
        glyph_decode = build_glyph_decode_table(base_font_name, text_names)
        if glyph_decode is None:
            self.glyph_decode_table = None
            self.glyph_decode_table_authoritative = False
        else:
            self.glyph_decode_table, self.glyph_decode_table_authoritative = glyph_decode

    def glyph_name(self, code: int) -> str:
        if 0 <= code < 256:
            return self.simple_encoding_glyph_names[code]
        return ".notdef"
