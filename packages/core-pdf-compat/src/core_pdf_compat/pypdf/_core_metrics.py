# The widths follow pypdf._codecs.core_font_metrics, Copyright (c) 2006, Mathieu Fenniak, under
# its BSD-style license, which pypdf built from Adobe's core font metrics.
"""The core font widths pypdf's text extraction uses for a simple font without /Widths."""

from __future__ import annotations

from functools import cache

from core_pdf.impl.adobe_fonts.afm.core14 import FONT_DATA
from core_pdf.impl.adobe_fonts.afm.core14 import ZAPF_DINGBATS_WIDTHS as WIDTHS_BY_DINGBAT
from core_pdf.impl.adobe_fonts.agl.zapf_dingbats import ZAPF_DINGBATS_GLYPHS

# pypdf's font name, the Adobe core font whose widths it has, and the width it gives the
# Euro sign, which the Adobe metrics leave out.
CORE_FONT_SOURCES: dict[str, tuple[str, int]] = {
    "Courier": ("Courier", 600),
    "Courier-Bold": ("Courier", 600),
    "Courier-BoldOblique": ("Courier", 600),
    "Courier-Oblique": ("Courier", 600),
    "CourierNew": ("Courier", 600),
    "CourierNew,Bold": ("Courier", 600),
    "CourierNew,BoldItalic": ("Courier", 600),
    "CourierNew,Italic": ("Courier", 600),
    "Helvetica": ("Helvetica", 556),
    "Helvetica-Bold": ("Helvetica-Bold", 556),
    "Helvetica-BoldOblique": ("Helvetica-Bold", 556),
    "Helvetica-Oblique": ("Helvetica", 556),
    "Arial": ("Helvetica", 556),
    "Arial,Bold": ("Helvetica-Bold", 556),
    "Arial,BoldItalic": ("Helvetica-Bold", 556),
    "Arial,Italic": ("Helvetica", 556),
    "Symbol": ("Symbol", 750),
    "Times-Bold": ("Times-Bold", 500),
    "Times-BoldItalic": ("Times-BoldItalic", 500),
    "Times-Italic": ("Times-Italic", 500),
    "Times-Roman": ("Times-Roman", 500),
    "TimesNewRoman": ("Times-Roman", 500),
    "TimesNewRoman,Bold": ("Times-Bold", 500),
    "TimesNewRoman,BoldItalic": ("Times-BoldItalic", 500),
    "TimesNewRoman,Italic": ("Times-Italic", 500),
}

# pypdf keys ZapfDingbats by characters of its own: glyph aN by chr(N).
ZAPF_DINGBATS_WIDTHS: dict[str, int] = {
    chr(int(name[1:])): WIDTHS_BY_DINGBAT[dingbat] for name, dingbat in ZAPF_DINGBATS_GLYPHS.items()
}


@cache
def core_font_widths(name: str) -> dict[str, int] | None:
    """pypdf's widths, by character, of the core font of that name, or None."""
    if name == "ZapfDingbats":
        return ZAPF_DINGBATS_WIDTHS
    source = CORE_FONT_SOURCES.get(name)
    if source is None:
        return None
    base, euro = source
    widths = {str(key): int(value) for key, value in FONT_DATA[base]["widths"].items()}
    widths["\u20ac"] = euro
    return widths
