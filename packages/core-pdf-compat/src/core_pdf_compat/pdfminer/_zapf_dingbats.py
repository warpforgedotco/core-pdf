"""pdfminer's ZapfDingbats widths, as its own metrics table keys them.

pdfminer keys the glyphs a1, a2, ... by chr(1), chr(2), ... rather than by the dingbats they
are, so a character's text rarely finds its width, and it is drawn with none; core-pdf's table
keys them by the dingbats.
"""

from core_pdf.impl.adobe_fonts.afm.core14 import ZAPF_DINGBATS_WIDTHS as WIDTHS_BY_DINGBAT
from core_pdf.impl.adobe_fonts.agl.zapf_dingbats import ZAPF_DINGBATS_GLYPHS

# The code point of the key pdfminer looks a character's text up by, and the width: glyph aN's
# key is N.
ZAPF_DINGBATS_WIDTHS: dict[int, int] = {
    int(name[1:]): WIDTHS_BY_DINGBAT[dingbat] for name, dingbat in ZAPF_DINGBATS_GLYPHS.items()
}
