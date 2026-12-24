# SPDX-License-Identifier: AGPL-3.0-only

"""Check that a content stream is read to its end, with what its operators mean on the page.

Each case is a page written here, with what must be captured from it.

- Text is visible by the size its glyphs have on the page, which the text matrix and the
  CTM scale, not by the operand of Tf: a font size of 0.05 under a matrix that scales by
  200 is 10 point text and is painted, as is a negative size under a matrix that turns it
  upright. Text under a tenth of a point on the page is the invisible text a scan carries:
  it is captured, unpainted, however its size is reached.

uv run --all-packages python scripts/check_content_streams.py
"""

from __future__ import annotations

import sys

from core_pdf import PdfDocument

FONT = b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica/Encoding/WinAnsiEncoding>>"


def stream(dictionary: bytes, data: bytes) -> bytes:
    return b"<<%b/Length %d>>\nstream\n%b\nendstream" % (dictionary, len(data), data)


def document(
    content: bytes, resources: bytes = b"", objects: dict[int, bytes] | None = None
) -> bytes:
    """A Letter page with content, the font F1, and resources and objects besides."""
    bodies = {
        1: b"<</Type/Catalog/Pages 2 0 R>>",
        2: b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        3: b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R"
        b"/Resources<</Font<</F1 5 0 R>>%b>>>>" % resources,
        4: stream(b"", content),
        5: FONT,
        **(objects or {}),
    }
    data = b"%PDF-1.7\n"
    offsets = {}
    for number, body in sorted(bodies.items()):
        offsets[number] = len(data)
        data += b"%d 0 obj\n%b\nendobj\n" % (number, body)
    size = max(bodies) + 1
    table = b"".join(
        b"%010d 00000 n \n" % offsets[number] if number in offsets else b"0000000000 65535 f \n"
        for number in range(1, size)
    )
    return (
        data
        + b"xref\n0 %d\n0000000000 65535 f \n%b" % (size, table)
        + b"trailer\n<</Root 1 0 R/Size %d>>\nstartxref\n%d\n%%%%EOF\n" % (size, len(data))
    )


def dark_pixels(pdf: PdfDocument) -> int:
    """How many pixels of the first page are not white."""
    raster = pdf.pages[0].render().rasterize(background=(255, 255, 255, 255))
    pixels = bytes(raster.pixels)
    channels = len(pixels) // (raster.width * raster.height)
    return sum(
        1 for at in range(0, len(pixels), channels) if pixels[at : at + 3] != b"\xff\xff\xff"
    )


# Each case: its name, the content, and whether its text is visible and painted.
TEXT_SIZES: tuple[tuple[str, bytes, bool], ...] = (
    ("10 point", b"BT /F1 10 Tf 1 0 0 1 100 700 Tm (Hello) Tj ET", True),
    (
        "0.05 point under a text matrix of 200",
        b"BT /F1 0.05 Tf 200 0 0 200 100 700 Tm (Hello) Tj ET",
        True,
    ),
    (
        "0.05 point under a CTM of 200",
        b"q 200 0 0 200 0 0 cm BT /F1 0.05 Tf 0.5 3.5 Td (Hello) Tj ET Q",
        True,
    ),
    (
        "-10 point under a matrix that turns it",
        b"BT /F1 -10 Tf -1 0 0 -1 100 700 Tm (Hello) Tj ET",
        True,
    ),
    (
        "0.09 point under a text matrix of 100",
        b"BT /F1 0.09 Tf 100 0 0 100 100 700 Tm (Hello) Tj ET",
        True,
    ),
    ("0.05 point", b"BT /F1 0.05 Tf 1 0 0 1 100 700 Tm (Hello) Tj ET", False),
    (
        "10 point under a text matrix of 0.005",
        b"BT /F1 10 Tf 0.005 0 0 0.005 100 700 Tm (Hello) Tj ET",
        False,
    ),
    (
        "10 point under a CTM of 0.005",
        b"q 0.005 0 0 0.005 100 700 cm BT /F1 10 Tf (Hello) Tj ET Q",
        False,
    ),
    ("10 point, render mode 3", b"BT /F1 10 Tf 3 Tr 1 0 0 1 100 700 Tm (Hello) Tj ET", False),
)


def check_text_sizes() -> list[str]:
    failures = []
    for name, content, visible in TEXT_SIZES:
        with PdfDocument(document(content)) as pdf:
            program = pdf.pages[0].get_page_program()
            painted = dark_pixels(pdf) > 0
        runs = [(run.text, run.visible) for run in program.runs]
        glyphs = {glyph.visible for glyph in program.glyphs}
        if runs != [("Hello", visible)] or glyphs != {visible} or painted != visible:
            failures.append(
                f"text of {name}: runs {runs}, glyphs visible {sorted(glyphs)}, "
                f"painted {painted}; wanted visible {visible}"
            )
    return failures


def main() -> int:
    failures = check_text_sizes()
    for failure in failures:
        print(failure)
    print(f"content streams: {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
