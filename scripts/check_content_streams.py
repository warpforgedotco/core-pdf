# SPDX-License-Identifier: AGPL-3.0-only

"""Check that a content stream is read to its end, with what its operators mean on the page.

Each case is a page written here, with what must be captured from it.

- Text is visible by the size its glyphs have on the page, which the text matrix and the
  CTM scale, not by the operand of Tf: a font size of 0.05 under a matrix that scales by
  200 is 10 point text and is painted, as is a negative size under a matrix that turns it
  upright. Text under a tenth of a point on the page is the invisible text a scan carries:
  it is captured, unpainted, however its size is reached.
- An operator has all its operands, up to the 33 that scn takes for a pattern over a
  DeviceN space of 32 colorants (ISO 32000-2 Annex C): a DeviceN colour of 17 to 32 tints is
  the colour its tint transform gives. Past 33 the operands written last are kept, which
  are the operator's own when stray ones come before them, and a diagnostic says some
  were left out.
- Marked content belongs to the stream that opens it. A sequence still open where its
  stream ends is closed there, as if EMC had been written: the text of an ActualText span
  left open is given, as its replacement text, rather than lost with the span. An EMC with
  no sequence open in its own stream closes nothing, so a form cannot close a sequence of
  the page that draws it, nor leave one of its own open over what follows.
- Forms that draw forms are read 100 deep, as far as any reader follows them (poppler
  stops there without a word, and MuPDF gives up the page before); the forms past that
  are left out with a diagnostic, and what the forms above them draw is kept.
- An inline image's data ends where the image says (ISO 32000-2 8.9.7): after the bytes
  its L or Length counts, whatever they hold, or at the end-of-data marker of an
  ASCII85Decode or ASCIIHexDecode filter, which EI may follow at once, as the data may
  follow ID. An image whose data cannot be found is left out, and what follows it is read.

uv run --all-packages python scripts/check_content_streams.py
"""

from __future__ import annotations

import sys
import zlib

from core_pdf import PdfDocument
from core_pdf.impl.capture.recovery import iter_content_operations
from core_pdf.impl.recovery.lexer import PdfLexer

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


def device_n(colorants: int) -> bytes:
    """A page filling a square in a DeviceN space of that many colorants, whose tint
    transform, object 8, gives blue for every colour."""
    names = b" ".join(b"/S%d" % index for index in range(colorants))
    function = stream(
        b"/FunctionType 4/Domain[%b]/Range[0 1 0 1 0 1]" % (b"0 1 " * colorants),
        b"{ %b 0 0 1 }" % (b"pop " * colorants),
    )
    tints = b" ".join([b"1 0 0", *[b"0.5"] * (colorants - 3)])
    return document(
        b"/CS1 cs " + tints + b" scn 0 0 100 100 re f",
        b"/ColorSpace<</CS1[/DeviceN[%b]/DeviceRGB 8 0 R]>>" % names,
        {8: function},
    )


def numbers(count: int) -> bytes:
    return b" ".join(b"%d" % number for number in range(1, count + 1))


def check_operands() -> list[str]:
    failures = []
    for colorants in (16, 17, 24, 32):
        with PdfDocument(device_n(colorants)) as pdf:
            fills = [drawing.fill for drawing in pdf.pages[0].get_page_program().drawings]
            notes = [(note.kind, note.context) for note in pdf.diagnostics]
        if fills != [(0.0, 0.0, 1.0)] or notes:
            failures.append(f"DeviceN of {colorants} colorants: fill {fills}, diagnostics {notes}")
    # Stray numbers before a string and its Tj: the string is shown, and past the
    # capacity a diagnostic of kind limit says operands were left out.
    for count, limited in ((18, False), (32, False), (33, True), (200, True)):
        content = b"BT /F1 10 Tf 100 700 Td %b (shown) Tj ET" % numbers(count)
        with PdfDocument(document(content)) as pdf:
            text = pdf.extract().pages[0].text
            notes = [(note.kind, note.context) for note in pdf.diagnostics]
        wanted = [("limit", "content-stream")] if limited else []
        if text != "shown" or notes != wanted:
            failures.append(f"{count} numbers before a Tj: text {text!r}, diagnostics {notes}")
    # The operands as they are read: all 33 of an operator, and the last 33 of more,
    # whether the scanner pushes them or the lexer it hands a token to (a dictionary
    # here, with an entry the scanner does not read).
    for name, data, wanted in (
        ("33 operands", numbers(32) + b" /P scn", (*range(1, 33), "P")),
        ("40 operands", numbers(39) + b" /P scn", (*range(8, 40), "P")),
        (
            "40 operands and a dictionary",
            numbers(39) + b" <</A 1 0 R>> BDC",
            (*range(8, 40), "dictionary"),
        ),
    ):
        operations = list(iter_content_operations(PdfLexer(data)))
        got = tuple(
            "dictionary" if isinstance(operand, dict) else operand
            for operand in (operations[0][1] if operations else ())
        )
        if len(operations) != 1 or got != wanted:
            failures.append(f"{name}: read as {operations}")
    return failures


SPAN = b"/Span <</ActualText (fi)>> BDC (f) Tj (i) Tj"
FORM = b"/Type/XObject/Subtype/Form/BBox[0 0 612 792]/Resources<</Font<</F1 5 0 R>>>>"
DRAW_FORM = b"/XObject<</X1 6 0 R>>"
AFTER_FORM = b"/X1 Do BT /F1 10 Tf 100 600 Td (after) Tj ET"
IN_SEQUENCE = (
    b"/P <</MCID 5>> BDC BT /F1 10 Tf 100 700 Td (before) Tj ET /X1 Do "
    b"BT /F1 10 Tf 100 600 Td (after) Tj ET EMC"
)

# Each case: its name, the page's content and the content of the form X1 it draws (or
# None), the same two written as they should be, each run's text with its MCID, and the
# diagnostics. The text extracted is that of the page as it should be.
MARKED: tuple[
    tuple[
        str,
        tuple[bytes, bytes | None],
        tuple[bytes, bytes | None],
        list[tuple[str, int | None]],
        list[tuple[str, str]],
    ],
    ...,
] = (
    (
        "a span left open on the page",
        (b"BT /F1 10 Tf 100 700 Td (intro ) Tj " + SPAN + b" ET", None),
        (b"BT /F1 10 Tf 100 700 Td (intro ) Tj " + SPAN + b" EMC ET", None),
        [("intro ", None), ("fi", None)],
        [],
    ),
    (
        "a span left open over the text object after it",
        (
            b"BT /F1 10 Tf 100 700 Td (intro ) Tj " + SPAN + b" (rst line) Tj ET "
            b"BT /F1 10 Tf 100 680 Td (second line) Tj ET",
            None,
        ),
        (
            b"BT /F1 10 Tf 100 700 Td (intro ) Tj " + SPAN + b" (rst line) Tj ET "
            b"BT /F1 10 Tf 100 680 Td (second line) Tj ET EMC",
            None,
        ),
        [("intro ", None), ("fi", None)],
        [],
    ),
    (
        "a span left open in a form",
        (AFTER_FORM, b"BT /F1 10 Tf 100 700 Td (in form ) Tj " + SPAN + b" ET"),
        (AFTER_FORM, b"BT /F1 10 Tf 100 700 Td (in form ) Tj " + SPAN + b" EMC ET"),
        [("in form ", None), ("fi", None), ("after", None)],
        [],
    ),
    (
        "a sequence left open in a form",
        (AFTER_FORM, b"/P <</MCID 3>> BDC BT /F1 10 Tf 100 700 Td (in form) Tj ET"),
        (AFTER_FORM, b"/P <</MCID 3>> BDC BT /F1 10 Tf 100 700 Td (in form) Tj ET EMC"),
        [("in form", 3), ("after", None)],
        [],
    ),
    (
        "an EMC in a form, inside a sequence of the page",
        (IN_SEQUENCE, b"EMC BT /F1 10 Tf 100 650 Td (in form) Tj ET"),
        (IN_SEQUENCE, b"BT /F1 10 Tf 100 650 Td (in form) Tj ET"),
        [("before", 5), ("in form", 5), ("after", 5)],
        [("malformed", "marked-content")],
    ),
)


def marked_page(
    content: bytes, form: bytes | None
) -> tuple[str, list[tuple[str, object]], list[tuple[str, str]]]:
    """The page's text, each run's text with its MCID, and the diagnostics."""
    objects = {6: stream(FORM, form)} if form is not None else None
    with PdfDocument(document(content, DRAW_FORM, objects)) as pdf:
        program = pdf.pages[0].get_page_program()
        notes: list[tuple[str, str]] = [(note.kind, note.context) for note in pdf.diagnostics]
        text = pdf.extract().pages[0].text
    return text, [(run.text, dict(run.provenance).get("mcid")) for run in program.runs], notes


def check_marked_content() -> list[str]:
    failures = []
    for name, written, meant, runs, notes in MARKED:
        got = marked_page(*written)
        text = marked_page(*meant)[0]
        if got != (text, runs, notes):
            failures.append(
                f"{name}: text {got[0]!r} for {text!r}, runs {got[1]}, diagnostics {got[2]}"
            )
    return failures


def nested_forms(count: int) -> bytes:
    """A page drawing a form that draws a form, count deep, each showing its depth before
    it draws the next and "end" and its depth after."""
    objects = {}
    for depth in range(1, count + 1):
        inner = b"/XObject<</X1 %d 0 R>>" % (6 + depth) if depth < count else b""
        objects[5 + depth] = stream(
            b"/Type/XObject/Subtype/Form/BBox[0 0 612 792]/Resources<</Font<</F1 5 0 R>>%b>>"
            % inner,
            b"BT /F1 4 Tf %d %d Td (%d) Tj ET%b BT /F1 4 Tf %d %d Td (end%d) Tj ET"
            % (
                20 + 40 * (depth // 60),
                780 - 6 * (depth % 60),
                depth,
                b" /X1 Do" if depth < count else b"",
                320 + 40 * (depth // 60),
                780 - 6 * (depth % 60),
                depth,
            ),
        )
    return document(b"/X1 Do", DRAW_FORM, objects)


def check_nested_forms() -> list[str]:
    failures = []
    for count, read in ((11, 11), (41, 41), (100, 100), (130, 100)):
        with PdfDocument(nested_forms(count)) as pdf:
            texts = [run.text for run in pdf.pages[0].get_page_program().runs]
            notes = [(note.kind, note.context) for note in pdf.diagnostics]
        wanted = [str(depth) for depth in range(1, read + 1)]
        wanted += [f"end{depth}" for depth in range(read, 0, -1)]
        limited = [("limit", "content-stream")] if read < count else []
        if texts != wanted or notes != limited:
            failures.append(
                f"{count} nested forms: {len(texts)} runs for {len(wanted)}, ending "
                f"{texts[-2:]}, diagnostics {notes}"
            )
    return failures


# Four grey samples that read " EI ", deflated without compression so that the bytes are
# in the data as they are.
STORED = zlib.compress(b" EI ", 0)
GREY = b"BI /W 2 /H 2 /BPC 8 /CS /G "
AFTER_IMAGE = b" BT /F1 10 Tf 100 600 Td (after) Tj ET"

# Each case: its name, the content before the text "after", each inline image's data,
# and the diagnostics.
INLINE_IMAGES: tuple[tuple[str, bytes, list[bytes], list[tuple[str, str]]], ...] = (
    (
        "L counts data that holds an EI",
        GREY + b"/F /Fl /L %d ID " % len(STORED) + STORED + b"\nEI",
        [STORED],
        [],
    ),
    (
        "Length counts data that holds an EI",
        GREY + b"/F /Fl /Length %d ID " % len(STORED) + STORED + b"\nEI",
        [STORED],
        [],
    ),
    ("L counts the data and EI follows at once", GREY + b"/L 4 ID abcdEI", [b"abcd"], []),
    ("L that does not end at an EI is not believed", GREY + b"/L 400 ID abcd\nEI", [b"abcd"], []),
    (
        "EI at once after the ASCII85 end marker",
        b"BI /W 1 /H 1 /BPC 8 /CS /G /F /A85 ID !!~>EI",
        [b"!!~>"],
        [],
    ),
    (
        "EI at once after the ASCIIHex end marker",
        b"BI /W 1 /H 1 /BPC 8 /CS /G /F /AHx ID 41>EI",
        [b"41>"],
        [],
    ),
    (
        "ASCIIHex data at once after ID",
        b"BI /W 1 /H 1 /BPC 8 /CS /G /F /AHx ID41>\nEI",
        [b"41>"],
        [],
    ),
    (
        "no white space after ID or before EI",
        b"BI /W 1 /H 1 /BPC 8 /CS /G IDxEI",
        [],
        [("malformed", "content-stream")],
    ),
)


def check_inline_images() -> list[str]:
    failures = []
    for name, content, images, notes in INLINE_IMAGES:
        with PdfDocument(document(content + AFTER_IMAGE)) as pdf:
            program = pdf.pages[0].get_page_program()
            got_notes = [(note.kind, note.context) for note in pdf.diagnostics]
        got_images = [bytes(image.data) for image in program.inline_images]
        texts = [run.text for run in program.runs]
        if got_images != images or texts != ["after"] or got_notes != notes:
            failures.append(f"{name}: images {got_images}, text {texts}, diagnostics {got_notes}")
    return failures


def main() -> int:
    failures = (
        check_text_sizes()
        + check_operands()
        + check_marked_content()
        + check_nested_forms()
        + check_inline_images()
    )
    for failure in failures:
        print(failure)
    print(f"content streams: {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
