# SPDX-License-Identifier: AGPL-3.0-only

"""Check that a page reads the same wherever its boxes put it and whichever way it is turned.

A page's MediaBox need not start at (0, 0), its content may be set sideways or upside down,
and Rotate may turn it for the viewer, with or without the content turned to match. None of
that changes what the page says. Each case is a page and the same page moved or turned:

- moved by its MediaBox, alone and with a CropBox or a Rotate: what is extracted (text,
  blocks, tables, figures, links, annotations, fields, the CropBox) must be the same JSON
  as from the page at the origin, since extraction works in the space whose origin is the
  MediaBox's corner;
- turned by a matrix, by Rotate, or by both so that it is upright on the screen: the text
  must be that of the upright page, lines in order and words apart.

uv run --all-packages python scripts/check_page_space.py
"""

from __future__ import annotations

import sys

from core_pdf import PdfDocument

FONT = b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"
SENTENCES = (
    b"The quick brown fox jumps over the lazy dog",
    b"while seven wizards quietly judge a boxing match",
    b"Pack my box with five dozen liquor jugs",
    b"and send them north before the winter comes",
    b"How vexingly quick daft zebras jump",
    b"is a question nobody has answered yet",
)
# Helvetica's widths of the letters SENTENCES use, in thousandths of the font size.
WIDTHS = dict(
    zip(
        b"abcdefghijklmnopqrstuvwxyzTPH",
        (556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556)
        + (556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 611, 667, 722),
        strict=True,
    )
)
SPACE = 278
# What turns a Letter page's content to each angle, and the page that then holds it.
TURNS = {
    90: (b"0 1 -1 0 792 0", (792, 612)),
    180: (b"-1 0 0 -1 612 792", (612, 792)),
    270: (b"0 -1 1 0 0 612", (792, 612)),
}


def stream(dictionary: bytes, data: bytes) -> bytes:
    return b"<<%b/Length %d>>\nstream\n%b\nendstream" % (dictionary, len(data), data)


def document(objects: dict[int, bytes]) -> bytes:
    """A file of these objects, whose catalog is object 1."""
    data = b"%PDF-1.7\n"
    rows = {}
    for number, body in sorted(objects.items()):
        rows[number] = len(data)
        data += b"%d 0 obj\n%b\nendobj\n" % (number, body)
    size = max(objects) + 1
    table = b"".join(
        b"%010d 00000 n \n" % rows[number] if number in rows else b"0000000000 00000 f \n"
        for number in range(1, size)
    )
    return (
        data
        + b"xref\n0 %d\n0000000000 65535 f \n%b" % (size, table)
        + b"trailer\n<</Root 1 0 R/Size %d>>\nstartxref\n%d\n%%%%EOF\n" % (size, len(data))
    )


def paragraphs(dx: int = 0, dy: int = 0, *, by_word: bool = False) -> bytes:
    """A heading over three paragraphs of two lines, moved by (dx, dy). by_word: each word
    is shown by its own Tj, a space's width after the one before, with no space character."""
    content = b"BT /F 16 Tf %d %d Td (Turned pages) Tj ET\n" % (72 + dx, 730 + dy)
    y = 690
    for index, sentence in enumerate(SENTENCES):
        content += b"BT /F 12 Tf %d %d Td " % (72 + dx, y + dy)
        if by_word:
            for word in sentence.split():
                advance = (sum(WIDTHS[letter] for letter in word) + SPACE) * 12 / 1000
                content += b"(%b) Tj %.2f 0 Td " % (word, advance)
        else:
            content += b"(%b) Tj " % sentence
        content += b"ET\n"
        y -= 34 if index % 2 else 14
    return content


def plain_page(content: bytes, size: tuple[int, int] = (612, 792), entries: bytes = b"") -> bytes:
    return document(
        {
            1: b"<</Type/Catalog/Pages 2 0 R>>",
            2: b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
            3: b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d %d]/Contents 4 0 R"
            b"/Resources<</Font<</F 5 0 R>>>>%b>>" % (*size, entries),
            4: stream(b"", content),
            5: FONT,
        }
    )


def full_page(dx: int, dy: int, entries: bytes = b"") -> bytes:
    """A page with everything that has a place, moved by (dx, dy): text, a ruled table, an
    image, a tiling pattern, a filled rectangle, a link, and a field with an appearance."""

    def at(x: int, y: int) -> bytes:
        return b"%d %d" % (x + dx, y + dy)

    content = paragraphs(dx, dy) + b"0.5 w\n"
    for index in range(4):
        content += b"%b m %b l S\n" % (at(72, 400 - 20 * index), at(372, 400 - 20 * index))
        content += b"%b m %b l S\n" % (at(72 + 100 * index, 400), at(72 + 100 * index, 340))
    for row in range(3):
        for column in range(3):
            where = at(78 + 100 * column, 386 - 20 * row)
            content += b"BT /F 10 Tf %b Td (cell%d%d) Tj ET\n" % (where, row, column)
    content += b"q 100 0 0 80 %b cm /I Do Q\n" % at(400, 250)
    content += b"/Pattern cs /P scn %b 60 40 re f\n" % at(72, 250)
    content += b"0.2 0.4 0.8 rg %b 50 30 re f\n" % at(200, 250)
    link = b"<</Type/Annot/Subtype/Link/Rect[%b %b]/A<</S/URI/URI(https://example.com/)>>>>" % (
        at(72, 686),
        at(330, 702),
    )
    widget = (
        b"<</Type/Annot/Subtype/Widget/FT/Tx/T(name)/V(filled)/F 4/Rect[%b %b]/AP<</N 10 0 R>>>>"
        % (at(300, 100), at(420, 120))
    )
    return document(
        {
            1: b"<</Type/Catalog/Pages 2 0 R/AcroForm<</Fields[9 0 R]>>>>",
            2: b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
            3: b"<</Type/Page/Parent 2 0 R/MediaBox[%b %b]/Contents 4 0 R/Annots[8 0 R 9 0 R]"
            b"/Resources<</Font<</F 5 0 R>>/XObject<</I 6 0 R>>/Pattern<</P 7 0 R>>>>%b>>"
            % (at(0, 0), at(612, 792), entries),
            4: stream(b"", content),
            5: FONT,
            6: stream(
                b"/Type/XObject/Subtype/Image/Width 8/Height 8/BitsPerComponent 8"
                b"/ColorSpace/DeviceGray",
                bytes(range(0, 256, 4)),
            ),
            7: stream(
                b"/Type/Pattern/PatternType 1/PaintType 1/TilingType 1/BBox[0 0 10 10]"
                b"/XStep 10/YStep 10/Resources<<>>",
                b"0 0 5 5 re f",
            ),
            8: link,
            9: widget,
            10: stream(
                b"/Type/XObject/Subtype/Form/BBox[0 0 120 20]/Resources<</Font<</F 5 0 R>>>>",
                b"BT /F 10 Tf 2 6 Td (filled) Tj ET",
            ),
        }
    )


def read(data: bytes) -> tuple[str, str, int]:
    """The JSON and the text of what the document's page extracts to, and how many
    diagnostics reading it recorded."""
    with PdfDocument.open(data) as opened:
        return (opened.extract().to_json(), opened.pages[0].extract().text, len(opened.diagnostics))


def check_moved() -> list[str]:
    """A page moved by its MediaBox extracts to what the page at the origin does."""
    failures = []
    for name, entries in (
        ("", b""),
        (" with a CropBox", b"/CropBox[%d %d %d %d]"),
        (" turned by Rotate 90", b"/Rotate 90"),
        (" turned by Rotate 180", b"/Rotate 180"),
        (" turned by Rotate 270", b"/Rotate 270"),
    ):

        def page_at(dx: int, dy: int, entries: bytes = entries) -> bytes:
            if b"%d" in entries:
                entries = entries % (36 + dx, 36 + dy, 576 + dx, 756 + dy)
            return full_page(dx, dy, entries)

        origin = read(page_at(0, 0))
        words = (b"Turned pages", SENTENCES[0], SENTENCES[-1], b"cell00", b"cell22")
        failures.extend(
            f"a page at the origin{name}: {word.decode()!r} is not in its text"
            for word in words
            if word.decode() not in origin[1]
        )
        for dx, dy in ((1000, 2000), (-300, -250), (0, 5000)):
            moved = read(page_at(dx, dy))
            if moved != origin:
                where = "its text" if moved[1] != origin[1] else "its JSON or diagnostics"
                failures.append(f"a page moved by ({dx}, {dy}){name}: {where} is not the origin's")
    return failures


def check_turned() -> list[str]:
    """Text set at any of the four angles, on a page shown at any of them, reads as it does
    upright: by whole lines and word by word."""
    failures = []
    upright = read(plain_page(paragraphs()))[1]
    lines = [line for line in upright.split("\n") if line]
    wanted = ["Turned pages", *(sentence.decode() for sentence in SENTENCES)]
    if lines != wanted:
        failures.append(f"the upright page: {upright!r}")
    for by_word in (False, True):
        content = paragraphs(by_word=by_word)
        how = "word by word" if by_word else "by lines"
        cases = {}
        for angle, (matrix, size) in TURNS.items():
            turned = b"q %b cm\n%bQ\n" % (matrix, content)
            cases[f"text at {angle}"] = plain_page(turned, size)
            cases[f"a page turned by Rotate {angle}"] = plain_page(
                content, entries=b"/Rotate %d" % angle
            )
            cases[f"text at {angle} on a page turned by Rotate {angle}"] = plain_page(
                turned, size, b"/Rotate %d" % angle
            )
        for name, data in cases.items():
            # Word by word, the upright page is no reference: its words are read as cells.
            if by_word and name.startswith("a page turned"):
                continue
            text = read(data)[1]
            if text != upright:
                failures.append(f"{name}, {how}: {text!r}")
    return failures


def main() -> int:
    failures = check_moved() + check_turned()
    for failure in failures:
        print(failure)
    print(f"pages moved and turned: {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
