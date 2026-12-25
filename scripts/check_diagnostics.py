# SPDX-License-Identifier: AGPL-3.0-only

"""Check that what a document is read around is recorded in its diagnostics.

Each case is a page of text with something wrong on it, or in the file around it. The text
must still be found, and PdfDocument.diagnostics must say what was declined: its kind, what
was being read, and the page. A page with nothing wrong must record nothing, a fault met many
times must be one diagnostic that counts them, and two documents read in turn must each keep
their own. A document opened with its own limits must be read under them, and a font read
around must be recorded for every document that has it. A number too large to be one, in
the content or in a page's box, must leave the text, valid JSON and a diagnostic. An object
stream that cannot be decoded, its filter one core does not have or its data damaged, must
leave the objects outside it read, the ones in it left out, and a diagnostic that says so.

uv run --all-packages python scripts/check_diagnostics.py
"""

from __future__ import annotations

import json
import struct
import sys
import zlib

from core_pdf import Limits, PdfDocument
from core_pdf.impl.base.diagnostics import MAX_DIAGNOSTICS, Diagnostics
from core_pdf.impl.base.exceptions import PdfRasterTooLargeError
from core_pdf.impl.spec.s_07_filters.errors import FilterLimitError

TEXT = b"BT /F 12 Tf 20 70 Td (Text) Tj ET\n"
FONT = b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"
IMAGE = b"/Type/XObject/Subtype/Image/Width 4/Height 4/BitsPerComponent 8/ColorSpace/DeviceGray"
FORM = b"/Type/XObject/Subtype/Form/BBox[0 0 9 9]"
FLATE = b"/Filter/FlateDecode"
# The header of a zlib stream, then a block of a type deflate does not have.
BROKEN = b"x\x9c" + b"\xff" * 40


def stream(dictionary: bytes, data: bytes) -> bytes:
    return b"<<%b/Length %d>>\nstream\n%b\nendstream" % (dictionary, len(data), data)


def document(
    contents: list[bytes], bodies: dict[int, bytes] | None = None, *, startxref: int | None = None
) -> bytes:
    """A page for each of contents, whose font is object 5 and whose XObject X is object 6."""
    pages = range(10, 10 + 2 * len(contents), 2)
    objects = {
        1: b"<</Type/Catalog/Pages 2 0 R>>",
        2: b"<</Type/Pages/Kids[%b]/Count %d>>"
        % (b" ".join(b"%d 0 R" % page for page in pages), len(contents)),
        5: FONT,
    }
    for page, content in zip(pages, contents, strict=True):
        objects[page] = (
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 100]/Contents %d 0 R"
            b"/Resources<</Font<</F 5 0 R>>/XObject<</X 6 0 R>>>>>>" % (page + 1)
        )
        objects[page + 1] = stream(b"", content)
    objects |= bodies or {}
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
        + b"trailer\n<</Root 1 0 R/Size %d>>\nstartxref\n%d\n%%%%EOF\n"
        % (size, len(data) if startxref is None else startxref)
    )


def read(data: bytes, *, draw: bool = False) -> tuple[str, set[tuple[str, str, int | None]]]:
    """The text of the document's pages, and the kind, context and page of its diagnostics."""
    with PdfDocument.open(data) as opened:
        text = ""
        for page in opened.pages:
            text += page.extract().text.strip()
            if draw:
                page.render().rasterize()
        return text, {(entry.kind, entry.context, entry.page) for entry in opened.diagnostics}


def cases() -> dict[str, tuple[bytes, bool, set[tuple[str, str, int | None]]]]:
    """Each case's file, whether its pages are drawn, and the diagnostics it must record."""
    draw_image = TEXT + b"q 9 0 0 9 5 5 cm /X Do Q"
    huge = b"/Filter/CCITTFaxDecode/DecodeParms<</K -1/Columns 60000/Rows 60000>>"
    return {
        "a page with nothing wrong": (document([TEXT]), True, set()),
        "an operator without its operands": (
            document([TEXT + b"Tf\n"]),
            False,
            {("malformed", "font-operands", 1)},
        ),
        "a dictionary that is not one, on the second page": (
            document([TEXT, TEXT + b"<<1 2>> Tj\n" + TEXT]),
            False,
            {("malformed", "object", 2)},
        ),
        "a form that runs itself": (
            document(
                [TEXT + b"/X Do"],
                {6: stream(FORM + b"/Resources<</XObject<</X 6 0 R>>>>", b"/X Do")},
            ),
            False,
            {("malformed", "content-stream", 1)},
        ),
        "a form that does not decompress": (
            document([TEXT + b"/X Do"], {6: stream(FORM + FLATE, BROKEN)}),
            False,
            {("malformed", "xobject", 1)},
        ),
        "an image that does not decompress": (
            document([draw_image], {6: stream(IMAGE + FLATE, BROKEN)}),
            True,
            {("malformed", "image", 1)},
        ),
        "an image of a filter core does not have": (
            document([draw_image], {6: stream(IMAGE + b"/Filter/NoSuchDecode", b"\0" * 16)}),
            True,
            {("unreadable", "image", 1)},
        ),
        "an image stated as larger than core decodes": (
            document([draw_image], {6: stream(IMAGE + huge, b"\xff" * 8)}),
            True,
            {("limit", "image", 1)},
        ),
        "an image whose Matte is not a colour of its space": (
            document(
                [draw_image],
                {
                    6: stream(IMAGE + b"/SMask 7 0 R", b"\x80" * 16),
                    7: stream(IMAGE + b"/Matte[1 1]", b"\x80" * 16),
                },
            ),
            True,
            {("malformed", "image", 1)},
        ),
        "a shading whose function fails": (
            document(
                [TEXT + b"/X Do"],
                {
                    6: stream(FORM + b"/Resources<</Shading<</S 8 0 R>>>>", b"/S sh"),
                    7: stream(b"/FunctionType 4/Domain[0 1]/Range[0 1 0 1 0 1]", b"{ pop pop }"),
                    8: b"<</ShadingType 2/ColorSpace/DeviceRGB/Coords[0 0 9 0]/Function 7 0 R>>",
                },
            ),
            True,
            {("malformed", "shading", 1)},
        ),
        "a dash pattern too fine to draw": (
            document([TEXT + b"[0.0001 0.0001] 0 d 0 0 m 100 50 l S"]),
            True,
            {("limit", "dash-pattern", 1)},
        ),
        "a tiling pattern of 80 000 cells in a knockout group, where none can be copied": (
            document(
                [TEXT + b"/X Do"],
                {
                    6: stream(
                        b"/Type/XObject/Subtype/Form/BBox[0 0 200 100]"
                        b"/Group<</S/Transparency/K true>>/Resources<</Pattern<</P 7 0 R>>>>",
                        b"/Pattern cs /P scn 0 0 200 100 re f",
                    ),
                    7: stream(
                        b"/PatternType 1/PaintType 1/TilingType 1/BBox[0 0 .5 .5]"
                        b"/XStep .5/YStep .5/Resources<<>>",
                        b"1 0 0 rg 0 0 .5 .5 re f",
                    ),
                },
            ),
            True,
            {("limit", "tiling-pattern", 1)},
        ),
        "a tiling pattern whose steps are far too small to paint its cells": (
            document(
                [TEXT + b"/X Do"],
                {
                    6: stream(
                        b"/Type/XObject/Subtype/Form/BBox[0 0 200 100]"
                        b"/Resources<</Pattern<</P 7 0 R>>>>",
                        b"/Pattern cs /P scn 0 0 200 100 re f",
                    ),
                    7: stream(
                        b"/PatternType 1/PaintType 1/TilingType 1/BBox[0 0 1 1]"
                        b"/XStep 0.%b1/YStep 0.%b1/Resources<<>>" % (b"0" * 199, b"0" * 199),
                        b"1 0 0 rg 0 0 1 1 re f",
                    ),
                },
            ),
            True,
            {("limit", "tiling-pattern", 1)},
        ),
        "a shading whose sampled function is a sample short": (
            document(
                [TEXT + b"/X Do"],
                {
                    6: stream(
                        b"/Type/XObject/Subtype/Form/BBox[0 0 200 100]"
                        b"/Resources<</Shading<</S 7 0 R>>>>",
                        b"/S sh",
                    ),
                    7: b"<</ShadingType 2/ColorSpace/DeviceGray/Coords[0 0 200 0]/Function 8 0 R>>",
                    8: stream(
                        b"/FunctionType 0/Domain[0 1]/Range[0 1]/Size[4]/BitsPerSample 8",
                        bytes((0, 100, 200)),
                    ),
                },
            ),
            True,
            {("malformed", "shading", 1)},
        ),
        "a cross-reference table that is not where startxref says": (
            document([TEXT], startxref=7),
            False,
            {("malformed", "xref", None)},
        ),
    }


def check_counts() -> list[str]:
    """A fault met many times is one diagnostic, and distinct ones past the limit are counted."""
    failures = []
    with PdfDocument.open(document([TEXT + b"Tf\n" * 500])) as opened:
        opened.pages[0].extract()
        counts = [entry.count for entry in opened.diagnostics]
    if counts != [500]:
        failures.append(f"an operator wrong 500 times: counts {counts}, expected [500]")
    many = MAX_DIAGNOSTICS + 100
    recorder = Diagnostics()
    for index in range(many):
        recorder.record("malformed", "object", f"fault {index}")
    entries = recorder.entries()
    last = entries[-1]
    if len(entries) != MAX_DIAGNOSTICS + 1 or (last.context, last.count) != ("diagnostics", 100):
        failures.append(
            f"{many} distinct faults: {len(entries)} diagnostics, the last for "
            f"{last.context} counting {last.count}"
        )
    return failures


def check_two_documents() -> list[str]:
    """Pages of two documents read in turn record each on its own document."""
    with (
        PdfDocument.open(document([TEXT + b"Tf\n"])) as wrong,
        PdfDocument.open(document([TEXT])) as right,
    ):
        wrong_page, right_page = wrong.pages[0], right.pages[0]
        right_page.extract()
        wrong_page.extract()
        right_page.extract()
        if right.diagnostics or len(wrong.diagnostics) != 1:
            return [
                f"two documents: {len(right.diagnostics)} on the sound one, "
                f"{len(wrong.diagnostics)} on the other"
            ]
    return []


def check_limits() -> list[str]:
    """A document opened with its own limits is read under them, and one opened beside it
    under the defaults: an image past the decoded size limit is left out and recorded, a
    page's own content past it raises, and nested content past the work limit is not run."""
    failures = []
    image = stream(IMAGE + FLATE, zlib.compress(b"\0" * (1 << 22), 9))
    data = document([TEXT + b"q 9 0 0 9 5 5 cm /X Do Q"], {6: image})
    small = Limits(max_decoded_bytes=1 << 20)
    with PdfDocument.open(data, limits=small) as limited, PdfDocument.open(data) as default:
        for opened in (limited, default, limited):
            opened.pages[0].render().rasterize()
        found = {(entry.kind, entry.context, entry.page) for entry in limited.diagnostics}
        if found != {("limit", "image", 1)} or default.diagnostics:
            failures.append(
                f"an image past a lowered decoded size limit: {found}, and "
                f"{len(default.diagnostics)} diagnostics under the defaults"
            )
    content = stream(FLATE, zlib.compress(TEXT * (1 << 16), 9))
    with PdfDocument.open(document([TEXT], {11: content}), limits=small) as opened:
        try:
            opened.pages[0].extract()
        except FilterLimitError:
            pass
        else:
            failures.append("a page's content past a lowered decoded size limit did not raise")
    # Its box takes in the text, which FORM's does not.
    form = stream(
        b"/Type/XObject/Subtype/Form/BBox[0 0 200 100]/Resources<</Font<</F 5 0 R>>>>", TEXT
    )
    data = document([b"/X Do " * 50], {6: form})
    with (
        PdfDocument.open(data, limits=Limits(max_content_work=10 * 1024)) as limited,
        PdfDocument.open(data) as default,
    ):
        runs = len(default.pages[0].chars), len(limited.pages[0].chars)
        found = {(entry.kind, entry.context) for entry in limited.diagnostics}
        if runs[0] != 50 or not 0 < runs[1] < 50 or found != {("limit", "content-stream")}:
            failures.append(f"a form run 50 times: {runs} runs of text, diagnostics {found}")
    try:
        Limits(max_image_samples=0)
    except ValueError:
        pass
    else:
        failures.append("a limit of zero was accepted")
    return failures


def truetype_font(*, short_metrics: bool = False) -> bytes:
    """A TrueType font of three square glyphs, the last two for A and B, with the bearings
    of its metrics table left out when asked (as subset fonts in real files leave them)."""
    glyph = struct.pack(
        ">5h2H4B8h", 1, 50, 0, 550, 500, 3, 0, 1, 1, 1, 1, 50, 500, 0, -500, 0, 0, 500, 0
    )
    segments = [(65, 66, 1 - 65), (0xFFFF, 0xFFFF, 1)]
    cmap = struct.pack(">4H", 2 * len(segments), 0, 0, 0)
    cmap += b"".join(struct.pack(">H", end) for _, end, _ in segments) + b"\0\0"
    cmap += b"".join(struct.pack(">H", start) for start, _, _ in segments)
    cmap += b"".join(struct.pack(">H", delta & 0xFFFF) for _, _, delta in segments)
    cmap += b"\0\0" * len(segments)
    cmap = struct.pack(">2H2HL3H", 0, 1, 3, 1, 12, 4, len(cmap) + 6, 0) + cmap
    metrics = struct.pack(">Hh", 600, 50) + (b"" if short_metrics else struct.pack(">2h", 50, 50))
    tables = {
        "cmap": cmap,
        "glyf": glyph * 3,
        "head": struct.pack(
            ">2l2L2H2Q4h2H3h",
            0x10000,
            0,
            0,
            0x5F0F3CF5,
            0,
            1000,
            0,
            0,
            0,
            0,
            1000,
            1000,
            0,
            8,
            2,
            1,
            0,
        ),
        "hhea": struct.pack(">L15hH", 0x10000, *[0] * 15, 1),
        "hmtx": metrics,
        "loca": struct.pack(">4L", *(index * len(glyph) for index in range(4))),
        "maxp": struct.pack(">lH", 0x10000, 3) + bytes(26),
        "post": struct.pack(">2l2h5L", 0x30000, 0, 0, 0, 0, 0, 0, 0, 0),
    }
    font = struct.pack(">4s4H", b"\0\1\0\0", len(tables), 0, 0, 0)
    offset = len(font) + 16 * len(tables)
    body = b""
    for tag, table in tables.items():
        font += struct.pack(">4s3L", tag.encode(), 0, offset + len(body), len(table))
        body += table + bytes(-len(table) % 4)
    return font + body


def font_document(program: bytes) -> bytes:
    """A page showing AB in a TrueType font whose program is given."""
    font = (
        b"<</Type/Font/Subtype/TrueType/BaseFont/Test/Encoding/WinAnsiEncoding/FirstChar 65"
        b"/LastChar 66/Widths[600 600]/FontDescriptor 7 0 R>>"
    )
    descriptor = (
        b"<</Type/FontDescriptor/FontName/Test/Flags 32/FontBBox[0 0 1000 1000]/ItalicAngle 0"
        b"/Ascent 800/Descent -200/CapHeight 700/StemV 80/FontFile2 8 0 R>>"
    )
    return document(
        [b"BT /F 40 Tf 20 30 Td (AB) Tj ET"],
        {5: font, 7: descriptor, 8: stream(b"/Length1 %d" % len(program), program)},
    )


def drawn(data: bytes) -> tuple[int, set[tuple[str, str]]]:
    """The dark pixels of the document's first page, and the kind and context of what
    reading and drawing it recorded."""
    with PdfDocument.open(data) as opened:
        opened.pages[0].extract()
        image = opened.pages[0].render().rasterize(background=(255, 255, 255, 255))
        pixels = bytes(image.pixels)
        dark = sum(pixels[index] < 128 for index in range(0, len(pixels), image.channels))
        return dark, {(entry.kind, entry.context) for entry in opened.diagnostics}


def check_fonts() -> list[str]:
    """A font that is read around records why: a program that is not one, a metrics table
    short of its bearings (whose glyphs are drawn all the same), a ToUnicode CMap with a
    range that cannot be read or is too wide, a CMap core does not have. A font program
    and a ToUnicode CMap are kept for later documents, which must be told the same."""
    failures = []
    sound, short = (
        drawn(font_document(truetype_font())),
        drawn(font_document(truetype_font(short_metrics=True))),
    )
    if not sound[0] or sound[1]:
        failures.append(f"a sound TrueType font: {sound[0]} dark pixels, diagnostics {sound[1]}")
    if short[0] != sound[0] or short[1] != {("malformed", "font-program")}:
        failures.append(
            f"a metrics table without its bearings: {short[0]} dark pixels for {sound[0]}, "
            f"diagnostics {short[1]}"
        )
    again = drawn(font_document(truetype_font(short_metrics=True)))
    if again != short:
        failures.append(f"the same font in a second document: {again}, at first {short}")
    broken = drawn(font_document(b"\0\1\0\0" + b"not a font" * 20))
    if broken[1] != {("malformed", "font-program")}:
        failures.append(f"a font program that is not one: diagnostics {broken[1]}")

    def with_to_unicode(mappings: bytes, codes: bytes = b"<00> <FF>") -> bytes:
        cmap = (
            b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def\n"
            b"1 begincodespacerange %b endcodespacerange\n%b\nendcmap end end" % (codes, mappings)
        )
        return document([TEXT], {5: FONT[:-2] + b"/ToUnicode 7 0 R>>", 7: stream(b"", cmap)})

    wide = b"<0000> <FFFF> <0041> " * 3
    to_unicode = {
        "a ToUnicode CMap as it should be": (b"1 beginbfchar <01> <0058> endbfchar", set()),
        "a ToUnicode range that ends before it starts": (
            b"2 beginbfrange <01> <01> <0058> <09> <02> <0059> endbfrange",
            {("malformed", "tounicode", 1)},
        ),
        "ToUnicode ranges wider than core expands": (
            b"3 beginbfrange " + wide + b"endbfrange",
            {("limit", "tounicode", 1)},
        ),
    }
    for name, (mappings, expected) in to_unicode.items():
        data = with_to_unicode(mappings, b"<0000> <FFFF>" if mappings.count(wide) else b"<00> <FF>")
        for attempt in ("", ", in a second document"):
            found = read(data)[1]
            if found != expected:
                failures.append(f"{name}{attempt}: diagnostics {found}, expected {expected}")
    composite = (
        b"<</Type/Font/Subtype/Type0/BaseFont/Test/Encoding/NoSuchCMap-H/DescendantFonts[7 0 R]>>"
    )
    descendant = (
        b"<</Type/Font/Subtype/CIDFontType2/BaseFont/Test/DW 500"
        b"/CIDSystemInfo<</Registry(Adobe)/Ordering(Identity)/Supplement 0>>>>"
    )
    found = read(document([TEXT], {5: composite, 7: descendant}))[1]
    if found != {("unreadable", "encoding", 1)}:
        failures.append(f"a composite font naming a CMap core does not have: diagnostics {found}")
    return failures


# A real of 400 digits, which is infinite as a float.
HUGE = b"9" * 400 + b"."


def boxed(box: bytes) -> bytes:
    """A page of text with box for its MediaBox entry, or with none."""
    page = b"<</Type/Page/Parent 2 0 R%b/Contents 11 0 R/Resources<</Font<</F 5 0 R>>>>>>" % box
    return document([TEXT], {10: page})


def numbers_read(
    data: bytes, limits: Limits | None = None
) -> tuple[str, set[tuple[str, str]], tuple[float, float], str]:
    """The document's text, the kind and context of its diagnostics, the first page's size,
    and what drawing it gave: "drawn", "too large", or the error that is neither. The
    extraction must also be JSON a strict reader takes."""

    def refuse(constant: str) -> float:
        raise ValueError(f"{constant} in JSON")

    with PdfDocument.open(data, limits=limits) as opened:
        extracted = opened.extract()
        json.loads(extracted.to_json(), parse_constant=refuse)
        page = opened.pages[0]
        try:
            page.render().rasterize()
            outcome = "drawn"
        except PdfRasterTooLargeError:
            outcome = "too large"
        found = {(str(entry.kind), entry.context) for entry in opened.diagnostics}
        return page.extract().text.strip(), found, (page.width, page.height), outcome


def check_numbers() -> list[str]:
    """A number no float holds, or one arithmetic makes of large ones, is read as the
    largest there is and never as infinity: the text beside it is kept, what is extracted
    is valid JSON, and drawing gives a page or PdfRasterTooLargeError. A page without a
    MediaBox it can be laid out in is read as US Letter."""
    failures = []
    far_text = b"BT /F 12 Tf 0 0 Td (Far) Tj ET"
    scale = HUGE + b" 0 0 " + HUGE + b" 0 0 cm "
    turn = HUGE + b" " + HUGE + b" -" + HUGE + b" " + HUGE + b" 0 0 cm "
    stroke = b"1 J 0 0 m " + HUGE + b" " + HUGE + b" l -" + HUGE + b" 5 l S"
    letter = (612.0, 792.0)
    expected: dict[str, tuple[bytes, set[tuple[str, str]], tuple[float, float], str]] = {
        "matrices concatenated past what a number holds": (
            document([TEXT + b"q " + scale * 12 + far_text + b" Q"]),
            {("malformed", "matrix"), ("limit", "text")},
            (200.0, 100.0),
            "drawn",
        ),
        "a path carried off by a matrix of the largest real": (
            document([TEXT + b"q " + scale + stroke + b" Q"]),
            set(),
            (200.0, 100.0),
            "drawn",
        ),
        "a matrix past the largest real, and a path it would make no number of": (
            document([TEXT + b"q " + scale * 2 + turn * 8 + stroke + b" Q"]),
            {("malformed", "matrix")},
            (200.0, 100.0),
            "drawn",
        ),
        "a font size no number holds": (
            document([TEXT + b"BT /F " + HUGE + b" Tf 20 50 Td (Far) Tj ET"]),
            {("limit", "text")},
            (200.0, 100.0),
            "drawn",
        ),
        "a character spacing and a text matrix no number holds": (
            document(
                [
                    TEXT
                    + b"BT /F 12 Tf "
                    + HUGE
                    + b" Tc "
                    + HUGE
                    + b" 0 0 "
                    + HUGE
                    + b" 0 0 Tm (Far) Tj ET"
                ]
            ),
            {("limit", "text")},
            (200.0, 100.0),
            "drawn",
        ),
        "line styles there are not": (
            document([TEXT + b"9999999999 J 9999999999 j 0 0 m 50 50 l S"]),
            {("malformed", "line-cap"), ("malformed", "line-join")},
            (200.0, 100.0),
            "drawn",
        ),
        "a MediaBox with an edge no number holds": (
            boxed(b"/MediaBox[0 0 " + HUGE + b" 100]"),
            {("limit", "page-box")},
            (1e9, 100.0),
            "too large",
        ),
        "a MediaBox with an edge in exponent form": (
            boxed(b"/MediaBox[0 0 1.5e999 100]"),
            {("limit", "page-box")},
            (1e9, 100.0),
            "too large",
        ),
        "a MediaBox with an edge that is not a number": (
            boxed(b"/MediaBox[0 0 nan 100]"),
            {("malformed", "page-box")},
            letter,
            "drawn",
        ),
        "a MediaBox of no size": (
            boxed(b"/MediaBox[0 0 0 0]"),
            {("malformed", "page-box")},
            letter,
            "drawn",
        ),
        "a page without a MediaBox": (boxed(b""), {("malformed", "page-box")}, letter, "drawn"),
        "a CropBox with an edge no number holds": (
            boxed(b"/MediaBox[0 0 200 100]/CropBox[0 0 " + HUGE + b" 100]"),
            {("limit", "page-box")},
            (200.0, 100.0),
            "drawn",
        ),
    }
    for name, (data, diagnostics, size, outcome) in expected.items():
        try:
            found = numbers_read(data)
        except Exception as error:  # noqa: BLE001 - any error here is the failure
            failures.append(f"{name}: {type(error).__name__}: {error}")
            continue
        # Text placed too far away is kept, and may be read first.
        if "Text" not in found[0] or found[1:] != (diagnostics, size, outcome):
            failures.append(f"{name}: {found}, expected {(diagnostics, size, outcome)}")
    small = numbers_read(document([TEXT]), Limits(max_raster_pixels=1000))
    if small[3] != "too large":
        failures.append(f"a page of 20,000 pixels under a limit of 1,000: {small[3]}")
    with PdfDocument.open(document([TEXT]), limits=Limits(max_raster_pixels=1000)) as opened:
        # The caller's own maximum is the one that counts.
        opened.pages[0].render().rasterize(max_pixels=1 << 20)
    return failures


def packed_document(packed: int, dictionary: bytes, *, holder: int | None = None) -> bytes:
    """A page of TEXT in a file with a cross-reference stream, whose object of number packed
    (3 its page, 5 its font) is in object stream 6, which has dictionary's entries too.

    With holder, the table lists object stream 6 as held in the object stream of that number,
    where no stream can be (ISO 32000-2 7.5.7).
    """
    bodies = {
        1: b"<</Type/Catalog/Pages 2 0 R>>",
        2: b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        3: b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 100]/Contents 4 0 R"
        b"/Resources<</Font<</F 5 0 R>>>>>>",
        4: stream(b"", TEXT),
        5: FONT,
    }
    member = b"%d 0 " % packed
    bodies[6] = stream(
        b"/Type/ObjStm/N 1/First %d%b" % (len(member), dictionary), member + bodies.pop(packed)
    )
    data = b"%PDF-1.7\n"
    rows = {packed: b"\x02\x00\x06\x00"}
    for number, body in sorted(bodies.items()):
        rows[number] = b"\x01%b\x00" % len(data).to_bytes(2)
        data += b"%d 0 obj\n%b\nendobj\n" % (number, body)
    rows[7] = b"\x01%b\x00" % len(data).to_bytes(2)
    if holder is not None:
        rows[6] = b"\x02%b\x00" % holder.to_bytes(2)
    table = b"\x00\x00\x00\xff" + b"".join(rows[number] for number in sorted(rows))
    section = stream(b"/Type/XRef/Size 8/W[1 2 1]/Root 1 0 R", table)
    return data + b"7 0 obj\n%b\nendobj\nstartxref\n%d\n%%%%EOF\n" % (section, len(data))


def check_object_streams() -> list[str]:
    failures = []
    for filtered, dictionary, kind in (
        ("a filter core does not have", b"/Filter/NoSuchDecode", "unreadable"),
        ("data that does not decompress", FLATE, "malformed"),
    ):
        for packed, held, text in ((5, "font", "Text"), (3, "page", "")):
            name = f"an object stream of {filtered}, holding the {held}"
            try:
                found_text, found = read(packed_document(packed, dictionary))
            except Exception as error:  # noqa: BLE001
                failures.append(f"{name}: {type(error).__name__}: {error}")
                continue
            if found_text != text or (kind, "object-stream") not in {entry[:2] for entry in found}:
                failures.append(
                    f"{name}: text {found_text!r}, diagnostics {sorted(found, key=str)}"
                )
    text, found = read(packed_document(5, b""))
    if text != "Text" or found:
        failures.append(f"a sound object stream: text {text!r}, diagnostics {found}")
    # A stream is never in an object stream, so a table that lists one there is wrong, and
    # following it from stream to stream would not end in a file that lists each in the next.
    for holder, where in ((6, "itself"), (4, "a stream that is not one"), (9, "a missing object")):
        for packed, held, text in ((5, "font", "Text"), (3, "page", "")):
            name = f"an object stream listed as held in {where}, holding the {held}"
            try:
                found_text, found = read(packed_document(packed, b"", holder=holder))
            except Exception as error:  # noqa: BLE001
                failures.append(f"{name}: {type(error).__name__}: {error}")
                continue
            if found_text != text or ("malformed", "object-stream") not in {
                entry[:2] for entry in found
            }:
                failures.append(
                    f"{name}: text {found_text!r}, diagnostics {sorted(found, key=str)}"
                )
    return failures


def main() -> int:
    failures = []
    for name, (data, draw, expected) in cases().items():
        text, found = read(data, draw=draw)
        if not text.startswith("Text"):
            failures.append(f"{name}: text {text!r}")
        if found != expected:
            failures.append(
                f"{name}: diagnostics {sorted(found, key=str)}, "
                f"expected {sorted(expected, key=str)}"
            )
    failures += (
        check_counts() + check_two_documents() + check_limits() + check_fonts() + check_numbers()
    )
    failures += check_object_streams()
    for failure in failures:
        print(failure)
    print(f"{len(cases()) + 6} diagnostics checks: {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
