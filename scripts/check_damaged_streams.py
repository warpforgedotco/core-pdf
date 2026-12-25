# SPDX-License-Identifier: AGPL-3.0-only

"""Check that a page keeps its text when something it uses cannot be read.

Each case is a page of two lines of text, with something broken between them, in their font or
in the page itself: a dictionary without an end, a form or a font program whose data does not
decompress, a content stream among several. The text outside what is broken must be found,
once. What a content stream gives before the damage that stops it must be found too.

A stream whose Length is missing, wrong or a reference to nothing ends at its endstream, and
its data must be what ISO 32000-2 7.3.8.1 makes it: the bytes before the one end-of-line
marker that precedes the keyword, as MuPDF reads it. A white-space byte or another end of
line before that marker is data. A Length that leads to the keyword is kept as it is.

uv run --all-packages python scripts/check_damaged_streams.py
"""

from __future__ import annotations

import zlib

from core_pdf import PdfDocument
from core_pdf.impl.base.types import PdfReference
from core_pdf.impl.spec.exceptions import PdfParseError
from core_pdf.impl.spec.s_07_filters.errors import FilterParseError
from core_pdf.impl.spec.s_07_syntax.stream import PdfStream

# The header of a zlib stream, then a block of a type deflate does not have.
BROKEN = b"x\x9c" + b"\xff" * 40
PIXEL = b"x\x9cc``\x00\x00\x00\x03\x00\x01\nendstream"
FIRST = b"BT /F 12 Tf 20 70 Td (First) Tj ET\n"
LAST = b"\nBT /F 12 Tf 20 40 Td (Last) Tj ET"
# Longer than the stretch core searches for the header of an object it cannot read.
FONT = b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica%b>>" % (b" " * 200)

# The contents, and the >> that ends the dictionary.
PAGE = (
    b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 100]/Contents %b"
    b"/Resources<</Font<</F 5 0 R>>/XObject<</X 6 0 R>>>>%b"
)


def stream(dictionary: bytes, data: bytes) -> bytes:
    return b"<<%b/Length %d>>\nstream\n%b\nendstream" % (dictionary, len(data), data)


def document(contents: bytes, bodies: dict[int, bytes]) -> bytes:
    """A page whose font is object 5 and whose XObject X is object 6."""
    objects = {
        1: b"<</Type/Catalog/Pages 2 0 R>>",
        2: b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        3: PAGE % (contents, b">>"),
        5: FONT,
    } | bodies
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


def cases() -> dict[str, tuple[bytes, str]]:
    both = stream(b"", FIRST + b"/X Do" + LAST)
    flate = b"/Filter/FlateDecode"
    descriptor = b"<</Type/FontDescriptor/FontName/Sample/Flags 32/FontFile2 8 0 R>>"
    # With the width of an f and a t, core looks in the program for their ligature.
    widths = b" ".join([b"500"] * 85)
    truetype = (
        b"<</Type/Font/Subtype/TrueType/BaseFont/Sample/FirstChar 32/LastChar 116"
        b"/Widths[%b]/Encoding/WinAnsiEncoding/FontDescriptor 7 0 R>>" % widths
    )
    image = b"/Type/XObject/Subtype/Image/Width 1/Height 1/BitsPerComponent 8/ColorSpace/DeviceGray"
    # The text, in a block of its own, and then one of a type deflate does not have.
    compressor = zlib.compressobj()
    started = compressor.compress(FIRST) + compressor.flush(zlib.Z_FULL_FLUSH) + b"\xff" * 40
    return {
        "a content stream damaged after its first line": (
            document(b"4 0 R", {4: stream(flate, started)}),
            "First",
        ),
        "an image whose dictionary has no end": (
            document(b"4 0 R", {4: both, 6: b"<<" + image + flate + b"\nstream\n" + PIXEL}),
            "FirstLast",
        ),
        "a page whose dictionary has no end": (
            document(b"4 0 R", {3: PAGE % (b"4 0 R", b""), 4: stream(b"", FIRST + LAST)}),
            "FirstLast",
        ),
        "an image that does not decompress": (
            document(b"4 0 R", {4: both, 6: stream(image + flate, BROKEN)}),
            "FirstLast",
        ),
        "a form that does not decompress": (
            document(
                b"4 0 R",
                {4: both, 6: stream(b"/Type/XObject/Subtype/Form/BBox[0 0 9 9]" + flate, BROKEN)},
            ),
            "FirstLast",
        ),
        "a font program that does not decompress": (
            document(b"4 0 R", {4: both, 5: truetype, 7: descriptor, 8: stream(flate, BROKEN)}),
            "FirstLast",
        ),
        "a content stream among three that does not decompress": (
            document(
                b"[4 0 R 7 0 R 8 0 R]",
                {4: stream(b"", FIRST), 7: stream(flate, BROKEN), 8: stream(b"", LAST)},
            ),
            "FirstLast",
        ),
    }


def stream_ends() -> dict[str, tuple[bytes, bytes]]:
    """Object 6 as a stream of abc written each way, and the data it must be read with."""

    def written(dictionary: bytes, data: bytes) -> bytes:
        return b"<<" + dictionary + b">>\nstream\n" + data

    return {
        "no Length, a line feed": (written(b"", b"abc\nendstream"), b"abc"),
        "no Length, a carriage return and line feed": (written(b"", b"abc\r\nendstream"), b"abc"),
        "no Length, a carriage return": (written(b"", b"abc\rendstream"), b"abc"),
        "no Length, no end of line": (written(b"", b"abcendstream"), b"abc"),
        "no Length, two line feeds": (written(b"", b"abc\n\nendstream"), b"abc\n"),
        "no Length, a space and a line feed": (written(b"", b"abc \nendstream"), b"abc "),
        "no Length, a line feed and a space": (written(b"", b"abc\n endstream"), b"abc\n "),
        "no Length, null bytes and a line feed": (written(b"", b"abc\0\0\nendstream"), b"abc\0\0"),
        "a Length too short": (written(b"/Length 2", b"abc\r\nendstream"), b"abc"),
        "a Length too long": (written(b"/Length 30", b"abc\r\nendstream"), b"abc"),
        "a Length below zero": (written(b"/Length -1", b"abc\nendstream"), b"abc"),
        "a Length that refers to no object": (
            written(b"/Length 99 0 R", b"abc\n\nendstream"),
            b"abc\n",
        ),
        "a Length that holds, of data ending in a line feed": (
            written(b"/Length 4", b"abc\n\nendstream"),
            b"abc\n",
        ),
        "a Length that takes in the end of line": (
            written(b"/Length 5", b"abc\r\nendstream"),
            b"abc\r\n",
        ),
        "no endstream, null bytes before endobj": (written(b"", b"abc\0\0"), b"abc\0\0"),
        "no endstream, spaces before endobj": (written(b"", b"abc  "), b"abc  "),
    }


def main() -> int:
    failures = []
    if not issubclass(FilterParseError, PdfParseError):
        failures.append("FilterParseError is not a PdfParseError, so what tolerates one raises")
    for name, (body, expected) in stream_ends().items():
        try:
            with PdfDocument.open(document(b"4 0 R", {4: stream(b"", FIRST), 6: body})) as opened:
                read = opened.resolver.resolve(PdfReference(6, 0))
                found = bytes(read.raw_data) if isinstance(read, PdfStream) else b"no stream"
        except Exception as error:  # noqa: BLE001
            failures.append(f"a stream with {name}: {type(error).__name__}: {error}")
            continue
        if found != expected:
            failures.append(f"a stream with {name}: {found!r}, not {expected!r}")
    for name, (data, expected) in cases().items():
        try:
            with PdfDocument.open(data) as opened:
                found = "".join(run.text for run in opened.pages[0].chars)
                opened.pages[0].render().rasterize()
        except Exception as error:  # noqa: BLE001
            found = f"{type(error).__name__}: {error}"
        if found != expected:
            failures.append(f"{name}: {found!r}, not {expected!r}")
    print(
        f"{len(cases())} pages with something broken and {len(stream_ends())} streams without "
        f"a Length to go by: {len(failures)} failures"
    )
    for failure in failures:
        print(failure)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
