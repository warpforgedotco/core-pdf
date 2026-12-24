# SPDX-License-Identifier: AGPL-3.0-only

"""Check that a file whose cross-reference table is missing or wrong opens with its pages,
however its object headers are written.

ISO 32000-2 7.2.3 ends a token at white-space or at a delimiter, so ``1 0 obj<<`` is a header
as ``1 0 obj <<`` is. This writes one-page files with each separator after ``obj``, with and
without one before ``endobj``, whose table is absent, misplaced or gives wrong offsets, and
fails on one that does not open with its page. ``1 0 objx`` is no header, and the page of a
file that writes its headers so must not be found.

The page's contents are a stream whose Length is a number, or refers to an object before or
after it, and its text must be found whichever it is. One file has its page in an object stream
whose Length is a reference.

A file saved twice has an object twice, the later one after the earlier (7.5.6). Its page's
MediaBox is written in each save, as an object of its own or in an object stream, and the
later one's size must be the page's, whichever way either is written and whatever the
streams' numbers are.

uv run --all-packages python scripts/check_xref_recovery.py
"""

from __future__ import annotations

import zlib

from core_pdf import PdfDocument
from core_pdf.impl.recovery.xref import parse_object_marker_prefix

BODIES = (
    b"<</Type/Catalog/Pages 2 0 R>>",
    b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
    b"<</Type/Page/Parent 2 0 R/MediaBox 4 0 R>>",
    b"[0 0 120 80]",
)
SEPARATORS = (b"\n", b"\r\n", b" ", b"", b"%a comment\n")
ENDINGS = (b"\nendobj\n", b"endobj\n")
TEXT = "Found again"
TRAILER = b"trailer\n<</Root 1 0 R/Size 5>>\n"
# Bytes that end the keyword, and some that go on with it.
ENDS = b"\x00\t\n\x0c\r ()<>[]/%"
CONTINUES = b"x0_-.\x80"


def files(separator: bytes, ending: bytes) -> dict[str, bytes]:
    """The same objects followed by each kind of damaged table."""
    data = b"%PDF-1.7\n"
    offsets = []
    for number, body in enumerate(BODIES, 1):
        offsets.append(len(data))
        data += b"%d 0 obj" % number + separator + body + ending
    rows = b"".join(b"%010d 00000 n \n" % (offset + 5) for offset in offsets)
    table = b"xref\n0 5\n0000000000 65535 f \n" + rows + TRAILER
    return {
        "no table": data,
        "only a trailer": data + TRAILER + b"%%EOF\n",
        "startxref elsewhere": data + TRAILER + b"startxref\n0\n%%EOF\n",
        "wrong offsets": data + table + b"startxref\n%d\n%%%%EOF\n" % len(data),
    }


def page_sizes(data: bytes) -> list[tuple[float, float]] | str:
    try:
        with PdfDocument.open(data) as document:
            return [(page.width, page.height) for page in document.pages]
    except Exception as error:  # noqa: BLE001
        return f"{type(error).__name__}: {error}"


def stream(dictionary: bytes, data: bytes) -> bytes:
    return b"<<" + dictionary + b">>\nstream\n" + data + b"\nendstream"


def text_files() -> dict[str, bytes]:
    """Files without a table whose page shows TEXT, by how the streams give their Length."""
    content = b"BT /F 12 Tf 20 40 Td (" + TEXT.encode() + b") Tj ET"
    page = (
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 100]/Contents 4 0 R"
        b"/Resources<</Font<</F 6 0 R>>>>>>"
    )
    objects = {
        1: BODIES[0],
        2: BODIES[1],
        3: page,
        4: stream(b"/Length 5 0 R", content),
        5: b"%d" % len(content),
        6: b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    }
    packed = zlib.compress(b"3 0 " + page)
    contained = objects | {
        7: stream(b"/Type/ObjStm/N 1/First 4/Filter/FlateDecode/Length 8 0 R", packed),
        8: b"%d" % len(packed),
    }

    def write(bodies: dict[int, bytes], order: tuple[int, ...]) -> bytes:
        written = (b"%d 0 obj\n%b\nendobj\n" % (number, bodies[number]) for number in order)
        return b"%PDF-1.7\n" + b"".join(written) + TRAILER

    direct = objects | {4: stream(b"/Length %d" % len(content), content)}
    return {
        "a Length": write(direct, (1, 2, 3, 4, 6)),
        "a Length after its stream": write(objects, (1, 2, 3, 4, 5, 6)),
        "a Length before its stream": write(objects, (5, 1, 2, 3, 4, 6)),
        "a Length that is missing": write(objects, (1, 2, 3, 4, 6)),
        "an object stream": write(contained, (1, 2, 4, 5, 6, 7, 8)),
    }


def updated_files() -> dict[str, bytes]:
    """Files without a table whose MediaBox, object 4, is written twice: [0 0 9 9], then the
    box the page has."""

    def members(number: int, body: bytes) -> bytes:
        head = b"%d 0 " % number
        return stream(b"/Type/ObjStm/N 1/First %d" % len(head), head + body)

    def write(*saves: tuple[int, bytes]) -> bytes:
        data = b"%PDF-1.7\n"
        for number, body in (*enumerate(BODIES[:3], 1), *saves):
            data += b"%d 0 obj\n%b\nendobj\n" % (number, body)
        return data + b"trailer\n<</Root 1 0 R/Size 10>>\n%%EOF\n"

    old, new = b"[0 0 9 9]", BODIES[3]
    return {
        "an object, then an object": write((4, old), (4, new)),
        "an object, then an object stream": write((4, old), (6, members(4, new))),
        "an object stream, then an object": write((5, members(4, old)), (4, new)),
        "an object stream, then another": write((5, members(4, old)), (6, members(4, new))),
        "an object stream, then one of a lower number": write(
            (6, members(4, old)), (5, members(4, new))
        ),
    }


def page_text(data: bytes) -> str:
    try:
        with PdfDocument.open(data) as document:
            return "".join(run.text for page in document.pages for run in page.chars)
    except Exception as error:  # noqa: BLE001
        return f"{type(error).__name__}: {error}"


def main() -> int:
    failures = []
    count = 0
    for separator in SEPARATORS:
        for ending in ENDINGS:
            for table, data in files(separator, ending).items():
                count += 1
                found = page_sizes(data)
                if found != [(120, 80)]:
                    failures.append(f"{table}, obj{separator!r}, {ending!r}: {found}")
    for table, data in files(b"x", b"\nendobj\n").items():
        count += 1
        found = page_sizes(data)
        if found == [(120, 80)]:
            failures.append(f"{table}: 'objx' was read as a header")
    for length, data in text_files().items():
        count += 1
        text = page_text(data)
        if text != TEXT:
            failures.append(f"{length}: read {text!r}")
    for saves, data in updated_files().items():
        count += 1
        found = page_sizes(data)
        if found != [(120, 80)]:
            failures.append(f"an object written twice, {saves}: {found}")
    for byte in ENDS + CONTINUES:
        count += 1
        header = parse_object_marker_prefix(b"7 0 obj" + bytes([byte]), 4)
        if header != ((0, 7, 0) if byte in ENDS else None):
            failures.append(f"a header followed by {bytes([byte])!r}: {header}")
    print(f"{count} damaged files and headers: {len(failures)} read wrong")
    for failure in failures[:10]:
        print(failure)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
