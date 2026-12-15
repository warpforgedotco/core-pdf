# SPDX-License-Identifier: AGPL-3.0-only

"""Check that a file whose cross-reference table is missing or wrong opens with its pages,
however its object headers are written.

ISO 32000-2 7.2.3 ends a token at white-space or at a delimiter, so ``1 0 obj<<`` is a header
as ``1 0 obj <<`` is. This writes one-page files with each separator after ``obj``, with and
without one before ``endobj``, whose table is absent, misplaced or gives wrong offsets, and
fails on one that does not open with its page. ``1 0 objx`` is no header, and the page of a
file that writes its headers so must not be found.

uv run --all-packages python scripts/check_xref_recovery.py
"""

from __future__ import annotations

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
