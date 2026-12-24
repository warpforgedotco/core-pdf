# SPDX-License-Identifier: AGPL-3.0-only

"""Check what a document gives for the parts of a file that are valid but unusual.

no pages: a page tree with no pages is a document with none. Extracting it, its images and
its structured form must give empty results, the command must succeed, and a selection that
names a page must still be refused.

uv run --all-packages python scripts/check_document_reads.py
"""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
from pathlib import Path
from typing import Any

from core_pdf import PdfDocument
from core_pdf.cli import main as command

FONT = b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"


def stream(dictionary: bytes, data: bytes) -> bytes:
    return b"<<%b/Length %d>>\nstream\n%b\nendstream" % (dictionary, len(data), data)


def table_file(bodies: dict[int, bytes]) -> bytes:
    data = b"%PDF-1.7\n"
    rows = {}
    for number, body in sorted(bodies.items()):
        rows[number] = len(data)
        data += b"%d 0 obj\n%b\nendobj\n" % (number, body)
    size = max(bodies) + 1
    table = b"xref\n0 %d\n0000000000 65535 f \n" % size
    for number in range(1, size):
        table += b"%010d 00000 n \n" % rows[number] if number in rows else b"0000000000 65535 f \n"
    end = b"trailer\n<</Root 1 0 R/Size %d>>\nstartxref\n%d\n%%%%EOF\n"
    return data + table + end % (size, len(data))


def document(
    bodies: dict[int, bytes] | None = None,
    *,
    catalog: bytes = b"",
    page: bytes = b"",
    content: bytes = b"BT /F 12 Tf 20 40 Td (One) Tj ET",
) -> bytes:
    """One page, object 3, whose content is object 4 and whose font is object 5."""
    return table_file(
        {
            1: b"<</Type/Catalog/Pages 2 0 R%b>>" % catalog,
            2: b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
            3: b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 100]/Contents 4 0 R"
            b"/Resources<</Font<</F 5 0 R>>>>%b>>" % page,
            4: stream(b"", content),
            5: FONT,
        }
        | (bodies or {})
    )


def outcome(action: Any) -> object:
    """What action returns, or the name of what it raises."""
    try:
        return action()
    except Exception as error:  # noqa: BLE001
        return type(error).__name__


# no pages


def check_no_pages() -> list[str]:
    failures = []
    data = table_file({1: b"<</Type/Catalog/Pages 2 0 R>>", 2: b"<</Type/Pages/Kids[]/Count 0>>"})
    reads = {
        "extract().pages": (lambda opened: opened.extract().pages, ()),
        "extract().to_markdown()": (lambda opened: opened.extract().to_markdown(), ""),
        "extract_images()": (lambda opened: opened.extract_images(), ()),
        "structured_document.pages": (lambda opened: opened.structured_document.pages, ()),
        "associated_files()": (lambda opened: opened.associated_files(), ()),
        "page_count()": (lambda opened: opened.page_count(), 0),
        "extract(pages=1)": (lambda opened: opened.extract(pages=1), "IndexError"),
        "extract(pages=[])": (lambda opened: opened.extract(pages=[]), "ValueError"),
    }
    for name, (read, expected) in reads.items():
        with PdfDocument.open(data) as opened:
            found = outcome(lambda read=read, opened=opened: read(opened))
        if found != expected:
            failures.append(f"no pages: {name} gave {found!r}, not {expected!r}")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "empty.pdf"
        path.write_bytes(data)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            status = outcome(lambda: command([str(path)]))
    if status != 0:
        failures.append(f"no pages: the command gave {status!r}: {printed.getvalue()!r}")
    return failures


def main() -> int:
    checks = (check_no_pages,)
    failures = []
    for check in checks:
        try:
            failures += check()
        except Exception as error:  # noqa: BLE001
            failures.append(f"{check.__name__}: {type(error).__name__}: {error}")
    for failure in failures:
        print(failure)
    print(f"{len(checks)} document-read checks: {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
