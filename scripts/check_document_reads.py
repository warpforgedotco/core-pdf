# SPDX-License-Identifier: AGPL-3.0-only

"""Check what a document gives for the parts of a file that are valid but unusual.

no pages: a page tree with no pages is a document with none. Extracting it, its images and
its structured form must give empty results, the command must succeed, and a selection that
names a page must still be refused.

fields: a field's flags (Ff) and options (Opt) are inherited from its parent field, and
either may be given by reference (ISO 32000-2 12.7.4.1, 12.7.5.2.3). An option is a text
string or an array of its export value and the text displayed (12.7.5.4), and the text
displayed is what a field lists. A widget whose /P names no page of the document is on the
page whose /Annots holds it.

attributes: a structure element's A is an attribute object, a dictionary or a stream, or an
array of them, each optionally followed by a revision number, and any of them may be given
by reference (14.7.6). Every form must give the attributes, and of several objects the one
with the highest revision.

pages: the pages found by scanning a file whose page tree is damaged come in the order of
the file, whatever each page holds. A closed document must refuse to give its pages rather
than give none.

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
from core_pdf.impl.base.exceptions import PdfDocumentClosedError

FONT = b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"
WIDGET = b"/Type/Annot/Subtype/Widget/Rect[10 10 100 30]"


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


# fields


def form(field: bytes, bodies: dict[int, bytes] | None = None, *, annots: bytes = b"7") -> bytes:
    """A form whose one field is object 6. The page's /Annots holds the object `annots`."""
    return document(
        {6: field} | (bodies or {}),
        catalog=b"/AcroForm<</Fields[6 0 R]>>",
        page=b"/Annots[%b 0 R]" % annots,
    )


def field_cases() -> dict[str, tuple[bytes, list[tuple[str, bool, bool, tuple[str, ...]]]]]:
    """Files, and the name, read-only and required flags and options of each field record."""
    merged = b"<<" + WIDGET + b"/P 3 0 R/T(f)"
    kid = {7: b"<<" + WIDGET + b"/P 3 0 R/Parent 6 0 R>>"}
    options = ("Apple", "Banana")
    return {
        "Ff on the field": (form(merged + b"/FT/Tx/Ff 3>>", annots=b"6"), [("f", True, True, ())]),
        "Ff by reference": (
            form(merged + b"/FT/Tx/Ff 8 0 R>>", {8: b"3"}, annots=b"6"),
            [("f", True, True, ())],
        ),
        "Ff inherited by a widget": (
            form(b"<</FT/Tx/T(f)/Ff 1/Kids[7 0 R]>>", kid),
            [("f", True, False, ()), ("f", True, False, ())],
        ),
        "Ff of a widget over its parent's": (
            form(
                b"<</FT/Tx/T(f)/Ff 1/Kids[7 0 R]>>",
                {7: kid[7].replace(b"/Parent", b"/Ff 2/Parent")},
            ),
            [("f", True, False, ()), ("f", False, True, ())],
        ),
        "Opt as text strings": (
            form(merged + b"/FT/Ch/Opt[(Apple)(Banana)]>>", annots=b"6"),
            [("f", False, False, options)],
        ),
        "Opt as export and display pairs": (
            form(merged + b"/FT/Ch/Opt[[(a)(Apple)][(b)(Banana)]]>>", annots=b"6"),
            [("f", False, False, options)],
        ),
        "Opt by reference": (
            form(
                merged + b"/FT/Ch/Opt 8 0 R>>",
                {8: b"[(Apple) 9 0 R]", 9: b"[(b) 10 0 R]"} | {10: b"(Banana)"},
                annots=b"6",
            ),
            [("f", False, False, options)],
        ),
        "Opt inherited by a widget": (
            form(b"<</FT/Ch/T(f)/Opt[(Apple)(Banana)]/Kids[7 0 R]>>", kid),
            [("f", False, False, options), ("f", False, False, options)],
        ),
    }


def check_fields() -> list[str]:
    failures = []
    for name, (data, expected) in field_cases().items():
        with PdfDocument.open(data) as opened:
            found = [
                (record.name, record.is_read_only, record.is_required, record.options)
                for record in opened.fields()
            ]
            shown = opened.extract().pages[0].form_fields
        if found != expected:
            failures.append(f"fields, {name}: {found}, expected {expected}")
        last = expected[-1]
        if [(item.read_only, item.required, item.options) for item in shown[-1:]] != [last[1:]]:
            failures.append(f"fields, {name}: the page's fields are {shown}")
    # /P names a page object the page tree does not hold.
    stale = form(
        b"<<" + WIDGET + b"/P 8 0 R/FT/Tx/T(f)>>",
        {8: b"<</Type/Page/MediaBox[0 0 9 9]>>"},
        annots=b"6",
    )
    with PdfDocument.open(stale) as opened:
        grouped = {
            index: [item.name for item in items] for index, items in opened.fields_by_page().items()
        }
    if grouped != {0: ["f"]}:
        failures.append(f"fields, a /P that names no page: fields_by_page gave {grouped}")
    return failures


# attributes


def check_attributes() -> list[str]:
    failures = []
    table = b"<</O/Table/RowSpan 2>>"
    layout = b"<</O/Layout/Width 5>>"
    first = {"O": "Table", "RowSpan": 2}
    cases = {
        "a dictionary": (table, first),
        "a reference to a dictionary": (b"8 0 R", first),
        "a reference to a stream": (b"9 0 R", {"O": "Table", "RowSpan": 3}),
        "an array of one": (b"[" + table + b"]", first),
        "an array of a reference": (b"[8 0 R]", first),
        "an array by reference": (b"10 0 R", first),
        "an array of two": (b"[" + table + layout + b"]", first),
        "an array of one and its revision": (b"[" + table + b" 0]", first),
        "revisions, the highest last": (
            b"[" + table + b" 1 " + layout + b" 2]",
            {"O": "Layout", "Width": 5},
        ),
        "revisions, the highest first": (b"[" + table + b" 4 " + layout + b" 2]", first),
        "a revision and none": (b"[" + table + layout + b" 1]", {"O": "Layout", "Width": 5}),
    }
    for name, (attributes, expected) in cases.items():
        data = document(
            {
                6: b"<</Type/StructTreeRoot/K[7 0 R]/ParentTree<</Nums[0[7 0 R]]>>>>",
                7: b"<</Type/StructElem/S/TD/P 6 0 R/Pg 3 0 R/K 0/A %b>>" % attributes,
                8: table,
                9: stream(b"/O/Table/RowSpan 3", b""),
                10: b"[8 0 R]",
            },
            catalog=b"/StructTreeRoot 6 0 R/MarkInfo<</Marked true>>",
            page=b"/StructParents 0",
            content=b"/TD<</MCID 0>>BDC BT /F 12 Tf 20 40 Td (Cell) Tj ET EMC",
        )

        def read(data: bytes = data) -> object:
            with PdfDocument.open(data) as opened:
                element: Any = opened.pages[0].structure[0]
                found = element.attributes
                return None if found is None else {key: plain(item) for key, item in found.items()}

        found = outcome(read)
        if found != expected:
            failures.append(f"attributes, {name}: {found!r}, expected {expected!r}")
    return failures


def plain(value: object) -> object:
    """A name as its text, to compare with."""
    return getattr(value, "value", value)


# pages


def check_pages() -> list[str]:
    failures = []
    # Three pages under a page tree that also holds an object that is no page, so the pages
    # are found by scanning. The second has annotations, which the others do not.
    bodies = {
        1: b"<</Type/Catalog/Pages 2 0 R>>",
        2: b"<</Type/Pages/Kids[10 0 R 12 0 R 14 0 R 20 0 R]/Count 3>>",
        5: FONT,
        20: b"<</Foo 1>>",
    }
    for index, extra in enumerate((b"", b"/Annots[]", b"")):
        number = 10 + 2 * index
        bodies[number] = (
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 100]/Contents %d 0 R"
            b"/Resources<</Font<</F 5 0 R>>>>%b>>" % (number + 1, extra)
        )
        bodies[number + 1] = stream(b"", b"BT /F 12 Tf 20 40 Td (Page %d) Tj ET" % (index + 1))
    with PdfDocument.open(table_file(bodies)) as opened:
        texts = ["".join(run.text for run in page.chars) for page in opened.pages]
    if texts != ["Page 1", "Page 2", "Page 3"]:
        failures.append(f"pages, found by scanning: in the order {texts}")

    closed = PdfDocument(document())
    count = len(closed.pages)
    closed.close()
    for name, read in (("pages", lambda: closed.pages), ("page_count()", closed.page_count)):
        try:
            found = read()
        except PdfDocumentClosedError:
            continue
        failures.append(f"pages, after close: {name} gave {found!r}, where there were {count}")
    unread = PdfDocument(document())
    unread.close()
    if outcome(lambda: unread.pages) != "PdfDocumentClosedError":
        failures.append("pages, after close: a document never read gave its pages")
    return failures


def main() -> int:
    checks = (check_no_pages, check_fields, check_attributes, check_pages)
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
