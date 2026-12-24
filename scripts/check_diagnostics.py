# SPDX-License-Identifier: AGPL-3.0-only

"""Check that what a document is read around is recorded in its diagnostics.

Each case is a page of text with something wrong on it, or in the file around it. The text
must still be found, and PdfDocument.diagnostics must say what was declined: its kind, what
was being read, and the page. A page with nothing wrong must record nothing, a fault met many
times must be one diagnostic that counts them, and two documents read in turn must each keep
their own. A document opened with its own limits must be read under them.

uv run --all-packages python scripts/check_diagnostics.py
"""

from __future__ import annotations

import sys
import zlib

from core_pdf import Limits, PdfDocument
from core_pdf.impl.base.diagnostics import MAX_DIAGNOSTICS, Diagnostics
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
        "a dash pattern too fine to draw": (
            document([TEXT + b"[0.0001 0.0001] 0 d 0 0 m 100 50 l S"]),
            True,
            {("limit", "dash-pattern", 1)},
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
    failures += check_counts() + check_two_documents() + check_limits()
    for failure in failures:
        print(failure)
    print(f"{len(cases()) + 3} diagnostics checks: {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
