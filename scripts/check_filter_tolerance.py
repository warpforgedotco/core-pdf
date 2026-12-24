# SPDX-License-Identifier: AGPL-3.0-only

"""Check that a stream is read when its coding breaks a rule other readers read past.

Each case is a page whose content stream is coded in a way MuPDF, poppler or qpdf read, and
that core lost: the page's text must be found.

- LZW data that does not start with a clear code, or sends none when its table is full. The
  fast decoder refuses both, and the decoder in spec/s_07_filters reads them.

What breaks a rule is recorded as a diagnostic; a case names the context it expects, or None
for a file that breaks none.

uv run --all-packages python scripts/check_filter_tolerance.py
"""

from __future__ import annotations

from core_pdf import PdfDocument

TEXT = b"BT /F 12 Tf 20 70 Td (Hello World) Tj ET"
# A comment twice as long as an LZW table: the fast decoder reads some codes past a full table.
LONG = b"%" + b"0123456789abcdef" * 520 + b"\n" + TEXT
LZW_TABLE = 4096


def lzw_literals(data: bytes, *, clear: bool) -> bytes:
    """data as LZW codes that each stand for one byte, with the code lengths a decoder
    expects, EarlyChange 1. The table is never cleared: codes after it is full stay 12 bits."""
    bits = ["100000000"] if clear else []
    size, following = 9, 258
    for byte in data:
        bits.append(f"{byte:0{size}b}")
        if following < LZW_TABLE:
            following += 1
            if following - 1 == (1 << size) - 1 and size < 12:  # noqa: PLR2004
                size += 1
    bits.append(f"{257:0{size}b}")
    joined = "".join(bits)
    joined += "0" * (-len(joined) % 8)
    return int(joined, 2).to_bytes(len(joined) // 8, "big")


def stream(dictionary: bytes, data: bytes) -> bytes:
    return b"<<%b/Length %d>>\nstream\n%b\nendstream" % (dictionary, len(data), data)


def document(width: int, height: int, contents: bytes) -> bytes:
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d %d]/Contents 4 0 R"
        b"/Resources<</Font<</F 5 0 R>>>>>>" % (width, height),
        contents,
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    data = b"%PDF-1.7\n"
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(data))
        data += b"%d 0 obj\n%b\nendobj\n" % (number, body)
    table = b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return data + (
        b"xref\n0 %d\n0000000000 65535 f \n%btrailer\n<</Size %d/Root 1 0 R>>\n"
        b"startxref\n%d\n%%%%EOF\n" % (len(objects) + 1, table, len(objects) + 1, len(data))
    )


def text_page(dictionary: bytes, data: bytes) -> bytes:
    return document(200, 100, stream(dictionary, data))


LZW = b"/Filter/LZWDecode"


def text_cases() -> dict[str, tuple[bytes, str | None]]:
    """Each page, and the context of the diagnostic reading it records."""
    return {
        "LZW": (text_page(LZW, lzw_literals(TEXT, clear=True)), None),
        "LZW without a first clear code": (
            text_page(LZW, lzw_literals(TEXT, clear=False)),
            "stream",
        ),
        "LZW with no clear code when its table is full": (
            text_page(LZW, lzw_literals(LONG, clear=True)),
            "stream",
        ),
    }


def contexts(pdf: PdfDocument) -> list[str]:
    return sorted({diagnostic.context for diagnostic in pdf.diagnostics})


def check_text(label: str, source: bytes, context: str | None) -> list[str]:
    with PdfDocument(source) as pdf:
        text = pdf.pages[0].extract().text.strip()
        found = contexts(pdf)
    failures = []
    if text != "Hello World":
        failures.append(f"{label}: text is {text!r}")
    if found != ([] if context is None else [context]):
        failures.append(f"{label}: diagnostics of {found}, not of {context}")
    return failures


def main() -> int:
    failures = []
    count = 0
    for label, (source, context) in text_cases().items():
        count += 1
        failures += check_text(label, source, context)
    print(f"{count} streams other readers read: {len(failures)} failures")
    for failure in failures:
        print(failure)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
