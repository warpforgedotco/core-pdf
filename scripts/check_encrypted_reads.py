# SPDX-License-Identifier: AGPL-3.0-only

"""Check reading encrypted files that keep to the format less than a writer should.

Each file is built here: a page of two content streams, "First" and "Last", and an Info
dictionary, sealed with core's own handler and then changed. The cases:

- AES-CBC data that is not an initialization vector and whole padded blocks. A stream gives
  what decrypts of it, the rest of the page is read and a diagnostic says so; a string of
  whole blocks gives its plaintext, and one that cannot be ciphertext is read as written.
  The handler itself still refuses each.

uv run --all-packages python scripts/check_encrypted_reads.py
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from core_pdf import NewEncryption, PdfDocument
from core_pdf.impl.base.exceptions import PdfDecryptionError
from core_pdf.impl.crypto.ciphers import aes_cbc_encrypt
from core_pdf.impl.spec.s_07_security.output import create_security_handler, encryption_dictionary
from core_pdf.impl.spec.s_07_security.standard import StandardSecurityHandler
from core_pdf.impl.spec.s_07_syntax.serialize import serialize_object

DOCUMENT_ID = b"0123456789abcdef"
FIRST = b"BT /F 12 Tf 20 70 Td (First) Tj ET"
LAST = b"BT /F 12 Tf 20 40 Td (Last) Tj ET"
SUBJECT = b"Subject text that is long enough"
# The objects whose data the cases change: the first content stream, and the Info
# dictionary, whose second string is the subject.
CONTENT, INFO = 4, 5

type Seal = Callable[[StandardSecurityHandler, int, bytes], bytes]


def sealed(handler: StandardSecurityHandler, number: int, data: bytes) -> bytes:
    return handler.encrypt(number, 0, data)


def unpadded(handler: StandardSecurityHandler, number: int, data: bytes) -> bytes:
    """data, padded to whole blocks with spaces, under AES-CBC with no padding block."""
    key = (
        handler.file_key if handler.config.version >= 5 else handler.object_key(number, 0, b"sAlT")
    )
    vector = os.urandom(16)
    data += b" " * (-len(data) % 16)
    return vector + aes_cbc_encrypt(key, vector, data, use_padding=False)


def document(
    handler: StandardSecurityHandler, *, stream: Seal = sealed, subject: Seal = sealed
) -> bytes:
    def hexadecimal(data: bytes) -> bytes:
        return b"<" + data.hex().encode() + b">"

    def stream_object(number: int, data: bytes, seal: Seal) -> bytes:
        data = seal(handler, number, data)
        return b"<</Length %d>>\nstream\n%b\nendstream" % (len(data), data)

    objects = {
        1: b"<</Type/Catalog/Pages 2 0 R>>",
        2: b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        3: b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 100]/Contents[4 0 R 8 0 R]"
        b"/Resources<</Font<</F 6 0 R>>>>>>",
        CONTENT: stream_object(CONTENT, FIRST, stream),
        INFO: b"<</Title %b/Subject %b>>"
        % (
            hexadecimal(sealed(handler, INFO, b"Title")),
            hexadecimal(subject(handler, INFO, SUBJECT)),
        ),
        6: b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
        7: serialize_object(encryption_dictionary(handler.config)),
        8: stream_object(8, LAST, sealed),
    }
    data = b"%PDF-1.7\n"
    rows = b""
    for number, body in sorted(objects.items()):
        rows += b"%010d 00000 n \n" % len(data)
        data += b"%d 0 obj\n%b\nendobj\n" % (number, body)
    identifier = hexadecimal(DOCUMENT_ID)
    return (
        data
        + b"xref\n0 9\n0000000000 65535 f \n"
        + rows
        + b"trailer\n<</Root 1 0 R/Info 5 0 R/Encrypt 7 0 R/Size 9/ID[%b %b]>>\n"
        % (identifier, identifier)
        + b"startxref\n%d\n%%%%EOF\n" % len(data)
    )


def read(data: bytes, password: str | bytes = "") -> tuple[str, str, set[tuple[str, str, Any]]]:
    """The page's text, the subject, and the diagnostics: or the error, in place of the text."""
    try:
        with PdfDocument.open(data, password) as opened:
            information: Any = opened.metadata["info"]
            subject = str(information.get("Subject", ""))
            text = "".join(run.text for run in opened.pages[0].chars)
            found: set[tuple[str, str, Any]] = {
                (entry.kind, entry.context, entry.page) for entry in opened.diagnostics
            }
            return text, subject, found
    except Exception as error:  # noqa: BLE001
        return f"{type(error).__name__}: {error}", "", set()


def check_damaged_aes() -> list[str]:
    failures = []
    on_page = ("malformed", "encryption", 1)
    off_page = ("malformed", "encryption", None)
    # What stands for the stream or the string, the text and subject to find, and the
    # diagnostic to find, or None for none at all.
    cases: dict[str, tuple[str, Seal, str, str, Any]] = {
        "an empty stream": ("stream", lambda *_: b"", "Last", SUBJECT.decode(), on_page),
        "a stream of an initialization vector alone": (
            "stream",
            lambda handler, number, data: sealed(handler, number, data)[:16],
            "Last",
            SUBJECT.decode(),
            on_page,
        ),
        "a stream one byte too long": (
            "stream",
            lambda handler, number, data: sealed(handler, number, data) + b"\n",
            "FirstLast",
            SUBJECT.decode(),
            on_page,
        ),
        "a stream with no padding block": (
            "stream",
            unpadded,
            "FirstLast",
            SUBJECT.decode(),
            on_page,
        ),
        "a string with no padding block": (
            "subject",
            unpadded,
            "FirstLast",
            SUBJECT.decode(),
            off_page,
        ),
        "an empty string left unencrypted": ("subject", lambda *_: b"", "FirstLast", "", None),
        "a short string left unencrypted": (
            "subject",
            lambda *_: b"not encrypted",
            "FirstLast",
            "not encrypted",
            off_page,
        ),
    }
    for algorithm in ("AES-128", "AES-256"):
        handler = create_security_handler(NewEncryption("", "owner", algorithm), DOCUMENT_ID)
        for name, (part, seal, text, subject, diagnostic) in cases.items():
            data = (
                document(handler, stream=seal)
                if part == "stream"
                else document(handler, subject=seal)
            )
            found = read(data)
            expected = (text, subject, set() if diagnostic is None else {diagnostic})
            if found != expected:
                failures.append(f"{algorithm}: {name}: {found!r}, not {expected!r}")
            number = CONTENT if part == "stream" else INFO
            changed = seal(handler, number, FIRST if part == "stream" else SUBJECT)
            try:
                handler.decrypt(number, 0, changed, {} if part == "stream" else None)
            except PdfDecryptionError:
                continue
            failures.append(f"{algorithm}: {name}: the handler itself decrypted it")
    return failures


def main() -> int:
    checks = (check_damaged_aes,)
    failures = [failure for check in checks for failure in check()]
    print(f"{len(checks)} kinds of encrypted file: {len(failures)} failures")
    for failure in failures:
        print(failure)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
