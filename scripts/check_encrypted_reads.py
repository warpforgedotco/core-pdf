# SPDX-License-Identifier: AGPL-3.0-only

"""Check reading encrypted files that keep to the format less than a writer should.

Each file is built here: a page of two content streams, "First" and "Last", and an Info
dictionary, sealed with core's own handler and then changed. The cases:

- AES-CBC data that is not an initialization vector and whole padded blocks. A stream gives
  what decrypts of it, the rest of the page is read and a diagnostic says so; a string of
  whole blocks gives its plaintext, and one that cannot be ciphertext is read as written.
  The handler itself still refuses each.
- /P with its reserved bits clear, bit 13 among them, on AES-256 files. Such a file has no
  PDF MAC and asks for none (ISO 32000-2 7.6.4.2), so it opens, saves, and refuses a wrong
  password as any file does, with a diagnostic of pdf-mac: a file its MAC was taken off
  looks the same. One that declares ISO/TS 32004 is refused without its MAC.
- RC4 keys of every length the format allows, 40 to 128 bits in steps of 8. qpdf, when
  installed, is a second reader of those files.
- A stream of a V 4 file whose /DecodeParms array is not as long as its /Filter array.
- A revision 6 password, given as str, with a code point SASLprep prohibits.

uv run --all-packages python scripts/check_encrypted_reads.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import zlib
from collections.abc import Callable
from typing import Any

from cryptography.hazmat.decrepit.ciphers.algorithms import ARC4
from cryptography.hazmat.primitives.ciphers import Cipher

from core_pdf import EditableDocument, NewEncryption, PdfDocument
from core_pdf.impl.base.exceptions import PdfDecryptionError, PdfError, PdfPasswordError
from core_pdf.impl.crypto.ciphers import aes_cbc_encrypt, rc4_crypt, rc4_crypt_any_key
from core_pdf.impl.spec.s_07_security.output import (
    create_security_handler,
    encryption_dictionary,
    legacy_handler,
    modern_handler,
)
from core_pdf.impl.spec.s_07_security.standard import (
    StandardSecurityConfig,
    StandardSecurityHandler,
)
from core_pdf.impl.spec.s_07_syntax.serialize import serialize_object

DOCUMENT_ID = b"0123456789abcdef"
FIRST = b"BT /F 12 Tf 20 70 Td (First) Tj ET"
LAST = b"BT /F 12 Tf 20 40 Td (Last) Tj ET"
SUBJECT = b"Subject text that is long enough"
# The objects whose data the cases change: the first content stream, and the Info
# dictionary, whose second string is the subject.
CONTENT, INFO = 4, 5
EXTENSION = b"/Extensions<</ISO_[<</BaseVersion/2.0/ExtensionLevel 32004>>]>>"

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
    handler: StandardSecurityHandler,
    *,
    stream: Seal = sealed,
    subject: Seal = sealed,
    content: bytes = FIRST,
    filters: bytes = b"",
    catalog: bytes = b"",
) -> bytes:
    def hexadecimal(data: bytes) -> bytes:
        return b"<" + data.hex().encode() + b">"

    def stream_object(number: int, data: bytes, seal: Seal, entries: bytes = b"") -> bytes:
        data = seal(handler, number, data)
        return b"<<%b/Length %d>>\nstream\n%b\nendstream" % (entries, len(data), data)

    objects = {
        1: b"<</Type/Catalog/Pages 2 0 R%b>>" % catalog,
        2: b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        3: b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 100]/Contents[4 0 R 8 0 R]"
        b"/Resources<</Font<</F 6 0 R>>>>>>",
        CONTENT: stream_object(CONTENT, content, stream, filters),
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


def config(version: int, revision: int, bits: int, method: Any, permissions: int) -> Any:
    name = "Identity" if method is None else "StdCF"
    return StandardSecurityConfig(
        version=version,
        revision=revision,
        permissions=permissions & 0xFFFFFFFF,
        owner_entry=b"",
        user_entry=b"",
        length_bits=bits,
        document_id=DOCUMENT_ID,
        encrypt_metadata=True,
        stream_filter=name,
        string_filter=name,
        embedded_file_filter=name,
        crypt_filters={} if method is None else {"StdCF": method},
        owner_encrypted_key=b"",
        user_encrypted_key=b"",
        encrypted_permissions=b"",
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


def check_reserved_permission_bits() -> list[str]:
    failures = []
    for revision in (5, 6):
        # 4 is the value pypdf writes for a permission to print alone: bits 13 to 32 clear.
        handler = modern_handler(config(5, revision, 256, "AESV3", 4), "", "owner")
        data = document(handler)
        failures += [
            f"R {revision}, /P 4, password {password!r}: {read(data, password)[0]}"
            for password in ("", "owner")
            if read(data, password)[0] != "FirstLast"
        ]
        # Nothing in such a file tells one written so from one a MAC was taken off, so it
        # opens and says that it was read unverified.
        if ("malformed", "pdf-mac", None) not in read(data)[2]:
            failures.append(f"R {revision}, /P 4: opened without a pdf-mac diagnostic")
        try:
            PdfDocument.open(data, "wrong").close()
        except PdfError as error:
            if type(error) is not PdfPasswordError:
                failures.append(f"R {revision}, /P 4, a wrong password: {error!r}")
        else:
            failures.append(f"R {revision}, /P 4: opened with a wrong password")
        try:
            with PdfDocument.open(data) as opened:
                saved = EditableDocument(opened).save()
            if not saved.encrypted or read(bytes(saved))[0] != "FirstLast":
                failures.append(f"R {revision}, /P 4: saved as {read(bytes(saved))[0]!r}")
        except PdfError as error:
            failures.append(f"R {revision}, /P 4: not saved: {error!r}")
        stripped = read(document(handler, catalog=EXTENSION))[0]
        if stripped != "PdfDecryptionError: Invalid PDF MAC":
            failures.append(f"R {revision}, /P 4, ISO 32004 declared, no MAC: {stripped}")
    return failures


def qpdf_reads(data: bytes) -> bool | None:
    if shutil.which("qpdf") is None:
        return None
    with tempfile.NamedTemporaryFile(suffix=".pdf") as output:
        output.write(data)
        output.flush()
        result = subprocess.run(
            ["qpdf", "--password=", "--decrypt", "--stream-data=uncompress", output.name, "-"],
            capture_output=True,
            check=False,
        )
    return result.returncode == 0 and FIRST in result.stdout and LAST in result.stdout


def check_rc4_key_lengths() -> list[str]:
    failures = []
    # RFC 6229: the key stream of the 40-bit key 0x0102030405 starts with these bytes.
    if rc4_crypt_any_key(bytes.fromhex("0102030405"), bytes(8)).hex() != "b2396305f03dc027":
        failures.append("rc4_crypt_any_key does not give RFC 6229's key stream")
    for size in sorted(bits // 8 for bits in ARC4.key_sizes):
        key, data = os.urandom(size), os.urandom(301)
        library = Cipher(ARC4(key), mode=None).encryptor().update(data)
        if rc4_crypt_any_key(key, data) != library:
            failures.append(f"rc4_crypt_any_key differs from the library's RC4 for {size} bytes")
    for size in range(1, 33):
        key, data = os.urandom(size), os.urandom(77)
        if rc4_crypt(key, rc4_crypt(key, data)) != data:
            failures.append(f"rc4_crypt is not its own inverse for a key of {size} bytes")
    for bits in range(40, 129, 8):
        handler = legacy_handler(config(2, 3, bits, None, -4), "", "owner")
        data = document(handler)
        for password in ("", "owner"):
            found = read(data, password)
            if found != ("FirstLast", SUBJECT.decode(), set()):
                failures.append(f"RC4 {bits} bits, password {password!r}: {found!r}")
        refused = read(data, "wrong")[0]
        if refused != "PdfPasswordError: Incorrect password":
            failures.append(f"RC4 {bits} bits, a wrong password: {refused}")
        if qpdf_reads(data) is False:
            failures.append(f"RC4 {bits} bits: qpdf does not read the file")
    return failures


def check_decode_parameters() -> list[str]:
    failures = []
    handler = create_security_handler(NewEncryption("", "owner", "AES-128"), DOCUMENT_ID)
    for parameters in (b"[null null]", b"[]", b"[null]"):
        filters = b"/Filter[/FlateDecode]/DecodeParms" + parameters
        found = read(document(handler, content=zlib.compress(FIRST), filters=filters))[0]
        if found != "FirstLast":
            failures.append(f"AES-128, /DecodeParms {parameters.decode()}: {found!r}")
    return failures


def check_unprepared_passwords() -> list[str]:
    failures = []
    # A code point SASLprep has not assigned, and one it prohibits.
    for password in ("pw\U0001f600", "a\tb"):
        request = NewEncryption(password.encode(), b"owner", "AES-256")
        data = document(create_security_handler(request, DOCUMENT_ID))
        for given in (password, password.encode()):
            found = read(data, given)[0]
            if found != "FirstLast":
                failures.append(f"password {given!r}: {found}")
        refused = read(data, password + "x")[0]
        if refused != "PdfPasswordError: Incorrect password":
            failures.append(f"password {password + 'x'!r}: {refused}")
    return failures


def main() -> int:
    checks = (
        check_damaged_aes,
        check_reserved_permission_bits,
        check_rc4_key_lengths,
        check_decode_parameters,
        check_unprepared_passwords,
    )
    failures = [failure for check in checks for failure in check()]
    print(f"{len(checks)} kinds of encrypted file: {len(failures)} failures")
    for failure in failures:
        print(failure)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
