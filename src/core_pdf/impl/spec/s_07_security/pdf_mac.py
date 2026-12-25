# SPDX-License-Identifier: AGPL-3.0-only

"""ISO 32004: finding and checking the PDF MAC token of an encrypted document."""

from __future__ import annotations

from core_pdf.impl.spec.citations import cites
from core_pdf.impl.spec.exceptions import PdfDecryptionError, PdfUnsupportedError
from core_pdf.impl.spec.s_07_security.standard import StandardSecurityHandler
from core_pdf.impl.spec.s_07_syntax.types import PdfDict
from core_pdf.impl.spec.types import MISSING, PdfByteBuffer, PdfName, PdfString
lazy from core_pdf.impl.crypto.pdf_mac import validate_pdf_mac_token

HEXADECIMAL_DIGITS = frozenset(b"0123456789ABCDEFabcdef")


PDF_MAC_EXTENSION_LEVEL = 32004


@cites("ISO 32004", extension="ISO_/2.0/32004", rule="PDF MAC integrity protection")
def validate_pdf_mac_if_present(
    raw_data: PdfByteBuffer, trailer: PdfDict, handler: StandardSecurityHandler
) -> bool:
    """Whether the document has a PDF MAC, which is then a valid one. It has one when its
    trailer has an AuthCode (5.2.1) or its encryption dictionary a KDFSalt, the entry of
    "documents that make use of PDF MAC" (5.1.1). A zero bit 13 of /P alone is not a MAC:
    requires_pdf_mac says when it calls for one."""
    raw_auth_code = trailer.get("AuthCode", MISSING)
    has_auth_code = raw_auth_code is not MISSING
    has_kdf_salt = handler.config.kdf_salt is not None

    if not (has_auth_code or has_kdf_salt):
        return False
    if handler.config.version < 5:
        raise PdfDecryptionError("Invalid PDF MAC")
    if not isinstance(raw_auth_code, dict) or handler.config.kdf_salt is None:
        raise PdfDecryptionError("Invalid PDF MAC")

    try:
        validate_standalone_pdf_mac(
            raw_data, raw_auth_code, handler.file_key, handler.config.kdf_salt
        )
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        raise PdfDecryptionError("Invalid PDF MAC") from exc
    return True


@cites(
    "ISO 32004",
    "5.1.2",
    extension="ISO_/2.0/32004",
    rule="a zero bit 13 of /P requires a PDF MAC in a document that declares the extension",
)
def requires_pdf_mac(handler: StandardSecurityHandler, declarations: object) -> bool:
    """Whether a document with no PDF MAC had to have one, so that one was taken off it.

    Table 3 adds to bit 13 of /P that zero requires a MAC token in every revision. That
    reading belongs to the extension: a document that uses it declares it in its catalog's
    Extensions (clause 4), and declarations is what that dictionary's ISO_ entry holds. In a
    document that does not, ISO 32000-2 7.6.4.2 stands, by which a reader ignores bit 13 as
    it does the other reserved bits, and a writer that clears them (pypdf, given a
    permission value of its own) has not asked for a MAC."""
    if not handler.config.pdf_mac_required:
        return False
    if isinstance(declarations, dict):
        declarations = [declarations]
    if not isinstance(declarations, list):
        return False
    return any(
        isinstance(declaration, dict)
        and declaration.get("ExtensionLevel") == PDF_MAC_EXTENSION_LEVEL
        for declaration in declarations
    )


def validate_pdf_mac_extension(declarations: object) -> None:
    if not isinstance(declarations, list):
        raise PdfDecryptionError("Invalid PDF MAC extension declaration")

    for declaration in declarations:
        if not isinstance(declaration, dict):
            continue
        extension_level = declaration.get("ExtensionLevel")
        revision = declaration.get("ExtensionRevision")
        url = declaration.get("URL")
        # ISO 32000-2 Table 49: /Type is optional, and iText leaves it out.
        if (
            declaration.get("Type", PdfName.of("DeveloperExtensions"))
            == PdfName.of("DeveloperExtensions")
            and declaration.get("BaseVersion") == PdfName.of("2.0")
            and type(extension_level) is int
            and extension_level == PDF_MAC_EXTENSION_LEVEL
            and isinstance(revision, PdfString)
            and revision.data == b":2024"
            and isinstance(url, PdfString)
            and url.data == b"https://www.iso.org/standard/45877.html"
        ):
            return

    raise PdfDecryptionError("Invalid PDF MAC extension declaration")


def validate_standalone_pdf_mac(
    raw_data: PdfByteBuffer, auth_code: PdfDict, file_key: bytes, kdf_salt: bytes
) -> None:
    raw_location = auth_code.get("MACLocation", MISSING)
    if not isinstance(raw_location, PdfName):
        raise ValueError("invalid PDF MAC location")
    location = raw_location.value
    if location == "AttachedToSig":
        raise PdfUnsupportedError("Attached-to-signature PDF MAC is not supported")
    if location != "Standalone":
        raise PdfUnsupportedError(f"Unsupported PDF MAC location: {location}")
    if "SigObjRef" in auth_code:
        raise ValueError("standalone PDF MAC cannot contain SigObjRef")

    byte_range, token = extract_standalone_token(raw_data, auth_code)
    validate_pdf_mac_token(raw_data, byte_range, token, file_key, kdf_salt)


def extract_standalone_token(
    raw_data: PdfByteBuffer, auth_code: PdfDict
) -> tuple[tuple[int, int, int, int], bytes]:
    raw_byte_range = auth_code.get("ByteRange", MISSING)
    if not isinstance(raw_byte_range, list) or len(raw_byte_range) != 4:
        raise ValueError("invalid PDF MAC ByteRange")
    if any(type(value) is not int or value < 0 for value in raw_byte_range):
        raise ValueError("invalid PDF MAC ByteRange")
    byte_range: tuple[int, int, int, int] = tuple(raw_byte_range)  # type: ignore[assignment]  # ty: ignore[invalid-assignment]
    first_start, first_length, second_start, second_length = byte_range

    if (
        first_start != 0
        or second_start <= first_length
        or second_start > len(raw_data)
        or second_start + second_length != len(raw_data)
    ):
        raise ValueError("PDF MAC ByteRange does not cover the entire file")

    raw_mac = auth_code.get("MAC", MISSING)
    if not isinstance(raw_mac, PdfString) or raw_mac.is_literal is not False:
        raise ValueError("standalone PDF MAC must be a hexadecimal string")

    serialized_mac = bytes(raw_data[first_length:second_start])
    encoded_token = serialized_mac[1:-1]
    if (
        len(serialized_mac) != (2 * len(raw_mac.data)) + 2
        or not serialized_mac.startswith(b"<")
        or not serialized_mac.endswith(b">")
        or any(byte not in HEXADECIMAL_DIGITS for byte in encoded_token)
        or bytes.fromhex(encoded_token.decode("ascii")) != raw_mac.data
    ):
        raise ValueError("invalid serialized standalone PDF MAC")

    return (first_start, first_length, second_start, second_length), raw_mac.data


__all__ = ("requires_pdf_mac", "validate_pdf_mac_if_present", "validate_pdf_mac_extension")
