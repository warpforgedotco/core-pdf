# SPDX-License-Identifier: AGPL-3.0-only

"""ISO 32000-2 7.6: a document's Encrypt dictionary, made into the handler that decrypts it."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from core_pdf.impl.spec.exceptions import PdfDecryptionError, PdfError, PdfUnsupportedError
from core_pdf.impl.spec.s_07_security.standard import (
    StandardSecurityHandler,
    create_standard_security_handler,
)
from core_pdf.impl.spec.s_07_syntax.resolver import ObjectResolver
from core_pdf.impl.spec.s_07_syntax.types import Decipher, PdfDict
from core_pdf.impl.spec.types import PdfByteBuffer, PdfReference
lazy from core_pdf.impl.spec.s_07_security.pdf_mac import (
    requires_pdf_mac,
    validate_pdf_mac_extension,
    validate_pdf_mac_if_present,
)


def initialize_document_security(
    data: PdfByteBuffer,
    trailer: PdfDict,
    resolver: ObjectResolver,
    password: str | bytes,
    *,
    handler_factory: Callable[
        [Sequence[object], PdfDict, str | bytes], StandardSecurityHandler
    ] = create_standard_security_handler,
) -> Decipher | None:
    encrypt_ref = trailer.get("Encrypt")
    if encrypt_ref is None:
        if "AuthCode" in trailer:
            raise PdfUnsupportedError("AuthCode requires an encrypted document")
        return None

    encrypt_dict = resolver.resolve_dict(encrypt_ref)
    if not isinstance(encrypt_dict, dict):
        raise PdfUnsupportedError("Invalid Encrypt dictionary")

    docid: object = trailer.get("ID")
    if isinstance(docid, PdfReference):
        docid = resolver.resolve(docid)
    if not isinstance(docid, (list, tuple)) or len(docid) == 0:
        raise PdfUnsupportedError("Invalid trailer ID array")
    docid_list: Sequence[object] = docid

    security_handler = handler_factory(docid_list, encrypt_dict, password)
    has_pdf_mac = validate_pdf_mac_if_present(data, trailer, security_handler)
    decipher = security_handler.decrypt
    if has_pdf_mac:
        resolver.decipher = decipher
        catalog = resolver.resolve(trailer.get("Root"))
        if not isinstance(catalog, dict):
            raise PdfUnsupportedError("invalid trailer Root dictionary")
        validate_pdf_mac_extension(iso_declarations(resolver, catalog))
    elif security_handler.config.pdf_mac_required:
        # Bit 13 of /P is zero and there is no MAC: one was taken off a document that
        # declares the extension, and none was ever asked for in a document that does not.
        resolver.decipher = decipher
        try:
            catalog = resolver.resolve(trailer.get("Root"))
            declarations = (
                iso_declarations(resolver, catalog) if isinstance(catalog, dict) else None
            )
        except PdfError:
            declarations = None
        if requires_pdf_mac(security_handler, declarations):
            raise PdfDecryptionError("Invalid PDF MAC")
    return decipher


def iso_declarations(resolver: ObjectResolver, catalog: PdfDict) -> object:
    """What the ISO_ entry of the catalog's Extensions dictionary holds (7.12.2)."""
    extensions = resolver.resolve(catalog.get("Extensions"))
    declarations: object = None
    if isinstance(extensions, dict):
        declarations = resolver.resolve(extensions.get("ISO_"))
    if isinstance(declarations, list):
        declarations = [resolver.resolve(value) for value in declarations]
    return declarations


__all__ = ("initialize_document_security",)
