# SPDX-License-Identifier: AGPL-3.0-only

"""ISO 32000-2 7.6.4: the standard security handler: passwords, file keys and crypt filters."""

from __future__ import annotations

import stringprep
import struct
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import md5, sha256, sha384, sha512
from types import MappingProxyType
from typing import Literal
lazy import secrets
lazy from hmac import compare_digest

from core_pdf.impl.spec.citations import cites
from core_pdf.impl.spec.exceptions import (
    PdfInvalidPermissionsError,
    PdfParseError,
    PdfPasswordError,
    PdfUnsupportedError,
)
from core_pdf.impl.spec.s_07_syntax.types import PdfDict
from core_pdf.impl.spec.s_07_syntax_primitives.coercion import (
    coerce_to_bytes,
    decoded_name,
    is_pdf_null,
    require_pdf_integer,
)
from core_pdf.impl.spec.types import MISSING, PdfReference
lazy from core_pdf.impl.crypto.ciphers import (
    aes_cbc_decrypt,
    aes_cbc_decrypt_damaged,
    aes_cbc_encrypt,
    aes_ecb_decrypt,
    aes_gcm_decrypt,
    aes_gcm_encrypt,
    rc4_crypt,
)

CryptMethod = Literal["V2", "AESV2", "AESV3", "AESV4"]
PasswordKind = Literal["user", "owner"]

PASSWORD_PADDING = (
    b"\x28\xbf\x4e\x5e\x4e\x75\x8a\x41\x64\x00\x4e\x56\xff\xfa\x01\x08"
    b"\x2e\x2e\x00\xb6\xd0\x68\x3e\x80\x2f\x0c\xa9\xfe\x64\x53\x69\x7a"
)
SASLPREP_PROHIBITED: tuple[tuple[Callable[[str], bool], str], ...] = (
    (stringprep.in_table_c12, "non-ASCII space character"),
    (stringprep.in_table_c21, "ASCII control character"),
    (stringprep.in_table_c22, "non-ASCII control character"),
    (stringprep.in_table_c3, "private use character"),
    (stringprep.in_table_c4, "non-character code point"),
    (stringprep.in_table_c5, "surrogate code point"),
    (stringprep.in_table_c6, "character inappropriate for plain text"),
    (stringprep.in_table_c7, "character inappropriate for canonical representation"),
    (stringprep.in_table_c8, "character that may change display properties"),
    (stringprep.in_table_c9, "tagging character"),
    (stringprep.in_table_a1, "unassigned code point"),
)

# ISO 32000-2 Table 20: the Length of a V 2 key is a multiple of 8 from 40 to 128.
SUPPORTED_RC4_KEY_BITS = tuple(range(40, 129, 8))
REVISION_3_PERMISSION_BITS = (9, 10, 11, 12)
PDF_MAC_PERMISSION_BIT = 13
PDF_MAC_PERMISSION_MASK = 1 << (PDF_MAC_PERMISSION_BIT - 1)


@dataclass(frozen=True, slots=True)
class StandardSecurityConfig:
    version: int
    revision: int
    permissions: int
    owner_entry: bytes
    user_entry: bytes
    length_bits: int
    document_id: bytes
    encrypt_metadata: bool
    stream_filter: str
    string_filter: str
    embedded_file_filter: str
    crypt_filters: Mapping[str, CryptMethod]
    owner_encrypted_key: bytes
    user_encrypted_key: bytes
    encrypted_permissions: bytes
    kdf_salt: bytes | None = None
    pdf_mac_required: bool = False


@dataclass(frozen=True, slots=True)
class StandardSecurityHandler:
    # The file key stays out of any repr, and so out of logs and tracebacks.
    config: StandardSecurityConfig
    file_key: bytes = field(repr=False)
    password_kind: PasswordKind = field(default="user", repr=False)
    # False for a file read although its /Perms does not match its /P.
    permissions_valid: bool = field(default=True, repr=False)

    def crypt_method(self, attrs: PdfDict | None, name: str | None) -> CryptMethod | None:
        config = self.config
        if config.version in (1, 2):
            return "V2"

        default_stream_filter = config.stream_filter
        if attrs is not None:
            object_type = decoded_name(attrs.get("Type"))
            if not config.encrypt_metadata and object_type == "Metadata":
                return None
            if object_type == "EmbeddedFile":
                default_stream_filter = config.embedded_file_filter

        if name is None:
            name = (
                stream_crypt_filter_name(attrs, default_stream_filter)
                if attrs is not None
                else config.string_filter
            )
        return resolve_crypt_method(name, config.crypt_filters)

    def encrypt(
        self,
        object_number: int,
        generation_number: int,
        data: bytes,
        attrs: PdfDict | None = None,
        name: str | None = None,
    ) -> bytes:
        """The inverse of decrypt. AES output differs each call, as each has a random IV."""
        match self.crypt_method(attrs, name):
            case None:
                return data
            case "V2":
                return rc4_crypt(self.object_key(object_number, generation_number), data)
            case "AESV2":
                key = self.object_key(object_number, generation_number, b"sAlT")
                return encrypt_aes_cbc(key, data)
            case "AESV3":
                return encrypt_aes_cbc(self.file_key, data)
            case "AESV4":
                return aes_gcm_encrypt(self.file_key, data)

    def decrypt(
        self,
        object_number: int,
        generation_number: int,
        data: bytes,
        attrs: PdfDict | None = None,
        name: str | None = None,
    ) -> bytes:
        match self.crypt_method(attrs, name):
            case None:
                return data
            case "V2":
                return rc4_crypt(self.object_key(object_number, generation_number), data)
            case "AESV2":
                key = self.object_key(object_number, generation_number, b"sAlT")
                return aes_cbc_decrypt(key, data[:16], data[16:], use_padding=True)
            case "AESV3":
                return aes_cbc_decrypt(self.file_key, data[:16], data[16:], use_padding=True)
            case "AESV4":
                return aes_gcm_decrypt(self.file_key, data)

    def decrypt_damaged(
        self,
        object_number: int,
        generation_number: int,
        data: bytes,
        attrs: PdfDict | None = None,
        name: str | None = None,
    ) -> bytes | None:
        """What decrypts of data that decrypt refused: under AES-CBC, the whole blocks after
        the initialization vector, with padding that is not valid left on. None under a
        method with nothing to salvage: AES-GCM authenticates what it decrypts, and data
        that fails its tag is not to be used."""
        match self.crypt_method(attrs, name):
            case "AESV2":
                key = self.object_key(object_number, generation_number, b"sAlT")
            case "AESV3":
                key = self.file_key
            case _:
                return None
        return aes_cbc_decrypt_damaged(key, data)

    def object_key(self, object_number: int, generation_number: int, extra: bytes = b"") -> bytes:
        seed = (
            self.file_key
            + struct.pack("<L", object_number)[:3]
            + struct.pack("<L", generation_number)[:2]
            + extra
        )
        return md5(seed).digest()[: min(len(seed), 16)]


def encrypt_aes_cbc(key: bytes, data: bytes) -> bytes:
    initialization_vector = secrets.token_bytes(16)
    return initialization_vector + aes_cbc_encrypt(
        key, initialization_vector, data, use_padding=True
    )


def create_standard_security_handler(
    document_id: Sequence[object],
    params: PdfDict,
    password: str | bytes = "",
    *,
    conforming_permissions: bool = True,
    verify_permissions: bool = True,
) -> StandardSecurityHandler:
    """The handler of the encryption dictionary params, authenticated with password.

    conforming_permissions holds the dictionary to the rule that revision 2 clears no
    permission revision 3 added. The permissions enter the key as they are written
    whichever revision wrote them, so a reader that only decrypts need not refuse a file
    over it, and passes False.

    A /Perms that does not match /P means the permissions were altered, and the file is
    refused. With verify_permissions False it is read, and the handler says so in
    permissions_valid: for a caller that must read what another reader reads.
    """
    filter_name = decoded_name(params.get("Filter"))
    if filter_name is None:
        raise PdfUnsupportedError("Invalid encryption dictionary")
    if filter_name in {"Adobe.PubSec", "PubSec"}:
        raise PdfUnsupportedError("Public-key encryption is not supported")
    if filter_name != "Standard":
        raise PdfUnsupportedError(f"Unsupported encryption filter: {filter_name}")

    try:
        version = require_pdf_integer(params.get("V"))
    except ValueError as exc:
        raise PdfUnsupportedError("Invalid encryption dictionary") from exc
    supported_revisions = supported_revisions_for_version(version)
    if supported_revisions is None:
        raise PdfUnsupportedError(f"Unsupported standard encryption algorithm V={version}")

    try:
        config = parse_config(
            document_id,
            params,
            version,
            supported_revisions,
            conforming_permissions=conforming_permissions,
        )
    except (TypeError, ValueError) as exc:
        raise PdfUnsupportedError("Invalid encryption dictionary") from exc
    authenticated = authenticate(config, password)
    if authenticated is None:
        raise PdfPasswordError("Incorrect password")
    file_key, password_kind = authenticated
    permissions_valid = config.revision < 5 or validate_permissions(config, file_key)
    if not permissions_valid and verify_permissions:
        raise PdfInvalidPermissionsError("Invalid encryption permissions", password_kind)
    return StandardSecurityHandler(config, file_key, password_kind, permissions_valid)


def parse_config(
    document_id: Sequence[object],
    params: PdfDict,
    version: int,
    supported_revisions: tuple[int, ...],
    *,
    conforming_permissions: bool = True,
) -> StandardSecurityConfig:
    revision = required_int(params, "R")
    if revision not in supported_revisions:
        raise ValueError(f"unsupported Standard Security revision R={revision} for V={version}")

    raw_permissions = params.get("P", MISSING)
    if raw_permissions is MISSING or raw_permissions is None:
        raise ValueError("missing encryption permissions")
    permissions = parse_int(raw_permissions, "P")
    if not -(1 << 31) <= permissions <= (1 << 32) - 1:
        raise ValueError("encryption permissions are outside the 32-bit range")
    if permissions < 0:
        permissions += 1 << 32

    # Whether bit 13 is zero where ISO 32004 reads it. Only a document that uses that
    # extension requires a MAC by it (pdf_mac.requires_pdf_mac): in any other, bit 13 is one
    # of the reserved bits a reader ignores (ISO 32000-2 7.6.4.2), which some writers clear.
    pdf_mac_supported_version = version in (5, 6)
    pdf_mac_required = pdf_mac_supported_version and not (permissions & PDF_MAC_PERMISSION_MASK)

    if conforming_permissions and version == 1 and revision == 2:
        revision_3_required = any(
            permissions & (1 << (bit_position - 1)) == 0
            for bit_position in REVISION_3_PERMISSION_BITS
        )
        if revision_3_required:
            raise ValueError(
                "Standard Security V=1 permissions require R=3 when any "
                "revision-3 permission is cleared, got R=2"
            )

    entry_length = 32 if revision <= 4 else 48
    owner_entry = required_bytes(params, "O", entry_length)
    user_entry = required_bytes(params, "U", entry_length)
    first_document_id = coerce_to_bytes(document_id[0]) if document_id else b""

    raw_length = params.get("Length", MISSING)
    if raw_length is MISSING:
        match version:
            case 1 | 2:
                length_bits = 40
            case 4:
                length_bits = 128
            case 5 | 6:
                length_bits = 256
            case _:
                raise ValueError(f"encryption key length is not defined for V={version}")
    else:
        length_bits = parse_int(raw_length, "Length")

    match version:
        case 1:
            if length_bits != 40:
                raise ValueError(f"invalid V=1 encryption key length: {length_bits}")
        case 2:
            if length_bits not in SUPPORTED_RC4_KEY_BITS:
                raise ValueError(f"invalid V=2 encryption key length: {length_bits}")
        case 4:
            if length_bits != 128:
                raise ValueError(f"invalid V=4 encryption key length: {length_bits}")
        case 5 | 6:
            if length_bits != 256:
                raise ValueError(f"invalid V={version} encryption key length: {length_bits}")

    encrypt_metadata = True
    stream_filter = "Identity"
    string_filter = "Identity"
    embedded_file_filter = "Identity"
    crypt_filters: Mapping[str, CryptMethod] = MappingProxyType({})
    owner_encrypted_key = b""
    user_encrypted_key = b""
    encrypted_permissions = b""
    kdf_salt: bytes | None = None

    if version in (4, 5, 6):
        (encrypt_metadata, stream_filter, string_filter, embedded_file_filter, crypt_filters) = (
            parse_crypt_filters(params, version)
        )
    if version in (5, 6):
        owner_encrypted_key = required_bytes(params, "OE", 32)
        user_encrypted_key = required_bytes(params, "UE", 32)
        encrypted_permissions = required_bytes(params, "Perms", 16)

        raw_kdf_salt = params.get("KDFSalt", MISSING)
        if raw_kdf_salt is not MISSING:
            kdf_salt = required_bytes(params, "KDFSalt", 32)
    elif params.get("KDFSalt", MISSING) is not MISSING:
        raise ValueError("KDFSalt requires encryption algorithm V >= 5")

    return StandardSecurityConfig(
        version=version,
        revision=revision,
        permissions=permissions,
        owner_entry=owner_entry,
        user_entry=user_entry,
        length_bits=length_bits,
        document_id=first_document_id,
        encrypt_metadata=encrypt_metadata,
        stream_filter=stream_filter,
        string_filter=string_filter,
        embedded_file_filter=embedded_file_filter,
        crypt_filters=crypt_filters,
        owner_encrypted_key=owner_encrypted_key,
        user_encrypted_key=user_encrypted_key,
        encrypted_permissions=encrypted_permissions,
        kdf_salt=kdf_salt,
        pdf_mac_required=pdf_mac_required,
    )


def parse_crypt_filters(
    params: PdfDict, version: int
) -> tuple[bool, str, str, str, Mapping[str, CryptMethod]]:
    raw_filters = params.get("CF", MISSING)
    if raw_filters is MISSING:
        filters: PdfDict = {}
    elif isinstance(raw_filters, dict):
        filters = raw_filters
    else:
        raise ValueError("invalid crypt filter dictionary")

    match version:
        case 4:
            allowed_methods = {"V2", "AESV2"}
        case 5:
            allowed_methods = {"AESV3"}
        case 6:
            allowed_methods = {"AESV4"}
        case _:
            raise ValueError(f"crypt filters are not defined for V={version}")
    crypt_filters: dict[str, CryptMethod] = {}
    for raw_name, raw_config in filters.items():
        filter_name = name(raw_name)
        if not filter_name:
            raise ValueError("invalid crypt filter name")
        if filter_name == "Identity":
            continue
        if filter_name != "StdCF":
            raise ValueError(f"unsupported Standard Security crypt filter: {filter_name}")
        if not isinstance(raw_config, dict):
            raise ValueError(f"invalid crypt filter dictionary: {raw_name!r}")
        filter_config = raw_config

        raw_type = filter_config.get("Type", MISSING)
        if raw_type is not MISSING and name(raw_type) != "CryptFilter":
            raise ValueError(f"invalid crypt filter type: {filter_name}")

        method_name = name(filter_config.get("CFM", "None"))
        if method_name not in allowed_methods:
            raise ValueError(f"unknown crypt filter method: {method_name}")

        auth_event = name(filter_config.get("AuthEvent", "DocOpen"))
        if auth_event != "DocOpen":
            raise ValueError(f"unsupported Standard Security authorization event: {auth_event}")

        raw_filter_length = filter_config.get("Length", MISSING)
        expected_filter_length = 32 if method_name in {"AESV3", "AESV4"} else 16
        if raw_filter_length is not MISSING:
            filter_length = parse_int(raw_filter_length, "CF/Length")
            if filter_length != expected_filter_length:
                raise ValueError(f"invalid {method_name} crypt filter length: {filter_length}")

        crypt_filters[filter_name] = method_name  # type: ignore[assignment]  # ty: ignore[invalid-assignment]

    if version == 6 and "AESV4" not in crypt_filters.values():
        raise ValueError("V=6 requires at least one AESV4 crypt filter")

    raw_stream_filter = params.get("StmF", MISSING)
    stream_filter = name("Identity" if raw_stream_filter is MISSING else raw_stream_filter)
    raw_string_filter = params.get("StrF", MISSING)
    string_filter = name("Identity" if raw_string_filter is MISSING else raw_string_filter)
    raw_embedded_file_filter = params.get("EFF", MISSING)
    embedded_file_filter = name(
        stream_filter if raw_embedded_file_filter is MISSING else raw_embedded_file_filter
    )

    for field_name, filter_name in (
        ("StmF", stream_filter),
        ("StrF", string_filter),
        ("EFF", embedded_file_filter),
    ):
        if not filter_name:
            raise ValueError(f"invalid {field_name} crypt filter")
        if filter_name != "Identity" and filter_name not in crypt_filters:
            raise ValueError(f"undefined {field_name} crypt filter: {filter_name}")

    encrypt_metadata = params.get("EncryptMetadata", MISSING)
    if encrypt_metadata is MISSING:
        encrypt_metadata = True
    if type(encrypt_metadata) is not bool:
        raise ValueError("invalid encryption metadata flag")
    return (
        encrypt_metadata,
        stream_filter,
        string_filter,
        embedded_file_filter,
        MappingProxyType(crypt_filters),
    )


def stream_crypt_filter_name(attrs: PdfDict, default_filter: str) -> str:
    # The filter list can be a reference, which decryption cannot resolve while it reads. A
    # stream's own crypt filter is then not looked for, and the default applies.
    if any(
        decoded_name(key) in {"Filter", "DecodeParms"} and isinstance(value, PdfReference)
        for key, value in attrs.items()
    ):
        return default_filter
    # Only the Crypt filter and its own parameters are looked for. What else the two
    # entries hold, and whether they agree in length, is for whatever decodes the stream:
    # a stream is decrypted whether or not its filters can then be applied.
    raw_filters = attrs.get("Filter")
    if is_pdf_null(raw_filters):
        raw_filters = attrs.get("FFilter")
    filters = raw_filters if isinstance(raw_filters, (list, tuple)) else [raw_filters]
    crypt_indexes = [index for index, item in enumerate(filters) if decoded_name(item) == "Crypt"]
    if not crypt_indexes:
        return default_filter
    if len(crypt_indexes) != 1 or crypt_indexes[0] != 0:
        raise PdfParseError("Crypt must be the first and only Crypt stream filter")

    params = attrs.get("DecodeParms")
    if is_pdf_null(params):
        params = attrs.get("FDecodeParms")
    if isinstance(params, (list, tuple)):
        params = params[0] if params else None
    elif len(filters) > 1 and not is_pdf_null(params):
        raise PdfParseError("invalid stream decode parameters")
    if is_pdf_null(params):
        return "Identity"
    if not isinstance(params, dict):
        raise PdfParseError("invalid Crypt filter params")
    raw_name = params.get("Name")
    if is_pdf_null(raw_name):
        return "Identity"
    filter_name = decoded_name(raw_name)
    if filter_name is None:
        raise PdfParseError("invalid Crypt filter name")
    return filter_name


def resolve_crypt_method(name: str, crypt_filters: Mapping[str, CryptMethod]) -> CryptMethod | None:
    if name == "Identity":
        return None
    method = crypt_filters.get(name)
    if method is None:
        raise PdfUnsupportedError(f"Undefined crypt filter: {name}")
    return method


def authenticate(
    config: StandardSecurityConfig, password: str | bytes
) -> tuple[bytes, PasswordKind] | None:
    match config.revision:
        case 2 | 3 | 4:
            return authenticate_legacy(config, password)
        case 5 | 6 | 7:
            return authenticate_modern(config, password)
        case _:
            raise ValueError(f"unsupported Standard Security revision R={config.revision}")


def authenticate_legacy(
    config: StandardSecurityConfig, password: str | bytes
) -> tuple[bytes, PasswordKind] | None:
    password_bytes = legacy_password_bytes(password)
    # The owner password comes first, because a file may use one password for both.
    owner_key = legacy_owner_key(password_bytes, config.revision, config.length_bits)
    if config.revision == 2:
        user_password = rc4_crypt(owner_key, config.owner_entry)
    else:
        user_password = rc4_cascade(owner_key, config.owner_entry, range(19, -1, -1))
    key = authenticate_legacy_user(config, user_password)
    if key is not None:
        return key, "owner"
    key = authenticate_legacy_user(config, password_bytes)
    return None if key is None else (key, "user")


def legacy_password_bytes(password: str | bytes) -> bytes:
    if isinstance(password, bytes):
        return password
    try:
        return password.encode("latin-1")
    except UnicodeEncodeError:
        return password.encode("utf-8")


def legacy_owner_key(password: bytes, revision: int, length_bits: int) -> bytes:
    digest = md5(pad_password(password)).digest()
    key_length = 5
    if revision >= 3:
        digest = md5_50_rounds(digest)
        key_length = length_bits // 8
    return digest[:key_length]


def authenticate_legacy_user(config: StandardSecurityConfig, password: bytes) -> bytes | None:
    key = legacy_file_key(config, password)
    expected = legacy_user_entry(config, key)
    if config.revision == 2:
        valid = compare_digest(expected, config.user_entry)
    else:
        valid = compare_digest(expected[:16], config.user_entry[:16])
    return key if valid else None


def legacy_file_key(config: StandardSecurityConfig, password: bytes) -> bytes:
    digest = md5(pad_password(password))
    digest.update(config.owner_entry)
    digest.update(struct.pack("<L", config.permissions))
    digest.update(config.document_id)
    if config.revision >= 4 and not config.encrypt_metadata:
        digest.update(b"\xff\xff\xff\xff")
    result = digest.digest()
    key_length = 5
    if config.revision >= 3:
        key_length = config.length_bits // 8
        result = md5_50_rounds(result, key_length)
    return result[:key_length]


def legacy_user_entry(config: StandardSecurityConfig, key: bytes) -> bytes:
    if config.revision == 2:
        return rc4_crypt(key, PASSWORD_PADDING)
    digest = md5(PASSWORD_PADDING)
    digest.update(config.document_id)
    result = rc4_crypt(key, digest.digest())
    result = rc4_cascade(key, result, range(1, 20))
    return result + result


def pad_password(password: bytes) -> bytes:
    return (password + PASSWORD_PADDING)[:32]


def md5_50_rounds(digest: bytes, keep: int = 16) -> bytes:
    for _ in range(50):
        digest = md5(digest[:keep]).digest()
    return digest


def rc4_cascade(key: bytes, data: bytes, indexes: range) -> bytes:
    for index in indexes:
        data = rc4_crypt(bytes(byte ^ index for byte in key), data)
    return data


def authenticate_modern(
    config: StandardSecurityConfig, password: str | bytes
) -> tuple[bytes, PasswordKind] | None:
    try:
        password_bytes = normalize_password(password, config.revision)
    except ValueError:
        # SASLprep has no form for this string (7.6.4.3.3), so no writer that prepares its
        # passwords made the file with it. One that does not hashed the UTF-8 as it was,
        # which is what the same password given as bytes is, and what pypdf then tries.
        assert isinstance(password, str)
        password_bytes = password.encode("utf-8", "surrogatepass")[:127]
    owner_hash = config.owner_entry[:32]
    owner_validation_salt = config.owner_entry[32:40]
    owner_key_salt = config.owner_entry[40:]
    user_hash = config.user_entry[:32]
    user_validation_salt = config.user_entry[32:40]
    user_key_salt = config.user_entry[40:]

    password_hash = compute_password_hash(
        config.revision, password_bytes, owner_validation_salt, config.user_entry
    )
    if compare_digest(password_hash, owner_hash):
        password_hash = compute_password_hash(
            config.revision, password_bytes, owner_key_salt, config.user_entry
        )
        file_key = aes_cbc_decrypt(
            password_hash, bytes(16), config.owner_encrypted_key, use_padding=False
        )
        return file_key, "owner"

    password_hash = compute_password_hash(config.revision, password_bytes, user_validation_salt)
    if compare_digest(password_hash, user_hash):
        password_hash = compute_password_hash(config.revision, password_bytes, user_key_salt)
        file_key = aes_cbc_decrypt(
            password_hash, bytes(16), config.user_encrypted_key, use_padding=False
        )
        return file_key, "user"
    return None


def validate_permissions(config: StandardSecurityConfig, file_key: bytes) -> bool:
    decrypted = aes_ecb_decrypt(file_key, config.encrypted_permissions)
    metadata_flag = b"T" if config.encrypt_metadata else b"F"
    expected = struct.pack("<L", config.permissions) + (b"\xff" * 4) + metadata_flag + b"adb"
    return compare_digest(decrypted[:12], expected)


def normalize_password(password: str | bytes, revision: int) -> bytes:
    if isinstance(password, bytes):
        return password[:127]
    if revision in (6, 7) and password:
        password = saslprep(password)
    return password.encode("utf-8")[:127]


@cites(
    "Adobe ExtensionLevel 3",
    extension="ADBE/1.7/3",
    rule="revision 5 password hash (AES-256 before revision 6)",
)
def compute_password_hash(
    revision: int, password: bytes, salt: bytes, vector: bytes | None = None
) -> bytes:
    if revision == 5:
        digest = sha256(password)
        digest.update(salt)
        if vector is not None:
            digest.update(vector)
        return digest.digest()
    return r6_password_hash(password, salt[:8], vector)


@cites(
    "ISO 32000-2", "7.6.4.3.4", introduced="2.0", rule="revision 6 password hash (Algorithm 2.B)"
)
def r6_password_hash(password: bytes, salt: bytes, vector: bytes | None = None) -> bytes:
    initial_hash = sha256(password)
    initial_hash.update(salt)
    if vector is not None:
        initial_hash.update(vector)
    result = initial_hash.digest()
    hashes = (sha256, sha384, sha512)
    round_number = last_byte = 0
    while round_number < 64 or last_byte > round_number - 32:
        repeated = (password + result + (vector or b"")) * 64
        encrypted = aes_cbc_encrypt(result[:16], result[16:32], repeated, use_padding=False)
        next_hash = hashes[bytes_mod_3(encrypted[:16])]
        result = next_hash(encrypted).digest()
        last_byte = encrypted[-1]
        round_number += 1
    return result[:32]


def bytes_mod_3(value: bytes) -> int:
    return sum(byte % 3 for byte in value) % 3


def saslprep(data: str) -> str:
    in_table_c12 = stringprep.in_table_c12
    in_table_b1 = stringprep.in_table_b1
    data = "".join(
        "\u0020" if in_table_c12(char) else char for char in data if not in_table_b1(char)
    )
    data = unicodedata.ucd_3_2_0.normalize("NFKC", data)
    if not data:
        return data

    for char in data:
        for in_table, description in SASLPREP_PROHIBITED:
            if in_table(char):
                raise ValueError(f"SASLprep: {description}")

    in_table_d1 = stringprep.in_table_d1
    if any(in_table_d1(char) for char in data):
        if any(stringprep.in_table_d2(char) for char in data):
            raise ValueError(
                "SASLprep: string with RandALCat characters must not contain LCat characters"
            )
        if not in_table_d1(data[0]) or not in_table_d1(data[-1]):
            raise ValueError(
                "SASLprep: string with RandALCat characters must start and end with "
                "RandALCat characters"
            )
    return data


@cites("ISO 32003", extension="ISO_/2.0/32003", rule="V 6 and R 7: AES-256-GCM")
def supported_revisions_for_version(version: int) -> tuple[int, ...] | None:
    match version:
        case 1:
            return (2, 3)
        case 2:
            return (3,)
        case 4:
            return (4,)
        case 5:
            return (5, 6)
        case 6:
            return (7,)
        case _:
            return None


def required_int(params: PdfDict, key: str) -> int:
    raw_value = params.get(key)
    if raw_value is None:
        raise ValueError(f"missing encryption dictionary value {key}")
    return parse_int(raw_value, key)


def required_bytes(params: PdfDict, key: str, length: int) -> bytes:
    raw_value = params.get(key, MISSING)
    if raw_value is MISSING or raw_value is None:
        raise ValueError(f"missing encryption dictionary value {key}")
    try:
        value = coerce_to_bytes(raw_value)
    except TypeError as exc:
        raise ValueError(f"invalid encryption dictionary value {key}") from exc
    if len(value) != length:
        raise ValueError(f"invalid encryption dictionary value {key}: expected {length} bytes")
    return value


def parse_int(value: object, field_name: str) -> int:
    return require_pdf_integer(value, f"invalid encryption dictionary value {field_name}")


def name(value: object) -> str:
    return decoded_name(value, "") or ""


__all__ = (
    "PasswordKind",
    "StandardSecurityHandler",
    "StandardSecurityConfig",
    "create_standard_security_handler",
    "saslprep",
)
