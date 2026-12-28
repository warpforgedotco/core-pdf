# Ported from pypdf 7.4.2's _encryption.py, Copyright (c) 2022, exiledkingcc, under its
# BSD-style license.
"""pypdf's encryption, statement for statement, on the facade's objects and crypt providers.

A writer encrypts with it, so an encrypted file holds the entry and the objects pypdf's holds.
A reader decrypts with core-pdf; the checks at the end of the module are those pypdf makes of
an /Encrypt dictionary when a reader opens.
"""

from __future__ import annotations

import hashlib
import secrets
import stringprep
import struct
import unicodedata
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any

from ._crypt_providers import (
    CryptAES,
    CryptBase,
    CryptIdentity,
    CryptRC4,
    aes_cbc_decrypt,
    aes_cbc_encrypt,
    aes_ecb_decrypt,
    aes_ecb_encrypt,
    rc4_decrypt,
    rc4_encrypt,
)
from .errors import PdfReadError
from .generic import (
    ArrayObject,
    BooleanObject,
    ByteStringObject,
    DictionaryObject,
    NameObject,
    NullObject,
    NumberObject,
    PdfObject,
    StreamObject,
    TextStringObject,
    create_string_object,
    logger_warning,
)
lazy from ._generic_content import ContentStream


class CryptFilter:
    def __init__(self, stm_crypt: CryptBase, str_crypt: CryptBase, ef_crypt: CryptBase) -> None:
        self.stm_crypt = stm_crypt
        self.str_crypt = str_crypt
        self.ef_crypt = ef_crypt

    def encrypt_object(self, obj: PdfObject) -> PdfObject:
        if isinstance(obj, ByteStringObject):
            data = self.str_crypt.encrypt(obj.original_bytes)
            obj = ByteStringObject(data)
        elif isinstance(obj, TextStringObject):
            data = self.str_crypt.encrypt(obj.get_encoded_bytes())
            obj = ByteStringObject(data)
        elif isinstance(obj, StreamObject):
            obj2 = StreamObject()
            obj2.update(obj)
            data = obj.get_data() if isinstance(obj, ContentStream) else obj._data
            obj2.set_data(self.stm_crypt.encrypt(data))
            for key, value in obj.items():
                obj2[key] = self.encrypt_object(value)
            obj = obj2
        elif isinstance(obj, DictionaryObject):
            obj2 = DictionaryObject()  # type: ignore[assignment]
            for key, value in obj.items():
                obj2[key] = self.encrypt_object(value)
            obj = obj2
        elif isinstance(obj, ArrayObject):
            obj = ArrayObject(self.encrypt_object(x) for x in obj)
        return obj

    def decrypt_object(self, obj: PdfObject, *, strict: bool = True) -> PdfObject:
        if isinstance(obj, (ByteStringObject, TextStringObject)):
            data = self.str_crypt.decrypt(obj.original_bytes, strict=strict)
            obj = create_string_object(data)
        elif isinstance(obj, StreamObject):
            obj._data = self.stm_crypt.decrypt(obj._data, strict=strict)
            for key, value in obj.items():
                obj[key] = self.decrypt_object(value, strict=strict)
        elif isinstance(obj, DictionaryObject):
            for key, value in obj.items():
                obj[key] = self.decrypt_object(value, strict=strict)
        elif isinstance(obj, ArrayObject):
            for i in range(len(obj)):
                obj[i] = self.decrypt_object(obj[i], strict=strict)
        return obj


_PADDING = b"(\xbfN^Nu\x8aAd\x00NV\xff\xfa\x01\x08..\x00\xb6\xd0h>\x80/\x0c\xa9\xfedSiz"


def _padding(data: bytes) -> bytes:
    return (data + _PADDING)[:32]


_SASLPREP_PROHIBITED_CHECKS = (
    (stringprep.in_table_c12, "non-ASCII space character"),
    (stringprep.in_table_c21, "ASCII control character"),
    (stringprep.in_table_c22, "non-ASCII control character"),
    (stringprep.in_table_c3, "private use character"),
    (stringprep.in_table_c4, "non-character code point"),
    (stringprep.in_table_c5, "surrogate code point"),
    (stringprep.in_table_c6, "inappropriate for plain text"),
    (stringprep.in_table_c7, "inappropriate for canonical representation"),
    (stringprep.in_table_c8, "change display properties/deprecated"),
    (stringprep.in_table_c9, "tagging character"),
    (stringprep.in_table_a1, "unassigned code point"),
)


class AlgV4:
    @staticmethod
    def compute_key(
        password: bytes,
        revision: int,
        key_size: int,
        owner_password_entry: bytes,
        permissions: int,
        id1_entry: bytes,
        encrypt_metadata: bool,
    ) -> bytes:
        a = _padding(password)
        u_hash = hashlib.md5(a)
        u_hash.update(owner_password_entry)
        u_hash.update(struct.pack("<I", permissions))
        u_hash.update(id1_entry)
        if revision >= 4 and (not encrypt_metadata):
            u_hash.update(b"\xff\xff\xff\xff")
        u_hash_digest = u_hash.digest()
        length = key_size // 8
        if revision >= 3:
            for _ in range(50):
                u_hash_digest = hashlib.md5(u_hash_digest[:length]).digest()
        return u_hash_digest[:length]

    @staticmethod
    def compute_owner_password_value_key(
        owner_password: bytes, revision: int, key_size: int
    ) -> bytes:
        a = _padding(owner_password)
        o_hash_digest = hashlib.md5(a).digest()
        if revision >= 3:
            for _ in range(50):
                o_hash_digest = hashlib.md5(o_hash_digest).digest()
        return o_hash_digest[: key_size // 8]

    @staticmethod
    def compute_owner_password_value(rc4_key: bytes, user_password: bytes, revision: int) -> bytes:
        a = _padding(user_password)
        rc4_enc = rc4_encrypt(rc4_key, a)
        if revision >= 3:
            for i in range(1, 20):
                key = bytes(x ^ i for x in rc4_key)
                rc4_enc = rc4_encrypt(key, rc4_enc)
        return rc4_enc

    @staticmethod
    def compute_user_password_value(key: bytes, revision: int, id1_entry: bytes) -> bytes:
        if revision <= 2:
            return rc4_encrypt(key, _PADDING)
        u_hash = hashlib.md5(_PADDING)
        u_hash.update(id1_entry)
        rc4_enc = rc4_encrypt(key, u_hash.digest())
        for i in range(1, 20):
            rc4_key = bytes(x ^ i for x in key)
            rc4_enc = rc4_encrypt(rc4_key, rc4_enc)
        return _padding(rc4_enc)

    @staticmethod
    def verify_user_password(
        user_password: bytes,
        revision: int,
        key_size: int,
        owner_password_entry: bytes,
        user_password_entry: bytes,
        permissions: int,
        id1_entry: bytes,
        encrypt_metadata: bool,
    ) -> bytes:
        key = AlgV4.compute_key(
            user_password,
            revision,
            key_size,
            owner_password_entry,
            permissions,
            id1_entry,
            encrypt_metadata,
        )
        user_password_value = AlgV4.compute_user_password_value(key, revision, id1_entry)
        if revision >= 3:
            user_password_value = user_password_value[:16]
            user_password_entry = user_password_entry[:16]
        if user_password_value != user_password_entry:
            key = b""
        return key

    @staticmethod
    def verify_owner_password(
        owner_password: bytes,
        revision: int,
        key_size: int,
        owner_password_entry: bytes,
        user_password_entry: bytes,
        permissions: int,
        id1_entry: bytes,
        encrypt_metadata: bool,
    ) -> bytes:
        rc4_key = AlgV4.compute_owner_password_value_key(owner_password, revision, key_size)
        if revision <= 2:
            user_password = rc4_decrypt(rc4_key, owner_password_entry)
        else:
            user_password = owner_password_entry
            for i in range(19, -1, -1):
                key = bytes(x ^ i for x in rc4_key)
                user_password = rc4_decrypt(key, user_password)
        return AlgV4.verify_user_password(
            user_password,
            revision,
            key_size,
            owner_password_entry,
            user_password_entry,
            permissions,
            id1_entry,
            encrypt_metadata,
        )


class AlgV5:
    @staticmethod
    def verify_owner_password(
        revision: int,
        password: bytes,
        owner_password_value: bytes,
        owner_encryption_value: bytes,
        user_password_value: bytes,
    ) -> bytes:
        password = password[:127]
        if (
            AlgV5.calculate_hash(
                revision, password, owner_password_value[32:40], user_password_value[:48]
            )
            != owner_password_value[:32]
        ):
            return b""
        iv = bytes(0 for _ in range(16))
        tmp_key = AlgV5.calculate_hash(
            revision, password, owner_password_value[40:48], user_password_value[:48]
        )
        return aes_cbc_decrypt(tmp_key, iv, owner_encryption_value)

    @staticmethod
    def verify_user_password(
        revision: int, password: bytes, user_password_value: bytes, user_encryption_value: bytes
    ) -> bytes:
        password = password[:127]
        if (
            AlgV5.calculate_hash(revision, password, user_password_value[32:40], b"")
            != user_password_value[:32]
        ):
            return b""
        iv = bytes(0 for _ in range(16))
        tmp_key = AlgV5.calculate_hash(revision, password, user_password_value[40:48], b"")
        return aes_cbc_decrypt(tmp_key, iv, user_encryption_value)

    @staticmethod
    def calculate_hash(revision: int, password: bytes, salt: bytes, udata: bytes) -> bytes:
        k = hashlib.sha256(password + salt + udata).digest()
        if revision < 6:
            return k
        count = 0
        while True:
            count += 1
            k1 = password + k + udata
            e = aes_cbc_encrypt(k[:16], k[16:32], k1 * 64)
            hash_fn = (hashlib.sha256, hashlib.sha384, hashlib.sha512)[sum(e[:16]) % 3]
            k = hash_fn(e).digest()
            if count >= 64 and e[-1] <= count - 32:
                break
        return k[:32]

    @staticmethod
    def verify_perms(
        key: bytes, permissions_value: bytes, permissions: int, encrypt_metadata: bool
    ) -> bool:
        b8 = b"T" if encrypt_metadata else b"F"
        p1 = struct.pack("<I", permissions) + b"\xff\xff\xff\xff" + b8 + b"adb"
        p2 = aes_ecb_decrypt(key, permissions_value)
        return p1 == p2[:12]

    @staticmethod
    def generate_values(
        revision: int,
        user_password: bytes,
        owner_password: bytes,
        key: bytes,
        permissions: int,
        encrypt_metadata: bool,
    ) -> dict[Any, Any]:
        user_password = user_password[:127]
        owner_password = owner_password[:127]
        user_password_value, user_encryption_value = AlgV5.compute_user_password_value(
            revision, user_password, key
        )
        owner_password_value, owner_encryption_value = AlgV5.compute_owner_password_value(
            revision, owner_password, key, user_password_value
        )
        permissions_value = AlgV5.compute_permissions_value(key, permissions, encrypt_metadata)
        return {
            "/U": user_password_value,
            "/UE": user_encryption_value,
            "/O": owner_password_value,
            "/OE": owner_encryption_value,
            "/Perms": permissions_value,
        }

    @staticmethod
    def compute_user_password_value(
        revision: int, password: bytes, key: bytes
    ) -> tuple[bytes, bytes]:
        random_bytes = secrets.token_bytes(16)
        val_salt = random_bytes[:8]
        key_salt = random_bytes[8:]
        user_password_value = (
            AlgV5.calculate_hash(revision, password, val_salt, b"") + val_salt + key_salt
        )
        tmp_key = AlgV5.calculate_hash(revision, password, key_salt, b"")
        iv = bytes(0 for _ in range(16))
        user_encryption_value = aes_cbc_encrypt(tmp_key, iv, key)
        return (user_password_value, user_encryption_value)

    @staticmethod
    def compute_owner_password_value(
        revision: int, password: bytes, key: bytes, user_password_value: bytes
    ) -> tuple[bytes, bytes]:
        random_bytes = secrets.token_bytes(16)
        val_salt = random_bytes[:8]
        key_salt = random_bytes[8:]
        owner_password_value = (
            AlgV5.calculate_hash(revision, password, val_salt, user_password_value)
            + val_salt
            + key_salt
        )
        tmp_key = AlgV5.calculate_hash(revision, password, key_salt, user_password_value[:48])
        iv = bytes(0 for _ in range(16))
        owner_encryption_value = aes_cbc_encrypt(tmp_key, iv, key)
        return (owner_password_value, owner_encryption_value)

    @staticmethod
    def compute_permissions_value(key: bytes, permissions: int, encrypt_metadata: bool) -> bytes:
        b8 = b"T" if encrypt_metadata else b"F"
        rr = secrets.token_bytes(4)
        data = struct.pack("<I", permissions) + b"\xff\xff\xff\xff" + b8 + b"adb" + rr
        return aes_ecb_encrypt(key, data)


class PasswordType(IntEnum):
    NOT_DECRYPTED = 0
    USER_PASSWORD = 1
    OWNER_PASSWORD = 2


def _saslprep(password: str) -> str:
    mapped: list[str] = []
    for character in password:
        if stringprep.in_table_b1(character):
            continue
        if stringprep.in_table_c12(character):
            mapped.append(" ")
        else:
            mapped.append(character)
    password = "".join(mapped)
    password = unicodedata.normalize("NFKC", password)
    for character in password:
        for check, description in _SASLPREP_PROHIBITED_CHECKS:
            if check(character):
                raise ValueError(f"SASLprep: {description} U+{ord(character):04X}")
    has_r_and_al = False
    has_l = False
    for character in password:
        if stringprep.in_table_d1(character):
            has_r_and_al = True
        if stringprep.in_table_d2(character):
            has_l = True
    if has_r_and_al:
        if has_l:
            raise ValueError(
                "SASLprep: string with RandALCat characters must not contain LCat characters"
            )
        if not stringprep.in_table_d1(password[0]) or not stringprep.in_table_d1(password[-1]):
            raise ValueError(
                "SASLprep: string with RandALCat characters must start "
                "and end with RandALCat characters"
            )
    return password


class EncryptAlgorithm(tuple, Enum):
    RC4_40 = (1, 2, 40)
    RC4_128 = (2, 3, 128)
    AES_128 = (4, 4, 128)
    AES_256_R5 = (5, 5, 256)
    AES_256 = (5, 6, 256)


@dataclass
class EncryptionValues:
    owner_password_value: bytes = b""
    user_password_value: bytes = b""
    owner_encryption_value: bytes = b""
    user_encryption_value: bytes = b""
    permissions_value: bytes = b""


def _get_entry(
    dictionary: DictionaryObject,
    key: str,
    *,
    expected_types: tuple[type, ...],
    type_name: str,
    default: Any | None = None,
    required: bool = False,
) -> Any:
    value = dictionary.get(key, NullObject()).get_object()
    if isinstance(value, NullObject):
        if required:
            raise PdfReadError(f"{key} entry of the encryption dictionary is missing")
        return default
    if not isinstance(value, expected_types):
        raise PdfReadError(f"{key} entry of the encryption dictionary is not a {type_name}")
    return value


def _get_crypt_filter(filters: DictionaryObject, name: str) -> DictionaryObject:
    crypt_filter = filters.get(name, NullObject()).get_object()
    if not isinstance(crypt_filter, DictionaryObject):
        raise PdfReadError(f"Crypt filter {name} is missing from /CF or not a dictionary")
    return crypt_filter


class Encryption:
    def __init__(
        self,
        version: int,
        revision: int,
        key_size: int,
        permissions: int,
        entry: DictionaryObject,  # noqa: ARG002
        encrypt_metadata: bool,
        first_id_entry: bytes,
        stream_filter: str,
        string_filter: str,
        embedded_file_filter: str,
        values: EncryptionValues | None,
    ) -> None:
        self.version = version
        self.revision = revision
        self.key_size = key_size
        self.permissions = (permissions + 4294967296) % 4294967296
        self.encrypt_metadata = encrypt_metadata
        self.id1_entry = first_id_entry
        self.stream_filter = stream_filter
        self.string_filter = string_filter
        self.embedded_file_filter = embedded_file_filter
        self.values: EncryptionValues = values or EncryptionValues()
        self._password_type = PasswordType.NOT_DECRYPTED
        self._key: bytes | None = None
        self._are_permissions_valid: bool = True

    def is_decrypted(self) -> bool:
        return self._password_type != PasswordType.NOT_DECRYPTED

    def encrypt_object(self, obj: PdfObject, idnum: int, generation: int) -> PdfObject:
        if not self._is_encryption_object(obj):
            return obj
        cf = self._make_crypt_filter(idnum, generation)
        return cf.encrypt_object(obj)

    def decrypt_object(
        self, obj: PdfObject, idnum: int, generation: int, *, strict: bool = True
    ) -> PdfObject:
        if not self._is_encryption_object(obj):
            return obj
        cf = self._make_crypt_filter(idnum, generation)
        return cf.decrypt_object(obj, strict=strict)

    @staticmethod
    def _is_encryption_object(obj: PdfObject) -> bool:
        return isinstance(
            obj, (ByteStringObject, TextStringObject, StreamObject, ArrayObject, DictionaryObject)
        )

    def _make_crypt_filter(self, idnum: int, generation: int) -> CryptFilter:
        pack1 = (idnum & 16777215).to_bytes(3, "little")
        pack2 = (generation & 65535).to_bytes(2, "little")
        assert self._key
        key = self._key
        if self.version <= 4:
            n = 5 if self.version == 1 else self.key_size // 8
            key_data = key[:n] + pack1 + pack2
            key_hash = hashlib.md5(key_data)
            rc4_key = key_hash.digest()[: min(n + 5, 16)]
            key_hash.update(b"sAlT")
            aes128_key = key_hash.digest()[: min(n + 5, 16)]
        else:
            rc4_key = b""
            aes128_key = b""
        aes256_key = key
        crypts: dict[str, CryptBase] = {}
        for method in (self.stream_filter, self.string_filter, self.embedded_file_filter):
            if method not in crypts:
                crypts[method] = self._get_crypt(method, rc4_key, aes128_key, aes256_key)
        return CryptFilter(
            crypts[self.stream_filter],
            crypts[self.string_filter],
            crypts[self.embedded_file_filter],
        )

    @staticmethod
    def _get_crypt(method: str, rc4_key: bytes, aes128_key: bytes, aes256_key: bytes) -> CryptBase:
        if method == "/AESV2":
            return CryptAES(aes128_key)
        if method == "/AESV3":
            return CryptAES(aes256_key)
        if method == "/Identity":
            return CryptIdentity()
        return CryptRC4(rc4_key)

    def _encode_password(self, password: bytes | str, *, strict: bool = False) -> bytes:
        if isinstance(password, str):
            if self.version >= 5:
                try:
                    password = _saslprep(password)
                except (ValueError, IndexError) as exception:
                    if strict:
                        raise ValueError(
                            f"Password SASLprep normalization failed: {exception}"
                        ) from exception
                    logger_warning(
                        "SASLprep normalization failed, using plain UTF-8: %(err)s",
                        source=__name__,
                        err=str(exception),
                    )
                pwd = password.encode("utf-8")
            else:
                try:
                    pwd = password.encode("latin-1")
                except UnicodeEncodeError:
                    pwd = password.encode("utf-8")
        else:
            pwd = password
        return pwd

    def verify(self, password: bytes | str, *, strict: bool = False) -> PasswordType:
        pwd = self._encode_password(password, strict=strict)
        key, rc = self.verify_v4(pwd) if self.version <= 4 else self.verify_v5(pwd)
        if rc != PasswordType.NOT_DECRYPTED:
            self._password_type = rc
            self._key = key
        return rc

    def verify_v4(self, password: bytes) -> tuple[bytes, PasswordType]:
        key = AlgV4.verify_owner_password(
            password,
            self.revision,
            self.key_size,
            self.values.owner_password_value,
            self.values.user_password_value,
            self.permissions,
            self.id1_entry,
            self.encrypt_metadata,
        )
        if key:
            return (key, PasswordType.OWNER_PASSWORD)
        key = AlgV4.verify_user_password(
            password,
            self.revision,
            self.key_size,
            self.values.owner_password_value,
            self.values.user_password_value,
            self.permissions,
            self.id1_entry,
            self.encrypt_metadata,
        )
        if key:
            return (key, PasswordType.USER_PASSWORD)
        return (b"", PasswordType.NOT_DECRYPTED)

    def verify_v5(self, password: bytes) -> tuple[bytes, PasswordType]:
        key = AlgV5.verify_owner_password(
            self.revision,
            password,
            self.values.owner_password_value,
            self.values.owner_encryption_value,
            self.values.user_password_value,
        )
        rc = PasswordType.OWNER_PASSWORD
        if not key:
            key = AlgV5.verify_user_password(
                self.revision,
                password,
                self.values.user_password_value,
                self.values.user_encryption_value,
            )
            rc = PasswordType.USER_PASSWORD
        if not key:
            return (b"", PasswordType.NOT_DECRYPTED)
        self._are_permissions_valid = AlgV5.verify_perms(
            key, self.values.permissions_value, self.permissions, self.encrypt_metadata
        )
        if not self._are_permissions_valid:
            logger_warning("ignore '/Perms' verify failed", source=__name__)
        return (key, rc)

    def write_entry(
        self, user_password: str, owner_password: str | None, *, strict: bool = False
    ) -> DictionaryObject:
        user_pwd = self._encode_password(user_password, strict=strict)
        owner_pwd = self._encode_password(owner_password, strict=strict) if owner_password else None
        if owner_pwd is None:
            owner_pwd = user_pwd
        if self.version <= 4:
            self.compute_values_v4(user_pwd, owner_pwd)
        else:
            self._key = secrets.token_bytes(self.key_size // 8)
            values = AlgV5.generate_values(
                self.revision,
                user_pwd,
                owner_pwd,
                self._key,
                self.permissions,
                self.encrypt_metadata,
            )
            self.values.owner_password_value = values["/O"]
            self.values.user_password_value = values["/U"]
            self.values.owner_encryption_value = values["/OE"]
            self.values.user_encryption_value = values["/UE"]
            self.values.permissions_value = values["/Perms"]
        dict_obj = DictionaryObject()
        dict_obj[NameObject("/V")] = NumberObject(self.version)
        dict_obj[NameObject("/R")] = NumberObject(self.revision)
        dict_obj[NameObject("/Length")] = NumberObject(self.key_size)
        dict_obj[NameObject("/P")] = NumberObject(self.permissions)
        dict_obj[NameObject("/Filter")] = NameObject("/Standard")
        dict_obj[NameObject("/O")] = ByteStringObject(self.values.owner_password_value)
        dict_obj[NameObject("/U")] = ByteStringObject(self.values.user_password_value)
        if self.version >= 4:
            std_cf = DictionaryObject()
            std_cf[NameObject("/AuthEvent")] = NameObject("/DocOpen")
            std_cf[NameObject("/CFM")] = NameObject(self.stream_filter)
            std_cf[NameObject("/Length")] = NumberObject(self.key_size // 8)
            cf = DictionaryObject()
            cf[NameObject("/StdCF")] = std_cf
            dict_obj[NameObject("/CF")] = cf
            dict_obj[NameObject("/StmF")] = NameObject("/StdCF")
            dict_obj[NameObject("/StrF")] = NameObject("/StdCF")
        if self.version >= 5:
            dict_obj[NameObject("/OE")] = ByteStringObject(self.values.owner_encryption_value)
            dict_obj[NameObject("/UE")] = ByteStringObject(self.values.user_encryption_value)
            dict_obj[NameObject("/Perms")] = ByteStringObject(self.values.permissions_value)
        return dict_obj

    def compute_values_v4(self, user_password: bytes, owner_password: bytes) -> None:
        rc4_key = AlgV4.compute_owner_password_value_key(
            owner_password, self.revision, self.key_size
        )
        owner_password_value = AlgV4.compute_owner_password_value(
            rc4_key, user_password, self.revision
        )
        key = AlgV4.compute_key(
            user_password,
            self.revision,
            self.key_size,
            owner_password_value,
            self.permissions,
            self.id1_entry,
            self.encrypt_metadata,
        )
        user_password_value = AlgV4.compute_user_password_value(key, self.revision, self.id1_entry)
        self._key = key
        self.values.owner_password_value = owner_password_value
        self.values.user_password_value = user_password_value

    @staticmethod
    def read(encryption_entry: DictionaryObject, first_id_entry: bytes) -> Encryption:
        if encryption_entry.get("/Filter") != "/Standard":
            raise NotImplementedError("only Standard PDF encryption handler is available")
        if "/SubFilter" in encryption_entry:
            raise NotImplementedError("/SubFilter NOT supported")
        stm_filter = "/V2"
        str_filter = "/V2"
        ef_filter = "/V2"
        alg_ver = encryption_entry.get("/V", 0)
        if alg_ver not in (1, 2, 3, 4, 5):
            raise NotImplementedError(f"Encryption V={alg_ver} NOT supported")
        stm_crypt_filter: DictionaryObject | None = None
        if alg_ver >= 4:
            filters = encryption_entry.get("/CF", DictionaryObject()).get_object()
            if not isinstance(filters, DictionaryObject):
                raise PdfReadError("/CF entry of the encryption dictionary is not a dictionary")
            stm_filter = _get_entry(
                encryption_entry,
                "/StmF",
                expected_types=(str,),
                type_name="name",
                default="/Identity",
            )
            str_filter = _get_entry(
                encryption_entry,
                "/StrF",
                expected_types=(str,),
                type_name="name",
                default="/Identity",
            )
            ef_filter = _get_entry(
                encryption_entry,
                "/EFF",
                expected_types=(str,),
                type_name="name",
                default=stm_filter,
            )
            if stm_filter != "/Identity":
                stm_crypt_filter = _get_crypt_filter(filters, stm_filter)
                stm_filter = _get_entry(
                    stm_crypt_filter,
                    "/CFM",
                    expected_types=(str,),
                    type_name="name",
                    default="/None",
                )
            if str_filter != "/Identity":
                str_filter = _get_entry(
                    _get_crypt_filter(filters, str_filter),
                    "/CFM",
                    expected_types=(str,),
                    type_name="name",
                    default="/None",
                )
            if ef_filter != "/Identity":
                ef_filter = _get_entry(
                    _get_crypt_filter(filters, ef_filter),
                    "/CFM",
                    expected_types=(str,),
                    type_name="name",
                    default="/None",
                )
            allowed_methods = ("/Identity", "/V2", "/AESV2", "/AESV3")
            if stm_filter not in allowed_methods:
                raise NotImplementedError(f"StmF Method {stm_filter} NOT supported!")
            if str_filter not in allowed_methods:
                raise NotImplementedError(f"StrF Method {str_filter} NOT supported!")
            if ef_filter not in allowed_methods:
                raise NotImplementedError(f"EFF Method {ef_filter} NOT supported!")
        alg_rev = int(
            _get_entry(
                encryption_entry,
                "/R",
                expected_types=(int, float),
                type_name="number",
                required=True,
            )
        )
        perm_flags = int(
            _get_entry(
                encryption_entry,
                "/P",
                expected_types=(int, float),
                type_name="number",
                required=True,
            )
        )
        key_bits = int(
            _get_entry(
                encryption_entry,
                "/Length",
                expected_types=(int, float),
                type_name="number",
                default=40,
            )
        )
        if alg_ver == 4 and stm_filter == "/AESV2" and (stm_crypt_filter is not None):
            key_bits = (
                int(
                    _get_entry(
                        stm_crypt_filter,
                        "/Length",
                        expected_types=(int, float),
                        type_name="number",
                        default=16,
                    )
                )
                * 8
            )
        encrypt_metadata = encryption_entry.get("/EncryptMetadata", NullObject()).get_object()
        if isinstance(encrypt_metadata, BooleanObject):
            encrypt_metadata = encrypt_metadata.value
        else:
            if not isinstance(encrypt_metadata, NullObject):
                logger_warning(
                    "Ignoring non-boolean /EncryptMetadata entry of the encryption dictionary",
                    source=__name__,
                )
            encrypt_metadata = True
        string_types = (ByteStringObject, TextStringObject)
        empty_string = ByteStringObject()
        values = EncryptionValues(
            owner_password_value=_get_entry(
                encryption_entry,
                "/O",
                expected_types=string_types,
                type_name="string",
                required=True,
            ).original_bytes,
            user_password_value=_get_entry(
                encryption_entry,
                "/U",
                expected_types=string_types,
                type_name="string",
                required=True,
            ).original_bytes,
            owner_encryption_value=_get_entry(
                encryption_entry,
                "/OE",
                expected_types=string_types,
                type_name="string",
                default=empty_string,
            ).original_bytes,
            user_encryption_value=_get_entry(
                encryption_entry,
                "/UE",
                expected_types=string_types,
                type_name="string",
                default=empty_string,
            ).original_bytes,
            permissions_value=_get_entry(
                encryption_entry,
                "/Perms",
                expected_types=string_types,
                type_name="string",
                default=empty_string,
            ).original_bytes,
        )
        return Encryption(
            version=alg_ver,
            revision=alg_rev,
            key_size=key_bits,
            permissions=perm_flags,
            encrypt_metadata=encrypt_metadata,
            first_id_entry=first_id_entry,
            values=values,
            string_filter=str_filter,
            stream_filter=stm_filter,
            embedded_file_filter=ef_filter,
            entry=encryption_entry,
        )

    @staticmethod
    def make(alg: EncryptAlgorithm, permissions: int, first_id_entry: bytes) -> Encryption:
        alg_ver, alg_rev, key_bits = alg
        stm_filter, str_filter, ef_filter = ("/V2", "/V2", "/V2")
        if alg == EncryptAlgorithm.AES_128:
            stm_filter, str_filter, ef_filter = ("/AESV2", "/AESV2", "/AESV2")
        elif alg in (EncryptAlgorithm.AES_256_R5, EncryptAlgorithm.AES_256):
            stm_filter, str_filter, ef_filter = ("/AESV3", "/AESV3", "/AESV3")
        return Encryption(
            version=alg_ver,
            revision=alg_rev,
            key_size=key_bits,
            permissions=permissions,
            encrypt_metadata=True,
            first_id_entry=first_id_entry,
            values=None,
            string_filter=str_filter,
            stream_filter=stm_filter,
            embedded_file_filter=ef_filter,
            entry=DictionaryObject(),
        )


# The checks pypdf's Encryption.read makes when a reader opens, with its errors and warnings.
def check_encryption_entry(entry: Any) -> None:
    """Check an /Encrypt dictionary as pypdf reads it."""
    if entry.get("/Filter") != "/Standard":
        raise NotImplementedError("only Standard PDF encryption handler is available")
    if "/SubFilter" in entry:
        raise NotImplementedError("/SubFilter NOT supported")
    version = entry.get("/V", 0)
    if version not in (1, 2, 3, 4, 5):
        raise NotImplementedError(f"Encryption V={version} NOT supported")
    name, number, string = (str,), (int, float), (ByteStringObject, TextStringObject)
    stream_crypt_filter = None
    stream_method = "/V2"
    if version >= 4:
        # /CF is needed only to look up named crypt filters, which default to /Identity.
        filters = entry.get("/CF", DictionaryObject()).get_object()
        if not isinstance(filters, DictionaryObject):
            raise PdfReadError("/CF entry of the encryption dictionary is not a dictionary")
        stream_filter = _get_entry(
            entry, "/StmF", expected_types=name, type_name="name", default="/Identity"
        )
        string_filter = _get_entry(
            entry, "/StrF", expected_types=name, type_name="name", default="/Identity"
        )
        file_filter = _get_entry(
            entry, "/EFF", expected_types=name, type_name="name", default=stream_filter
        )
        methods = []
        for index, filter_name in enumerate((stream_filter, string_filter, file_filter)):
            method = filter_name
            if filter_name != "/Identity":
                crypt_filter = _get_crypt_filter(filters, filter_name)
                if index == 0:
                    stream_crypt_filter = crypt_filter
                method = _get_entry(
                    crypt_filter, "/CFM", expected_types=name, type_name="name", default="/None"
                )
            methods.append(method)
        stream_method = methods[0]
        allowed = ("/Identity", "/V2", "/AESV2", "/AESV3")
        for label, method in zip(("StmF", "StrF", "EFF"), methods, strict=True):
            if method not in allowed:
                raise NotImplementedError(f"{label} Method {method} NOT supported!")
    _get_entry(entry, "/R", expected_types=number, type_name="number", required=True)
    _get_entry(entry, "/P", expected_types=number, type_name="number", required=True)
    _get_entry(entry, "/Length", expected_types=number, type_name="number", default=40)
    if version == 4 and stream_method == "/AESV2" and stream_crypt_filter is not None:
        _get_entry(
            stream_crypt_filter, "/Length", expected_types=number, type_name="number", default=16
        )
    encrypt_metadata = entry.get("/EncryptMetadata", NullObject()).get_object()
    if not isinstance(encrypt_metadata, (BooleanObject, NullObject)):
        logger_warning(
            "Ignoring non-boolean /EncryptMetadata entry of the encryption dictionary",
            source=__name__,
        )
    for key in ("/O", "/U"):
        _get_entry(entry, key, expected_types=string, type_name="string", required=True)
    for key in ("/OE", "/UE", "/Perms"):
        _get_entry(entry, key, expected_types=string, type_name="string")


def encrypts_metadata(entry: Any) -> bool:
    """/EncryptMetadata as pypdf reads it: anything but a boolean is true."""
    value = entry.get("/EncryptMetadata", NullObject()).get_object()
    return value.value if isinstance(value, BooleanObject) else True


def check_file_identifier(identifier: Any) -> bool:
    """Warn, as pypdf does, about a trailer /ID it cannot take its first entry from.

    Whether the /ID is usable; pypdf uses an empty identifier in place of a malformed one.
    """
    if isinstance(identifier, ArrayObject) and identifier:
        if isinstance(identifier[0].get_object(), (ByteStringObject, TextStringObject)):
            return True
        logger_warning("Ignoring non-string first /ID entry of the trailer", source=__name__)
        return False
    if not isinstance(identifier, NullObject):
        logger_warning("Ignoring malformed /ID entry of the trailer", source=__name__)
        return False
    return True


__all__ = (
    "AlgV4",
    "AlgV5",
    "CryptAES",
    "CryptBase",
    "CryptFilter",
    "CryptIdentity",
    "CryptRC4",
    "EncryptAlgorithm",
    "Encryption",
    "EncryptionValues",
    "PasswordType",
    "_saslprep",
)
