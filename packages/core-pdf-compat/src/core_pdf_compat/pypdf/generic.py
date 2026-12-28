"""pypdf's object types, converted to and from core-pdf's parsed objects.

Each type writes and hashes itself with pypdf's own methods, so a saved file holds the bytes
pypdf's holds. core-pdf reads the objects through to_core.
"""

from __future__ import annotations

import binascii
import codecs
import functools
import hashlib
import inspect
import logging
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import log10
from struct import iter_unpack
from typing import Any, ClassVar, Self, cast

from core_pdf.impl.base.types import PdfName, PdfReference, PdfString
from core_pdf.impl.recovery.lexer import BareKeyword
from core_pdf.impl.spec.s_07_syntax.stream import PdfStream
from core_pdf_compat.pypdf._configuration import get_configuration
lazy from core_pdf_compat.pypdf.constants import FilterTypes, StreamAttributes
lazy from core_pdf_compat.pypdf.errors import (
    STREAM_TRUNCATED_PREMATURELY,
    LimitReachedError,
    PdfReadError,
    PdfStreamError,
)

logger = logging.getLogger(__name__)

WHITESPACES = (b"\x00", b"\t", b"\n", b"\f", b"\r", b" ")
# The logger of what reading an object warns about: the reading module's, as before the
# readers moved into their classes.
_READ_SOURCE = "core_pdf_compat.pypdf._generic_read"


def logger_warning(message: str, *, source: str, **values: Any) -> None:
    """pypdf's: every warning of its readers is logged from here, its values by name."""
    if values:
        logging.getLogger(source).warning(message, values)
    else:
        logging.getLogger(source).warning(message)


# clone, replicate, write_to_stream and the hash functions are pypdf's, Copyright (c) 2006,
# Mathieu Fenniak, under its BSD-style license.
class PdfObject:
    hash_func: Callable[..., Any] = hashlib.sha1
    # Declared, not defaulted: as in pypdf, a direct object has no indirect_reference.
    indirect_reference: IndirectObject | None

    def hash_bin(self) -> int:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement .hash_bin() so far"
        )

    def hash_value_data(self) -> bytes:
        return f"{self}".encode()

    def hash_value(self) -> bytes:
        return (
            f"{self.__class__.__name__}:{self.hash_func(self.hash_value_data()).hexdigest()}"
        ).encode()

    def replicate(self, pdf_dest: Any) -> Any:
        return self.clone(pdf_dest)

    def clone(
        self,
        pdf_dest: Any,
        force_duplicate: bool = False,
        ignore_fields: Sequence[str | int] | None = (),
    ) -> Any:
        raise NotImplementedError(f"{self.__class__.__name__} does not implement .clone so far")

    def _reference_clone(self, clone: Any, pdf_dest: Any, force_duplicate: bool = False) -> Any:
        """Reference the clone within the _objects of pdf_dest, only if this object has an
        indirect_reference attribute; a clone already referenced there is left as it is.
        """
        if not hasattr(self, "indirect_reference"):
            # Direct object: nothing to reference.
            return clone
        try:
            if (
                not force_duplicate
                and clone.indirect_reference is not None
                and clone.indirect_reference.pdf == pdf_dest
            ):
                return clone
        except MemoryError:
            raise
        except Exception:  # noqa: BLE001, S110
            pass
        ind = self.indirect_reference
        generation = 0
        if (
            pdf_dest.incremental
            and ind is not None
            and ind.pdf == pdf_dest._reader
            and ind.idnum <= len(pdf_dest._objects)
        ):
            # Keep the number and generation the incremental source uses for this object.
            i = ind.idnum
            generation = ind.generation
        else:
            i = len(pdf_dest._objects) + 1
        if ind is not None:
            if id(ind.pdf) not in pdf_dest._id_translated:
                pdf_dest._id_translated[id(ind.pdf)] = {}
                pdf_dest._id_translated[id(ind.pdf)]["PreventGC"] = ind.pdf
            translation_key = (ind.idnum, ind.generation)
            if not force_duplicate and translation_key in pdf_dest._id_translated[id(ind.pdf)]:
                obj = pdf_dest.get_object(pdf_dest._id_translated[id(ind.pdf)][translation_key])
                assert isinstance(obj, PdfObject), "mypy"
                return obj
            pdf_dest._id_translated[id(ind.pdf)][translation_key] = i
        try:
            pdf_dest._objects[i - 1] = clone
        except IndexError:
            pdf_dest._objects.append(clone)
            i = len(pdf_dest._objects)
        clone.indirect_reference = IndirectObject(i, generation, pdf_dest)
        return clone

    def get_object(self) -> PdfObject | None:
        return self

    def write_to_stream(self, stream: Any) -> None:
        raise NotImplementedError


class NullObject(PdfObject):
    def clone(
        self,
        pdf_dest: Any,
        force_duplicate: bool = False,
        ignore_fields: Sequence[str | int] | None = (),  # noqa: ARG002
    ) -> NullObject:
        if not hasattr(self, "indirect_reference"):
            # Direct object: shortcut, as some arrays consist mostly of nulls.
            return NullObject()
        return cast("NullObject", self._reference_clone(NullObject(), pdf_dest, force_duplicate))

    def hash_bin(self) -> int:
        return hash((self.__class__,))

    def write_to_stream(self, stream: Any) -> None:
        stream.write(b"null")

    @staticmethod
    def read_from_stream(stream: Any) -> NullObject:
        nulltxt = stream.read(4)
        if nulltxt != b"null":
            raise PdfReadError("Could not read Null object")
        return NullObject()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, NullObject)

    def __hash__(self) -> int:
        return self.hash_bin()

    def __repr__(self) -> str:
        return "NullObject"


class BooleanObject(PdfObject):
    value: bool

    def __init__(self, value: Any) -> None:
        self.value = value

    def clone(
        self,
        pdf_dest: Any,
        force_duplicate: bool = False,
        ignore_fields: Sequence[str | int] | None = (),  # noqa: ARG002
    ) -> BooleanObject:
        return cast(
            "BooleanObject",
            self._reference_clone(BooleanObject(self.value), pdf_dest, force_duplicate),
        )

    def hash_bin(self) -> int:
        return hash((self.__class__, self.value))

    def write_to_stream(self, stream: Any) -> None:
        if self.value:
            stream.write(b"true")
        else:
            stream.write(b"false")

    @staticmethod
    def read_from_stream(stream: Any) -> BooleanObject:
        word = stream.read(4)
        if word == b"true":
            return BooleanObject(True)
        if word == b"fals":
            stream.read(1)
            return BooleanObject(False)
        raise PdfReadError("Could not read Boolean object")

    def __eq__(self, o: object, /) -> bool:
        if isinstance(o, BooleanObject):
            return self.value == o.value
        if isinstance(o, bool):
            return self.value == o
        return False

    def __hash__(self) -> int:
        return self.hash_bin()

    def __repr__(self) -> str:
        return "True" if self.value else "False"


class NumberObject(int, PdfObject):
    NumberPattern = re.compile(b"[^+-.0-9]")
    _LENGTH_LIMIT = 64

    def __new__(cls, value: Any) -> Self:
        try:
            return int.__new__(cls, int(value))
        except ValueError:
            logger_warning(
                "NumberObject(%(value)s) invalid; use 0 instead", source=__name__, value=value
            )
            return int.__new__(cls, 0)

    def clone(
        self,
        pdf_dest: Any,
        force_duplicate: bool = False,
        ignore_fields: Sequence[str | int] | None = (),  # noqa: ARG002
    ) -> NumberObject:
        return cast(
            "NumberObject", self._reference_clone(NumberObject(self), pdf_dest, force_duplicate)
        )

    def hash_bin(self) -> int:
        return hash((self.__class__, self.as_numeric()))

    def as_numeric(self) -> int:
        return int(repr(self).encode("utf8"))

    def write_to_stream(self, stream: Any) -> None:
        stream.write(repr(self).encode("utf8"))

    @staticmethod
    def read_from_stream(stream: Any) -> NumberObject | FloatObject:
        num = read_until_regex(
            stream=stream, regex=NumberObject.NumberPattern, length=NumberObject._LENGTH_LIMIT
        )
        if b"." in num:
            return FloatObject(num)
        return NumberObject(num)


FLOAT_WRITE_PRECISION = 8  # shall be min 5 digits max, allow user adj


class FloatObject(float, PdfObject):
    def __new__(cls, value: Any = "0.0", context: Any | None = None) -> Self:  # noqa: ARG004
        try:
            value = float(value)
            return float.__new__(cls, value)
        except MemoryError:
            raise
        except Exception as exception:  # noqa: BLE001
            # If this isn't a valid decimal (happens in malformed PDFs) fall back to 0.
            logger_warning(
                "%(error)s : FloatObject (%(value)s) invalid; use 0.0 instead",
                source=__name__,
                error=exception,
                value=value,
            )
            return float.__new__(cls, 0.0)

    def clone(
        self,
        pdf_dest: Any,
        force_duplicate: bool = False,
        ignore_fields: Sequence[str | int] | None = (),  # noqa: ARG002
    ) -> FloatObject:
        return cast(
            "FloatObject", self._reference_clone(FloatObject(self), pdf_dest, force_duplicate)
        )

    def hash_bin(self) -> int:
        return hash((self.__class__, self.as_numeric()))

    def myrepr(self) -> str:
        if self == 0:
            return "0.0"
        nb = FLOAT_WRITE_PRECISION - int(log10(abs(self)))
        return f"{self:.{max(1, nb)}f}".rstrip("0").rstrip(".")

    def __repr__(self) -> str:
        return self.myrepr()

    def as_numeric(self) -> float:
        return float(self)

    def write_to_stream(self, stream: Any) -> None:
        stream.write(self.myrepr().encode("utf8"))


class NameObject(str, PdfObject):  # noqa: SLOT000
    delimiter_pattern = re.compile(rb"\s+|[\(\)<>\[\]{}/%]")
    prefix = b"/"
    renumber_table: ClassVar[dict[str, bytes]] = {
        **{chr(i): f"#{i:02X}".encode() for i in b"#()<>[]{}/%"},
        **{chr(i): f"#{i:02X}".encode() for i in range(33)},
    }
    CHARSETS = ("utf-8", "gbk", "latin1")
    _LENGTH_LIMIT = 4096

    def clone(
        self,
        pdf_dest: Any,
        force_duplicate: bool = False,
        ignore_fields: Sequence[str | int] | None = (),  # noqa: ARG002
    ) -> NameObject:
        return cast(
            "NameObject", self._reference_clone(NameObject(self), pdf_dest, force_duplicate)
        )

    def hash_bin(self) -> int:
        return hash((self.__class__, self))

    def renumber(self) -> bytes:
        # The facade's own: a name the loop below leaves as it is, under the table pypdf
        # ships (one changed in place is not seen), is written without the loop. The test
        # allocates nothing, where a regular expression allocates a stack for each match.
        if (
            self.renumber_table is _RENUMBER_TABLE
            and str.rstrip(self, _PLAIN_NAME_CHARACTERS) == "/"
        ):
            return str.encode(self, "utf-8")
        out = self[0].encode("utf-8")
        if out != b"/":
            raise PdfStreamError(
                f"Incorrect first char in NameObject, should start with '/': ({self})"
            )
        parts = [out]
        for c in self[1:]:
            if c > "~":
                parts.extend(f"#{x:02X}".encode() for x in c.encode("utf-8"))
            else:
                try:
                    parts.append(self.renumber_table[c])
                except KeyError:
                    parts.append(c.encode("utf-8"))
        return b"".join(parts)

    def _sanitize(self) -> NameObject:
        name = str(self).removeprefix("/")
        name = re.sub(" ", "_", name)
        name = re.sub("[^a-zA-Z0-9_-]", "_", name)
        return NameObject("/" + name)

    def write_to_stream(self, stream: Any) -> None:
        stream.write(self.renumber())

    @staticmethod
    def unnumber(sin: bytes) -> bytes:
        if b"#" not in sin:
            return bytes(sin)
        result = bytearray()
        i = 0
        while i < len(sin):
            if sin[i : i + 1] == b"#":
                try:
                    result.append(int(sin[i + 1 : i + 3], 16))
                    i += 3
                    continue
                except ValueError, IndexError:
                    # If the 2 characters after # can not be converted to hex we change
                    # nothing and carry on.
                    pass
            result.append(sin[i])
            i += 1
        return bytes(result)

    @staticmethod
    def read_from_stream(stream: Any, pdf: Any) -> NameObject:
        name = stream.read(1)
        if name != NameObject.prefix:
            raise PdfReadError("Name read error")
        name += read_until_regex(
            stream=stream, regex=NameObject.delimiter_pattern, length=NameObject._LENGTH_LIMIT
        )
        try:
            # Name objects should represent irregular characters with a '#' followed by
            # the symbol's hex number.
            name = NameObject.unnumber(name)
            for enc in NameObject.CHARSETS:
                try:
                    ret = name.decode(enc)
                    return NameObject(ret)
                except MemoryError:
                    raise
                except Exception:  # noqa: BLE001, S110
                    pass
            raise UnicodeDecodeError("", name, 0, 0, "Code Not Found")
        except (UnicodeEncodeError, UnicodeDecodeError) as exception:
            if not pdf.strict:
                logger_warning(
                    "Illegal character in NameObject (%(name)r), "
                    "you may need to adjust NameObject.CHARSETS",
                    source=_READ_SOURCE,
                    name=name,
                )
                return NameObject(name.decode("charmap"))
            raise PdfReadError(
                f"Illegal character in NameObject ({name!r}). "
                "You may need to adjust NameObject.CHARSETS."
            ) from exception


def _name_bytes(name: str) -> bytes:
    """A name's bytes without its slash. Written names are UTF-8, as in pypdf, so a name read
    from GBK or Latin-1 bytes is written in UTF-8, not in its file's bytes.
    """
    if not name.startswith("/"):
        raise PdfStreamError(f"Incorrect first char in NameObject, should start with '/': ({name})")
    return name[1:].encode("utf-8")


_RENUMBER_TABLE = NameObject.renumber_table
# The characters renumber() writes as they are: none after "~", none in the table, which has
# "/". A name is "/" and then only these when stripping them from its end leaves "/".
_PLAIN_NAME_CHARACTERS = "".join(
    chr(code) for code in range(33, 127) if chr(code) not in _RENUMBER_TABLE
)


class TextStringObject(str, PdfObject):  # noqa: SLOT000
    autodetect_pdfdocencoding: bool
    autodetect_utf16: bool
    utf16_bom: bytes
    _original_bytes: bytes | None

    def __new__(cls, value: Any) -> Self:
        original = value if isinstance(value, bytes) else None
        text = super().__new__(cls, value.decode("charmap") if original is not None else value)
        text._original_bytes = original
        text.autodetect_utf16 = False
        text.autodetect_pdfdocencoding = False
        text.utf16_bom = b""
        if original is not None and original[:2] in {codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE}:
            try:
                decoded = original.decode("utf-16")
            except UnicodeDecodeError as error:
                logger_warning(
                    "%(exception)s; initial string: %(initial_string)r",
                    source=__name__,
                    exception=error,
                    initial_string=error.object,
                )
                decoded = error.object[: error.start].decode("utf-16")
            text = super().__new__(cls, decoded)
            text._original_bytes = original
            text.autodetect_pdfdocencoding = False
            text.autodetect_utf16 = True
            text.utf16_bom = original[:2]
            return text
        try:
            encode_pdfdocencoding(text)
        except UnicodeEncodeError:
            text.autodetect_utf16 = True
            text.utf16_bom = codecs.BOM_UTF16_BE
        else:
            text.autodetect_pdfdocencoding = True
        return text

    def clone(
        self,
        pdf_dest: Any,
        force_duplicate: bool = False,
        ignore_fields: Sequence[str | int] | None = (),  # noqa: ARG002
    ) -> TextStringObject:
        obj = TextStringObject(self)
        obj._original_bytes = self._original_bytes
        obj.autodetect_pdfdocencoding = self.autodetect_pdfdocencoding
        obj.autodetect_utf16 = self.autodetect_utf16
        obj.utf16_bom = self.utf16_bom
        return cast("TextStringObject", self._reference_clone(obj, pdf_dest, force_duplicate))

    def hash_bin(self) -> int:
        return hash((self.__class__, self.original_bytes))

    @property
    def original_bytes(self) -> bytes:
        if self._original_bytes is not None:
            return self._original_bytes
        return self.get_original_bytes()

    def get_original_bytes(self) -> bytes:
        if self.autodetect_utf16:
            if self.utf16_bom == codecs.BOM_UTF16_LE:
                return codecs.BOM_UTF16_LE + self.encode("utf-16le")
            if self.utf16_bom == codecs.BOM_UTF16_BE:
                return codecs.BOM_UTF16_BE + self.encode("utf-16be")
            return self.encode("utf-16be")
        if self.autodetect_pdfdocencoding:
            return encode_pdfdocencoding(self)
        raise Exception("no information about original bytes")

    def get_encoded_bytes(self) -> bytes:
        try:
            if self._original_bytes is not None:
                return self._original_bytes
            if self.autodetect_utf16:
                raise UnicodeEncodeError("", "forced", -1, -1, "")
            bytearr = encode_pdfdocencoding(self)
        except UnicodeEncodeError:
            if self.utf16_bom == codecs.BOM_UTF16_LE:
                bytearr = codecs.BOM_UTF16_LE + self.encode("utf-16le")
            elif self.utf16_bom == codecs.BOM_UTF16_BE:
                bytearr = codecs.BOM_UTF16_BE + self.encode("utf-16be")
            else:
                bytearr = self.encode("utf-16be")
        return bytearr

    def write_to_stream(self, stream: Any) -> None:
        bytearr = self.get_encoded_bytes()
        stream.write(b"(")
        if type(bytearr) is bytes:
            # The facade's own: the writes of pypdf's loop below, each byte's from a table.
            written = _STRING_BYTE_WRITES
            for code in bytearr:
                stream.write(written[code])
        else:
            for c_ in iter_unpack("c", bytearr):
                c = cast(bytes, c_[0])
                if not c.isalnum() and c != b" ":
                    stream.write(b"\\%03o" % ord(c))
                else:
                    stream.write(c)
        stream.write(b")")


# What TextStringObject.write_to_stream writes for each byte: a letter, a digit or a space as
# it is, any other byte as its octal escape.
_STRING_BYTE_WRITES = tuple(
    bytes((code,)) if bytes((code,)).isalnum() or code == ord(" ") else b"\\%03o" % code
    for code in range(256)
)


class ByteStringObject(bytes, PdfObject):
    def clone(
        self,
        pdf_dest: Any,
        force_duplicate: bool = False,
        ignore_fields: Sequence[str | int] | None = (),  # noqa: ARG002
    ) -> ByteStringObject:
        return cast(
            "ByteStringObject",
            self._reference_clone(ByteStringObject(bytes(self)), pdf_dest, force_duplicate),
        )

    def hash_bin(self) -> int:
        return hash((self.__class__, bytes(self)))

    @property
    def original_bytes(self) -> bytes:
        return self

    def write_to_stream(self, stream: Any) -> None:
        stream.write(b"<")
        stream.write(binascii.hexlify(self))
        stream.write(b">")

    def __str__(self) -> str:
        charset_to_try = ["utf-16", *list(NameObject.CHARSETS)]
        for enc in charset_to_try:
            try:
                return self.decode(enc)
            except UnicodeDecodeError:
                pass
        raise PdfReadError("Cannot decode ByteStringObject.")


class ArrayObject(list[Any], PdfObject):
    def replicate(self, pdf_dest: Any) -> ArrayObject:
        arr = cast("ArrayObject", self._reference_clone(ArrayObject(), pdf_dest, False))
        for data in self:
            if hasattr(data, "replicate"):
                arr.append(data.replicate(pdf_dest))
            else:
                arr.append(data)
        return arr

    def clone(
        self,
        pdf_dest: Any,
        force_duplicate: bool = False,
        ignore_fields: Sequence[str | int] | None = (),
    ) -> ArrayObject:
        try:
            if self.indirect_reference.pdf == pdf_dest and not force_duplicate:  # type: ignore[union-attr]  # ty: ignore[unresolved-attribute]
                return self
        except MemoryError:
            raise
        except Exception:  # noqa: BLE001, S110
            pass
        arr = cast(
            "ArrayObject", self._reference_clone(ArrayObject(), pdf_dest, force_duplicate=True)
        )
        for data in self:
            if type(data) in _SCALAR_TYPES:
                # Same as the generic case below, but without the isinstance() checks.
                arr.append(data.clone(pdf_dest, force_duplicate, ignore_fields))
            elif isinstance(data, StreamObject):
                dup = data._reference_clone(
                    data.clone(pdf_dest, force_duplicate, ignore_fields), pdf_dest, force_duplicate
                )
                arr.append(dup.indirect_reference)
            elif isinstance(data, IndirectObject) and isinstance(
                resolved := data.get_object(), StreamObject
            ):
                dup = data._reference_clone(
                    resolved.clone(pdf_dest, force_duplicate=True, ignore_fields=ignore_fields),
                    pdf_dest,
                    force_duplicate,
                )
                arr.append(dup.indirect_reference)
            elif hasattr(data, "clone"):
                arr.append(data.clone(pdf_dest, force_duplicate, ignore_fields))
            else:
                arr.append(data)
        return arr

    def hash_bin(self) -> int:
        return hash((self.__class__, tuple(x.hash_bin() for x in self)))

    def write_to_stream(self, stream: Any) -> None:
        stream.write(b"[")
        for data in self:
            stream.write(b" ")
            data.write_to_stream(stream)
        stream.write(b" ]")

    def items(self) -> Iterable[Any]:
        return enumerate(self)

    def _to_lst(self, lst: Any) -> list[Any]:
        result: list[Any]
        if isinstance(lst, (list, tuple, set)):
            result = list(lst)
        elif isinstance(lst, PdfObject):
            result = [lst]
        elif isinstance(lst, str):
            if lst[0] == "/":
                result = [NameObject(lst)]
            else:
                result = [TextStringObject(lst)]
        elif isinstance(lst, bytes):
            result = [ByteStringObject(lst)]
        else:
            result = [lst]
        return result

    def __add__(self, lst: Any) -> ArrayObject:
        temp = ArrayObject(self)
        temp.extend(self._to_lst(lst))
        return temp

    def __iadd__(self, lst: Any) -> Self:
        self.extend(self._to_lst(lst))
        return self

    def __isub__(self, lst: Any) -> Self:
        for x in self._to_lst(lst):
            try:
                index = self.index(x)
                del self[index]
            except ValueError:
                pass
        return self

    @staticmethod
    def read_from_stream(
        stream: Any,
        pdf: Any,
        forced_encoding: Any = None,
        *,
        parsing_budget: StreamParsingBudget | None = None,
    ) -> ArrayObject:
        arr = ArrayObject()
        tmp = stream.read(1)
        if tmp != b"[":
            raise PdfReadError("Could not read array")
        remaining_elements = get_configuration().array_maximum_element_count
        while True:
            # skip leading whitespace
            tok = stream.read(1)
            while tok.isspace() or tok in WHITESPACES:
                tok = stream.read(1)
            if tok == b"":
                break
            if tok == b"%":
                stream.seek(-1, 1)
                skip_over_comment(stream)
                continue
            # check for array ending
            if tok == b"]":
                break
            remaining_elements = ArrayObject._check_limits(
                remaining_elements=remaining_elements, parsing_budget=parsing_budget
            )
            if tok == b"n":
                # Shortcut for null, as some arrays consist mostly of nulls
                rest = stream.read(3)
                if rest == b"ull":
                    arr.append(NullObject())
                    continue
                stream.seek(-len(rest), 1)
            stream.seek(-1, 1)
            # read and append object
            try:
                obj = read_object(stream, pdf, forced_encoding, parsing_budget=parsing_budget)
            except LimitReachedError:
                # Always propagate security issues.
                raise
            except (MemoryError, RecursionError) as exc:
                raise PdfReadError("Error reading PDF file.") from exc
            arr.append(obj)
        return arr

    @staticmethod
    def _check_limits(
        *, remaining_elements: int, parsing_budget: StreamParsingBudget | None
    ) -> int:
        remaining_elements -= 1
        if remaining_elements < 0:
            raise LimitReachedError("Reached maximum array element count.")
        if parsing_budget is not None:
            parsing_budget.remaining_budget -= 1
            if parsing_budget.remaining_budget < 0:
                raise LimitReachedError("Reached maximum number of tokens.")
        return remaining_elements


# Direct objects of these exact types are neither streams nor references.
_SCALAR_TYPES = frozenset(
    (
        BooleanObject,
        ByteStringObject,
        FloatObject,
        NameObject,
        NullObject,
        NumberObject,
        TextStringObject,
    )
)


# Keys such as /%is_open% hold pypdf's own state, and are never written.
def _is_internal_key(key: str) -> bool:
    return len(key) > 2 and key[1] == "%" and key[-1] == "%"


@functools.cache
def _requires_constructor_arguments(cls: type[DictionaryObject]) -> bool:
    """Whether ``cls`` can only be instantiated with arguments, as pypdf 7.0.0 checks (#4262)."""
    parameters = inspect.signature(cls.__init__).parameters
    return any(
        parameter.default is inspect.Parameter.empty
        and parameter.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        for parameter in list(parameters.values())[1:]
    )


class DictionaryObject(dict[Any, Any], PdfObject):
    def _new_for_clone(self) -> DictionaryObject:
        """A blank instance to receive cloned entries; a class that needs constructor
        arguments, such as an annotation, is made without calling ``__init__``.
        """
        if _requires_constructor_arguments(self.__class__):
            return self.__class__.__new__(self.__class__)
        return self.__class__()

    def replicate(self, pdf_dest: Any) -> DictionaryObject:
        d__ = cast(
            "DictionaryObject", self._reference_clone(self._new_for_clone(), pdf_dest, False)
        )
        for k, v in self.items():
            d__[k.replicate(pdf_dest)] = v.replicate(pdf_dest) if hasattr(v, "replicate") else v
        return d__

    def clone(
        self,
        pdf_dest: Any,
        force_duplicate: bool = False,
        ignore_fields: Sequence[str | int] | None = (),
    ) -> DictionaryObject:
        try:
            if self.indirect_reference.pdf == pdf_dest and not force_duplicate:  # type: ignore[union-attr]  # ty: ignore[unresolved-attribute]
                return self
        except MemoryError:
            raise
        except Exception:  # noqa: BLE001, S110
            pass

        visited: set[tuple[int, int]] = set()  # (idnum, generation)
        d__ = cast(
            "DictionaryObject",
            self._reference_clone(self._new_for_clone(), pdf_dest, force_duplicate),
        )
        if ignore_fields is None:
            ignore_fields = []
        if len(d__.keys()) == 0:
            d__._clone(self, pdf_dest, force_duplicate, ignore_fields, visited)
        return d__

    def _clone(  # noqa: C901, PLR0912
        self,
        src: DictionaryObject,
        pdf_dest: Any,
        force_duplicate: bool,
        ignore_fields: Sequence[str | int] | None,
        visited: set[tuple[int, int]],  # (idnum, generation)
    ) -> None:
        """Update the object from src."""
        # First we remove the ignore_fields that are for a limited number of levels.
        assert ignore_fields is not None
        ignore_fields = list(ignore_fields)
        x = 0
        while x < len(ignore_fields):
            if isinstance(ignore_fields[x], int):
                if cast("int", ignore_fields[x]) <= 0:
                    del ignore_fields[x]
                    del ignore_fields[x]
                    continue
                ignore_fields[x] -= 1  # type: ignore[operator]  # ty: ignore[unsupported-operator]
            x += 1
        # Check if this is a chain list, we need to loop to prevent recur. Only indirect
        # objects are chain nodes: a direct dictionary has no object number for the cycle
        # detection below, so its links are cloned by the generic loop at the end.
        if getattr(src, "indirect_reference", None) is not None and any(
            field not in ignore_fields
            and field in src
            and isinstance(src.raw_get(field), IndirectObject)
            and isinstance(src[field], DictionaryObject)
            and (
                src.get("/Type", None) is None
                or cast("DictionaryObject", src[field]).get("/Type", None) is None
                or src.get("/Type", None) == cast("DictionaryObject", src[field]).get("/Type", None)
            )
            for field in ["/Next", "/Prev", "/N", "/V"]
        ):
            ignore_fields = list(ignore_fields)
            for lst in (("/Next", "/Prev"), ("/N", "/V")):
                for k in lst:
                    objs = []
                    if (
                        k in src
                        and k not in self
                        and isinstance(src.raw_get(k), IndirectObject)
                        and isinstance(src[k], DictionaryObject)
                        # If need to go further the idea is to check that the types are the same.
                        and (
                            src.get("/Type", None) is None
                            or cast("DictionaryObject", src[k]).get("/Type", None) is None
                            or src.get("/Type", None)
                            == cast("DictionaryObject", src[k]).get("/Type", None)
                        )
                    ):
                        cur_obj: DictionaryObject | None = cast("DictionaryObject", src[k])
                        prev_obj: DictionaryObject | None = self
                        while cur_obj is not None:
                            source_reference = getattr(cur_obj, "indirect_reference", None)
                            clon = cast(
                                "DictionaryObject",
                                cur_obj._reference_clone(
                                    cur_obj._new_for_clone(), pdf_dest, force_duplicate
                                ),
                            )
                            # Check to see if we've previously processed our item.
                            if source_reference is not None:
                                source_idnum = source_reference.idnum
                                source_generation = source_reference.generation
                                if (source_idnum, source_generation) in visited:
                                    cur_obj = None
                                    break
                                visited.add((source_idnum, source_generation))
                            objs.append((cur_obj, clon))
                            assert prev_obj is not None
                            clone_reference = getattr(clon, "indirect_reference", None)
                            prev_obj[NameObject(k)] = (
                                clone_reference if clone_reference is not None else clon
                            )
                            prev_obj = clon
                            try:
                                if cur_obj == src:
                                    cur_obj = None
                                else:
                                    next_obj = cur_obj[k]
                                    if isinstance(next_obj, DictionaryObject):
                                        cur_obj = next_obj
                                    else:
                                        cur_obj = None
                            except MemoryError:
                                raise
                            except Exception:  # noqa: BLE001
                                cur_obj = None
                        for s, c in objs:
                            c._clone(s, pdf_dest, force_duplicate, ignore_fields, visited)

        for k, v in src.items():
            if k not in ignore_fields:
                # The type check does not change the result. It only skips the slower
                # isinstance() check for the most common values.
                if type(v) not in _SCALAR_TYPES and isinstance(v, StreamObject):
                    if not hasattr(v, "indirect_reference"):
                        v.indirect_reference = None
                    vv = v.clone(pdf_dest, force_duplicate, ignore_fields)
                    assert vv.indirect_reference is not None
                    self[k.clone(pdf_dest)] = vv.indirect_reference
                elif k not in self:
                    self[NameObject(k)] = (
                        v.clone(pdf_dest, force_duplicate, ignore_fields)
                        if hasattr(v, "clone")
                        else v
                    )

    def hash_bin(self) -> int:
        return hash((self.__class__, tuple(((k, v.hash_bin()) for k, v in self.items()))))

    def write_to_stream(self, stream: Any) -> None:
        stream.write(b"<<\n")
        for key, value in self.items():
            if len(key) > 2 and key[1] == "%" and (key[-1] == "%"):
                continue
            key.write_to_stream(stream)
            stream.write(b" ")
            value.write_to_stream(stream)
            stream.write(b"\n")
        stream.write(b">>")

    def __getitem__(self, key: Any) -> Any:
        return cast(PdfObject, dict.__getitem__(self, key).get_object())

    def __setitem__(self, key: Any, value: Any) -> Any:
        if not isinstance(key, PdfObject):
            raise TypeError("Key must be a PdfObject")
        if not isinstance(value, PdfObject):
            raise TypeError("Value must be a PdfObject")
        return dict.__setitem__(self, key, value)

    def setdefault(self, key: Any, value: Any = None) -> Any:
        if not isinstance(key, PdfObject):
            raise TypeError("Key must be a PdfObject")
        if not isinstance(value, PdfObject):
            raise TypeError("Value must be a PdfObject")
        return dict.setdefault(self, key, value)

    def raw_get(self, key: Any) -> Any:
        return dict.__getitem__(self, key)

    @classmethod
    def _get_next_object_position(
        cls, position_before: int, position_end: int, generations: list[int], pdf: Any
    ) -> int:
        out = position_end
        for generation in generations:
            for x in pdf.xref[generation].values():
                if position_before < x <= position_end:
                    out = min(out, x)
        return out

    @classmethod
    def _read_unsized_from_stream(cls, *, stream: Any, pdf: Any, length: int) -> bytes:
        current_position = stream.tell()
        # Determine stream size.
        try:
            stream.seek(0, os.SEEK_END)
            stream_length = stream.tell()
        finally:
            stream.seek(current_position)
        object_position = cls._get_next_object_position(
            position_before=current_position,
            position_end=stream_length,
            generations=list(pdf.xref),
            pdf=pdf,
        )
        bytes_to_read = object_position - current_position
        if bytes_to_read >= length:
            raise LimitReachedError(
                f"Requested length of {bytes_to_read} exceeds maximum allowed length."
            )
        # Read until the next object position.
        read_value = stream.read(bytes_to_read)
        endstream_position = read_value.find(b"endstream")
        if endstream_position < 0:
            raise PdfReadError(
                f"Unable to find 'endstream' marker for obj starting at {current_position}."
            )
        # 9 = len(b"endstream")
        stream.seek(current_position + endstream_position + 9)
        data = read_value[:endstream_position]
        # The EOL in front of the marker delimits the data and does not belong to it.
        if data.endswith(b"\r\n"):
            return data[:-2]
        if data.endswith((b"\n", b"\r")):
            return data[:-1]
        return data

    @staticmethod
    def read_from_stream(  # noqa: C901, PLR0912, PLR0915
        stream: Any,
        pdf: Any,
        forced_encoding: Any = None,
        *,
        parsing_budget: StreamParsingBudget | None = None,
    ) -> DictionaryObject:
        tmp = stream.read(2)
        if tmp != b"<<":
            raise PdfReadError(
                f"Dictionary read error at byte {hex(stream.tell())}: stream must begin with '<<'"
            )
        data: dict[Any, Any] = {}
        remaining_count = get_configuration().dictionary_maximum_element_count
        while True:
            tok = read_non_whitespace(stream)
            if tok == b"%":
                stream.seek(-1, 1)
                skip_over_comment(stream)
                continue
            if not tok:
                raise PdfStreamError(STREAM_TRUNCATED_PREMATURELY)
            if tok == b">":
                stream.read(1)
                break
            stream.seek(-1, 1)
            remaining_count -= 1
            if remaining_count < 0:
                raise LimitReachedError("Reached maximum number of dictionary entries.")
            if parsing_budget is not None:
                parsing_budget.remaining_budget -= 2
                if parsing_budget.remaining_budget < 0:
                    raise LimitReachedError("Reached maximum number of tokens.")
            try:
                try:
                    key = read_object(stream, pdf, parsing_budget=parsing_budget)
                    if isinstance(key, NullObject):
                        break
                    if not isinstance(key, NameObject):
                        raise PdfReadError(f"Expecting a NameObject for key but found {key!r}")
                except PdfReadError as exc:
                    if pdf is not None and pdf.strict:
                        raise
                    logger_warning("%(exception)r", source=_READ_SOURCE, exception=exc)
                    continue
                tok = read_non_whitespace(stream)
                stream.seek(-1, 1)
                value = read_object(stream, pdf, forced_encoding, parsing_budget=parsing_budget)
            except LimitReachedError:
                # Always propagate security issues.
                raise
            except (MemoryError, RecursionError) as exc:
                raise PdfReadError("Error reading PDF file.") from exc
            except Exception as exc:
                if pdf is not None and pdf.strict:
                    raise PdfReadError("Error reading PDF file.") from exc
                logger_warning("%(exception)s", source=_READ_SOURCE, exception=repr(exc)[:500])
                retval = DictionaryObject()
                retval.update(data)
                return retval  # return partial data
            if key not in data:
                data[key] = value
            else:
                # multiple definitions of key not permitted
                msg = "Multiple definitions in dictionary at byte %(position)s for key %(key)s"
                values = {"position": hex(stream.tell()), "key": key}
                if pdf is not None and pdf.strict:
                    raise PdfReadError(msg % values)
                logger_warning(msg, source=_READ_SOURCE, **values)
        DictionaryObject._read_stream_data(stream=stream, pdf=pdf, data=data)
        if "__streamdata__" in data:
            return StreamObject.initialize_from_dictionary(data)
        retval = DictionaryObject()
        retval.update(data)
        return retval

    @staticmethod
    def _read_stream_data(*, stream: Any, pdf: Any, data: dict[Any, Any]) -> None:
        pos = stream.tell()
        s = read_non_whitespace(stream)
        if s == b"s" and stream.read(5) == b"tream":
            eol = stream.read(1)
            # Occasional PDF file output has spaces after 'stream' keyword but before EOL.
            while eol == b" ":
                eol = stream.read(1)
            if eol not in (b"\n", b"\r"):
                raise PdfStreamError("Stream data must be followed by a newline")
            if eol == b"\r" and stream.read(1) != b"\n":
                stream.seek(-1, 1)
            # this is a stream object, not a dictionary
            if "/Length" not in data:
                if pdf is not None and pdf.strict:
                    raise PdfStreamError("Stream length not defined")
                logger_warning(
                    "Stream length not defined @pos=%(position)d",
                    source=_READ_SOURCE,
                    position=stream.tell(),
                )
                data[NameObject("/Length")] = NumberObject(-1)
            length = data["/Length"]
            if isinstance(length, IndirectObject):
                t = stream.tell()
                assert pdf is not None, "mypy"
                length = pdf.get_object(length)
                stream.seek(t, 0)
            if length is None:  # if the PDF is damaged
                length = -1
            pstart = stream.tell()
            configuration = get_configuration()
            if length >= 0:
                if length > configuration.maximum_declared_stream_length:
                    raise LimitReachedError(
                        f"Declared stream length of {length} exceeds maximum allowed length."
                    )
                data["__streamdata__"] = stream.read(length)
            else:
                data["__streamdata__"] = read_until_regex(
                    stream=stream,
                    regex=re.compile(b"endstream"),
                    length=configuration.maximum_declared_stream_length,
                )
            e = read_non_whitespace(stream)
            ndstream = stream.read(8)
            if (e + ndstream) != b"endstream":
                # The odd PDF file has a length that is too long, so we need to read
                # backwards to find the "endstream" ending, and chop off an extra character.
                pos = stream.tell()
                stream.seek(-10, 1)
                end = stream.read(9)
                if end == b"endstream":
                    # we found it by looking back one character further.
                    data["__streamdata__"] = data["__streamdata__"][:-1]
                elif pdf is not None and not pdf.strict:
                    stream.seek(pstart, 0)
                    data["__streamdata__"] = DictionaryObject._read_unsized_from_stream(
                        stream=stream, pdf=pdf, length=configuration.maximum_declared_stream_length
                    )
                    pos = stream.tell()
                else:
                    stream.seek(pos, 0)
                    raise PdfReadError(
                        "Unable to find 'endstream' marker after stream at byte "
                        f"{hex(stream.tell())} (nd='{ndstream!r}', end='{end!r}')."
                    )
        else:
            stream.seek(pos, 0)

    @property
    def xmp_metadata(self) -> Any:
        from .xmp import XmpInformation

        metadata = self.get("/Metadata", None)
        if is_null_or_none(metadata):
            return None
        assert metadata is not None, "mypy"
        metadata = metadata.get_object()
        return XmpInformation(metadata)

    def get_resolved(self, key: Any, default: Any = None) -> Any:
        # pypdf's get returns references as stored, which a writer needs. Readers that want
        # the object use this.
        return self[key] if key in self else default  # noqa: SIM401

    def get_inherited(self, key: str, default: Any = None) -> Any:
        current = self
        visited: set[int] = set()
        while True:
            obj_id = id(current)
            if obj_id in visited:
                raise LimitReachedError(
                    f"Detected cycle in /Parent hierarchy when retrieving value for key {key!r}."
                )
            visited.add(obj_id)
            if key in current:
                return current[key]
            if "/Parent" not in current:
                return default
            parent = current["/Parent"].get_object()
            if not isinstance(parent, DictionaryObject):
                return default
            current = parent


# The stream classes' behaviour is ported from pypdf, Copyright (c) 2006-2008, Mathieu
# Fenniak, under its BSD-style license. core_pdf.impl.spec does the decoding and encoding.
class StreamObject(DictionaryObject):
    def __init__(self) -> None:
        self._data = b""
        self.decoded_self: DecodedStreamObject | None = None

    # The facade's own. pypdf copies a stream's data out of the file when it reads the
    # object. Data core-pdf read stays a view of the file's bytes until it is first asked
    # for, so a stream read for its dictionary alone, like an image on a page whose text
    # is extracted, takes no memory of its own.
    @property
    def _data(self) -> bytes:
        try:
            data = self.__dict__["_data"]
        except KeyError:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute '_data'", name="_data", obj=self
            ) from None
        if type(data) is memoryview:
            data = self.__dict__["_data"] = bytes(data)
        return data

    @_data.setter
    def _data(self, value: bytes) -> None:
        self.__dict__["_data"] = value

    @_data.deleter
    def _data(self) -> None:
        try:
            del self.__dict__["_data"]
        except KeyError:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute '_data'", name="_data", obj=self
            ) from None

    def __getstate__(self) -> Any:
        # pickle and copy take the attributes as they are, so the data is bytes by then.
        data = self.__dict__.get("_data")
        if type(data) is memoryview:
            self.__dict__["_data"] = bytes(data)
        return super().__getstate__()

    def replicate(self, pdf_dest: Any) -> StreamObject:
        d__ = cast("StreamObject", self._reference_clone(self.__class__(), pdf_dest, False))
        d__._data = self._data
        try:
            decoded_self = self.decoded_self
            if decoded_self is None:
                self.decoded_self = None
            else:
                self.decoded_self = cast("DecodedStreamObject", decoded_self.replicate(pdf_dest))
        except MemoryError:
            raise
        except Exception:
            pass
        for k, v in self.items():
            d__[k.replicate(pdf_dest)] = v.replicate(pdf_dest) if hasattr(v, "replicate") else v
        return d__

    def _replicate_decoded(self, pdf_dest: Any) -> None:
        decoded = getattr(self, "decoded_self", None)
        self.decoded_self = None if decoded is None else decoded.replicate(pdf_dest)

    def _clone(
        self,
        src: DictionaryObject,
        pdf_dest: Any,
        force_duplicate: bool,
        ignore_fields: Any,
        visited: set[tuple[int, int]],
    ) -> None:
        self._data = cast("StreamObject", src)._data
        try:
            decoded_self = cast("StreamObject", src).decoded_self
            if decoded_self is None:
                self.decoded_self = None
            else:
                self.decoded_self = cast(
                    "DecodedStreamObject",
                    decoded_self.clone(pdf_dest, force_duplicate, ignore_fields),
                )
        except MemoryError:
            raise
        except Exception:  # noqa: BLE001, S110
            pass
        super()._clone(src, pdf_dest, force_duplicate, ignore_fields, visited)

    def hash_bin(self) -> int:
        return hash((super().hash_bin(), self._data))

    def hash_value_data(self) -> bytes:
        data = super().hash_value_data()
        data += self._get_data_without_caching()
        return data

    def write_to_stream(self, stream: Any) -> None:
        self[NameObject(StreamAttributes.LENGTH)] = NumberObject(len(self._data))
        DictionaryObject.write_to_stream(self, stream)
        del self[StreamAttributes.LENGTH]
        stream.write(b"\nstream\n")
        stream.write(self._data)
        stream.write(b"\nendstream")

    def get_data(self) -> bytes:
        return self._data

    def _get_data_without_caching(self) -> bytes:
        """The data for one use, keeping no decoded copy that was not already kept."""
        return self.get_data()

    def set_data(self, data: bytes) -> None:
        self._data = data

    def _stored_data(self) -> bytes:
        """The bytes a file holds for this stream, still encoded by its /Filter."""
        return self._data

    def decode_as_image(self, pillow_parameters: dict[str, Any] | None = None) -> Any:
        from ._image_xobject import _xobj_to_image

        if self.get("/Subtype", "") != "/Image":
            try:
                logger_warning(
                    "%(indirect_reference)s does not seem to be an Image",
                    source=__name__,
                    indirect_reference=self.indirect_reference,
                )
            except AttributeError:
                logger_warning(
                    "%(obj)r object does not seem to be an Image", source=__name__, obj=self
                )
        extension, _, img = _xobj_to_image(self, pillow_parameters)
        if extension is None:
            return None
        return img

    @staticmethod
    def initialize_from_dictionary(
        data: dict[str, Any],
    ) -> EncodedStreamObject | DecodedStreamObject:
        retval: EncodedStreamObject | DecodedStreamObject
        if StreamAttributes.FILTER in data:
            retval = EncodedStreamObject()
        else:
            retval = DecodedStreamObject()
        retval._data = data["__streamdata__"]
        del data["__streamdata__"]
        if StreamAttributes.LENGTH in data:
            del data[StreamAttributes.LENGTH]
        retval.update(data)
        return retval

    def flate_encode(self, level: int = -1) -> EncodedStreamObject:
        from .filters import FlateDecode

        if StreamAttributes.FILTER in self:
            f = self[StreamAttributes.FILTER]
            if isinstance(f, ArrayObject):
                f = ArrayObject([NameObject(FilterTypes.FLATE_DECODE), *f])
                try:
                    params = ArrayObject(
                        [NullObject(), *self.get(StreamAttributes.DECODE_PARMS, ArrayObject())]
                    )
                except TypeError:
                    params = ArrayObject(
                        [NullObject(), self.get(StreamAttributes.DECODE_PARMS, ArrayObject())]
                    )
            else:
                f = ArrayObject([NameObject(FilterTypes.FLATE_DECODE), f])
                params = ArrayObject(
                    [NullObject(), self.get(StreamAttributes.DECODE_PARMS, NullObject())]
                )
        else:
            f = NameObject(FilterTypes.FLATE_DECODE)
            params = None
        retval = EncodedStreamObject()
        retval.update(self)
        retval[NameObject(StreamAttributes.FILTER)] = f
        if params is not None:
            retval[NameObject(StreamAttributes.DECODE_PARMS)] = params
        retval._data = FlateDecode.encode(self._data, level)
        return retval


class DecodedStreamObject(StreamObject):
    pass


class EncodedStreamObject(StreamObject):
    def __init__(self) -> None:
        self.decoded_self: DecodedStreamObject | None = None

    def hash_value_data(self) -> bytes:
        return DictionaryObject.hash_value_data(self) + self._data

    def get_data(self) -> bytes:
        # The facade's own: core's decoders say ValueError where pypdf says PdfReadError.
        from ._generic_content import decode_stream as decode_stream_data

        if self.decoded_self is not None:
            return self.decoded_self.get_data()
        decoded = DecodedStreamObject()
        decoded.set_data(decode_stream_data(self))
        for key, value in self.items():
            if key not in (
                StreamAttributes.LENGTH,
                StreamAttributes.FILTER,
                StreamAttributes.DECODE_PARMS,
            ):
                decoded[key] = value
        self.decoded_self = decoded
        return decoded.get_data()

    def set_data(self, data: bytes) -> None:
        from .filters import FlateDecode

        if self.get(StreamAttributes.FILTER, "") in (
            FilterTypes.FLATE_DECODE,
            [FilterTypes.FLATE_DECODE],
        ):
            if not isinstance(data, bytes):
                raise TypeError("Data must be bytes")
            if self.decoded_self is None:
                self.get_data()
            assert self.decoded_self is not None, "mypy"
            self.decoded_self.set_data(data)
            super().set_data(FlateDecode.encode(data))
        else:
            raise PdfReadError(
                "Streams encoded with a filter different from FlateDecode are not supported"
            )

    def _get_data_without_caching(self) -> bytes:
        cached = self.decoded_self
        try:
            return self.get_data()
        finally:
            self.decoded_self = cached


class IndirectObject(PdfObject):
    _MAXIMUM_PART_LENGTH = 64

    # The core form, made once: a writer converts the same reference on every save, and
    # cloned objects share their references, as in pypdf. core_reference checks it still
    # names idnum and generation, which callers may reassign.
    _core_reference: PdfReference | None = None

    def __init__(self, idnum: int, generation: int, pdf: Any) -> None:
        self.idnum = idnum
        self.generation = generation
        self.pdf = pdf

    def write_to_stream(self, stream: Any) -> None:
        # Written as read, so a reference core's types reject, like -12 3 R, still writes.
        stream.write(f"{self.idnum} {self.generation} R".encode())

    def hash_bin(self) -> int:
        return hash((self.__class__, self.idnum, self.generation, id(self.pdf)))

    def replicate(self, pdf_dest: Any) -> IndirectObject:
        return IndirectObject(self.idnum, self.generation, pdf_dest)

    def clone(
        self,
        pdf_dest: Any,
        force_duplicate: bool = False,
        ignore_fields: Sequence[str | int] | None = (),
    ) -> IndirectObject:
        if self.pdf == pdf_dest and not force_duplicate:
            # Already duplicated and no extra duplication required
            return self
        if id(self.pdf) not in pdf_dest._id_translated:
            pdf_dest._id_translated[id(self.pdf)] = {}
            pdf_dest._id_translated[id(self.pdf)]["PreventGC"] = self.pdf

        translation_key = (self.idnum, self.generation)
        if translation_key in pdf_dest._id_translated[id(self.pdf)]:
            dup = pdf_dest.get_object(pdf_dest._id_translated[id(self.pdf)][translation_key])
            if force_duplicate:
                assert dup is not None
                assert dup.indirect_reference is not None
                idref = dup.indirect_reference
                return IndirectObject(idref.idnum, idref.generation, idref.pdf)
        else:
            obj = self.get_object()
            # case observed : a pointed object can not be found
            if obj is None:
                # this normally
                obj = NullObject()
                assert isinstance(self, (IndirectObject,))
                obj.indirect_reference = self
            dup = pdf_dest._add_object(obj.clone(pdf_dest, force_duplicate, ignore_fields))
        assert isinstance(dup, PdfObject), "mypy"
        assert dup.indirect_reference is not None, "mypy"
        return dup.indirect_reference

    def get_object(self) -> Any:
        obj: PdfObject | None = self.pdf.get_object(self)
        return obj

    def _get_object_with_check(self) -> Any:
        o = self.get_object()
        if isinstance(o, IndirectObject):
            raise PdfStreamError(f"{self.__repr__()} references an IndirectObject {o.__repr__()}")
        return o

    def __deepcopy__(self, memo: Any) -> IndirectObject:
        # A copied reference points at the same document, which is not copied.
        return IndirectObject(self.idnum, self.generation, self.pdf)

    @property
    def indirect_reference(self) -> IndirectObject:  # type: ignore[override]  # ty: ignore[invalid-property-type-override]
        return self

    def __hash__(self) -> int:
        return hash((self.idnum, self.generation, id(self.pdf)))

    def __eq__(self, other: object) -> bool:
        return (
            other is not None
            and isinstance(other, IndirectObject)
            and (self.idnum == other.idnum)
            and (self.generation == other.generation)
            and (self.pdf is other.pdf)
        )

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    def __repr__(self) -> str:
        return f"IndirectObject({self.idnum!r}, {self.generation!r}, {id(self.pdf)})"

    def __str__(self) -> str:
        return self.get_object().__str__()

    def __getattr__(self, name: str) -> Any:
        # Any name, as in pypdf: so a reference made without its attributes, as unpickling
        # makes one, looks itself up without end and raises RecursionError.
        try:
            return getattr(self._get_object_with_check(), name)
        except AttributeError as exception:
            raise AttributeError(
                f"No attribute {name} found in IndirectObject or pointed object"
            ) from exception

    def __float__(self) -> str:
        return self.get_object().__float__()

    def __int__(self) -> int:
        return self.get_object().__int__()

    @staticmethod
    def read_from_stream(stream: Any, pdf: Any) -> IndirectObject:
        def read_part(name: str, skip_leading_whitespace: bool) -> bytes:
            result = bytearray()
            while True:
                tok = stream.read(1)
                if not tok:
                    raise PdfStreamError(STREAM_TRUNCATED_PREMATURELY)
                if tok.isspace() or tok in WHITESPACES:
                    if skip_leading_whitespace and not result:
                        continue
                    break
                if len(result) >= IndirectObject._MAXIMUM_PART_LENGTH:
                    raise PdfReadError(
                        f"{name} exceeds maximum length limit of "
                        f"{IndirectObject._MAXIMUM_PART_LENGTH}."
                    )
                result += tok
            return bytes(result)

        idnum = read_part("Object ID", skip_leading_whitespace=False)
        generation = read_part("Generation number", skip_leading_whitespace=True)

        r = read_non_whitespace(stream)
        if r != b"R":
            raise PdfReadError(
                f"Error reading indirect object reference at byte {hex(stream.tell())}"
            )
        try:
            return IndirectObject(int(idnum), int(generation), pdf)
        except (ValueError, OverflowError) as exception:
            raise PdfReadError(
                f"Invalid indirect object reference ({idnum!r} {generation!r} R): {exception}"
            ) from exception

    def __getitem__(self, key: Any) -> Any:
        return self._get_object_with_check()[key]

    def __contains__(self, key: Any) -> bool:
        return key in self._get_object_with_check()

    def __iter__(self) -> Any:
        return self._get_object_with_check().__iter__()


class RectangleObject(ArrayObject):
    def __init__(self, arr: Sequence[Any]) -> None:
        if (length := len(arr)) != 4:
            raise ValueError(f"Expected four values for a rectangle, got {length}: {arr}")
        ArrayObject.__init__(self, [self._ensure_is_number(x) for x in arr])

    def _ensure_is_number(self, value: Any) -> FloatObject | NumberObject:
        if not isinstance(value, (FloatObject, NumberObject)):
            return FloatObject(value)
        return value

    def scale(self, sx: float, sy: float) -> RectangleObject:
        return RectangleObject(
            (
                float(self.left) * sx,
                float(self.bottom) * sy,
                float(self.right) * sx,
                float(self.top) * sy,
            )
        )

    def __repr__(self) -> str:
        return f"RectangleObject({list(self)!r})"

    @property
    def left(self) -> FloatObject:
        value: FloatObject = self[0]
        return value

    @left.setter
    def left(self, f: float) -> None:
        self[0] = FloatObject(f)

    @property
    def bottom(self) -> FloatObject:
        value: FloatObject = self[1]
        return value

    @bottom.setter
    def bottom(self, f: float) -> None:
        self[1] = FloatObject(f)

    @property
    def right(self) -> FloatObject:
        value: FloatObject = self[2]
        return value

    @right.setter
    def right(self, f: float) -> None:
        self[2] = FloatObject(f)

    @property
    def top(self) -> FloatObject:
        value: FloatObject = self[3]
        return value

    @top.setter
    def top(self, f: float) -> None:
        self[3] = FloatObject(f)

    @property
    def lower_left(self) -> tuple[float, float]:
        return (self.left, self.bottom)

    @lower_left.setter
    def lower_left(self, value: tuple[float, float]) -> None:
        self[0], self[1] = (self._ensure_is_number(x) for x in value)

    @property
    def lower_right(self) -> tuple[float, float]:
        return (self.right, self.bottom)

    @lower_right.setter
    def lower_right(self, value: tuple[float, float]) -> None:
        self[2], self[1] = (self._ensure_is_number(x) for x in value)

    @property
    def upper_left(self) -> tuple[float, float]:
        return (self.left, self.top)

    @upper_left.setter
    def upper_left(self, value: tuple[float, float]) -> None:
        self[0], self[3] = (self._ensure_is_number(x) for x in value)

    @property
    def upper_right(self) -> tuple[float, float]:
        return (self.right, self.top)

    @upper_right.setter
    def upper_right(self, value: tuple[float, float]) -> None:
        self[2], self[3] = (self._ensure_is_number(x) for x in value)

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.top - self.bottom


def is_null_or_none(value: object) -> bool:
    if isinstance(value, IndirectObject):
        value = value.get_object()
    return value is None or isinstance(value, NullObject)


def _fast_text_string(
    text: str, original: bytes, *, pdfdoc: bool = False, utf16: bool = False, bom: bytes = b""
) -> TextStringObject:
    output = str.__new__(TextStringObject, text)
    output._original_bytes = original
    output.autodetect_pdfdocencoding = pdfdoc
    output.autodetect_utf16 = utf16
    output.utf16_bom = bom
    return output


def _encodes_as_pdfdoc(text: str) -> bool:
    try:
        encode_pdfdocencoding(text)
    except UnicodeEncodeError:
        return False
    return True


def string_from_core(string: bytes) -> TextStringObject | ByteStringObject:
    """create_string_object's result for bytes, without its calls.

    For the strings core parsed. pypdf's constructor tries each text as PDFDocEncoding,
    which a text decoded from PDFDocEncoding always is.
    """
    if string.startswith(codecs.BOM_UTF8):
        try:
            text = string[len(codecs.BOM_UTF8) :].decode("utf-8")
        except UnicodeDecodeError:
            pass
        else:
            pdfdoc = _encodes_as_pdfdoc(text)
            return _fast_text_string(
                text,
                string,
                pdfdoc=pdfdoc,
                utf16=not pdfdoc,
                bom=b"" if pdfdoc else codecs.BOM_UTF16_BE,
            )
    try:
        if string.startswith((codecs.BOM_UTF16_BE, codecs.BOM_UTF16_LE)):
            text, bom = string.decode("utf-16"), string[:2]
        elif string.startswith(b"\x00"):
            text, bom = string.decode("utf-16be"), codecs.BOM_UTF16_BE
        elif string[1:2] == b"\x00":
            text, bom = string.decode("utf-16le"), codecs.BOM_UTF16_LE
        else:
            return _fast_text_string(decode_pdfdocencoding(string), string, pdfdoc=True)
    except UnicodeDecodeError:
        return ByteStringObject(string)
    return _fast_text_string(text, string, pdfdoc=_encodes_as_pdfdoc(text), utf16=True, bom=bom)


def create_string_object(
    string: str | bytes, forced_encoding: str | list[str] | dict[int, str] | None = None
) -> TextStringObject | ByteStringObject:
    if isinstance(string, str):
        return TextStringObject(string)
    if isinstance(string, bytes):
        if isinstance(forced_encoding, (list, dict)):
            out = []

            if isinstance(forced_encoding, list):
                list_length = len(forced_encoding)
            else:
                list_length = None

            for x in string:
                if (list_length is not None and x < list_length) or (
                    list_length is None and x in forced_encoding
                ):
                    value = forced_encoding[x]
                else:
                    value = bytes((x,)).decode("charmap")
                out.append(value)
            obj = TextStringObject("".join(out))
            obj._original_bytes = string
            return obj
        if isinstance(forced_encoding, str):
            if forced_encoding == "bytes":
                return ByteStringObject(string)
            obj = TextStringObject(string.decode(forced_encoding))
            obj._original_bytes = string
            return obj
        try:
            unicode_string = _create_unicode_string_object(string)
            if unicode_string is not None:
                return unicode_string

            # Some strings are strings, some are just byte arrays.
            retval = TextStringObject(decode_pdfdocencoding(string))
        except UnicodeDecodeError:
            return ByteStringObject(string)

        retval._original_bytes = string
        retval.autodetect_pdfdocencoding = True
        return retval
    raise TypeError("create_string_object should have str or unicode arg")


def _create_unicode_string_object(data: bytes) -> TextStringObject | None:
    """A text string marked or detected as UTF-8 or UTF-16, or None for PDFDocEncoding."""
    if data.startswith(codecs.BOM_UTF8):
        # UTF-8 text strings have been added with PDF 2.0, see ISO 32000-2:2020, 7.9.2.2.1.
        # Data which is not valid UTF-8 is still decoded as PDFDocEncoding.
        try:
            retval = TextStringObject(data[len(codecs.BOM_UTF8) :].decode("utf-8"))
        except UnicodeDecodeError:
            return None
        retval._original_bytes = data
        return retval
    if data.startswith((codecs.BOM_UTF16_BE, codecs.BOM_UTF16_LE)):
        retval = TextStringObject(data.decode("utf-16"))
        retval._original_bytes = data
        retval.autodetect_utf16 = True
        retval.utf16_bom = data[:2]
        return retval
    if data.startswith(b"\x00"):
        retval = TextStringObject(data.decode("utf-16be"))
        retval._original_bytes = data
        retval.autodetect_utf16 = True
        retval.utf16_bom = codecs.BOM_UTF16_BE
        return retval
    if data[1:2] == b"\x00":
        retval = TextStringObject(data.decode("utf-16le"))
        retval._original_bytes = data
        retval.autodetect_utf16 = True
        retval.utf16_bom = codecs.BOM_UTF16_LE
        return retval
    return None


def to_generic(value: Any, pdf: Any = None) -> Any:
    """Present a core-pdf object as a pypdf one, leaving references unresolved."""
    convert = _TO_GENERIC.get(type(value))
    return _to_generic_by_checks(value, pdf) if convert is None else convert(value, pdf)


def _to_generic_by_checks(value: Any, pdf: Any = None) -> Any:
    if value is None:
        return NullObject()
    if isinstance(value, bool):
        return BooleanObject(value)
    if isinstance(value, int):
        return NumberObject(value)
    if isinstance(value, float):
        return FloatObject(value)
    if isinstance(value, BareKeyword) and getattr(pdf, "_bare_keywords_raise", False):
        # Only a reader's object read asks for this, to re-read the object as pypdf does.
        raise BareKeywordFound(value)
    if isinstance(value, (PdfName, str)):
        return _generic_key(value)
    if isinstance(value, PdfString):
        return string_from_core(bytes(value.data))
    if isinstance(value, (bytes, bytearray, memoryview)):
        return string_from_core(bytes(value))
    if isinstance(value, PdfReference):
        return IndirectObject(value.object_number, value.generation_number, pdf)
    if isinstance(value, PdfStream):
        items: dict[str, Any] = {
            _generic_key(key): to_generic(item, pdf) for key, item in value.dictionary.items()
        }
        items["__streamdata__"] = value.raw_data
        return StreamObject.initialize_from_dictionary(items)
    if isinstance(value, Mapping):
        output = DictionaryObject()
        for key, item in value.items():
            dict.__setitem__(output, _generic_key(key), to_generic(item, pdf))
        return output
    if isinstance(value, (list, tuple)):
        array = ArrayObject()
        array.extend(to_generic(item, pdf) for item in value)
        return array
    return value


class BareKeywordFound(Exception):  # noqa: N818
    """Core read a word that is no PDF value, where pypdf's parser would fail instead."""


def decode_name(data: bytes) -> str | None:
    for charset in NameObject.CHARSETS:
        try:
            return data.decode(charset)
        except UnicodeError, LookupError:
            continue
    return None


def _generic_key(key: Any) -> NameObject:
    text = key.str_value if type(key) is PdfName else getattr(key, "value", key)
    if text.isascii():
        return str.__new__(NameObject, f"/{text}")
    data = key.value_bytes if isinstance(key, PdfName) else text.encode("latin-1")
    decoded = decode_name(data)
    return str.__new__(NameObject, f"/{data.decode('charmap') if decoded is None else decoded}")


def _core_key(key: str) -> Any:
    if not key.startswith("/"):
        raise PdfStreamError(f"Incorrect first char in NameObject, should start with '/': ({key})")
    body = key[1:]
    return body if body.isascii() else PdfName.of(body.encode("utf-8"))


def _core_dictionary(items: Iterable[tuple[Any, Any]]) -> dict[Any, Any]:
    return {_core_key(key): to_core(item) for key, item in items if not _is_internal_key(key)}


def to_core(value: Any) -> Any:
    """Convert a pypdf object to the form core-pdf reads."""
    convert = _TO_CORE.get(type(value))
    return _to_core_by_checks(value) if convert is None else convert(value)


def _to_core_by_checks(value: Any) -> Any:
    if isinstance(value, (NullObject, type(None))):
        return None
    if isinstance(value, IndirectObject):
        return core_reference(value)
    # Destinations and outline items are written in a different form from the one they hold.
    core_form = getattr(value, "core_form", None)
    if core_form is not None:
        return to_core(core_form())
    if isinstance(value, BooleanObject):
        return bool(value.value)
    if isinstance(value, NumberObject):
        return int(value)
    if isinstance(value, FloatObject):
        return float(value)
    if isinstance(value, NameObject):
        return PdfName(_name_bytes(value))
    if isinstance(value, ByteStringObject):
        return PdfString(bytes(value), is_literal=False)
    if isinstance(value, str):
        return PdfString(_encode_text(value))
    if isinstance(value, StreamObject):
        return PdfStream(_core_dictionary(dict.items(value)), value._stored_data())
    if isinstance(value, dict):
        return _core_dictionary(dict.items(value))
    if isinstance(value, Mapping):
        return _core_dictionary(value.items())
    if isinstance(value, list):
        return [to_core(item) for item in list.__iter__(value)]
    return value


def core_reference(value: IndirectObject) -> PdfReference:
    """The reference's core form. PdfReference is never changed once made, so one serves every
    conversion of the reference, and of the copies that share it.
    """
    core = value._core_reference
    if (
        core is None
        or core.object_number != value.idnum
        or core.generation_number != value.generation
    ):
        core = value._core_reference = PdfReference(value.idnum, value.generation)
    return core


def cached_core_reference(value: IndirectObject) -> PdfReference | None:
    """The reference's core form if it has one that still names it, without making one."""
    core = value._core_reference
    if (
        core is not None
        and core.object_number == value.idnum
        and core.generation_number == value.generation
    ):
        return core
    return None


def _generic_reference(value: PdfReference, pdf: Any) -> IndirectObject:
    reference = IndirectObject(value.object_number, value.generation_number, pdf)
    # The parsed reference is its core form already: a read object written back, or the
    # object it names read, needs no new one.
    reference._core_reference = value
    return reference


# The conversions above test types in order, millions of times when a writer converts a whole
# document. For these exact types the order always ends at the same branch: none of them
# defines core_form, none is a BareKeyword, and none is an instance of a type tested before
# its own. Their branches are looked up by type; any other type, subclasses included, still
# goes through the tests.
def _generic_mapping(value: Any, pdf: Any) -> DictionaryObject:
    output = DictionaryObject()
    for key, item in value.items():
        dict.__setitem__(output, _generic_key(key), to_generic(item, pdf))
    return output


def _generic_array(value: Any, pdf: Any) -> ArrayObject:
    array = ArrayObject()
    array.extend([to_generic(item, pdf) for item in value])
    return array


def _generic_stream(value: PdfStream, pdf: Any) -> StreamObject:
    items: dict[str, Any] = {
        _generic_key(key): to_generic(item, pdf) for key, item in value.dictionary.items()
    }
    items["__streamdata__"] = value.raw_data
    return StreamObject.initialize_from_dictionary(items)


_TO_GENERIC: dict[type, Callable[[Any, Any], Any]] = {
    type(None): lambda _value, _pdf: NullObject(),
    bool: lambda value, _pdf: BooleanObject(value),
    int: lambda value, _pdf: int.__new__(NumberObject, value),
    float: lambda value, _pdf: float.__new__(FloatObject, value),
    str: lambda value, _pdf: _generic_key(value),
    PdfName: lambda value, _pdf: _generic_key(value),
    PdfString: lambda value, _pdf: string_from_core(value.data),
    PdfReference: _generic_reference,
    PdfStream: _generic_stream,
    dict: _generic_mapping,
    list: _generic_array,
    tuple: _generic_array,
}

_TO_CORE: dict[type, Callable[[Any], Any]] = {
    type(None): lambda _value: None,
    NullObject: lambda _value: None,
    IndirectObject: core_reference,
    # Written by truth, as pypdf writes it: the value is whatever the caller gave.
    BooleanObject: lambda value: bool(value.value),
    NumberObject: int,
    FloatObject: float,
    NameObject: lambda value: PdfName.of(_name_bytes(value)),
    ByteStringObject: lambda value: PdfString(bytes(value), is_literal=False),
    TextStringObject: lambda value: PdfString(_encode_text(value)),
    StreamObject: lambda value: PdfStream(
        _core_dictionary(dict.items(value)), value._stored_data()
    ),
    DictionaryObject: lambda value: _core_dictionary(dict.items(value)),
    # ArrayObject keeps list's iteration, so this exact type is read directly.
    ArrayObject: lambda value: [to_core(item) for item in value],
}


@dataclass(slots=True)
class StreamParsingBudget:
    """
    Shared, mutable budget for limiting parsing work, as pypdf.generic has it.

    Pass the same instance to recursive parsing calls to enforce a
    cumulative budget across nested arrays and dictionaries.
    """

    remaining_budget: int


def _encode_text(value: str) -> bytes:
    text = value if isinstance(value, TextStringObject) else TextStringObject(value)
    return text.get_encoded_bytes()


from core_pdf_compat.pypdf._generic_read import (  # noqa: E402
    read_non_whitespace,
    read_object,
    read_until_regex,
    skip_over_comment,
)
lazy from core_pdf_compat.pypdf._generic_content import ContentStream  # noqa: E402

__all__ = (
    "PAGE_FIT",
    "ArrayObject",
    "BooleanObject",
    "ByteStringObject",
    "ContentStream",
    "DecodedStreamObject",
    "Destination",
    "DictionaryObject",
    "DirectReferenceLink",
    "EmbeddedFile",
    "EncodedStreamObject",
    "Field",
    "Fit",
    "FloatObject",
    "IndirectObject",
    "NameObject",
    "NamedReferenceLink",
    "NullObject",
    "NumberObject",
    "OutlineFontFlag",
    "OutlineItem",
    "PdfObject",
    "RectangleObject",
    "ReferenceLink",
    "StreamObject",
    "StreamParsingBudget",
    "TextStringObject",
    "TreeObject",
    "ViewerPreferences",
    "create_string_object",
    "decode_pdfdocencoding",
    "encode_pdfdocencoding",
    "extract_links",
    "hex_to_rgb",
    "is_null_or_none",
    "read_hex_string_from_stream",
    "read_object",
    "read_string_from_stream",
    "to_core",
    "to_generic",
)

from ._generic_trees import (  # noqa: E402
    PAGE_FIT,
    Destination,
    DirectReferenceLink,
    EmbeddedFile,
    Field,
    Fit,
    NamedReferenceLink,
    OutlineFontFlag,
    OutlineItem,
    ReferenceLink,
    TreeObject,
    ViewerPreferences,
    decode_pdfdocencoding,
    encode_pdfdocencoding,
    extract_links,
    hex_to_rgb,
    read_hex_string_from_stream,
    read_string_from_stream,
)
