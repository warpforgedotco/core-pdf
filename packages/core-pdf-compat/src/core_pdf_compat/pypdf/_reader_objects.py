"""The parts of PdfReader that read one object as pypdf reads it."""

from __future__ import annotations

import contextlib
import functools
import logging
from io import BytesIO
from typing import Any, cast

from core_pdf import PdfDocument
from core_pdf.impl.base.exceptions import PdfDecryptionError
from core_pdf.impl.base.types import PdfName, PdfReference, PdfString
from core_pdf.impl.recovery.lexer import PdfLexer as RecoveryLexer
from core_pdf.impl.spec.exceptions import PdfParseError
from core_pdf.impl.spec.s_07_filters.errors import FilterError
from core_pdf.impl.spec.s_07_syntax.objects import PdfObjectStream as SpecObjectStream
from core_pdf.impl.spec.s_07_syntax.stream import PdfStream
from core_pdf.impl.spec.s_07_syntax.xref import key_for
from core_pdf_compat.pypdf._configuration import get_configuration
from core_pdf_compat.pypdf._generic_read import read_non_whitespace, read_object
from core_pdf_compat.pypdf._reader_scan import (
    DECODE_KEY_REFERENCE,
    HEX_WITH_OTHER,
    INDIRECT_HEADER,
    NAME_INTO_NUL,
    OBJECT_VALUES_END,
    PYPDF_ONLY_ESCAPE,
    STRING_ACROSS_CR,
    find_objects,
    plain_header,
    stream_framed_plainly,
    stream_keyword,
)
from core_pdf_compat.pypdf.generic import (
    ArrayObject,
    BareKeywordFound,
    ByteStringObject,
    DictionaryObject,
    IndirectObject,
    NullObject,
    NumberObject,
    StreamObject,
    TextStringObject,
    create_string_object,
    to_generic,
)
lazy from core_pdf.impl.spec.s_07_security.output import is_signature_contents
lazy from core_pdf_compat.pypdf._crypt_providers import CryptAES
lazy from core_pdf_compat.pypdf.errors import LimitReachedError, PdfReadError, PdfStreamError

# pypdf logs these from its reader; the facade's reader is the package itself.
logger = logging.getLogger("core_pdf_compat.pypdf")

DECODE_KEYS = frozenset({"Filter", "DecodeParms", "DP", "FFilter", "FDecodeParms"})


def _holds_reference(value: Any) -> bool:
    if isinstance(value, PdfReference):
        return True
    if isinstance(value, dict):
        return any(_holds_reference(item) for item in value.values())
    if isinstance(value, list):
        return any(_holds_reference(item) for item in value)
    return False


class ObjectReader:
    # PdfReader's state, set in its __init__.
    strict: bool
    xref: dict[int, dict[int, int]]
    xref_free_entry: dict[int, dict[int, bool]]
    xref_objStm: dict[int, tuple[int, int]]  # noqa: N815
    _data: bytes
    _stream: Any
    stream: Any
    _stream_opened: bool
    resolved_objects: dict[tuple[Any, Any], Any]
    _pdf: PdfDocument | None
    _known_objects: set[tuple[int, int]]
    _object_stream_resolution_stack: list[int]
    _object_recovery_cache: dict[tuple[int, int], int] | None

    # Provided by PdfReader.
    get_object: Any
    cache_indirect_object: Any
    read_object_header: Any
    _check_header_as_pypdf: Any

    def _get_object_from_stream(self, number: int) -> Any:
        """pypdf's _get_object_from_stream: the object of an object stream, and with it every
        other object of that stream, which pypdf reads and caches in the same pass.
        """
        # pypdf 7.0.0 tracks the objects it is reading from object streams, so a stream
        # stored in another stream that leads back to it is an error, not a recursion.
        stack = self._object_stream_resolution_stack
        if number in stack:
            cycle = [*stack[stack.index(number) :], number]
            raise PdfReadError(
                "Circular object-stream reference detected: " + " -> ".join(map(str, cycle))
            )
        stack.append(number)
        try:
            return self._read_object_stream(number)
        finally:
            stack.pop()

    def _read_object_stream(self, number: int) -> Any:
        container = self.xref_objStm[number][0]
        if container in self.xref_objStm:
            # An object stream is a stream, so it cannot be in another object stream
            # (ISO 32000-2 7.5.7).
            message = (
                f"Object stream {container} referenced by object {number} "
                "cannot be stored in another object stream"
            )
            if self.strict:
                raise PdfReadError(f"{message}.")
            logger.warning("%s; ignoring it.", message)
            return NullObject()
        stream = self.get_object(IndirectObject(container, 0, self))
        if not isinstance(stream, StreamObject) or stream.get("/Type") != "/ObjStm":
            # A truncated file may lack the stream, or have another object under its number.
            message = (
                f"Object stream {container} referenced by object {number} "
                "is missing or is not an object stream"
            )
            if self.strict:
                raise PdfReadError(f"{message}.")
            logger.warning("%s; ignoring it.", message)
            return NullObject()
        data = stream.get_data()
        count, first = stream.get("/N"), stream.get("/First")
        if not isinstance(count, NumberObject) or not isinstance(first, NumberObject):
            raise PdfReadError(
                f"Invalid /ObjStm header for object {container}: "
                "/N or /First missing or not a number"
            )
        count, first = int(count), int(first)
        length = len(data)
        if count < 0 or not 0 <= first <= length:
            message = f"Invalid /N ({count}) or /First ({first}) in object stream {container}"
            if self.strict:
                raise PdfReadError(f"{message}.")
            logger.warning("%s; ignoring the stream.", message)
            return NullObject()
        maximum = length // 3
        if count > maximum:
            message = (
                f"Value /N {count} for object {container} exceeds maximum allowed value {maximum}."
            )
            if self.strict:
                raise LimitReachedError(message)
            logger.warning("%s Limiting to %d.", message, maximum)
            count = maximum
        index = self._object_stream_index(container, data, count, first)
        # Every object the stream lists is read and cached, in the order of its header.
        source = BytesIO(data)
        core = self._core_object_stream(container, data, first)
        target: Any = NullObject()
        found = False
        cached_objects = self.resolved_objects
        for position, (listed, offset) in enumerate(index):
            cached = cached_objects.get((0, listed))
            if cached is not None:
                if listed == number:
                    target = cached
                    found = True
                continue
            try:
                item = self._object_of_stream(core, source, first, listed, offset)
            except PdfStreamError as error:
                # pypdf goes on, as Adobe Reader does.
                logger.warning(
                    "Invalid stream (index %d) within object %d 0: %s", position, listed, error
                )
                if self.strict:
                    raise PdfReadError(f"Cannot read object stream: {error}") from error
                item = NullObject()
            # An incremental update may put the object elsewhere: then this one is stale.
            if self.xref_objStm.get(listed, (None, None))[0] == container:
                self.cache_indirect_object(0, listed, item)
            if listed == number:
                target = item
                found = True
        if not found and self.strict:
            raise PdfReadError("This is a fatal error in strict mode.")
        return target

    def _object_stream_index(
        self, container: int, data: bytes, count: int, first: int
    ) -> list[tuple[int, int]]:
        """The pairs of an object stream's header as pypdf reads them, each time it reads an
        object of the stream that it has not cached."""
        header = BytesIO(data)
        length = len(data)
        index: list[tuple[int, int]] = []
        last_offset = -1
        for _ in range(count):
            read_non_whitespace(header)
            header.seek(-1, 1)
            listed = NumberObject.read_from_stream(header)
            read_non_whitespace(header)
            header.seek(-1, 1)
            offset = NumberObject.read_from_stream(header)
            read_non_whitespace(header)
            header.seek(-1, 1)
            if listed < 0 or offset < 0 or first + offset > length:
                message = (
                    f"Invalid object number ({listed}) or offset ({offset}) "
                    f"in object stream {container}"
                )
                if self.strict:
                    raise PdfReadError(f"{message}.")
                logger.warning("%s; skipping the entry.", message)
                continue
            # pypdf 7.0.0 requires strictly increasing offsets, strict or not (#4364).
            if int(offset) <= last_offset:
                raise PdfReadError(f"Invalid offset {offset} in object stream {container}.")
            last_offset = int(offset)
            index.append((int(listed), int(offset)))
        return index

    def _core_object_stream(self, container: int, data: bytes, first: int) -> Any:
        """Core's reading of the object stream, if it is of the same bytes as pypdf's."""
        if self._pdf is None:
            return None
        try:
            core = self._pdf.resolver.get_object_stream(container)
        except PdfParseError, FilterError, PdfDecryptionError:
            return None
        if core is None or core.raw_body != data[first:]:
            return None
        return core

    def _object_of_stream(
        self, core: Any, source: BytesIO, first: int, listed: int, offset: int
    ) -> Any:
        """The object at `offset` of an object stream as pypdf's parser reads it.

        Core's parser reads the same value from an object written plainly, and it is the
        faster one, so it is asked first. It is not trusted with a backslash or a NUL byte,
        with a dictionary that repeats a key or has a broken entry, with a bare word, or with
        an object it has to recover: pypdf's parser reads those its own way, or fails.
        """
        if core is not None and core.index.get(listed) == offset:
            with core.lock:
                end = core.ends[offset]
                span = bytes(core.raw_body[offset:end])
                plain = (
                    b"\\" not in span
                    and b"\x00" not in span
                    and (b"\r" not in span or STRING_ACROSS_CR.search(span) is None)
                    and HEX_WITH_OTHER.search(span) is None
                )
                if plain:
                    core.irregular_dictionary = False
                    try:
                        value = core.scan_dictionary_at(offset, end)
                        if value is None:
                            value = SpecObjectStream.parse_object_at(core, offset, end)
                    except PdfParseError:
                        plain = False
                    else:
                        plain = not core.irregular_dictionary
                    if plain:
                        core.objects.setdefault(listed, value)
            if plain:
                self._bare_keywords_raise = True
                try:
                    return to_generic(value, self)
                except BareKeywordFound:
                    pass
                finally:
                    self._bare_keywords_raise = False
        source.seek(first + offset, 0)
        # The offset may be of the white space before the object.
        read_non_whitespace(source)
        source.seek(-1, 1)
        return read_object(source, self)

    def _read_object_unchecked(
        self, number: int, generation: int, core: PdfReference | None = None
    ) -> Any:
        if (number, generation) in self._known_objects:
            reference = IndirectObject(number, generation, self)
            raise LimitReachedError(f"Detected loop with self reference for {reference!r}.")
        source = self._pdf
        if getattr(self, "_stream_replaced", False):
            return self._repaired_object(number, generation, PdfReadError("stream replaced"))
        # Core has no object under a generation above 65535 or a negative number, and its
        # key refuses them. pypdf looks such a reference up like any other and does not find it.
        in_core = number >= 0 and 0 <= generation <= 65535
        if (
            source is not None
            and in_core
            and (entry := source.xref.get(key_for(number, generation))) is not None
        ):
            if self.strict:
                header = self._check_header_as_pypdf(entry)
                if header is not None and header != (number, generation):
                    # Another object is there: pypdf searches the file, and fails in its way.
                    return self._repaired_object(number, generation, None)
            core_offset = entry.offset
            gen_table = self.xref.get(generation)
            offset = gen_table.get(number) if gen_table is not None else None
            if (
                offset is None
                and number not in self.xref_objStm
                and not self.xref_free_entry.get(generation, {}).get(number, False)
            ):
                # pypdf's tables do not list it, so pypdf searches the file for it.
                return self._found_object(number, generation)
            if isinstance(offset, int) and isinstance(core_offset, int) and offset != core_offset:
                # Core recovered the object somewhere else than pypdf's xref walk found it.
                return self._repaired_object(number, generation, None)
            if isinstance(offset, int) and not plain_header(self._data, offset, number, generation):
                # Not this object's plain header ("10 0 obx", a comment first, another
                # generation). Core then takes an object whose header is near; pypdf reads
                # two numbers, passes three bytes without looking at them and reads the
                # value that follows, or searches the file for the object.
                self.__dict__["_plain_headers"] = False
                return self._repaired_object(number, generation, None)
            try:
                resolved = source.resolver.resolve(
                    PdfReference(number, generation) if core is None else core
                )
            except PdfParseError as error:
                return self._repaired_object(number, generation, error)
            if (number, generation) in getattr(source.resolver, "unterminated_objects", ()):
                # Core kept a value that something other than endobj follows; pypdf reads
                # such an object its own way, or fails.
                return self._repaired_object(
                    number, generation, PdfParseError("expected keyword 'endobj'")
                )
            # pypdf notes the object as one it is reading before it parses it, and forgets it
            # only once it is parsed: an object whose read fails stays known, and reading it
            # again raises LimitReachedError.
            found: Any = None
            ported = False
            try:
                is_stream = False
                framed = True
                if isinstance(resolved, PdfStream):
                    is_stream = True
                    length = resolved.dictionary.get("Length")
                    if (
                        type(length) is PdfReference
                        and length.object_number == number
                        and length.generation_number == generation
                    ):
                        # pypdf reads /Length while reading the object, so it meets it again.
                        reference = IndirectObject(number, generation, self)
                        raise LimitReachedError(
                            f"Detected loop with self reference for {reference!r}."
                        )
                    self._check_stream_length(resolved, entry)
                    framed = self._framed_plainly(resolved, entry)
                    if framed:
                        resolved = self._with_decode_references(resolved, entry)
                in_object_stream = getattr(entry, "object_stream", None) is not None
                if in_object_stream:
                    pass
                elif (
                    not framed
                    or self._has_pypdf_only_value(entry, is_stream=is_stream)
                    or self._has_irregular_dictionary(number, generation)
                ):
                    ported = True
                    found = self._read_with_pypdf_rules(entry)
                else:
                    if source.security_handler is not None:
                        resolved = self._with_signatures_decrypted(resolved, number, generation)
                    self._bare_keywords_raise = True
                    try:
                        return to_generic(resolved, self)
                    except BareKeywordFound:
                        # Core tolerated a word pypdf's parser refuses, and pypdf keeps only
                        # what it read before it, so this object is read with pypdf's rules.
                        ported = True
                        found = self._read_with_pypdf_rules(entry)
                    finally:
                        self._bare_keywords_raise = False
            except BaseException:
                self._known_objects.add((number, generation))
                raise
            if ported:
                return self._decrypted_as_pypdf(found, number, generation)
            # Core's tables put in an object stream an object that pypdf's put in the file
            # itself: pypdf reads the one in the file.
            return self._repaired_object(number, generation, None)
        # Core cannot read it: pypdf's get_object, from the object stream its xref names,
        # from its own xref, then by searching.
        if number in self.xref.get(generation, {}):
            return self._repaired_object(number, generation, None)
        return self._found_object(number, generation)

    def _framed_plainly(self, stream: PdfStream, entry: Any) -> bool:
        """Whether pypdf reads the stream's data as core did: see stream_framed_plainly.

        In an encrypted file /Length counts the encrypted bytes, which core's data no longer
        is, so only the layout is checked there.
        """
        offset = getattr(entry, "offset", None)
        if not isinstance(offset, int) or self._pdf is None:
            return True
        declared = stream.dictionary.get("Length")
        if type(declared) is PdfReference:
            try:
                declared = self._pdf.resolver.resolve(declared)
            except PdfParseError:
                return False
        if type(declared) is not int or declared < 0:
            return False
        if not stream_framed_plainly(self._data, offset, declared):
            return False
        return self._pdf.security_handler is not None or declared == len(stream.raw_data)

    def _decrypted_as_pypdf(self, value: Any, number: int, generation: int) -> Any:
        """Decrypt what pypdf's parser read, as pypdf's reader does after parsing."""
        handler = None if self._pdf is None else self._pdf.security_handler
        if handler is None:
            return value
        if isinstance(value, (TextStringObject, ByteStringObject)):
            try:
                data = handler.decrypt(number, generation, value.original_bytes)
            except PdfDecryptionError, ValueError:
                data = self._decrypted_despite_padding(number, generation, value.original_bytes)
            return create_string_object(data)
        if isinstance(value, StreamObject):
            if value.get("/Type") != "/XRef":
                with contextlib.suppress(PdfDecryptionError, ValueError):
                    value._data = handler.decrypt(number, generation, value._data, None)
            for key, item in list(dict.items(value)):
                dict.__setitem__(value, key, self._decrypted_as_pypdf(item, number, generation))
            return value
        if isinstance(value, DictionaryObject):
            for key, item in list(dict.items(value)):
                dict.__setitem__(value, key, self._decrypted_as_pypdf(item, number, generation))
        elif isinstance(value, ArrayObject):
            for index, item in enumerate(value):
                list.__setitem__(value, index, self._decrypted_as_pypdf(item, number, generation))
        return value

    def _with_signatures_decrypted(self, value: Any, number: int, generation: int) -> Any:
        """Decrypt a signature's /Contents too, as pypdf does, though PDF leaves it in the clear."""
        if isinstance(value, PdfStream) or not isinstance(value, (dict, list)):
            return value
        if isinstance(value, list):
            return [self._with_signatures_decrypted(item, number, generation) for item in value]
        output = {
            key: self._with_signatures_decrypted(item, number, generation)
            for key, item in value.items()
        }
        for key, item in value.items():
            if str(getattr(key, "value", key)) == "Contents" and is_signature_contents(value, item):
                handler = cast(Any, self._pdf).security_handler
                try:
                    data = handler.decrypt(number, generation, bytes(item.data))
                except PdfDecryptionError, ValueError:
                    data = self._decrypted_despite_padding(number, generation, bytes(item.data))
                output[key] = PdfString(data, is_literal=False)
        return output

    def _decrypted_despite_padding(self, number: int, generation: int, data: bytes) -> bytes:
        """A string core cannot decrypt, as pypdf decrypts it: AES data whose padding is wrong
        is kept, cut by its last byte, with a warning, and raises in strict mode.
        """
        handler = cast(Any, self._pdf).security_handler
        match handler.crypt_method(None, None):
            case "AESV2":
                key = handler.object_key(number, generation, b"sAlT")
            case "AESV3":
                key = handler.file_key
            case _:
                return data
        try:
            return CryptAES(key).decrypt(data, strict=self.strict)
        except PdfDecryptionError, ValueError:
            return data

    @functools.cached_property
    def _holds_nul(self) -> bool:
        return b"\x00" in self._data

    def _has_pypdf_only_value(self, entry: Any, *, is_stream: bool = True) -> bool:
        """Whether the object holds a value pypdf's parser reads differently from core's: a
        name running into a NUL byte, which pypdf reads as part of the name, a string escape
        whose backslash pypdf keeps, a carriage return in a literal string, which pypdf
        keeps too, or a hexadecimal string with another character, which pypdf refuses.
        """
        offset = getattr(entry, "offset", None)
        if not isinstance(offset, int):
            return False
        data = self._data
        if is_stream:
            end = OBJECT_VALUES_END.search(data, offset)
            stop = len(data) if end is None else end.start()
        else:
            stop = data.find(b"endobj", offset)
            if stop < 0:
                stop = len(data)
        if (
            self._holds_nul
            and data.find(b"\x00", offset, stop) >= 0
            and NAME_INTO_NUL.search(data, offset, stop) is not None
        ):
            return True
        if (
            data.find(b"\\", offset, stop) >= 0
            and PYPDF_ONLY_ESCAPE.search(data, offset, stop) is not None
        ):
            return True
        if (
            data.find(b"\r", offset, stop) >= 0
            and STRING_ACROSS_CR.search(data, offset, stop) is not None
        ):
            return True
        return HEX_WITH_OTHER.search(data, offset, stop) is not None

    def _has_irregular_dictionary(self, number: int, generation: int) -> bool:
        """Whether core noted a repeated key in the object's dictionaries, or recovered a
        broken entry. pypdf's parser warns there and may read other values (the first of a
        repeated key, for one), so such an object is read as pypdf reads it.
        """
        duplicates: set[tuple[int, int]] = getattr(
            cast(Any, self._pdf).resolver, "irregular_dictionaries", set()
        )
        return bool(duplicates) and (number, generation) in duplicates

    def _repaired_object(self, number: int, generation: int, error: Exception | None) -> Any:
        """The object as pypdf's get_object reads it, when core cannot parse the one at its
        offset: pypdf's own xref offset, then the first `number generation obj` in the file,
        then wherever its failed header read left off, with its messages in strict mode.
        """
        offset = self.xref.get(generation, {}).get(number)
        if not isinstance(offset, int):
            return self._found_object(number, generation)
        stream = BytesIO(self._data)
        stream.seek(offset)
        try:
            found_number, found_generation = self.read_object_header(stream)
            if (found_number, found_generation) != (number, generation):
                raise PdfReadError("Not matching, we parse the file for it")
        except Exception:  # noqa: BLE001
            recovered = self._object_recovery_offset(number, generation)
            if recovered is not None:
                logger.warning("Object ID %d,%d ref repaired", number, generation)
                self.xref[generation][number] = recovered
                stream.seek(recovered)
                found_number, found_generation = self.read_object_header(stream)
            else:
                found_number = found_generation = -1
        if found_number != number and getattr(self, "xref_index", False):
            if self.strict:
                raise PdfReadError(
                    f"Expected object ID ({number} {generation}) does not match actual "
                    f"({found_number} {found_generation}); xref table not zero-indexed."
                ) from error
        elif found_number != number and self.strict:
            raise PdfReadError(
                f"Expected object ID ({number} {generation}) does not match actual "
                f"({found_number} {found_generation})."
            ) from error
        current = (number, generation)
        if current in self._known_objects:
            # As in pypdf, an object stays known once its read fails.
            reference = IndirectObject(number, generation, self)
            raise LimitReachedError(f"Detected loop with self reference for {reference!r}.")
        self._known_objects.add(current)
        found = read_object(stream, self)
        self._known_objects.remove(current)
        return self._decrypted_as_pypdf(found, number, generation)

    def _object_recovery_offset(self, number: int, generation: int) -> int | None:
        """Where the file first has `number generation obj`, from one search of the file for
        all its objects (pypdf 7.4.0), not one search for each object asked for."""
        cache = self._object_recovery_cache
        if cache is None:
            cache = self._object_recovery_cache = {}
            for found_number, found_generation, start in find_objects(self._data):
                cache.setdefault((found_number, found_generation), start)
        return cache.get((number, generation))

    def _stream_closed(self) -> bool:
        """Whether the reader's stream is closed, by close() or by the caller. pypdf reads
        each object from the stream when it is first asked for, so what it has not read
        and cached by then it cannot read any more."""
        return getattr(self.stream, "closed", False) is True

    def _read_closed_stream(self, number: int, generation: int) -> None:
        """Make the call pypdf first makes on its stream to read this object, which raises
        for a closed one: a seek to the object its tables list, a tell before it searches
        the file for one they do not.
        """
        offset = self.xref.get(generation, {}).get(number)
        if offset is None:
            self.stream.tell()
        else:
            self.stream.seek(offset, 0)

    def _found_object(self, number: int, generation: int) -> Any:
        """pypdf's reading of an object its xref does not list: the first `number generation
        obj` in the file, or nothing.
        """
        offset = self._object_recovery_offset(number, generation)
        if offset is None:
            logger.warning("Object %d %d not defined.", number, generation)
            if self.strict:
                raise PdfReadError("Could not find object.")
            return None
        logger.warning("Object %d %d found", number, generation)
        self.xref.setdefault(generation, {})[number] = offset
        stream = BytesIO(self._data)
        stream.seek(offset)
        self.read_object_header(stream)
        found = read_object(stream, self)
        return self._decrypted_as_pypdf(found, number, generation)

    def _read_with_pypdf_rules(self, entry: Any) -> Any:
        offset = getattr(entry, "offset", None)
        header = INDIRECT_HEADER.match(self._data, offset) if isinstance(offset, int) else None
        if header is None:
            return None
        stream = BytesIO(self._data)
        stream.seek(header.end())
        read_non_whitespace(stream)
        stream.seek(-1, 1)
        return read_object(stream, self)

    def _with_decode_references(self, stream: PdfStream, entry: Any) -> PdfStream:
        """Put back the references core resolves in /Filter and its siblings while reading,
        nested ones too, such as /JBIG2Globals in /DecodeParms.
        """
        offset = getattr(entry, "offset", None)
        if not isinstance(offset, int) or self._pdf is None:
            return stream
        if not any(
            (key.str_value if type(key) is PdfName else getattr(key, "value", key)) in DECODE_KEYS
            for key in stream.dictionary
        ):
            return stream
        keyword = stream_keyword(self._data, offset)
        if (
            keyword is None
            or DECODE_KEY_REFERENCE.search(self._data, offset, keyword.start()) is None
        ):
            return stream
        header = INDIRECT_HEADER.match(self._data, offset)
        if header is None:
            return stream
        lexer = RecoveryLexer(self._data)
        lexer.rewind(lexer.skip_ignored_at(header.end()))
        try:
            # The dictionary alone, with its references as they are in the file.
            raw = lexer.parse_dictionary()
        except PdfParseError:
            return stream
        if not isinstance(raw, dict):
            return stream
        restored = dict(stream.dictionary)
        keys = {str(getattr(key, "value", key)): key for key in restored}
        changed = False
        for key, value in raw.items():
            name = str(getattr(key, "value", key))
            if name in DECODE_KEYS and name in keys and _holds_reference(value):
                restored[keys[name]] = value
                changed = True
        return stream.replace(dictionary=restored) if changed else stream

    def _check_stream_length(self, stream: PdfStream, entry: Any) -> None:
        limit = get_configuration().maximum_declared_stream_length
        declared = stream.dictionary.get("Length")
        if isinstance(declared, PdfReference):
            length = self.get_object(
                IndirectObject(declared.object_number, declared.generation_number, self)
            )
            if length is not None and not isinstance(length, (int, float)):
                # pypdf compares the length with 0.
                raise TypeError(
                    f"'>=' not supported between instances of '{type(length).__name__}' and 'int'"
                )
        if isinstance(declared, int):
            if declared > limit:
                raise LimitReachedError(
                    f"Declared stream length of {declared} exceeds maximum allowed length."
                )
            # A plain BytesIO gives only what it has; a class of the caller's is asked.
            if declared > len(stream.raw_data) and type(self._stream) is not BytesIO:
                self._read_declared_length(entry, declared)
            return
        if declared is None and len(stream.raw_data) >= limit:
            # pypdf reads in chunks up to 8192 bytes, and checks each chunk before searching it.
            read, chunk = 0, 16
            while read + chunk < limit:
                read += chunk
                chunk = min(chunk * 2, 8192)
            start = self._data.index(b"stream", entry.offset) + len(b"stream\n")
            read = min(read + chunk, len(self._data) - start)
            raise LimitReachedError(
                f"Read stream length of {read} exceeds maximum allowed length of {limit}."
            )

    def _read_declared_length(self, entry: Any, declared: int) -> None:
        """Read a too-long /Length from the file handle, as pypdf does.

        pypdf reads a stream by asking its file for /Length bytes. From an open file that
        allocates the whole length, so a huge one raises MemoryError where memory is limited.
        A path or bytes are read through BytesIO, which returns only what is there, so pypdf
        and this reader skip the allocation then.
        """
        offset = getattr(entry, "offset", None)
        keyword = stream_keyword(self._data, offset) if isinstance(offset, int) else None
        if keyword is None:
            return
        position = self._stream.tell()
        self._stream.seek(keyword.end())
        try:
            self._stream.read(declared)
        finally:
            self._stream.seek(position)
