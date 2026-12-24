# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, overload

import core_pdf.impl.spec.s_07_syntax.lexer
import core_pdf.impl.spec.s_07_syntax.resolver
from core_pdf.impl.base.diagnostics import MALFORMED, Diagnostics, error_kind
from core_pdf.impl.base.exceptions import PdfDecryptionError, PdfParseError, PdfUnsupportedError
from core_pdf.impl.base.types import MISSING, PdfReference, PdfString
from core_pdf.impl.base.values import (
    decode_pdf_text_string,
    lenient_float,
    lenient_int,
    recover_pdf_name,
)
from core_pdf.impl.graphics.stream_decoding import decode_stream_data
from core_pdf.impl.recovery.lexer import PdfLexer
from core_pdf.impl.recovery.policy import RecoveryMode
from core_pdf.impl.recovery.xref import iter_indirect_object_headers
from core_pdf.impl.spec.limits import DEFAULT_LIMITS, within
from core_pdf.impl.spec.s_07_filters import pipeline
from core_pdf.impl.spec.s_07_filters.decode_spec import StreamDecoder
from core_pdf.impl.spec.s_07_filters.errors import FilterError
from core_pdf.impl.spec.s_07_syntax import resources
from core_pdf.impl.spec.s_07_syntax.resolution import resolve_reference_chain
from core_pdf.impl.spec.s_07_syntax.stream import PdfStream
from core_pdf.impl.spec.s_07_syntax.types import PdfArray, PdfDict, PdfObject, PdfValueResolver
from core_pdf.impl.spec.s_07_syntax.xref import PdfXRefEntry, key_for
from core_pdf.impl.spec.s_07_syntax_primitives.tokens import LexicalRules
lazy import core_pdf.impl.spec.s_07_syntax.objects
lazy from core_pdf.impl.recovery.objects import PdfObjectStream

LEXER_POOL_LIMIT = 8


class ObjectResolver(core_pdf.impl.spec.s_07_syntax.resolver.ObjectResolver):
    __slots__ = (
        "diagnostics",
        "limits",
        "irregular_dictionaries",
        "lexer_pool",
        "parsed_objects",
        "parsed_rules",
        "strict_reads",
        "unterminated_objects",
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.lexer_pool: list[PdfLexer] | None = []
        # Where an object that had to be looked for is recorded: its document's diagnostics.
        self.diagnostics: Diagnostics | None = None
        # The limits its streams are decoded under: its document's.
        self.limits = DEFAULT_LIMITS
        # The indirect objects whose dictionaries repeat a key or needed recovery, as their
        # lexers note them.
        self.irregular_dictionaries: set[tuple[int, int]] = set()
        # The indirect objects read though something other than endobj followed their
        # values, as their lexers note them.
        self.unterminated_objects: set[tuple[int, int]] = set()
        self.parsed_objects: dict[int, object] = {}
        self.parsed_rules: LexicalRules | None = None
        # Once record_strict_reads is called, by offset, each plain indirect object the scanner
        # read as the strict scanner would: (object number, generation, end, value, lexical
        # rules). A save reuses these rather than reading the same bytes again with the strict
        # lexer; nothing else pays for them.
        self.strict_reads: dict[int, tuple[int, int, int, object, LexicalRules]] | None = None
        super().__init__(*args, **kwargs)

    def adopt_parsed_objects(self, objects: dict[int, object], rules: LexicalRules) -> None:
        with self.lock:
            self.parsed_objects = objects
            self.parsed_rules = rules

    def record_strict_reads(self) -> None:
        if self.strict_reads is None:
            self.strict_reads = {}

    def detach_parsed_caches(
        self,
    ) -> tuple[core_pdf.impl.spec.s_07_syntax.objects.PdfObjectStream, ...]:
        if self.strict_reads is not None:
            self.strict_reads = {}
        return super().detach_parsed_caches()

    def close(self) -> None:
        with self.lock:
            self.parsed_objects = {}
            lexers = self.lexer_pool
            self.lexer_pool = None
        if lexers:
            for lexer in lexers:
                lexer.close()
        super().close()

    def xref_entry(self, ref: PdfReference) -> PdfXRefEntry | None:
        entry = super().xref_entry(ref)
        if entry is None and ref.generation_number != 0:
            entry = self.xref.get(key_for(ref.object_number, 0))
        return entry

    def create_object_stream(self, stream: PdfStream) -> PdfObjectStream:
        return PdfObjectStream(
            stream,
            semantic_context=self.semantic_context,
            irregular_dictionaries=self.irregular_dictionaries,
        )

    def note_irregular_dictionary(self, lexer: PdfLexer) -> None:
        if lexer.current_obj_num is not None:
            self.irregular_dictionaries.add((lexer.current_obj_num, lexer.current_gen_num or 0))

    def note_unterminated_object(self, object_number: int, generation_number: int) -> None:
        self.unterminated_objects.add((object_number, generation_number))

    def load_indirect_object(
        self,
        lexer: core_pdf.impl.spec.s_07_syntax.lexer.PdfLexer,
        offset: int,
        *,
        expected_reference: PdfReference,
    ) -> object:
        if (
            self.parsed_objects
            and lexer.decipher is None
            and type(lexer) is PdfLexer
            and lexer.lexical_rules == self.parsed_rules
        ):
            with self.lock:
                parsed = self.parsed_objects.pop(offset, MISSING)
            if parsed is not MISSING:
                return parsed
        try:
            lexer.rewind(offset)
            return lexer.parse_indirect_object()
        except PdfDecryptionError, PdfUnsupportedError:
            raise
        except Exception as error:
            recovered = self.recover_indirect_object(lexer, offset, expected_reference)
            if self.diagnostics is not None:
                self.diagnostics.record(
                    MALFORMED,
                    "object",
                    f"object {expected_reference.object_number} could not be read at its "
                    f"offset and was looked for near it: {error}",
                )
            return recovered

    def get_object_stream(
        self, stream_number: int
    ) -> core_pdf.impl.spec.s_07_syntax.objects.PdfObjectStream | None:
        """The object stream of that number. One that cannot be decoded, its data damaged
        or in a filter core does not have, leaves the objects in it unreadable: that is
        recorded once, and what asked for one of them is told as it is of an object whose
        own bytes are damaged, by a PdfParseError, which what reads a document reads around."""
        with self.lock:
            failure = self.failed_object_streams.get(stream_number)
        try:
            return super().get_object_stream(stream_number)
        except PdfDecryptionError:
            raise
        except (FilterError, PdfParseError) as error:
            if self.diagnostics is not None and (
                failure is None or failure[0] is not self.decipher
            ):
                self.diagnostics.record(
                    error_kind(error),
                    "object-stream",
                    f"object stream {stream_number} could not be read, and the objects in "
                    f"it were left out: {error}",
                )
            if isinstance(error, PdfParseError):
                raise
            raise PdfParseError(
                f"object stream {stream_number} could not be read: {error}"
            ) from error

    def load_compressed_object(self, ref: PdfReference, entry: PdfXRefEntry) -> object:
        stream_number = entry.object_stream
        if stream_number is None:
            return None
        container = self.get_object_stream(stream_number)
        return None if container is None else container.get(ref.object_number)

    def resolve_stream(self, stream: PdfStream) -> PdfStream:
        stream = super().resolve_stream(stream)
        return (
            stream.replace(decoder=self.stream_decoder())
            if stream.decoder is pipeline.decode_stream_data
            else stream
        )

    def stream_decoder(self) -> StreamDecoder:
        """What decodes this resolver's streams: under its document's limits when they are
        not the defaults, wherever the stream's data is asked for."""
        return decode_stream_data if self.limits is DEFAULT_LIMITS else self.decode_stream

    def decode_stream(
        self,
        data: bytes | memoryview,
        dictionary: object | None,
        *,
        parent_dictionary: object | None = None,
    ) -> bytes:
        with within(self.limits):
            return decode_stream_data(data, dictionary, parent_dictionary=parent_dictionary)

    def get_lexer(self) -> PdfLexer:
        with self.lock:
            pool = self.lexer_pool
            lexer = pool.pop() if pool else None
        if lexer is None:
            lexer = PdfLexer(
                self.data,
                reference_resolver=self.resolve,
                decipher=self.decipher,
                stream_decoder=self.stream_decoder(),
                semantic_context=self.semantic_context,
                mode=RecoveryMode.RESOLVING,
            )
            lexer.on_irregular_dictionary = self.note_irregular_dictionary
            lexer.on_unterminated_object = self.note_unterminated_object
            lexer.strict_reads = self.strict_reads
            return lexer
        lexer.reference_resolver = self.resolve
        lexer.decipher = self.decipher
        lexer.strict_reads = self.strict_reads
        if lexer.semantic_context is not self.semantic_context:
            lexer.semantic_context = self.semantic_context
        return lexer

    def release_lexer(self, lexer: core_pdf.impl.spec.s_07_syntax.lexer.PdfLexer) -> None:
        if type(lexer) is PdfLexer and lexer.raw_data.obj is self.data.obj:
            with self.lock:
                pool = self.lexer_pool
                if pool is not None and len(pool) < LEXER_POOL_LIMIT:
                    pool.append(lexer)
                    return
        lexer.close()

    def recover_indirect_object(
        self,
        lexer: core_pdf.impl.spec.s_07_syntax.lexer.PdfLexer,
        offset: int,
        expected_reference: PdfReference,
    ) -> object:
        """The object whose header is near offset: the one referred to, or, if none there has
        its number, the first."""
        data = lexer.raw_data
        search_start = max(0, offset - 128)
        search_end = min(len(data), offset + 128)
        headers = list(
            iter_indirect_object_headers(
                data, search_start, search_end, source_buffer=lexer.source_buffer
            )
        )
        if not headers:
            raise PdfParseError("expected indirect object header")
        number = expected_reference.object_number
        header = next((header for header in headers if header[1] == number), headers[0])
        lexer.rewind(header[0])
        return lexer.parse_indirect_object()

    def resolve_or_none(self, value: object) -> PdfObject | None:
        try:
            return self.resolve(value)
        except Exception:
            return None

    def resolve_name_or_text(self, value: object, *, name_like: bool = False) -> str | None:
        text = self.resolve_name(value)
        if text is None and name_like:
            text = self.resolve_name_like_value(value)
        return text or self.resolve_str(value)

    def resolve_name_like_value(self, resolved: object) -> str | None:
        val = self.resolve(resolved)
        name = recover_pdf_name(val)
        if name is not None:
            return name
        if type(val) is PdfString:
            return self.decode_text(val.data)
        return None

    def resolve_float(self, value: object, default: float | None = 0.0) -> float | None:
        return lenient_float(self.resolve(value), default)

    def resolve_name(self, value: object) -> str | None:
        return recover_pdf_name(resolve_reference_chain(value, self.resolve))

    def resolve_int(self, value: object, default: int | None = None) -> int | None:
        return lenient_int(self.resolve(value), default)

    def as_dict(self, value: object) -> PdfDict | None:
        resolved = self.resolve(value)
        return resolved if isinstance(resolved, dict) else None

    def dict_at(self, container: Mapping[Any, object], key: object) -> PdfDict | None:
        resolved = self.resolve(container.get(key))
        return resolved if isinstance(resolved, dict) else None

    def array_at(self, container: Mapping[Any, object], key: object) -> PdfArray | None:
        resolved = self.resolve(container.get(key))
        return resolved if isinstance(resolved, list) else None

    @overload
    def int_at(
        self, container: Mapping[Any, object], key: object, default: None = None
    ) -> int | None: ...

    @overload
    def int_at(self, container: Mapping[Any, object], key: object, default: int) -> int: ...

    def int_at(
        self, container: Mapping[Any, object], key: object, default: int | None = None
    ) -> int | None:
        return lenient_int(self.resolve(container.get(key)), default)

    @overload
    def float_at(
        self, container: Mapping[Any, object], key: object, default: None
    ) -> float | None: ...

    @overload
    def float_at(
        self, container: Mapping[Any, object], key: object, default: float = 0.0
    ) -> float: ...

    def float_at(
        self, container: Mapping[Any, object], key: object, default: float | None = 0.0
    ) -> float | None:
        return lenient_float(self.resolve(container.get(key)), default)

    def name_at(self, container: Mapping[Any, object], key: object) -> str | None:
        return self.resolve_name(container.get(key))

    def resolve_box(
        self, value: object, *, python_syntax: bool = True
    ) -> tuple[float, float, float, float] | None:
        return super().resolve_box(value, python_syntax=python_syntax)

    def decode_text(self, data: bytes) -> str:
        return decode_pdf_text_string(data)


def resolve_resource_dict(value: object, resolver: PdfValueResolver) -> PdfDict | None:
    try:
        return resources.resolve_resource_dict(value, resolver)
    except PdfParseError:
        return None
