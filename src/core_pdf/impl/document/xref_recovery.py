# SPDX-License-Identifier: AGPL-3.0-only

"""Recovering a damaged cross-reference table: scanning, repairing offsets, and inferring
the catalog and trailer.

The PdfDocument methods here are functions taking the document as self;
PdfDocument lists them as its methods.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

from core_pdf.impl.base.diagnostics import MALFORMED, report
from core_pdf.impl.base.exceptions import PdfParseError, PdfUnsupportedError
from core_pdf.impl.base.types import MISSING, PdfByteBuffer, PdfReference
from core_pdf.impl.base.values import recover_pdf_name
from core_pdf.impl.document.page_tree import (
    MAX_PAGE_TREE_DEPTH,
    infer_page_tree_node_type,
    page_tree_extent,
    resolve_page_tree_node_type,
)
from core_pdf.impl.document.security import SECURITY_TRAILER_KEYS
from core_pdf.impl.document.source import (
    TRAILER_METADATA_KEYS,
    is_xref_stream_dictionary,
    object_headers_present,
    xref_stream_candidates,
)
from core_pdf.impl.document.standards import find_pdf_header
from core_pdf.impl.recovery.lexer import PdfLexer, reader_rules_for
from core_pdf.impl.recovery.policy import RecoveryMode
from core_pdf.impl.recovery.resolver import ObjectResolver
from core_pdf.impl.recovery.xref import StrictXRefScanner, XRefScanner, iter_indirect_object_headers
from core_pdf.impl.spec.exceptions import reading_input
from core_pdf.impl.spec.s_07_filters.errors import FilterError
from core_pdf.impl.spec.s_07_syntax.stream import PdfStream
from core_pdf.impl.spec.s_07_syntax.types import PdfDict, PdfObject, ResolvedObjectCache
from core_pdf.impl.spec.s_07_syntax.xref import (
    ParsedXRefSection,
    PdfXRefEntry,
    XRefRevision,
    XRefSectionReader,
    iter_xref_revisions,
    merge_xref_sections,
)
from core_pdf.impl.spec.standards import SemanticContext
lazy from core_pdf_cythonized._markers import markers_present, security_marker_present

if TYPE_CHECKING:
    from core_pdf.impl.document.pdf_document import PdfDocument

# What reading the cross-reference sections raises when they cannot be used, and the
# objects are found by scanning the file instead: a malformed section (reading_input makes
# a PdfParseError of whatever its parser raised), one core does not support, a section
# stream in a filter core cannot decode, and a source that cannot be read.
UNREADABLE_XREF = (PdfParseError, PdfUnsupportedError, FilterError, OSError)


def strict_xref_validation_error(self: PdfDocument[Any]) -> str | None:
    return self.caches.get_keyed(
        "strict_xref_error", self.xref_context, self.read_strict_xref_error
    )


def read_strict_xref_error(self: PdfDocument[Any]) -> str | None:
    start = XRefScanner.find_startxref(self.raw_data, semantic_context=self.xref_context)
    if start is None:
        return None
    try:
        read_section = partial(
            StrictXRefScanner.recover_section_at, self.raw_data, semantic_context=self.xref_context
        )
        with reading_input():
            for _revision in iter_xref_revisions(start, read_section):
                pass
    except UNREADABLE_XREF as error:
        return str(error)
    return None


def brute_force_xref(self: PdfDocument[Any]) -> dict[int, PdfXRefEntry]:
    parsed: dict[int, object] = {}
    context = self.xref_context
    xref = XRefScanner.brute_force_scan(
        self.raw_data,
        stop_at_first_trailer=not self.recovery_scan_all_revisions,
        semantic_context=context,
        parsed_objects=parsed,
    )
    self.pending_parsed_objects = (context, parsed)
    return xref


def brute_forced_objects(self: PdfDocument[Any]) -> dict[int, object]:
    scanned = self.pending_parsed_objects
    if scanned is None or scanned[0] != self.xref_context:
        return {}
    return scanned[1]


def scan_xref(self: PdfDocument[Any]) -> None:
    self.pending_parsed_objects = None
    try:
        self.scan_xref_sections()
    finally:
        parsed = self.brute_forced_objects()
        self.pending_parsed_objects = None
        self.resolver.adopt_parsed_objects(parsed, reader_rules_for(self.xref_context))


def scan_xref_sections(self: PdfDocument[Any]) -> None:
    data = self.raw_data
    # A startxref that names no offset a section can be at leaves the file without its
    # sections, as one that is absent does: the objects are found by scanning.
    recovery_reason = None
    try:
        start = XRefScanner.find_startxref(data, semantic_context=self.xref_context)
    except ValueError:
        start, recovery_reason = None, "invalid xref section"
    else:
        if start is None and b"startxref" in data:
            recovery_reason = "missing startxref"
        elif start is not None and start < 0:
            start, recovery_reason = None, "invalid xref section"

    brute_forced: dict[int, PdfXRefEntry] | None = None

    def brute_force() -> dict[int, PdfXRefEntry]:
        nonlocal brute_forced
        if brute_forced is None:
            brute_forced = self.brute_force_xref()
        return brute_forced

    if start is not None:
        try:
            read_section = SectionReader(data, self.xref_context, self.pdf_header_offset)
            with reading_input():
                revisions = self.read_xref_revisions(start, read_section, brute_force)
                if read_section.moved:
                    self.xref_was_recovered = True
                    left_out = read_section.section_not_read()
                    if left_out is not None:
                        raise PdfParseError(
                            "a cross-reference section is not at its stated offset, and those "
                            f"read in its place leave out the one at byte {left_out}"
                        )
                self.xref = merge_xref_sections(revision.entries for revision in revisions)
                self.trailer_dict = self.merge_revision_trailers(revisions)
                self.repair_stale_xref_offsets(brute_force)
                self.trailer_dict = self.merge_recovered_trailer_metadata(self.trailer_dict)
                root_ref = self.trailer_dict.get("Root")
                if root_ref is None or not self.is_valid_catalog_root(root_ref):
                    self.xref.update(brute_force())
                    self.xref_was_recovered = True
                    self.recovery.malformed(
                        "the trailer names no catalog: the objects were found by scanning", "xref"
                    )
                    catalog_ref = self.infer_catalog_root()
                    if catalog_ref is not None:
                        self.trailer_dict = dict(self.trailer_dict)
                        self.trailer_dict["Root"] = catalog_ref
                    self.trailer_dict = self.merge_recovered_trailer_metadata(self.trailer_dict)
        except UNREADABLE_XREF as error:
            recovery_reason = str(error)
        else:
            return

    self.xref = brute_force()
    self.xref_was_recovered = True
    if recovery_reason is not None:
        self.xref_recovery_reason = recovery_reason
    self.recovery.malformed(
        "the cross-reference table was rebuilt by scanning the file"
        + ("" if recovery_reason is None else f": {recovery_reason}"),
        "xref",
    )
    if not self.xref:
        self.trailer_dict = {}
        return
    catalog_ref = self.infer_catalog_root()
    self.trailer_dict = {"Root": catalog_ref} if catalog_ref is not None else {}
    self.trailer_dict = self.merge_recovered_trailer_metadata(self.trailer_dict)


class SectionReader:
    """Reads the cross-reference section at an offset the file states, or the one it means.

    With bytes before the %PDF- header, an offset that holds no section counted from the
    start of the file is counted from the header, as qpdf, poppler and MuPDF count every
    offset of such a file. Failing that, the section nearest the offset is taken, which
    covers an offset a few bytes out. That one may belong to another save than the offset
    meant: a file saved again has a section for each save (ISO 32000-2 7.5.6), and one
    read in another's place opens the file as it was before a later save. So a document
    whose sections were not all where they were stated to be is read from them only when
    they are all the file has, which section_not_read tells; qpdf, poppler and MuPDF
    rebuild the table from the objects whenever an offset holds no section.
    """

    __slots__ = ("context", "data", "header_offset", "moved", "read")

    def __init__(
        self, data: PdfByteBuffer, context: SemanticContext | None, header_offset: Callable[[], int]
    ) -> None:
        self.data = data
        self.context = context
        self.header_offset = header_offset
        # Whether a section was read from somewhere other than its stated offset, and
        # where each section read is.
        self.moved = False
        self.read: set[int] = set()

    def __call__(self, offset: int, /, *, stream_only: bool = False) -> ParsedXRefSection:
        try:
            section = XRefScanner.parse_section_at(
                self.data, offset, stream_only=stream_only, semantic_context=self.context
            )
        except PdfParseError:
            self.moved = True
            section = self.section_meant(offset, stream_only)
        self.read.add(section.offset)
        return section

    def section_meant(self, offset: int, stream_only: bool) -> ParsedXRefSection:
        shift = self.header_offset()
        if shift:
            try:
                section = XRefScanner.parse_section_at(
                    self.data,
                    offset + shift,
                    stream_only=stream_only,
                    semantic_context=self.context,
                )
            except PdfParseError:
                pass
            else:
                report(
                    MALFORMED,
                    "xref",
                    "a cross-reference section is at its stated offset counted from the "
                    "%PDF- header, which bytes precede",
                )
                return section
        return XRefScanner.recover_section_at(
            self.data, offset, stream_only=stream_only, semantic_context=self.context
        )

    def section_not_read(self) -> int | None:
        """The offset of a cross-reference section of the file that was not read, or None
        when the sections read are all it has."""
        data = self.data
        for candidate in XRefScanner.find_nearby_sections(data, len(data), window=len(data)):
            if candidate in self.read:
                continue
            try:
                with reading_input():
                    XRefScanner.parse_section_at(data, candidate, semantic_context=self.context)
            except UNREADABLE_XREF:
                continue
            return candidate
        return None


def read_xref_revisions(
    self: PdfDocument[Any],
    start: int,
    read_section: XRefSectionReader,
    brute_force: Callable[[], dict[int, PdfXRefEntry]],
) -> list[XRefRevision]:
    revisions: list[XRefRevision] = []
    try:
        # extend keeps the revisions read before one that fails.
        with reading_input():
            revisions.extend(iter_xref_revisions(start, read_section))
    except UNREADABLE_XREF as error:
        # Recovery that stops at the first trailer keeps the sections read before a
        # broken /Prev, which name the catalog, and finds the other objects by scanning.
        if self.recovery_scan_all_revisions or not any(
            "Root" in revision.trailer for revision in revisions
        ):
            raise
        self.xref_was_recovered = True
        self.xref_recovery_reason = str(error)
        self.recovery.malformed(
            f"a cross-reference section was replaced by scanning the file: {error}", "xref"
        )
        revisions.append(XRefRevision(0, brute_force(), {}))
    return revisions


def repair_stale_xref_offsets(
    self: PdfDocument[Any], brute_force: Callable[[], dict[int, PdfXRefEntry]] | None = None
) -> None:
    header_offset = self.pdf_header_offset()
    recovered_xref: dict[int, PdfXRefEntry] | None = None
    repaired = False
    selected = [
        (key, entry)
        for key, entry in self.xref.items()
        if entry.in_use and entry.object_stream is None and entry.offset >= 0
    ]
    matched = object_headers_present(
        self.raw_data, [key for key, _ in selected], [entry.offset for _, entry in selected]
    )
    for (key, entry), present in zip(selected, matched, strict=True):
        if present:
            continue
        if self.xref_entry_header_nearby(key, entry):
            continue
        if header_offset:
            shifted = entry._replace(offset=entry.offset + header_offset)
            if self.xref_entry_matches_header(key, shifted):
                self.xref[key] = shifted
                repaired = True
                continue
            shifted_offset = self.find_xref_entry_header(key, entry.offset + header_offset)
            if shifted_offset is not None:
                self.xref[key] = entry._replace(offset=shifted_offset)
                repaired = True
                continue
        if recovered_xref is None:
            recovered_xref = self.brute_force_xref() if brute_force is None else brute_force()
        replacement = recovered_xref.get(key)
        if replacement is None or not replacement.in_use or replacement.object_stream is not None:
            continue
        if replacement.offset != entry.offset:
            self.xref[key] = replacement
            repaired = True

    if repaired:
        self.xref_was_recovered = True
        self.recovery.malformed(
            "cross-reference offsets that point at no object were corrected", "xref"
        )


def pdf_header_offset(self: PdfDocument[Any]) -> int:
    return max(0, find_pdf_header(self.raw_data))


def find_xref_entry_header(self: PdfDocument[Any], key: int, offset: int) -> int | None:
    data = self.raw_data
    expected_object_number = key >> 16
    expected_generation_number = key & 0xFFFF
    search_start = max(0, offset - 1024)
    search_end = min(len(data), offset + 1024)
    for parsed_offset, object_number, generation_number in iter_indirect_object_headers(
        data, search_start, search_end, allow_prefix_before_start=True
    ):
        if (
            object_number == expected_object_number
            and generation_number == expected_generation_number
        ):
            return parsed_offset
    return None


def xref_entry_matches_header(self: PdfDocument[Any], key: int, entry: PdfXRefEntry) -> bool:
    return object_headers_present(self.raw_data, [key], [entry.offset])[
        0
    ] or self.xref_entry_header_nearby(key, entry)


def xref_entry_header_nearby(self: PdfDocument[Any], key: int, entry: PdfXRefEntry) -> bool:
    data = self.raw_data
    offset = entry.offset
    data_len = len(data)
    if offset < 0 or offset >= data_len:
        return False
    search_end = min(data_len, offset + 64)
    for parsed_offset, object_number, generation_number in iter_indirect_object_headers(
        data, offset, search_end, allow_prefix_before_start=True
    ):
        return (
            parsed_offset == offset
            and object_number == key >> 16
            and generation_number == key & 0xFFFF
        )
    return False


def is_valid_catalog_root(self: PdfDocument[Any], root_ref: object) -> bool:
    reuse_resolver = (
        self.trailer_dict.get("Encrypt") is None and self.trailer_dict.get("AuthCode") is None
    )
    if reuse_resolver:
        resolver = self.resolver
        resolver.xref = self.xref
    else:
        resolver = ObjectResolver(self.raw_data, self.xref, semantic_context=self.xref_context)
    valid = False
    try:
        root = resolver.as_dict(root_ref)
        if root is None:
            return False
        if recover_pdf_name(root.get("Type")) != "Catalog":
            return False
        pages = resolver.dict_at(root, "Pages")
        if pages is None:
            return False
        node_type = resolve_page_tree_node_type(resolver, pages)
        if node_type != "Pages":
            return False
        kids, count = page_tree_extent(resolver.resolve, pages)
        valid = kids is not None or count is not None
        return valid
    except Exception:
        return False
    finally:
        if not reuse_resolver:
            resolver.close()
        elif not valid:
            for stream in resolver.detach_parsed_caches():
                stream.close()


def infer_catalog_root(self: PdfDocument[Any]) -> PdfReference | None:
    data = self.raw_data
    object_cache: ResolvedObjectCache = {}
    resolver = ObjectResolver(self.raw_data, self.xref, semantic_context=self.xref_context)
    # It reads the objects as the scan that found them did, one not ended by endobj too.
    lexer = PdfLexer(data, semantic_context=self.xref_context, mode=RecoveryMode.RESOLVING)
    entries_by_ref = {
        (k >> 16, k & 0xFFFF): entry for k, entry in self.xref.items() if entry.in_use
    }
    unclaimed = dict(self.brute_forced_objects())

    def resolve_compressed(ref: PdfReference, stream_number: int | None) -> PdfObject | None:
        # An object stream that failed to load fails again for each object in it, as every
        # one of an encrypted document's does before its security handler is ready.
        failure = (
            None if stream_number is None else resolver.failed_object_streams.get(stream_number)
        )
        if failure is not None and failure[0] is resolver.decipher:
            return None
        return resolver.resolve_or_none(ref)

    def parse_at(offset: int) -> Any:
        parsed = unclaimed.pop(offset, MISSING)
        if parsed is not MISSING:
            return parsed
        lexer.rewind(offset)
        return lexer.parse_indirect_object()

    def resolve_for_inference(value: object, depth: int = 0) -> object:
        if depth > 12:
            return None
        if not isinstance(value, PdfReference):
            return value
        key = (value.object_number, value.generation_number)
        if key in object_cache:
            return object_cache[key]
        entry = entries_by_ref.get(key)
        if entry is None and value.generation_number != 0:
            key = (value.object_number, 0)
            entry = entries_by_ref.get(key)
        if entry is None:
            return None
        if entry.object_stream is not None:
            resolved = resolve_compressed(value, entry.object_stream)
            object_cache[key] = resolved
            return resolved
        try:
            resolved = parse_at(entry.offset)
        except Exception:
            return None
        object_cache[key] = resolved
        return resolved

    def page_tree_score(node: object, depth: int = 0, seen: set[int] | None = None) -> int:
        if depth > MAX_PAGE_TREE_DEPTH:
            return -1000
        if seen is None:
            seen = set()
        node = resolve_for_inference(node, depth)
        if not isinstance(node, dict):
            return -100
        marker = id(node)
        if marker in seen:
            return -100
        seen.add(marker)
        node_type = recover_pdf_name(resolve_for_inference(node.get("Type"), depth + 1))
        if node_type is None:
            node_type = infer_page_tree_node_type(node)
        if node_type == "Page":
            score = 10
            if node.get("Contents") is not None:
                score += 3
            if node.get("MediaBox") is not None:
                score += 2
            return score
        if node_type != "Pages":
            return -50
        kids = resolve_for_inference(node.get("Kids"), depth + 1)
        count = resolve_for_inference(node.get("Count"), depth + 1)
        score = 15
        if type(count) is int and count >= 0:
            score += min(count, 20)
        if not isinstance(kids, list) or not kids:
            return score - 20
        child_scores = [page_tree_score(kid, depth + 1, seen.copy()) for kid in kids[:32]]
        valid_children = [child_score for child_score in child_scores if child_score > 0]
        if not valid_children:
            return score - 30
        return score + sum(valid_children)

    def catalog_score(obj: object) -> int:
        if not isinstance(obj, dict):
            return -1000
        type_name = recover_pdf_name(obj.get("Type"))
        pages = obj.get("Pages")
        score = 0
        if type_name == "Catalog":
            score += 100
        elif pages is not None:
            score += 25
        else:
            return -100
        if pages is not None:
            pages_score = page_tree_score(pages)
            if pages_score <= 0:
                score -= 150
            else:
                score += pages_score
        for key in ("Outlines", "Names", "Dests", "AcroForm", "PageLabels"):
            if obj.get(key) is not None:
                score += 2
        return score

    def select_catalog_root() -> PdfReference | None:
        candidates = sorted(
            {
                (
                    k >> 16,
                    k & 0xFFFF,
                    entry.offset if entry.object_stream is None else 0,
                    entry.object_stream is not None,
                    entry.object_stream,
                )
                for k, entry in self.xref.items()
                if entry.in_use and (entry.object_stream is not None or entry.offset >= 0)
            },
            key=lambda item: (item[3], item[2], item[0]),
        )
        scored: list[tuple[int, int, int, int]] = []
        for obj_num, gen_num, offset, compressed, stream_number in candidates:
            if compressed:
                obj = resolve_compressed(PdfReference(obj_num, gen_num), stream_number)
            else:
                try:
                    obj = parse_at(offset)
                except Exception:
                    continue
            object_cache[(obj_num, gen_num)] = obj
            score = catalog_score(obj)
            if score > -100:
                scored.append((score, -offset, obj_num, gen_num))
        if not scored:
            return None
        scored.sort(reverse=True)
        ignored, ignored, obj_num, gen_num = scored[0]
        return PdfReference(obj_num, gen_num)

    try:
        return select_catalog_root()
    finally:
        object_cache.clear()
        lexer.close()
        resolver.close()


def missing_trailer_keys(trailer: PdfDict) -> list[str]:
    """The entries a trailer lacks that an earlier trailer, or the file's objects, may give.

    7.5.6 has an update's trailer repeat every entry of the one before, and files leave
    some out, so those are looked for. An entry given as null is not one of them: null is
    how an update says the entry is gone, which leaving it out cannot say to a reader that
    looks further. The security entries are looked for either way, as a file whose strings
    are encrypted cannot be read without them.
    """
    return [
        key
        for key in TRAILER_METADATA_KEYS
        if trailer.get(key) is None and (key in SECURITY_TRAILER_KEYS or key not in trailer)
    ]


def merge_revision_trailers(self: PdfDocument[Any], revisions: Sequence[XRefRevision]) -> PdfDict:
    trailer = revisions[0].trailer
    if len(revisions) == 1:
        return trailer
    missing_keys = missing_trailer_keys(trailer)
    if not missing_keys:
        return trailer
    merged: PdfDict | None = None
    for revision in revisions[1:]:
        candidate = revision.trailer
        for key in missing_keys:
            if (merged or trailer).get(key) is not None or key not in candidate:
                continue
            value = candidate[key]
            if self.is_valid_trailer_metadata_value(key, value):
                if merged is None:
                    merged = dict(trailer)
                merged[key] = value
    return trailer if merged is None else merged


def merge_recovered_trailer_metadata(self: PdfDocument[Any], trailer: PdfDict) -> PdfDict:
    missing_keys = missing_trailer_keys(trailer)
    if not missing_keys:
        return trailer
    if SECURITY_TRAILER_KEYS.issuperset(missing_keys):
        if not security_marker_present(self.raw_data):
            return trailer
    elif not self.xref_was_recovered and not (
        any(
            markers_present(
                self.raw_data, tuple(b"/" + key.encode("ascii") for key in missing_keys)
            )
        )
        or (
            not SECURITY_TRAILER_KEYS.isdisjoint(missing_keys)
            and security_marker_present(self.raw_data)
        )
    ):
        return trailer
    recovered = self.infer_trailer_metadata()
    if not recovered:
        return trailer
    merged = dict(trailer)
    for key in missing_keys:
        if key in recovered:
            merged[key] = recovered[key]
    return merged


def infer_trailer_metadata(self: PdfDocument[Any]) -> PdfDict:
    metadata: PdfDict = {}

    for candidate in self.literal_trailer_dictionaries():
        for key in TRAILER_METADATA_KEYS:
            if key not in candidate:
                continue
            value = candidate[key]
            if self.is_valid_trailer_metadata_value(key, value):
                metadata[key] = value

    missing_keys = [key for key in TRAILER_METADATA_KEYS if key not in metadata]
    if not missing_keys:
        return metadata
    if (
        SECURITY_TRAILER_KEYS.issuperset(missing_keys)
        and metadata
        and not security_marker_present(self.raw_data)
    ):
        return metadata

    for candidate in self.iter_recoverable_xref_stream_dictionaries():
        for key in missing_keys:
            if key not in candidate:
                continue
            value = candidate[key]
            if self.is_valid_trailer_metadata_value(key, value):
                metadata[key] = value
    return metadata


def literal_trailer_dictionaries(self: PdfDocument[Any]) -> tuple[PdfDict, ...]:
    return self.caches.get_keyed(
        "literal_trailers", self.xref_context, self.collect_literal_trailer_dictionaries
    )


def collect_literal_trailer_dictionaries(self: PdfDocument[Any]) -> tuple[PdfDict, ...]:
    return tuple(self.iter_literal_trailer_dictionaries())


def iter_literal_trailer_dictionaries(self: PdfDocument[Any]) -> Iterator[PdfDict]:
    data = self.raw_data
    lexer = PdfLexer(data, semantic_context=self.xref_context)
    try:
        search_from = 0
        while True:
            marker = data.find(b"trailer", search_from)
            if marker < 0:
                break
            search_from = marker + len(b"trailer")
            dict_start = data.find(b"<<", search_from, search_from + 4096)
            if dict_start < 0:
                continue
            lexer.rewind(dict_start)
            try:
                candidate = lexer.parse_dictionary()
            except Exception:
                continue
            yield candidate
    finally:
        lexer.close()


def iter_recoverable_xref_stream_dictionaries(self: PdfDocument[Any]) -> Iterator[PdfDict]:
    data = self.raw_data
    data_len = len(data)
    starts = sorted(
        {
            entry.offset
            for entry in self.xref.values()
            if entry.in_use and entry.object_stream is None and 0 <= entry.offset < data_len
        }
    )
    lexer = PdfLexer(data, semantic_context=self.xref_context)
    try:
        for index in xref_stream_candidates(data, starts, data_len):
            start = starts[index]
            # Only a stream's dictionary decides; a dictionary that parses and
            # does not qualify is passed over without parsing its stream.
            lexer.rewind(start)
            try:
                lexer.read_indirect_header()
                lexer.pos = lexer.skip_ignored_at(lexer.pos)
                if data[lexer.pos : lexer.pos + 2] == b"<<" and not is_xref_stream_dictionary(
                    lexer.parse_dictionary()
                ):
                    continue
            except Exception:
                pass
            lexer.rewind(start)
            try:
                obj = lexer.parse_indirect_object()
            except Exception:
                continue
            if not isinstance(obj, PdfStream):
                continue
            dictionary = obj.dictionary
            if is_xref_stream_dictionary(dictionary):
                yield dictionary
    finally:
        lexer.close()


def is_valid_trailer_metadata_value(self: PdfDocument[Any], key: str, value: object) -> bool:
    if key == "Info":
        return isinstance(value, (PdfReference, dict))
    if key == "ID":
        return isinstance(value, (list, tuple)) and len(value) > 0
    if key == "Encrypt":
        return value is not None
    return key == "AuthCode"
