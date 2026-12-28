# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import contextlib
import mmap
import threading
from collections.abc import Iterable, Sequence
from types import TracebackType
from typing import TYPE_CHECKING, Any, BinaryIO, Generic, Protocol, Self, TypeVar

from core_pdf.impl.base.caches import DocumentCaches
from core_pdf.impl.base.collector import pauses_collector
from core_pdf.impl.base.diagnostics import MALFORMED, Diagnostic, Diagnostics, Recording
from core_pdf.impl.base.exceptions import (
    ExtractionScope,
    PdfDocumentClosedError,
    PdfEmptySourceError,
    PdfError,
    PdfParseError,
)
from core_pdf.impl.base.types import PageScoped, PdfSource
from core_pdf.impl.base.values import recover_pdf_name
from core_pdf.impl.document.metadata import MetadataRecord, resolve_metadata
from core_pdf.impl.document.pdf_page import PdfPage
from core_pdf.impl.document.standards import discover_profile_claims
from core_pdf.impl.fonts.fallback import RasterFontRepository
from core_pdf.impl.recovery.policy import Recovery
from core_pdf.impl.recovery.resolver import ObjectResolver
from core_pdf.impl.spec.limits import DEFAULT_LIMITS, Limits
from core_pdf.impl.spec.s_07_security.standard import StandardSecurityHandler
from core_pdf.impl.spec.s_07_syntax.types import PdfDict
from core_pdf.impl.spec.s_07_syntax.xref import PdfXRefEntry
from core_pdf.impl.spec.standards import DocumentStandards, SemanticContext
lazy from core_pdf.impl.base.pages import PageSelection
lazy from core_pdf.impl.document.structure import StructureTree
lazy from core_pdf.impl.extract.selection import extract_document
lazy from core_pdf.impl.output.media import ImageRecord
lazy from core_pdf.impl.output.model import Document

if TYPE_CHECKING:
    from core_pdf.impl.fonts.fallback import RasterFontProviderLike
    from core_pdf.impl.spec.s_07_syntax.types import Decipher


from core_pdf.impl.document import associated_files as attached
from core_pdf.impl.document import fields as form_fields
from core_pdf.impl.document import navigation, page_tree, security, xref_recovery
from core_pdf.impl.document.operations import DocumentOperation
from core_pdf.impl.document.page_tree import PageLookup
from core_pdf.impl.document.source import load_source

PageT = TypeVar("PageT", bound=PdfPage, default=PdfPage)


def object_numbers(objects: set[tuple[int, int]], limit: int = 12) -> str:
    """The object numbers of objects, lowest first, and how many more there are past limit."""
    numbers = sorted(number for number, generation in objects)
    listed = ", ".join(map(str, numbers[:limit]))
    return listed if len(numbers) <= limit else f"{listed} and {len(numbers) - limit} more"


class DocumentAdapter(Protocol):
    def apply(self, document: Document, /) -> Document: ...


class PdfDocument(Generic[PageT]):
    page_class: type[PdfPage] = PdfPage

    __slots__ = (
        "source",
        "raw_data",
        "xref",
        "trailer_dict",
        "decipher",
        "resolver",
        "file_handle",
        "xref_was_recovered",
        "xref_recovery_reason",
        "recovery_scan_all_revisions",
        "verify_permissions",
        "raster_font_provider",
        "page_tree_was_recovered",
        "_closed",
        "closing",
        "operation_lock",
        "operation_cancelled",
        "active_operations",
        "_standards",
        "standards_complete",
        "font_decoders",
        "caches",
        "pending_parsed_objects",
        "_recovery",
        "_diagnostics",
        "limits",
    )
    source: PdfSource
    raw_data: bytes | mmap.mmap
    xref: dict[int, PdfXRefEntry]
    trailer_dict: PdfDict
    decipher: Decipher | None
    resolver: ObjectResolver
    file_handle: BinaryIO | None
    xref_was_recovered: bool
    xref_recovery_reason: str | None
    recovery_scan_all_revisions: bool
    verify_permissions: bool
    raster_font_provider: RasterFontProviderLike | RasterFontRepository | None
    page_tree_was_recovered: bool
    _closed: bool
    closing: bool
    operation_lock: threading.RLock
    operation_cancelled: threading.Event
    active_operations: int
    _standards: DocumentStandards
    standards_complete: bool
    font_decoders: dict[object, object]
    caches: DocumentCaches
    pending_parsed_objects: tuple[SemanticContext | None, dict[int, object]] | None
    _recovery: Recovery
    _diagnostics: Diagnostics
    limits: Limits

    def __init__(
        self,
        source: PdfSource,
        password: str | bytes = "",
        *,
        recovery_scan_all_revisions: bool = True,
        raster_font_provider: RasterFontProviderLike | None = None,
        limits: Limits | None = None,
        verify_permissions: bool = True,
    ) -> None:
        self._closed = False
        self.closing = False
        self.limits = DEFAULT_LIMITS if limits is None or limits == DEFAULT_LIMITS else limits
        self._diagnostics = Diagnostics(self.limits)
        self._recovery = Recovery(True, self._diagnostics)
        self.operation_lock = threading.RLock()
        self.operation_cancelled = threading.Event()
        self.active_operations = 0
        self.source = source
        self.file_handle = None
        self.raw_data = b""
        self.decipher = None
        self.xref = {}
        self.trailer_dict = {}
        self.xref_was_recovered = False
        self.xref_recovery_reason = None
        self.recovery_scan_all_revisions = recovery_scan_all_revisions
        self.verify_permissions = verify_permissions
        self.raster_font_provider = RasterFontRepository(raster_font_provider)
        self.page_tree_was_recovered = False
        self._standards = DocumentStandards()
        self.standards_complete = False
        self.font_decoders = {}
        self.pending_parsed_objects = None
        self.caches = DocumentCaches()
        try:
            self.raw_data, self.file_handle = load_source(source)
            if not len(self.raw_data):
                raise PdfEmptySourceError("PDF source is empty")
            # What the file's structure is read around is recorded as the page's is.
            with self.recording():
                self.negotiate_security(password)
        except BaseException:
            self.close()
            raise

    @property
    def font_semantic_context(self) -> SemanticContext | None:
        return self.resolver.semantic_context

    @classmethod
    def open(
        cls,
        source: PdfSource,
        password: str | bytes = "",
        *,
        recovery_scan_all_revisions: bool = True,
        raster_font_provider: RasterFontProviderLike | None = None,
        limits: Limits | None = None,
        verify_permissions: bool = True,
    ) -> Self:
        """Open a PDF. limits: the limits the document is read under (how much a stream may
        decode to, how large an image may be, how much content a page may run), for a
        caller that takes larger files than the defaults allow or wants less of its memory
        at stake; None reads it under the defaults. verify_permissions: False reads an
        AES-256 file whose /Perms does not match its /P, which is otherwise refused as
        altered; it is recorded in diagnostics, and security_handler.permissions_valid is
        False."""
        return cls(
            source,
            password=password,
            recovery_scan_all_revisions=recovery_scan_all_revisions,
            raster_font_provider=raster_font_provider,
            limits=limits,
            verify_permissions=verify_permissions,
        )

    def resolve(self, ref: object) -> object:
        return self.resolver.resolve(ref)

    def catalog(self) -> PdfDict:
        """The catalog. A file with none, whose pages were found by scanning, raises a
        PdfParseError, which what reads a catalog entry meets as it meets any malformed
        object: catalog_dict reads every entry as absent."""
        root_ref = self.trailer_dict.get("Root")
        if root_ref is None:
            raise PdfParseError("missing catalog root")
        root = self.resolver.as_dict(root_ref)
        if root is None:
            raise PdfParseError("invalid catalog root")
        return root

    def get_metadata(self) -> MetadataRecord:
        return resolve_metadata(self.resolver, self.trailer_dict, recover=self.recovery)

    def get_standards(self) -> DocumentStandards:
        with self.resolver.lock:
            if not self.standards_complete:
                self._standards = discover_profile_claims(
                    self._standards, self.resolver, self.trailer_dict
                )
                self.standards_complete = True
            return self._standards

    @property
    def is_pdfx(self) -> bool:
        """Whether the document claims PDF/X: an output intent of subtype GTS_PDFX, which
        every part of ISO 15930 requires, or a PDF/X version in its Info dictionary or its
        XMP metadata (discover_profile_claims)."""
        return bool(self.caches.get("is_pdfx", self.find_pdfx))

    def find_pdfx(self) -> bool:
        with contextlib.suppress(PdfError, RecursionError, TypeError, ValueError):
            intents = self.resolver.resolve(self.catalog().get("OutputIntents"))
            if isinstance(intents, (list, tuple)):
                for intent in intents:
                    entry = self.resolver.resolve(intent)
                    if (
                        isinstance(entry, dict)
                        and recover_pdf_name(self.resolver.resolve(entry.get("S"))) == "GTS_PDFX"
                    ):
                        return True
        return any(claim.family == "PDF/X" for claim in self.get_standards().profile_claims)

    def catalog_dict(self, key: str) -> PdfDict | None:
        """The catalog's dictionary under key; an entry of another type is declined
        (malformed) and read as absent, so the document has no outline, say, rather
        than no pages. So is every entry of a catalog that cannot be parsed, whose pages
        were found without it."""
        try:
            value = self.resolver.resolve(self.catalog().get(key))
        except PdfParseError as error:
            return self.recovery.reject(error, "catalog-entry", None)
        if value is None or isinstance(value, dict):
            return value
        self.malformed(f"invalid {key} dictionary")
        return None

    @property
    def structure(self) -> StructureTree | None:
        return self.caches.get("structure", self.build_structure)

    def build_structure(self) -> StructureTree | None:
        root = self.catalog_dict("StructTreeRoot")
        return None if root is None else StructureTree(self, root, page_lookup=self.page_lookup)

    @property
    def recovery_enabled(self) -> bool:
        """Whether the file's structure was damaged and rebuilt: its cross-reference table
        or its page tree. It turns on the searches a damaged file needs (widgets no field
        tree names, content streams after one that cannot be read). It does not decide
        whether a malformed object is tolerated: recovery does, for every file."""
        return self.xref_was_recovered or self.page_tree_was_recovered

    @property
    def recovery(self) -> Recovery:
        """How the document meets a malformed object: it declines the object and reads
        the smallest thing around it that still makes sense (a bookmark without its
        destination, a form without the one field, a page without its Rotate), whatever
        state the cross-reference table is in. One bad object says nothing about the rest
        of the file, so a file whose xref is intact is read no more strictly than one whose
        xref had to be rebuilt."""
        return self._recovery

    @property
    def diagnostics(self) -> tuple[Diagnostic, ...]:
        """What the document has been read around so far, in the order each was first met:
        the malformed objects declined, the content past a limit of this reader that was
        left out or simplified, and the streams, images and fonts that could not be decoded.
        It grows as pages are read, since a page's damage is met when the page is. A
        malformed entry says the file breaks a rule of its format and was read as well as
        it could be, which may be in full; a limit or unreadable entry says something was
        left out. Empty for a file that keeps to the format and to this reader's limits."""
        entries = self._diagnostics.entries()
        resolver = getattr(self, "resolver", None)
        if resolver is None:
            return entries
        return entries + tuple(
            Diagnostic(MALFORMED, "object", f"{message}: {object_numbers(objects)}", None, count)
            for message, objects in (
                (
                    "dictionaries that repeat a key or were repaired",
                    resolver.irregular_dictionaries,
                ),
                ("objects that do not end with endobj", resolver.unterminated_objects),
            )
            if (count := len(objects))
        )

    def recording(self, page: int | None = None) -> Recording:
        """The time something of this document is being read, on the page numbered page if
        any: what report() is called with inside it is recorded in diagnostics."""
        return self._diagnostics.recording(page)

    def malformed(self, message: str) -> None:
        self.recovery.malformed(message)

    def page_count(self) -> int:
        return len(self.pages)

    @property
    def metadata(self) -> dict[str, object]:
        value = self.get_metadata()
        return dict(value) if isinstance(value, dict) else {}

    @property
    def standards(self) -> DocumentStandards:
        with self.acquire_operation():
            return self.get_standards()

    def scoped_pending[RecordT](
        self, pending: Iterable[tuple[int, RecordT]]
    ) -> tuple[PageScoped[RecordT], ...]:
        pending = tuple(pending)
        if not pending:
            return ()
        labels = self.cached_page_labels()
        return tuple(
            PageScoped(
                page_index=page_index,
                page_number=page_index + 1,
                page_label=labels[page_index] if labels is not None else None,
                record=record,
            )
            for page_index, record in pending
        )

    @pauses_collector
    def extract(
        self, *, pages: PageSelection | None = None, adapters: Iterable[DocumentAdapter] = ()
    ) -> Document:
        with self.acquire_operation() as operation:
            selected_pages = tuple(page for _index, page in self.iter_selected_pages(pages))
            context = ExtractionScope(cancelled=lambda: operation.cancelled)
            result = self.run_extract_document(context, selected_pages)
        for adapter in adapters:
            result = adapter.apply(result)
        return result

    def run_extract_document(self, context: ExtractionScope, pages: Sequence[PdfPage]) -> Document:
        return extract_document(self, context, pages)

    @property
    def structured_document(self) -> Document:
        if self.page_count() == 0:
            return Document(metadata=self.metadata, associated_files=self.associated_files())
        return self.extract()

    def extract_images(
        self,
        *,
        pages: PageSelection | None = None,
        include_inline: bool = True,
        include_xobjects: bool = True,
    ) -> tuple[PageScoped[ImageRecord], ...]:
        return self.scoped_pending(
            (page_index, record)
            for page_index, page in self.iter_selected_pages(pages)
            for record in page.extract_images(
                include_inline=include_inline, include_xobjects=include_xobjects
            )
        )

    @property
    def pages(self) -> tuple[PageT, ...]:
        # A closed document has let go of its bytes, and would read as one with no pages.
        # One that is closing still serves the operations that hold it.
        if self._closed:
            raise PdfDocumentClosedError("PDF document is closed")
        return self.caches.get("pages", self.build_page_tree)

    @property
    def page_labels(self) -> list[str] | None:
        labels = self.cached_page_labels()
        return None if labels is None else list(labels)

    @property
    def page_lookup(self) -> PageLookup[PageT]:
        return self.caches.get("page_lookup", self.build_page_lookup)

    @property
    def acroform(self) -> PdfDict | None:
        return self.catalog_dict("AcroForm")

    def __enter__(self) -> Self:
        if self.closed:
            raise PdfDocumentClosedError("PDF document is closed")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def closed(self) -> bool:
        return self.closing or self._closed

    def acquire_operation(self) -> DocumentOperation:
        with self.operation_lock:
            if self.closed:
                raise PdfDocumentClosedError("PDF document is closed")
            self.active_operations += 1
        return DocumentOperation(self)

    def release_operation(self) -> None:
        with self.operation_lock:
            self.active_operations = max(0, self.active_operations - 1)
            should_close = self.closing and self.active_operations == 0
        if should_close:
            self.close_resources()

    def close(self) -> None:
        with self.operation_lock:
            if self.closing or self._closed:
                return
            self.closing = True
            self.operation_cancelled.set()
            if self.active_operations:
                return
        self.close_resources()

    def close_resources(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.font_decoders.clear()
        self.caches.clear()

        resolver = getattr(self, "resolver", None)
        if resolver is not None:
            resolver.close()

        raster_fonts = self.raster_font_provider
        if isinstance(raster_fonts, RasterFontRepository):
            raster_fonts.close()

        raw_data = self.raw_data
        self.raw_data = b""
        if isinstance(raw_data, mmap.mmap):
            with contextlib.suppress(BufferError, OSError, ValueError):
                raw_data.close()

        if self.file_handle is not None:
            with contextlib.suppress(OSError):
                self.file_handle.close()
            self.file_handle = None

    @property
    def xref_context(self) -> SemanticContext | None:
        return self.resolver.semantic_context

    @property
    def outlines(self) -> tuple[Any, ...]:
        return tuple(self.iter_outlines())

    @property
    def security_handler(self) -> StandardSecurityHandler | None:
        """The handler of a file opened with its password, or None for a plain file."""
        handler = getattr(self.decipher, "__self__", None)
        return handler if isinstance(handler, StandardSecurityHandler) else None

    # The interactive form.
    fields = form_fields.fields
    fields_by_page = form_fields.fields_by_page
    cached_fields_by_page = form_fields.cached_fields_by_page
    group_all_fields_by_page = form_fields.group_all_fields_by_page
    group_fields_by_page = form_fields.group_fields_by_page
    discover_widget_field_records = form_fields.discover_widget_field_records
    widget_field_root = form_fields.widget_field_root

    # The page tree.
    build_page_tree = page_tree.build_page_tree
    build_pages = page_tree.build_pages
    cached_page_labels = page_tree.cached_page_labels
    build_page_label_tuple = page_tree.build_page_label_tuple
    page_label = page_tree.page_label
    build_page_labels = page_tree.build_page_labels
    build_page_lookup = page_tree.build_page_lookup
    page_index_for = page_tree.page_index_for
    iter_selected_pages = page_tree.iter_selected_pages
    discover_page_nodes = page_tree.discover_page_nodes
    page_candidate_score = page_tree.page_candidate_score
    pages_candidate_score = page_tree.pages_candidate_score
    recovered_inherited_values = page_tree.recovered_inherited_values
    recovered_page_values = page_tree.recovered_page_values
    collect_inherited_values_from_node = page_tree.collect_inherited_values_from_node
    recovered_page_signature = page_tree.recovered_page_signature
    normalized_reference_signature = page_tree.normalized_reference_signature
    recovered_page_nodes = page_tree.recovered_page_nodes
    page_tree_root = page_tree.page_tree_root
    iter_recovered_page_nodes = page_tree.iter_recovered_page_nodes

    # Outlines, destinations and optional content.
    iter_outlines = navigation.iter_outlines
    walk_outlines = navigation.walk_outlines
    extract_outline_count = navigation.extract_outline_count
    resolve_destination = navigation.resolve_destination
    resolve_named_destination = navigation.resolve_named_destination
    destination_from_list = navigation.destination_from_list
    normalize_destination_value = navigation.normalize_destination_value
    normalize_destination_entry = navigation.normalize_destination_entry
    named_destinations = navigation.named_destinations
    oc_hidden_layers = navigation.oc_hidden_layers
    build_oc_hidden_layers = navigation.build_oc_hidden_layers

    # Associated files and the catalog's embedded files.
    associated_files = attached.associated_files
    collect_associated_files = attached.collect_associated_files
    embedded_files = property(attached.embedded_files)
    file_attachments = attached.file_attachments
    embedded_file_data = attached.embedded_file_data
    embedded_file_record = attached.embedded_file_record

    # Encryption.
    negotiate_security = security.negotiate_security
    rescan_xref = security.rescan_xref
    init_security = security.init_security

    # Recovering a damaged cross-reference table.
    strict_xref_validation_error = xref_recovery.strict_xref_validation_error
    read_strict_xref_error = xref_recovery.read_strict_xref_error
    brute_force_xref = xref_recovery.brute_force_xref
    brute_forced_objects = xref_recovery.brute_forced_objects
    scan_xref = xref_recovery.scan_xref
    scan_xref_sections = xref_recovery.scan_xref_sections
    read_xref_revisions = xref_recovery.read_xref_revisions
    repair_stale_xref_offsets = xref_recovery.repair_stale_xref_offsets
    pdf_header_offset = xref_recovery.pdf_header_offset
    find_xref_entry_header = xref_recovery.find_xref_entry_header
    xref_entry_matches_header = xref_recovery.xref_entry_matches_header
    xref_entry_header_nearby = xref_recovery.xref_entry_header_nearby
    is_valid_catalog_root = xref_recovery.is_valid_catalog_root
    infer_catalog_root = xref_recovery.infer_catalog_root
    merge_revision_trailers = xref_recovery.merge_revision_trailers
    merge_recovered_trailer_metadata = xref_recovery.merge_recovered_trailer_metadata
    infer_trailer_metadata = xref_recovery.infer_trailer_metadata
    literal_trailer_dictionaries = xref_recovery.literal_trailer_dictionaries
    collect_literal_trailer_dictionaries = xref_recovery.collect_literal_trailer_dictionaries
    iter_literal_trailer_dictionaries = xref_recovery.iter_literal_trailer_dictionaries
    iter_recoverable_xref_stream_dictionaries = (
        xref_recovery.iter_recoverable_xref_stream_dictionaries
    )
    is_valid_trailer_metadata_value = xref_recovery.is_valid_trailer_metadata_value
