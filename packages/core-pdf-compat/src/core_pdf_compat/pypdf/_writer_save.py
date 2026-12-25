"""The parts of PdfWriter that write the file: links, identifiers, encryption, the saved bytes."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
lazy import secrets

from core_pdf.impl.base.types import PdfReference
lazy from core_pdf.impl.document.editing import (
    TRAILER_KEYS,
    EditableDocument,
    SavedPdf,
    file_header,
    references_in,
    serialize_body,
)
lazy from core_pdf.impl.spec.s_07_security.output import describe_encryption
lazy from core_pdf.impl.spec.s_07_syntax.serialize import ObjectLayout

from ._encryption import EncryptAlgorithm, Encryption
from ._generic_trees import NamedReferenceLink, ReferenceLink
from .constants import UserAccessPermissions
from .generic import (
    ArrayObject,
    ByteStringObject,
    DictionaryObject,
    IndirectObject,
    core_reference,
    to_core,
)

# The mixin is one of PdfWriter's bases, so its module cannot import _writer eagerly.
lazy from ._writer import SaveReport

# pypdf logs these from its _writer module.
logger = logging.getLogger("core_pdf_compat.pypdf._writer")
ALL_DOCUMENT_PERMISSIONS = UserAccessPermissions.all()


class SaveWriter:
    # PdfWriter's state, set in its __init__.
    strict: bool
    incremental: bool
    last_save: SaveReport | None
    _objects: list[Any]
    _root_object: DictionaryObject
    _info_obj: Any
    _file_identifiers: Any
    _reader: Any
    _header: bytes
    _encryption: Encryption | None
    _encrypt_entry: dict[Any, Any] | None
    _file_id: bytes | None
    _original_hash: list[bytes | None]
    _original_reachable: set[int]
    _superseded_pages: set[int]
    _unresolved_links: list[tuple[ReferenceLink, ReferenceLink]]
    _merged_in_pages: dict[Any, Any]
    _write_cores: dict[int, Any] | None
    _increment_cache: list[IndirectObject] | None
    _objects_written: int

    # Provided by the classes PdfWriter is built from.
    named_destinations: Any
    list_objects_in_increment: Any
    _core_form: Any

    def write_stream(self, stream: Any) -> None:
        if hasattr(stream, "mode") and "b" not in stream.mode:
            logger.warning(
                "File <%s> to write to is not in binary mode. It may not be written to correctly.",
                stream.name,
            )
        self._resolve_links()
        self._write_cores = {}
        try:
            if (
                self.incremental
                and self._reader.is_encrypted
                and len(self.list_objects_in_increment()) > 0
            ):
                raise NotImplementedError(
                    "Writing incremental updates of encrypted PDF files is currently not supported."
                )
            data = self.write_bytes()
        finally:
            self._write_cores = None
            self._increment_cache = None
        stream.write(data)

    def _resolve_links(self) -> None:
        """Aim the links of added pages at the copies of their target pages, as pypdf does."""
        known_names: set[str] | None = None
        for new_link, old_link in self._unresolved_links:
            old_page = old_link.find_referenced_page()
            if not old_page:
                continue
            new_page = self._merged_in_pages.get(old_page)
            if new_page is None:
                continue
            if isinstance(new_link, NamedReferenceLink):
                if known_names is None:
                    known_names = set(self.named_destinations)
                new_link.patch_reference(self, new_page, known_names=known_names)
            else:
                new_link.patch_reference(self, new_page)

    def generate_file_identifiers(self) -> None:
        """Random file identifiers, as pypdf 7.0.0 makes them (#4366): the first is kept once
        set, the second changes each time.
        """
        if self._file_identifiers:
            first = self._file_identifiers[0]
            second = ByteStringObject(secrets.token_bytes(16))
        else:
            first = ByteStringObject(secrets.token_bytes(16))
            second = first
        self._file_identifiers = ArrayObject((first, second))

    def encrypt(
        self,
        user_password: str,
        owner_password: str | None = None,
        use_128bit: bool = True,
        permissions_flag: UserAccessPermissions = ALL_DOCUMENT_PERMISSIONS,
        *,
        algorithm: str | None = None,
    ) -> None:
        """Encrypt the written file, as pypdf does. Only the key is kept, not the passwords."""
        if self.incremental:
            raise NotImplementedError(
                "Encrypting incremental PDF files is currently not supported."
            )
        if algorithm is None:
            chosen = EncryptAlgorithm.RC4_128 if use_128bit else EncryptAlgorithm.RC4_40
        else:
            try:
                chosen = EncryptAlgorithm[algorithm.replace("-", "_")]
            except KeyError:
                raise ValueError(f"Algorithm '{algorithm}' NOT supported") from None
        self.generate_file_identifiers()
        self._file_id = bytes(self._file_identifiers[0])
        encryption = Encryption.make(chosen, permissions_flag, self._file_id)
        self._encrypt_entry = encryption.write_entry(
            user_password, owner_password or user_password, strict=self.strict
        )
        self._encryption = encryption

    @property
    def is_encrypted(self) -> bool:
        # As in pypdf, whose writer has the property for commonality with a reader only.
        return False

    def write(self, stream: Any) -> tuple[bool, Any]:
        if stream == "":
            raise ValueError(f"Output({stream=}) is empty.")
        if isinstance(stream, (str, Path)):
            with Path(stream).open("wb") as handle:
                self.write_stream(handle)
            return True, handle
        self.write_stream(stream)
        stream.flush()
        return False, stream

    def _reachable(self) -> dict[int, Any]:
        """Core forms of the objects the file reaches, by object number.

        A full rewrite leaves out anything else, so removed pages and images are gone from
        the output rather than kept as unused objects.
        """
        trailer = self._trailer()
        output: dict[int, Any] = {}
        pending = references_in(trailer)
        visited: set[int] = set()
        while pending:
            reference = pending.pop()
            number = reference.object_number
            if number in visited or not 0 < number <= len(self._objects):
                continue
            visited.add(number)
            item = self._objects[number - 1]
            if item is None:
                continue
            core = self._core_form(number - 1)
            output[number] = core
            pending.extend(references_in(core))
        return output

    def _core_key(self, number: int, item: Any) -> PdfReference:
        """PdfReference(number, 0), shared with the core forms that refer to the object."""
        reference = getattr(item, "indirect_reference", None)
        if (
            type(reference) is IndirectObject
            and reference.pdf is self
            and reference.idnum == number
            and reference.generation == 0
        ):
            return core_reference(reference)
        return PdfReference(number, 0)

    def _trailer(self) -> dict[str, Any]:
        trailer = {"Root": to_core(self._root_object.indirect_reference)}
        if self._info_obj is not None:
            trailer["Info"] = to_core(self._info_obj)
        if self._file_identifiers is not None:
            trailer["ID"] = to_core(self._file_identifiers)
        return trailer

    def _serialized(self) -> bytes:
        header = file_header(self._header)
        # Every object the writer holds, as pypdf writes them, reached or not. A page removed
        # through the writer stays in the file, as in pypdf; EditableDocument.save drops it.
        objects: dict[PdfReference, Any] = {}
        for index, item in enumerate(self._objects):
            if item is not None:
                objects[self._core_key(index + 1, item)] = self._core_form(index)
        self._objects_written = len(objects)
        trailer = self._trailer()
        security = None
        exempt = set[int]()
        if self._encryption is not None:
            security = self._encryption.handler
            # Past every object in the table, as what is left out keeps its number.
            entry = PdfReference(len(self._objects) + 1, 0)
            objects[entry] = self._encrypt_entry
            exempt.add(entry.object_number)
            trailer["Encrypt"] = entry
        return header + serialize_body(
            len(header), objects, trailer, ObjectLayout.SPACED, security=security, exempt=exempt
        )

    def _incremental_update(self) -> SavedPdf | bytes:
        """The source's bytes, unchanged, followed by the objects that changed."""
        changed = self.list_objects_in_increment()
        document = self._reader._pdf
        editable = EditableDocument(document)
        trailer = self._trailer()
        same_trailer = all(editable.trailer.get(key) == trailer.get(key) for key in TRAILER_KEYS)
        if not changed and same_trailer:
            return bytes(document.raw_data)
        for reference in changed:
            core = to_core(reference.get_object())
            editable.set_object(PdfReference(reference.idnum, reference.generation), core)
        # pypdf numbers the xref stream after its own table, not after a declared /Size, which
        # can be too large. Every number in the file's sections stays clear of it.
        kept, compressed = editable.existing_entries()
        editable.next_object_number = max(len(self._objects), *kept, *compressed, 0) + 1
        for key in TRAILER_KEYS:
            editable.trailer.pop(key, None)
        editable.trailer.update(trailer)
        # An xref stream either way, and an encrypted source's update in the clear, as in pypdf.
        return editable.save_incremental(
            xref_stream=True, layout=ObjectLayout.SPACED, keep_encryption=False
        )

    def _write_increment(self, stream: Any) -> None:
        """pypdf's step after it has written the source's bytes: the update alone."""
        if self._reader.is_encrypted:
            raise NotImplementedError(
                "Writing incremental updates of encrypted PDF files is currently not supported."
            )
        stream.write(bytes(self._incremental_update())[len(self._reader._pdf.raw_data) :])

    def _report_save(self) -> None:
        if not self.incremental:
            # pypdf writes every object it holds, so what the document no longer reaches is
            # still in the file, and named here.
            reached = self._reachable().keys()
            kept = tuple(
                index + 1
                for index, item in enumerate(self._objects)
                if item is not None and index + 1 not in reached
            )
            self.last_save = SaveReport("full", self._objects_written, (), kept)
            if set(kept) - self._superseded_pages:
                logger.warning(
                    "Saved %d objects the document no longer reaches, as pypdf does. "
                    "EditableDocument.save leaves them out.",
                    len(kept),
                )
            return
        changed = {reference.idnum for reference in self.list_objects_in_increment()}
        present = {number for number, value in self._reachable().items() if value is not None}
        removed = tuple(sorted(self._original_reachable - present))
        superseded = tuple(
            number for number in sorted(changed) if number <= len(self._original_hash)
        )
        self.last_save = SaveReport("incremental", len(changed), superseded, removed)
        if removed:
            logger.warning(
                "Saved incrementally, so the %d removed objects stay readable in the earlier "
                "revision of the file. Write a full rewrite to remove them.",
                len(removed),
            )

    def write_bytes(self) -> SavedPdf:
        data = self._incremental_update() if self.incremental else self._serialized()
        self._report_save()
        if self.incremental and self.last_save is not None:
            # The writer's own table knows what it removed; the source's numbers are the same.
            return SavedPdf(
                bytes(data),
                incremental=True,
                encryption=getattr(data, "encryption", None),
                xref_stream=getattr(data, "xref_stream", False),
                removed=self.last_save.removed,
            )
        handler = None if self._encryption is None else self._encryption.handler
        encryption = None if handler is None else describe_encryption(handler.config)
        return SavedPdf(
            data, incremental=self.incremental, encryption=encryption, xref_stream=False
        )
