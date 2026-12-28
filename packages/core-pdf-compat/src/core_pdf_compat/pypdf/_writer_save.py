# Ported from pypdf 7.4.2, Copyright (c) 2006, Mathieu Fenniak, under its BSD-style license.
"""The parts of PdfWriter that write the file: links, identifiers, encryption, the saved bytes.

The methods that write are pypdf's own, statement for statement, so a saved file holds the
bytes pypdf's holds and the stream is written to as pypdf writes to it. last_save, write_bytes
and the DEBUG message about objects a save keeps are the facade's.
"""

from __future__ import annotations

import logging
import secrets
import struct
from io import BytesIO, FileIO
from pathlib import Path
from typing import Any, cast

lazy from core_pdf.impl.base.types import PdfReference
lazy from core_pdf.impl.document.editing import SavedPdf, file_header, serialize_body
lazy from core_pdf.impl.spec.s_07_security.output import ALGORITHMS
lazy from core_pdf.impl.spec.s_07_syntax.serialize import ObjectLayout

from ._encryption import EncryptAlgorithm, Encryption
from ._generic_trees import NamedReferenceLink, ReferenceLink
from .constants import TrailerKeys, UserAccessPermissions
from .generic import (
    ArrayObject,
    BooleanObject,
    ByteStringObject,
    DictionaryObject,
    FloatObject,
    IndirectObject,
    NameObject,
    NullObject,
    NumberObject,
    PdfObject,
    StreamObject,
    TextStringObject,
    logger_warning,
    to_core,
)

# The mixin is one of PdfWriter's bases, so its module cannot import _writer eagerly.
lazy from ._writer import SaveReport

# pypdf logs these from its _writer module.
_SOURCE = "core_pdf_compat.pypdf._writer"
logger = logging.getLogger(_SOURCE)
ALL_DOCUMENT_PERMISSIONS = UserAccessPermissions.all()


def _is_internal_key(key: Any) -> bool:
    """A key DictionaryObject.write_to_stream leaves out, like /%Serialized%."""
    return len(key) > 2 and key[1] == "%" and key[-1] == "%"


# The types of the values that hold no reference, by exact type: a subclass is looked at.
_LEAF_TYPES = frozenset(
    {
        NameObject,
        NumberObject,
        FloatObject,
        TextStringObject,
        ByteStringObject,
        BooleanObject,
        NullObject,
        type(None),
    }
)


class SaveWriter:
    # PdfWriter's state, set in its __init__.
    strict: bool
    incremental: bool
    last_save: SaveReport | None
    _objects: list[Any]
    _root_object: DictionaryObject
    _info_obj: Any
    _info: Any
    _file_identifiers: Any
    _reader: Any
    _header: bytes
    _encryption: Encryption | None
    _encrypt_entry: DictionaryObject | None
    _original_hash: list[int]
    _original_reachable: set[int]
    _superseded_pages: set[int]
    _unresolved_links: list[tuple[ReferenceLink, ReferenceLink]]
    _merged_in_pages: dict[Any, Any]

    # Provided by the classes PdfWriter is built from.
    named_destinations: Any
    root_object: Any
    pdf_header: Any
    _add_object: Any

    def write_stream(self, stream: Any) -> None:
        if hasattr(stream, "mode") and "b" not in stream.mode:
            logger_warning(
                "File <%(stream_name)s> to write to is not in binary mode. "
                "It may not be written to correctly.",
                source=_SOURCE,
                stream_name=stream.name,
            )
        self._resolve_links()
        if self.incremental:
            assert self._reader is not None, "mypy"
            has_increment = len(self.list_objects_in_increment()) > 0
            if has_increment and self._reader.is_encrypted:
                raise NotImplementedError(
                    "Writing incremental updates of encrypted PDF files is currently not supported."
                )
            self._reader.stream.seek(0)
            stream.write(self._reader.stream.read(-1))
            if has_increment:
                self._write_increment(stream)
        else:
            object_positions, free_objects = self._write_pdf_structure(stream)
            xref_location = self._write_xref_table(stream, object_positions, free_objects)
            self._write_trailer(stream, xref_location)
        # The facade's own: how the save was made.
        self._report_save()

    def write(self, stream: Any) -> tuple[bool, Any]:
        my_file = False
        if stream == "":
            raise ValueError(f"Output(stream={stream!r}) is empty.")
        if isinstance(stream, (str, Path)):
            stream = FileIO(stream, "wb")
            my_file = True
        self.write_stream(stream)
        if my_file:
            stream.close()
        else:
            stream.flush()
        return (my_file, stream)

    def list_objects_in_increment(self) -> list[IndirectObject]:
        original_hash_count = len(self._original_hash)
        return [
            cast(IndirectObject, obj).indirect_reference
            for i, obj in enumerate(self._objects)
            if obj is not None
            and (i >= original_hash_count or obj.hash_bin() != self._original_hash[i])
        ]

    def _write_increment(self, stream: Any) -> None:
        assert self._reader is not None, "mypy"
        if self._reader.is_encrypted:
            raise NotImplementedError(
                "Writing incremental updates of encrypted PDF files is currently not supported."
            )
        object_positions = {}
        object_blocks = []
        current_start = -1
        current_stop = -2
        original_hash_count = len(self._original_hash)
        for i, obj in enumerate(self._objects):
            if obj is not None and (
                i >= original_hash_count or obj.hash_bin() != self._original_hash[i]
            ):
                idnum = i + 1
                assert isinstance(obj, PdfObject), "mypy"
                reference = getattr(obj, "indirect_reference", None)
                generation = reference.generation if isinstance(reference, IndirectObject) else 0
                object_positions[idnum] = (stream.tell(), generation)
                stream.write(f"{idnum} {generation} obj\n".encode())
                obj.write_to_stream(stream)
                stream.write(b"\nendobj\n")
                if idnum != current_stop:
                    if current_start > 0:
                        object_blocks.append([current_start, current_stop - current_start])
                    current_start = idnum
                current_stop = idnum + 1
        assert current_start > 0, "for pytest only"
        object_blocks.append([current_start, current_stop - current_start])
        xref_location = stream.tell()
        xr_id = len(self._objects) + 1
        stream.write(f"{xr_id} 0 obj".encode())
        init_data = {
            NameObject("/Type"): NameObject("/XRef"),
            NameObject("/Size"): NumberObject(xr_id + 1),
            NameObject("/Root"): self.root_object.indirect_reference,
            NameObject("/Filter"): NameObject("/FlateDecode"),
            NameObject("/Index"): ArrayObject(
                [NumberObject(_it) for _su in object_blocks for _it in _su]
            ),
            NameObject("/W"): ArrayObject([NumberObject(1), NumberObject(4), NumberObject(2)]),
            "__streamdata__": b"",
        }
        if self._info is not None and (
            self._info.indirect_reference.idnum - 1 >= len(self._original_hash)
            or cast(IndirectObject, self._info).hash_bin()
            != self._original_hash[self._info.indirect_reference.idnum - 1]
        ):
            init_data[NameObject(TrailerKeys.INFO)] = self._info.indirect_reference
        init_data[NameObject(TrailerKeys.PREV)] = NumberObject(self._reader._startxref)
        if self._file_identifiers:
            init_data[NameObject(TrailerKeys.ID)] = self._file_identifiers
        xr = StreamObject.initialize_from_dictionary(init_data)
        xr.set_data(
            b"".join(
                [struct.pack(b">BIH", 1, _pos, _gen) for _pos, _gen in object_positions.values()]
            )
        )
        xr.write_to_stream(stream)
        stream.write(f"\nendobj\nstartxref\n{xref_location}\n%%EOF\n".encode())

    def _write_pdf_structure(self, stream: Any) -> tuple[list[int], list[int]]:
        object_positions = []
        free_objects = []
        stream.write(self.pdf_header.encode() + b"\n")
        stream.write(b"%\xe2\xe3\xcf\xd3\n")
        for idnum, obj in enumerate(self._objects, start=1):
            if obj is not None:
                object_positions.append(stream.tell())
                stream.write(f"{idnum} 0 obj\n".encode())
                if self._encryption and obj != self._encrypt_entry:
                    obj = self._encryption.encrypt_object(obj, idnum, 0)
                obj.write_to_stream(stream)
                stream.write(b"\nendobj\n")
            else:
                object_positions.append(-1)
                free_objects.append(idnum)
        free_objects.append(0)
        return (object_positions, free_objects)

    def _write_xref_table(
        self, stream: Any, object_positions: list[int], free_objects: list[int]
    ) -> int:
        xref_location = stream.tell()
        stream.write(b"xref\n")
        stream.write(f"0 {len(self._objects) + 1}\n".encode())
        stream.write(f"{free_objects[0]:0>10} {65535:0>5} f \n".encode())
        free_idx = 1
        for offset in object_positions:
            if offset > 0:
                stream.write(f"{offset:0>10} {0:0>5} n \n".encode())
            else:
                stream.write(f"{free_objects[free_idx]:0>10} {1:0>5} f \n".encode())
                free_idx += 1
        return xref_location

    def _write_trailer(self, stream: Any, xref_location: int) -> None:
        stream.write(b"trailer\n")
        trailer = DictionaryObject(
            {
                NameObject(TrailerKeys.SIZE): NumberObject(len(self._objects) + 1),
                NameObject(TrailerKeys.ROOT): self.root_object.indirect_reference,
            }
        )
        if self._info is not None:
            trailer[NameObject(TrailerKeys.INFO)] = self._info.indirect_reference
        if self._file_identifiers is not None:
            trailer[NameObject(TrailerKeys.ID)] = self._file_identifiers
        if self._encrypt_entry:
            trailer[NameObject(TrailerKeys.ENCRYPT)] = self._encrypt_entry.indirect_reference
        trailer.write_to_stream(stream)
        stream.write(f"\nstartxref\n{xref_location}\n%%EOF\n".encode())

    def _resolve_links(self) -> None:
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
        if self._file_identifiers:
            id1 = self._file_identifiers[0]
            id2 = ByteStringObject(secrets.token_bytes(16))
        else:
            id1 = ByteStringObject(secrets.token_bytes(16))
            id2 = id1
        self._file_identifiers = ArrayObject((id1, id2))

    def encrypt(
        self,
        user_password: str,
        owner_password: str | None = None,
        use_128bit: bool = True,
        permissions_flag: UserAccessPermissions = ALL_DOCUMENT_PERMISSIONS,
        *,
        algorithm: str | None = None,
    ) -> None:
        if self.incremental:
            raise NotImplementedError(
                "Encrypting incremental PDF files is currently not supported."
            )
        if owner_password is None:
            owner_password = user_password
        if algorithm is not None:
            try:
                alg = getattr(EncryptAlgorithm, algorithm.replace("-", "_"))
            except AttributeError as exception:
                raise ValueError(f"Algorithm '{algorithm}' NOT supported") from exception
        else:
            alg = EncryptAlgorithm.RC4_128
            if not use_128bit:
                alg = EncryptAlgorithm.RC4_40
        self.generate_file_identifiers()
        assert self._file_identifiers
        self._encryption = Encryption.make(alg, permissions_flag, self._file_identifiers[0])
        entry = self._encryption.write_entry(user_password, owner_password, strict=self.strict)
        if self._encrypt_entry:
            assert self._encrypt_entry.indirect_reference is not None
            entry.indirect_reference = self._encrypt_entry.indirect_reference
            self._objects[entry.indirect_reference.idnum - 1] = entry
        else:
            self._add_object(entry)
        self._encrypt_entry = entry

    @property
    def is_encrypted(self) -> bool:
        # As in pypdf, whose writer has the property for commonality with a reader only.
        return False

    def _reachable(self) -> set[int]:
        """The numbers of the objects the file reaches from its trailer.

        A full rewrite writes the others too, as pypdf does, so removed pages and images
        stay in the output as unused objects; last_save names them.
        """
        objects = self._objects
        count = len(objects)
        pending: list[Any] = [self._root_object.indirect_reference, self._info_obj]
        pending.append(self._file_identifiers)
        if self._encrypt_entry:
            pending.append(self._encrypt_entry.indirect_reference)
        reached: set[int] = set()
        # Most values are names, numbers and strings, which lead nowhere: they are left
        # out as a container is read, and only what may hold a reference is looked at.
        leaves = _LEAF_TYPES
        while pending:
            item = pending.pop()
            if isinstance(item, IndirectObject):
                number = item.idnum
                if not isinstance(number, int) or number in reached:
                    continue
                if not 0 < number <= count or objects[number - 1] is None:
                    continue
                reached.add(number)
                target = objects[number - 1]
                if type(target) not in leaves:
                    pending.append(target)
                continue
            written = getattr(item, "core_form", None)
            if written is not None:
                item = written()
            if isinstance(item, dict):
                pending.extend(
                    [
                        value
                        for key, value in dict.items(item)
                        if type(value) not in leaves and not _is_internal_key(key)
                    ]
                )
            elif isinstance(item, list):
                pending.extend([value for value in item if type(value) not in leaves])
        return reached

    def _core_document(self) -> bytes:
        """The writer's objects as a file for core-pdf to read, in the clear.

        Extracting the text of a page the writer holds reads it. Nothing of the writer
        changes, unlike in a save, which resolves links and rewrites stream lengths.
        """
        header = file_header(self._header)
        objects = {
            PdfReference(index + 1, 0): to_core(item)
            for index, item in enumerate(self._objects)
            if item is not None
        }
        trailer = {"Root": to_core(self._root_object.indirect_reference)}
        return header + serialize_body(len(header), objects, trailer, ObjectLayout.SPACED)

    def _report_save(self) -> None:
        written = [index + 1 for index, item in enumerate(self._objects) if item is not None]
        if not self.incremental:
            # pypdf writes every object it holds, so what the document no longer reaches is
            # still in the file, and named here.
            reached = self._reachable()
            kept = tuple(number for number in written if number not in reached)
            self.last_save = SaveReport("full", len(written), (), kept)
            if set(kept) - self._superseded_pages:
                # At DEBUG: pypdf logs nothing here, so nothing shows at the usual level.
                logger.debug(
                    "Saved %d objects the document no longer reaches, as pypdf does. "
                    "EditableDocument.save leaves them out.",
                    len(kept),
                )
            return
        changed = {reference.idnum for reference in self.list_objects_in_increment()}
        removed = tuple(sorted(self._original_reachable - self._reachable()))
        superseded = tuple(
            number for number in sorted(changed) if number <= len(self._original_hash)
        )
        self.last_save = SaveReport("incremental", len(changed), superseded, removed)
        if removed:
            logger.debug(
                "Saved incrementally, so the %d removed objects stay readable in the earlier "
                "revision of the file. Write a full rewrite to remove them.",
                len(removed),
            )

    def write_bytes(self) -> SavedPdf:
        """The file as write writes it, stating how it was saved."""
        buffer = BytesIO()
        self.write_stream(buffer)
        report = cast("SaveReport", self.last_save)
        if self.incremental:
            # pypdf's update is in the clear and ends in an xref stream; with nothing
            # changed it writes none, and the bytes are the source's.
            return SavedPdf(
                buffer.getvalue(),
                incremental=True,
                encryption=None,
                xref_stream=report.objects_written > 0,
                removed=report.removed,
            )
        return SavedPdf(
            buffer.getvalue(),
            incremental=False,
            encryption=self._encryption_name(),
            xref_stream=False,
        )

    def _encryption_name(self) -> str | None:
        """The output's algorithm, by the names core-pdf's saves use."""
        encryption = self._encryption
        if encryption is None:
            return None
        chosen = (encryption.version, encryption.revision, encryption.key_size)
        for name, algorithm in ALGORITHMS.items():
            if tuple(algorithm[:3]) == chosen:
                return name
        return f"RC4-{encryption.key_size}"
