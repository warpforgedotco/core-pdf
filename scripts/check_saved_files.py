# SPDX-License-Identifier: AGPL-3.0-only

"""Check that what a save writes is a file other readers read as the document it was given.

Each case builds a small file, edits it, saves it, and reads the bytes back. A saved file
must open without its cross-reference table being rebuilt, every object in it must read
under the strict lexer, and `qpdf --check`, when qpdf is installed, must find nothing wrong.

streams: ISO 32000-2 7.3.8 makes a stream an indirect object. The resolver puts the stream a
JBIG2 image's /DecodeParms refers to into the image's dictionary, and a caller can put a
stream inside any value. Whichever way a stream comes to be inside another object, every
kind of save must write it as an object of its own and a reference: the file's own reference
when the stream is the file's, one object when the stream is held twice.

numbers: an object added to a file whose table was rebuilt, and so has no /Size, must take a
number no object in the file has, an object stream that the trailer does not reach included.

trailers: an update that changes only the trailer must still write a cross-reference
subsection (7.5.4), and an entry it removes must be gone when the file is opened again.

reals: a real must be written as a token that reads back as a real: one too large for an
integer keeps a fraction digit, and none is larger than the largest a file may hold.

origins: readers count the offsets of a file whose %PDF- header has bytes before it from the
header. An update of such a file must count the same way, so that the bytes from the header
on are a file with a correct table; a file that counts from its first byte keeps doing so;
and a rewrite starts at the header and keeps its version.

uv run --all-packages python scripts/check_saved_files.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from core_pdf import EditableDocument, NewEncryption, PdfDocument
from core_pdf.impl.base.types import PdfReference, PdfString
from core_pdf.impl.document.object_writer import serialize_object
from core_pdf.impl.recovery.lexer import StrictPdfLexer
from core_pdf.impl.spec.exceptions import PdfParseError
from core_pdf.impl.spec.s_07_syntax.stream import PdfStream

FONT = b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"
TEXT = "Kept"
JBIG2_FILE = Path("tests/upstream/pdfminer.six/samples/contrib/pdf-with-jbig2.pdf")
MAX_REAL = 3.4028234663852886e38
JUNK = b"bytes before the header\n"


def stream(dictionary: bytes, data: bytes) -> bytes:
    return b"<<%b/Length %d>>\nstream\n%b\nendstream" % (dictionary, len(data), data)


def page_bodies() -> dict[int, bytes]:
    """A page showing TEXT. Object 4 is left free."""
    return {
        1: b"<</Type/Catalog/Pages 2 0 R>>",
        2: b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        3: b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 100]/Contents 5 0 R"
        b"/Resources<</Font<</F 6 0 R>>>>>>",
        5: stream(b"", b"BT /F 12 Tf 20 40 Td (%b) Tj ET" % TEXT.encode()),
        6: FONT,
    }


def table_file(
    bodies: dict[int, bytes],
    trailer: bytes = b"",
    *,
    version: bytes = b"1.7",
    free_head: int = 0,
    origin: int = 0,
) -> bytes:
    """The objects, a table and a trailer. `origin` is added to every offset, as in a file
    that counts them from before its header."""
    data = b"%PDF-" + version + b"\n"
    rows = {}
    for number, body in sorted(bodies.items()):
        rows[number] = origin + len(data)
        data += b"%d 0 obj\n%b\nendobj\n" % (number, body)
    size = max(bodies) + 1
    table = b"xref\n0 %d\n%010d 65535 f \n" % (size, free_head)
    for number in range(1, size):
        table += b"%010d 00000 n \n" % rows[number] if number in rows else b"0000000000 65535 f \n"
    end = b"trailer\n<</Root 1 0 R/Size %d%b>>\nstartxref\n%d\n%%%%EOF\n"
    return data + table + end % (size, trailer, origin + len(data))


def qpdf_faults(data: bytes, password: str) -> list[str]:
    if shutil.which("qpdf") is None:
        return []
    with tempfile.NamedTemporaryFile(suffix=".pdf") as output:
        output.write(data)
        output.flush()
        result = subprocess.run(
            ["qpdf", f"--password={password}", "--check", output.name],
            capture_output=True,
            check=False,
            text=True,
        )
    if result.returncode == 0:
        return []
    lines = [line.split(".pdf", 1)[-1] for line in result.stderr.splitlines()]
    return [f"qpdf --check: {'; '.join(lines[:2]) or result.returncode}"]


def holds_stream(value: Any) -> bool:
    """Whether a stream lies inside value, which is not one itself or is its dictionary."""
    if isinstance(value, PdfStream):
        return True
    if isinstance(value, dict):
        return any(holds_stream(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(holds_stream(item) for item in value)
    return False


def faults(data: bytes, password: str = "", *, qpdf: bool = True) -> list[str]:
    """What is wrong with a saved file, as a list that is empty when nothing is."""
    found = []
    try:
        with PdfDocument.open(bytes(data), password=password) as document:
            if document.xref_was_recovered:
                found.append("its table had to be rebuilt")
            lexer = StrictPdfLexer(document.raw_data, reference_resolver=document.resolver.resolve)
            for key, entry in sorted(document.xref.items()):
                if not entry.in_use or entry.object_stream is not None:
                    continue
                reference = PdfReference(key >> 16, key & 0xFFFF)
                lexer.rewind(entry.offset)
                try:
                    value = lexer.parse_indirect_object(expected_reference=reference)
                except PdfParseError as error:
                    found.append(f"object {reference.object_number} does not read: {error}")
                    continue
                inside = value.dictionary if isinstance(value, PdfStream) else value
                if holds_stream(inside):
                    found.append(f"object {reference.object_number} holds a stream")
    except Exception as error:  # noqa: BLE001
        found.append(f"{type(error).__name__}: {error}")
    return found + (qpdf_faults(bytes(data), password) if qpdf else [])


def read(document: Any, value: object) -> Any:
    """What a reference in an open document leads to."""
    return document.resolver.resolve(value)


def page_text(data: bytes, password: str = "") -> str:
    try:
        with PdfDocument.open(bytes(data), password=password) as document:
            return "".join(run.text for page in document.pages for run in page.chars)
    except Exception as error:  # noqa: BLE001
        return f"{type(error).__name__}: {error}"


def saves(editor: EditableDocument) -> dict[str, tuple[bytes, str]]:
    """Each kind of save of one edited document, with the password that opens it."""
    return {
        "save": (editor.save(), ""),
        "save with an xref stream": (editor.save(xref_stream=True), ""),
        "save_incremental": (editor.save_incremental(), ""),
        "save_incremental with an xref stream": (editor.save_incremental(xref_stream=True), ""),
        "save encrypted": (editor.save(encryption=NewEncryption("user")), "user"),
    }


# streams


def image_file() -> bytes:
    """A page with an image whose decode parameters name a stream, object 8, as JBIG2's do."""
    bodies = page_bodies()
    bodies[3] = bodies[3].replace(b"/Font<<", b"/XObject<</Im 7 0 R>>/Font<<")
    image = b"/Type/XObject/Subtype/Image/Width 1/Height 1/BitsPerComponent 1/ImageMask true"
    bodies[7] = stream(image + b"/Filter/JBIG2Decode/DecodeParms<</JBIG2Globals 8 0 R>>", b"\x00")
    bodies[8] = stream(b"", b"the globals")
    return table_file(bodies)


def globals_of(data: bytes, password: str) -> tuple[object, bytes | None]:
    """What the image's /JBIG2Globals is written as, and the data it leads to."""
    try:
        with PdfDocument.open(bytes(data), password=password) as document:
            entry = document.xref[7 << 16]
            lexer = StrictPdfLexer(document.raw_data, reference_resolver=document.resolver.resolve)
            lexer.rewind(entry.offset)
            image = lexer.parse_indirect_object(expected_reference=PdfReference(7, 0))
            written = image.dictionary["DecodeParms"]["JBIG2Globals"]
            held = read(document, PdfReference(7, 0)).dictionary["DecodeParms"]
            target = held["JBIG2Globals"]
            return written, bytes(target.raw_data) if isinstance(target, PdfStream) else None
    except Exception as error:  # noqa: BLE001
        return f"{type(error).__name__}: {error}", None


def check_file_streams() -> list[str]:
    failures = []
    source = image_file()
    locked = None
    with PdfDocument.open(source) as document:
        editor = EditableDocument(document)
        editor.edit_object(PdfReference(7, 0)).dictionary["Interpolate"] = True
        outputs = saves(editor)
        locked = outputs["save encrypted"][0]
    try:
        with PdfDocument.open(bytes(locked), password="user") as document:
            editor = EditableDocument(document)
            editor.edit_object(PdfReference(7, 0)).dictionary["Interpolate"] = False
            outputs["save decrypted"] = (editor.save(encryption="decrypt"), "")
            outputs["save of an encrypted file"] = (editor.save(), "user")
    except Exception as error:  # noqa: BLE001
        failures.append(f"image, saves of the encrypted save: {type(error).__name__}: {error}")
    for name, (data, password) in outputs.items():
        failures += [f"image, {name}: {fault}" for fault in faults(data, password)]
        written, target = globals_of(data, password)
        if written != PdfReference(8, 0):
            failures.append(f"image, {name}: /JBIG2Globals written as {written!r}, not 8 0 R")
        if target != b"the globals":
            failures.append(f"image, {name}: the globals read back as {target!r}")
        if page_text(data, password) != TEXT:
            failures.append(f"image, {name}: text {page_text(data, password)!r}")
    return failures


def check_upstream_image() -> list[str]:
    """A real JBIG2 image must decode to the same pixels after each save."""
    if not JBIG2_FILE.exists():
        return [f"{JBIG2_FILE} is missing"]
    failures = []
    image = PdfReference(6, 0)
    with PdfDocument.open(JBIG2_FILE) as document:
        expected = bytes(read(document, image).data)
        outputs = {
            "save encrypted": (
                EditableDocument(document).save(encryption=NewEncryption("user")),
                "user",
            )
        }
        editor = EditableDocument(document)
        editor.edit_object(image).dictionary["Interpolate"] = True
        outputs["save"] = (editor.save(), "")
        outputs["save_incremental"] = (editor.save_incremental(), "")
    for name, (data, password) in outputs.items():
        failures += [f"{JBIG2_FILE.name}, {name}: {fault}" for fault in faults(data, password)]
        try:
            with PdfDocument.open(bytes(data), password=password) as document:
                same = bytes(read(document, image).data) == expected
        except Exception as error:  # noqa: BLE001
            failures.append(f"{JBIG2_FILE.name}, {name}: {type(error).__name__}: {error}")
            continue
        if not same:
            failures.append(f"{JBIG2_FILE.name}, {name}: the image decodes to other pixels")
    return failures


def check_given_streams() -> list[str]:
    """Streams a caller puts inside values: in a dictionary, in an array, inside another
    stream's dictionary, and the same one twice."""
    failures = []
    with PdfDocument.open(table_file(page_bodies())) as document:
        editor = EditableDocument(document)
        shared = PdfStream({"Kind": "Shared"}, b"shared data")
        inner = PdfStream({"Kind": "Inner"}, b"inner data")
        outer = PdfStream({"Kind": "Outer", "Inner": inner}, b"outer data")
        holder = editor.add_object({"Once": shared, "List": [1, shared, outer]})
        editor.edit_object(editor.trailer["Root"])["Holder"] = holder
        outputs = saves(editor)
    for name, (data, password) in outputs.items():
        failures += [f"given streams, {name}: {fault}" for fault in faults(data, password)]
        try:
            with PdfDocument.open(bytes(data), password=password) as document:
                held = read(document, read(document, document.trailer_dict["Root"])["Holder"])
                once, (_, again, other) = held["Once"], held["List"]
                inside = read(document, other).dictionary["Inner"]
                found = [bytes(read(document, item).data) for item in (once, again, other, inside)]
        except Exception as error:  # noqa: BLE001
            failures.append(f"given streams, {name}: {type(error).__name__}: {error}")
            continue
        if found != [b"shared data", b"shared data", b"outer data", b"inner data"]:
            failures.append(f"given streams, {name}: read back as {found}")
        if not isinstance(once, PdfReference) or once != again:
            failures.append(f"given streams, {name}: one stream written as {once!r}, {again!r}")
    return failures


# numbers


def object_stream_file() -> bytes:
    """A file whose startxref finds no table, and whose page tree and page are in an object
    stream, object 7, which nothing refers to."""
    bodies = page_bodies()
    heads, packed = b"", b""
    for number in (2, 3):
        heads += b"%d %d " % (number, len(packed))
        packed += bodies.pop(number) + b" "
    bodies[7] = stream(b"/Type/ObjStm/N 2/First %d" % len(heads), heads + packed)
    data = b"%PDF-1.7\n"
    for number, body in sorted(bodies.items()):
        data += b"%d 0 obj\n%b\nendobj\n" % (number, body)
    return data + b"trailer\n<</Root 1 0 R>>\nstartxref\n7\n%%EOF\n"


def check_numbers() -> list[str]:
    failures = []
    source = object_stream_file()
    if page_text(source) != TEXT:
        return [f"numbers: the file reads as {page_text(source)!r}"]
    for stream_section in (None, True):
        with PdfDocument.open(source) as document:
            used = {key >> 16 for key, entry in document.xref.items() if entry.in_use}
            editor = EditableDocument(document)
            added = editor.add_object({"Note": PdfString(b"added")})
            editor.edit_object(editor.trailer["Root"])["Note"] = added
            output = editor.save_incremental(xref_stream=stream_section)
        name = f"numbers, xref_stream={stream_section}"
        if added.object_number in used:
            failures.append(f"{name}: add_object gave {added.object_number}, which is in use")
        if page_text(output) != TEXT:
            failures.append(f"{name}: text after the update {page_text(output)!r}")
    return failures


# trailers


def check_trailers() -> list[str]:
    failures = []
    bodies = page_bodies() | {7: b"<</Title(Removed)>>"}
    table = table_file(bodies, b"/Info 7 0 R", free_head=4)
    with PdfDocument.open(table) as document:
        streamed = bytes(EditableDocument(document).save(xref_stream=True))
    for name, source in (("a table", table), ("an xref stream", streamed)):
        with PdfDocument.open(source) as document:
            editor = EditableDocument(document)
            del editor.trailer["Info"]
            output = editor.save_incremental()
        update = bytes(output[len(source) :])
        failures += [f"trailer of {name}: {fault}" for fault in faults(output)]
        if not output.startswith(source) or not update:
            failures.append(f"trailer of {name}: the update is not the source and more")
        with PdfDocument.open(bytes(output)) as document:
            if document.trailer_dict.get("Info") is not None:
                failures.append(f"trailer of {name}: /Info is still there after its removal")
            if document.metadata.get("info"):
                failures.append(f"trailer of {name}: metadata {document.metadata.get('info')}")
        if page_text(output) != TEXT:
            failures.append(f"trailer of {name}: text {page_text(output)!r}")
        if name == "a table" and not update.startswith(b"xref\n0 1\n0000000004 65535 f \ntrailer"):
            failures.append(f"trailer of a table: the update starts {update[:40]!r}")
    return failures


# reals


def check_reals() -> list[str]:
    failures = []
    expected = {
        3.0: b"3",
        -0.0: b"0",
        0.5: b"0.5",
        2147483647.0: b"2147483647",
        -2147483648.0: b"-2147483648",
        2147483648.0: b"2147483648.0",
        -2147483649.0: b"-2147483649.0",
        2147483648.5: b"2147483648.5",
        -2576980377.6: b"-2576980377.6",
        1e20: b"100000000000000000000.0",
        MAX_REAL: b"340282346638528860000000000000000000000.0",
        1e308: b"340282346638528860000000000000000000000.0",
        -1e308: b"-340282346638528860000000000000000000000.0",
    }
    for value, token in expected.items():
        if serialize_object(value) != token:
            failures.append(f"reals: {value!r} written as {serialize_object(value)!r}")
    values = list(expected)
    with PdfDocument.open(table_file(page_bodies())) as document:
        editor = EditableDocument(document)
        added = editor.add_object(values)
        editor.edit_object(editor.trailer["Root"])["Reals"] = added
        output = editor.save()
    failures += [f"reals: {fault}" for fault in faults(output)]
    with PdfDocument.open(bytes(output)) as document:
        found = read(document, added)
    wanted = [max(-MAX_REAL, min(MAX_REAL, value)) for value in values]
    if found != wanted:
        failures.append(f"reals: read back as {found}")
    for value, back in zip(values, found, strict=False):
        if abs(value) > 2**31 and not isinstance(back, float):
            failures.append(f"reals: {value!r} read back as the integer {back!r}")
    return failures


# origins


def rotated(source: bytes, **options: Any) -> bytes:
    with PdfDocument.open(source) as document:
        editor = EditableDocument(document)
        editor.edit_object(PdfReference(3, 0))["Rotate"] = 90
        return bytes(editor.save_incremental(**options))


def rotation(data: bytes) -> object:
    try:
        with PdfDocument.open(data) as document:
            return document.pages[0].rotation
    except Exception as error:  # noqa: BLE001
        return f"{type(error).__name__}: {error}"


def check_origins() -> list[str]:
    failures = []
    table = table_file(page_bodies())
    with PdfDocument.open(table) as document:
        streamed = bytes(EditableDocument(document).save(xref_stream=True))
    for name, plain in (("a table", table), ("an xref stream", streamed)):
        source = JUNK + plain
        for options in ({}, {"xref_stream": True}):
            label = f"bytes before {name}, save_incremental({options or ''})"
            output = rotated(source, **options)
            if not output.startswith(source):
                failures.append(f"{label}: the source's bytes changed")
            # From the header on, the offsets must be those of a file that starts there.
            body = output[len(JUNK) :]
            failures += [f"{label}, from its header: {fault}" for fault in faults(body)]
            failures += [f"{label}: {fault}" for fault in qpdf_faults(output, "")]
            for which, data in (("from its header", body), ("as saved", output)):
                if rotation(data) != 90 or page_text(data) != TEXT:
                    failures.append(f"{label}, {which}: {rotation(data)!r}, {page_text(data)!r}")
    # A file that counts from its first byte, bytes before the header included, which core
    # reads as it stands and qpdf does not.
    source = JUNK + table_file(page_bodies(), origin=len(JUNK))
    output = rotated(source)
    failures += [f"offsets from the first byte: {fault}" for fault in faults(output, qpdf=False)]
    if rotation(output) != 90 or page_text(output) != TEXT:
        failures.append(f"offsets from the first byte: {rotation(output)!r}")
    for version in (b"1.4", b"2.0"):
        with PdfDocument.open(JUNK + table_file(page_bodies(), version=version)) as document:
            output = EditableDocument(document).save()
        failures += [f"rewrite of bytes before a header: {fault}" for fault in faults(output)]
        if not output.startswith(b"%PDF-" + version + b"\n") or page_text(output) != TEXT:
            failures.append(f"rewrite of bytes before a {version.decode()} header: {output[:9]!r}")
    return failures


def main() -> int:
    checks = (
        check_file_streams,
        check_upstream_image,
        check_given_streams,
        check_numbers,
        check_trailers,
        check_reals,
        check_origins,
    )
    failures = []
    for check in checks:
        try:
            failures += check()
        except Exception as error:  # noqa: BLE001
            failures.append(f"{check.__name__}: {type(error).__name__}: {error}")
    for failure in failures:
        print(failure)
    reader = "with" if shutil.which("qpdf") else "without"
    print(f"{len(checks)} saved-file checks, {reader} qpdf: {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
