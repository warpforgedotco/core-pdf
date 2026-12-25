# SPDX-License-Identifier: AGPL-3.0-only

"""Check that ContentScanner's dispatch reads and captures exactly as the Python paths it replaces.

Every content stream here is read twice: as shipped, and with the scanner's native features
off, so that what they replace runs instead. The two must agree on everything a caller sees.
This first version covers the native operands (core_pdf_cythonized._content.NATIVE_OPERANDS):
strings made without calling PdfString, integers without a bytes copy, and plain dictionary
operands read by the scanner rather than by the Python lexer. Off, the scanner hands each
dictionary to ContentFallback, as it did before.

Two comparisons, on the same corpus:

- the operation stream: each operator, its operands by type and value (a PdfString's data
  and is_literal, a dictionary's keys and values in order), and the lexer's position after
  it, or the error that ends the stream. It is read through each lexer content is read with
  (core's, the spec's, pdfminer's and pdfplumber's with their recovery, pypdf's, one that
  deciphers strings, and core's and the spec's with PDF 1.0's lexical rules), and through
  pypdf's own readers.
- the capture events: every call the dispatch loop makes into Python (each handler with its
  operands, each sink call the native operators make), the state at each handler call, and
  each page's captured program or error, for core, pdfminer with and without layout_only,
  unstructured's pdfminer, pdfplumber with and without direct chars, and x-ray's capture and
  drawings probe. Only the calls the native operands remove or move (PdfString.__init__,
  PdfName.of, ContentFallback.__call__, and PdfName's __hash__ and __eq__, which a
  dictionary's keys call in the scanner rather than in the lexer) are left out.

The corpus is every page of the benchmarks' three files, the first pages of the upstream
PDFs, encrypted ones included, content written around the edge cases (strings with escapes,
odd hex strings, every way a dictionary operand is not plain, operands past the 33 the
scanner keeps, numbers at the length limit, more names than the scanner keeps), and random
token sequences. The check also proves that the native operands ran: on, the scanner reads
dictionaries without the Python lexer and strings without PdfString's __init__; off, it does
neither. And that they stay off where they must: a string class not vouched for is called,
and pypdf's budgeted reader of a stream longer than its budget gets each dictionary back.

uv run --all-packages python scripts/check_dispatch_events.py [random contents]
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import random
import re
import sys
import warnings
from collections.abc import Callable, Generator, Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core_pdf_cythonized._content as scanner_kernel  # noqa: E402
from core_pdf import PdfDocument  # noqa: E402
from core_pdf.impl.capture import recording as capture_recording  # noqa: E402
from core_pdf.impl.capture.recording import TextState  # noqa: E402
from core_pdf.impl.capture.recovery import CaptureRecovery, ContentFallback, iter_content_operations  # noqa: E402
from core_pdf.impl.recovery.lexer import PdfLexer  # noqa: E402
from core_pdf.impl.spec.s_07_content.inline_images import InlineImage  # noqa: E402
from core_pdf.impl.spec.s_07_syntax import lexer as spec_lexer  # noqa: E402
from core_pdf.impl.spec.standards import PdfVersion, SemanticContext  # noqa: E402
from core_pdf.impl.spec.types import PdfName, PdfReference, PdfString  # noqa: E402
from core_pdf_compat.pdfminer import _capture as pdfminer_capture  # noqa: E402
from core_pdf_compat.pdfplumber import _capture as plumber_capture  # noqa: E402
from core_pdf_compat.pypdf import _generic_content, _text  # noqa: E402
from core_pdf_compat.xray import _capture_page, _has_rectangles  # noqa: E402
from scripts.check_native_state_operators import DESCRIBED, one_page_pdf, serialize_pdf, state_key  # noqa: E402

UPSTREAM = Path("tests/upstream")
# The benchmarks' files, every page.
STEADY = (
    "pdfplumber/tests/pdfs/federal-register-2020-17221.pdf",
    "pdfplumber/tests/pdfs/WARN-Report-for-7-1-2015-to-03-25-2016.pdf",
    "unstructured/example-docs/pdf/layout-parser-paper.pdf",
)
# And the first pages of these: every checkout's PDFs but pypdf's downloaded ones.
FIRST_PAGES = (
    "pdfplumber/tests/pdfs/*.pdf",
    "pdfminer.six/samples/**/*.pdf",
    "unstructured/example-docs/**/*.pdf",
    "llama_index/**/*.pdf",
    "x-ray/**/*.pdf",
    "pypdf/resources/**/*.pdf",
    "pypdf/sample-files/**/*.pdf",
)
# Pages captured with each facade in UPSTREAM_FACADES, and pages whose content streams are
# read through each reader, of the benchmarks' files and of the others.
STEADY_PAGES = (5, 10_000)
FIRST_PAGES_READ = (1, 3)
# Encrypted files, with the password that opens them.
ENCRYPTED = (
    ("pypdf/resources/encryption/r2-empty-password.pdf", ""),
    ("pypdf/resources/encryption/r3-user-password.pdf", "asdfzxcv"),
    ("pypdf/resources/encryption/r4-aes-user-password.pdf", "asdfzxcv"),
    ("pypdf/resources/encryption/r5-user-password.pdf", "asdfzxcv"),
    ("pypdf/resources/encryption/r6-user-password.pdf", "asdfzxcv"),
    ("pypdf/resources/crazyones-encrypted-256.pdf", "password"),
)
ADDRESS = re.compile(r"0x[0-9a-f]+|'[0-9]{8,}'")
# Python calls the native operands remove from under the dispatch loop, or bring there from
# inside the Python lexer: a dictionary's keys hash where the scanner reads it.
REMOVED_CALLS = frozenset(
    ("PdfString.__init__", "PdfName.of", "PdfName.__hash__", "PdfName.__eq__")
)


@contextlib.contextmanager
def native_operands(enabled: bool) -> Generator[None]:
    saved = scanner_kernel.NATIVE_OPERANDS
    scanner_kernel.NATIVE_OPERANDS = enabled
    try:
        yield
    finally:
        scanner_kernel.NATIVE_OPERANDS = saved


def operand_key(value: object) -> object:
    """A key equal only for operands of the same types, values and bits."""
    kind = type(value)
    if kind is float:
        return ("float", value.hex())  # type: ignore[attr-defined]  # ty: ignore[unresolved-attribute]
    if kind is int or kind is bool or kind is str or kind is bytes or value is None:
        return (kind.__name__, value)
    if kind is PdfName:
        return ("PdfName", value.value_bytes)  # type: ignore[attr-defined]  # ty: ignore[unresolved-attribute]
    if kind is PdfString:
        data = value.data  # type: ignore[attr-defined]  # ty: ignore[unresolved-attribute]
        return ("PdfString", type(data).__name__, data, operand_key(value.is_literal))  # type: ignore[attr-defined]  # ty: ignore[unresolved-attribute]
    if kind is PdfReference:
        return ("PdfReference", value.object_number, value.generation_number)  # type: ignore[attr-defined]  # ty: ignore[unresolved-attribute]
    if isinstance(value, (list, tuple)):
        return (kind.__name__, tuple(operand_key(item) for item in value))
    if isinstance(value, dict):
        return (
            kind.__name__,
            tuple((operand_key(key), operand_key(item)) for key, item in value.items()),
        )
    if kind is InlineImage:
        return ("InlineImage", operand_key(value.dictionary), bytes(value.data))  # type: ignore[attr-defined]  # ty: ignore[unresolved-attribute]
    if isinstance(value, memoryview):
        return ("memoryview", value.tobytes())
    return (kind.__name__, ADDRESS.sub("0x", repr(value)))


def failure_key(error: BaseException) -> tuple[str, str]:
    return ("raised", f"{type(error).__name__}: {ADDRESS.sub('0x', str(error))}")


# --- The operation stream, through each lexer -----------------------------------------------


def xor_decipher(number: int, generation: int, value: bytes, dictionary: object) -> bytes:
    return bytes(byte ^ 0x5A for byte in value)


def deciphering_lexer(data: bytes) -> PdfLexer:
    lexer = PdfLexer(data, decipher=xor_decipher)
    lexer.current_obj_num = 7
    lexer.current_gen_num = 0
    return lexer


EARLY = SemanticContext(PdfVersion(1, 0))
LEXERS: tuple[tuple[str, Callable[[bytes], Any], Callable[[], CaptureRecovery]], ...] = (
    ("core", PdfLexer, CaptureRecovery),
    ("spec", spec_lexer.PdfLexer, CaptureRecovery),
    ("pdf-1.0", lambda data: PdfLexer(data, semantic_context=EARLY), CaptureRecovery),
    # The spec's rules for PDF 1.0, where NUL is no white-space and braces delimit.
    ("spec-1.0", lambda data: spec_lexer.PdfLexer(data, semantic_context=EARLY), CaptureRecovery),
    ("pdfminer", pdfminer_capture.PdfminerContentLexer, pdfminer_capture.PdfminerRecovery),
    ("pdfplumber", plumber_capture.PlumberContentLexer, pdfminer_capture.PdfminerRecovery),
    ("pypdf-images", _generic_content._ImageScanLexer, CaptureRecovery),
    ("deciphered", deciphering_lexer, CaptureRecovery),
)


def collected(operations: Iterable[tuple[str, Any]], position: Callable[[], int]) -> list[object]:
    stream: list[object] = []
    try:
        for name, operands in operations:
            stream.append((name, operand_key(operands), position()))
    except Exception as error:  # noqa: BLE001
        stream.append(failure_key(error))
    return stream


def operation_streams(data: bytes) -> dict[str, list[object]]:
    """The operations each reader reads from data, by reader."""
    streams: dict[str, list[object]] = {}
    for label, make_lexer, make_recovery in LEXERS:
        lexer = make_lexer(data)
        streams[label] = collected(
            iter_content_operations(lexer, recovery=make_recovery()), lambda lexer=lexer: lexer.pos
        )
    streams["pypdf-text"] = collected(_text.scanned_operations(data), lambda: 0)
    streams["pypdf-operations"] = collected(_generic_content._scanned_operations(data), lambda: 0)
    streams["pypdf-budget"] = collected(
        _generic_content._scanned_operations(data, _generic_content._ParsingWork()), lambda: 0
    )
    return streams


FALLBACK_CALLS = [0]


def counted_fallback(call: Callable[..., Any]) -> Callable[..., Any]:
    def counted(self: Any, cursor: int) -> Any:
        FALLBACK_CALLS[0] += 1
        return call(self, cursor)

    return counted


def stream_difference(data: bytes) -> str | None:
    with native_operands(True):
        native = operation_streams(data)
    with native_operands(False):
        handled = operation_streams(data)
    for label, operations in native.items():
        other = handled[label]
        if operations == other:
            continue
        for index, (left, right) in enumerate(zip(operations, other, strict=False)):
            if left != right:
                return f"{label}: operation {index} differs: {left!r:.200} / {right!r:.200}"
        return f"{label}: {len(operations)} operations natively, {len(other)} handled"
    return None


# --- The capture events, through each facade --------------------------------------------------


def arguments_key(frame: Any) -> object:
    code = frame.f_code
    values = []
    for name in code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]:
        if name == "self":
            continue
        value = frame.f_locals.get(name)
        if isinstance(value, TextState):
            values.append((name, "state"))
        elif isinstance(value, (int, float, str, bytes, tuple, list, dict, PdfName, PdfString)):
            values.append((name, operand_key(value)))
        else:
            values.append((name, type(value).__name__))
    return tuple(values)


def page_state_key(state: Any) -> object:
    extra = tuple(
        operand_key(getattr(state, name, None))
        for name in ("current_mcid", "current_tag", "text_object_id")
    )
    events = getattr(state, "layout_events", None)
    return (state_key(state), extra, None if events is None else len(events))


@contextlib.contextmanager
def recorded_events(events: list[object], detail: bool) -> Generator[None]:
    """Each Python call the dispatch loop makes, with its arguments and the state: in full
    with detail, and otherwise as its hash, which both runs, in one process, compute alike."""
    dispatch = capture_recording.CaptureStreamExecutor.dispatch_frame.__code__

    def profile(frame: Any, event: str, _arg: object) -> None:
        if event != "call":
            return
        caller = frame.f_back
        if caller is None or caller.f_code is not dispatch:
            return
        name = frame.f_code.co_qualname
        if name in REMOVED_CALLS or name.endswith(("Fallback.__call__", "<locals>.counted")):
            return
        # The state at each handler call: a sink call comes between two handler calls.
        state = page_state_key(caller.f_locals["state"]) if ".op_" in name else None
        call = (name, arguments_key(frame), state)
        events.append(call if detail else hash(call))

    sys.setprofile(profile)
    try:
        yield
    finally:
        sys.setprofile(None)


def program_key(value: object) -> str:
    return hashlib.sha256(ADDRESS.sub("0x", repr(value)).encode()).hexdigest()


def captured(
    page: Any, capture: Callable[[Any], object], detail: bool
) -> tuple[list[object], object]:
    events: list[object] = []
    DESCRIBED.clear()
    try:
        with recorded_events(events, detail):
            result: object = program_key(capture(page))
    except Exception as error:  # noqa: BLE001
        result = failure_key(error)
    return events, result


def pdfminer_program(layout_only: bool, strict_cmaps: bool) -> Callable[[Any], object]:
    def capture(page: Any) -> object:
        saved = pdfminer_capture.LAYOUT_ONLY
        pdfminer_capture.LAYOUT_ONLY = layout_only
        try:
            return pdfminer_capture.pdfminer_page_program(page, strict_cmaps=strict_cmaps)
        finally:
            pdfminer_capture.LAYOUT_ONLY = saved

    return capture


def xray_probe(page: Any) -> object:
    box = page.crop_box or page.media_box
    return _has_rectangles(page, tuple(box), 1.0)


FACADES: tuple[tuple[str, Callable[[Any], object]], ...] = (
    ("core", lambda page: page.get_page_program()),
    ("pdfminer", pdfminer_program(True, True)),
    ("pdfminer-full", pdfminer_program(False, True)),
    ("unstructured", pdfminer_program(True, False)),
    ("pdfplumber", plumber_capture.plumber_page_capture),
    ("pdfplumber-chars", plumber_capture.plumber_page_chars_capture),
    ("x-ray", _capture_page),
    ("x-ray-probe", xray_probe),
)


# The facades captured on upstream pages: one for each capture state class.
UPSTREAM_FACADES = tuple(
    facade for facade in FACADES if facade[0] in {"core", "pdfminer", "pdfplumber", "x-ray"}
)


Capture = tuple[str, int, tuple[list[object], object]]


def captures(
    data: bytes,
    pages: int,
    password: str,
    facades: tuple[tuple[str, Callable[[Any], object]], ...],
    detail: bool,
) -> list[Capture]:
    results: list[Capture] = []
    try:
        document = PdfDocument.open(data, password=password)
    except Exception as error:  # noqa: BLE001
        return [("open", 0, ([], failure_key(error)))]
    with document:
        for number, page in enumerate(document.pages[:pages]):
            for label, capture in facades:
                results.append((label, number, captured(page, capture, detail)))
    return results


def capture_difference(
    data: bytes,
    pages: int,
    password: str = "",
    facades: tuple[tuple[str, Callable[[Any], object]], ...] = FACADES,
    detail: bool = False,
) -> str | None:
    """Where the native and handled captures part, or None when they agree. The events are
    compared by hash, and captured again in full to say where they part."""
    with native_operands(True):
        native = captures(data, pages, password, facades, detail)
    with native_operands(False):
        handled = captures(data, pages, password, facades, detail)
    if native != handled and not detail:
        return capture_difference(data, pages, password, facades, detail=True)
    if len(native) != len(handled):
        return f"{len(native)} captures natively, {len(handled)} handled"
    for (label, number, (events, result)), (_, _, (other_events, other_result)) in zip(
        native, handled, strict=True
    ):
        where = f"{label} page {number + 1}"
        if len(events) != len(other_events):
            return f"{where}: {len(events)} calls natively, {len(other_events)} handled"
        for index, (left, right) in enumerate(zip(events, other_events, strict=True)):
            if left != right:
                return f"{where}: call {index} differs: {left!r:.240} / {right!r:.240}"
        if result != other_result:
            return f"{where}: result differs: {result!r:.200} / {other_result!r:.200}"
    return None


# --- Content ---------------------------------------------------------------------------------

STRINGS = (
    b"(plain)", b"()", b"(a\\)b)", b"(a(b)c)", b"(line\nend)", b"(cr\rend)", b"(\\101\\n)",
    b"(unbalanced", b"<41>", b"<>", b"<4>", b"<41 42>", b"<4G>", b"<a1B2>", b"<41",
)  # fmt: skip
NAMES = (
    b"/N", b"/MCID", b"/P", b"/Span", b"/A#20B", b"/A#2", b"/", b"/\xe9t\xe9", b"/a\x0bb",
    b"/a\x00b", b"/a{b}", b"/OC",
)  # fmt: skip
NUMBERS = (
    b"0", b"1", b"-1", b"+3", b"-0", b"007", b"3", b"12", b"0.5", b"-.25", b"1.", b".5",
    b"123456789012345", b"-12345678901234", b"+12345678901234", b"1234567890123456",
    b"-123456789012345", b"99999999999999999", b"1e5", b"1-2", b"--1", b"+", b"-",
)  # fmt: skip
SPACES = (b" ", b"\n", b"\r\n", b"\t", b"\x0c", b"\x00", b"\x0b", b"", b"%c\n")
DICTIONARIES = (
    b"<<>>", b"<< >>", b"<</MCID 0>>", b"<< /MCID 12 >>", b"<</MCID -3/Lang(en)>>",
    b"<</A/B/C 1>>", b"<</A (x)/B <41>>>", b"<</A<41>/B()>>", b"<< /A 1 /A 2 >>",
    b"<< /A 1 % comment\n>>", b"<< % comment\n/A 1 >>", b"<< /A << /B 1 >> >>",
    b"<< /A [1 2] >>", b"<< /A 1 0 R >>", b"<< /A 1 0 >>", b"<< /A 1.5 >>", b"<< /A .5 >>",
    b"<< /A 1. >>", b"<< /A true >>", b"<< /A false >>", b"<< /A null >>", b"<< /A#20B 1 >>",
    b"<< /A /B#20C >>", b"<< /A 1 >>stream\nxx\nendstream", b"<< /A 1 >> stream", b"<< /A 1",
    b"<< /A", b"<<", b"<< /A >>", b"<< 1 2 >>", b"<< /A 1 >", b"<< /A 1 >>>", b"<< (a) 1 >>",
    b"<< /A (a\\)b) >>", b"<< /A <41 42> >>", b"<< /A <4> >>", b"<< /A 1/B 2>>",
    b"<< / 1 >>", b"<< /A / >>", b"<< /A\x00 1 >>", b"<< /A\x0b1 >>", b"<< /A{ 1 >>",
    b"<< /A 1\x00>>", b"<< /A 1 >>\x00stream\nx\nendstream", b"<< /A 1 >> %c\n",
    b"<< /A 1 >>%c\nstream\nx\nendstream", b"<< /\xe9 1 >>", b"<< /A +5 /B -0 /C 007 >>",
    b"<< /A 123456789012345 >>", b"<< /A 1234567890123456 >>", b"<< /A -123456789012345 >>",
    b"<< /A 1e5 >>", b"<< /A 1-2 >>", b"<< /A 1endobj >>", b"<< /A /B >>endobj",
    b"<< /Contents <41> >>", b"<< /A 1 >><< /B 2 >>", b"<</A 1>>>>",
)  # fmt: skip
OPERATORS = (
    b"BDC", b"DP", b"BMC", b"MP", b"EMC", b"BT", b"ET", b"Tj", b"TJ", b"Tf", b"re", b"n",
    b"W", b"f", b"q", b"Q", b"cm", b"d", b"gs", b"sh", b"Do", b"Td", b"g", b"rg", b"xyz",
    b"R", b"obj", b"true", b"null", b"]", b")", b">", b"}",
)  # fmt: skip

EDGE_CASES = {
    "marked-content": (
        b"/P <</MCID 0>> BDC q 1 0 0 1 0 0 cm 10 10 50 20 re W* n BT /F1 12 Tf "
        b"1 0 0 1 20 30 Tm 0 g 0 G [(a) -120 (b)] TJ ET Q EMC /Span <</Lang (en)>> BDC EMC "
        b"/Artifact <</Type /Pagination /Subtype /Header>> BDC EMC /OC /L1 BDC EMC"
    ),
    "strings": b"BT /F1 9 Tf " + b" ".join(s + b" Tj" for s in STRINGS) + b" ET",
    "string-arrays": b"BT /F1 9 Tf [" + b" -3 ".join(STRINGS[:7]) + b"] TJ ET",
    "dictionaries": b" ".join(b"/P " + d + b" BDC EMC" for d in DICTIONARIES),
    "dictionaries-dp": b" ".join(b"/P " + d + b" DP" for d in DICTIONARIES[:40]),
    "too-many-operands": b" ".join([b"1"] * 32 + [b"<< /A 1 >> (s) <</B 2>> /N"]) + b" BDC EMC",
    "dictionary-thirty-fourth": b" ".join([b"(s)"] * 33 + [b"<< /A 1 >>"]) + b" BDC EMC",
    "operands-dropped": (
        b" ".join(b"%d" % number for number in range(60))
        + b" <</A [1 2]>> 1 2 3 (s) /N <</B 2>> BDC EMC BT /F1 9 Tf "
        + b" ".join(b"%d" % number for number in range(40))
        + b" (kept) Tj ET"
    ),
    "numbers": b" ".join(n + b" g" for n in NUMBERS) + b" [" + b" ".join(NUMBERS[:18]) + b"] 0 d",
    "integer-limits": (
        b"123456789012345 123456789012345 m -123456789012345 +12345678901234 l "
        b"1234567890123456 1 m [123456789012345 -12345678901234] 0 d S"
    ),
    "inline-image": (
        b"q 1 0 0 1 0 0 cm BI /W 1 /H 1 /BPC 8 /CS /G ID \x00 EI Q /P <</MCID 1>> BDC EMC"
    ),
    # pdfplumber's lexer notes a skip just after "BI", as the Python lexer makes before <<.
    "inline-image-after-name": (
        b"/BI<</MCID 1>> BDC EMC q BI /W 1 /H 1 /BPC 8 /CS /G ID \x00 EI Q"
    ),
    "type3-and-forms": b"/Fm1 Do /P <</MCID 2>> BDC /Im0 Do EMC",
    "truncated-dictionary": b"/P <</MCID 3 /Lang (en",
    "unterminated-string": b"/P <</MCID 3>> BDC (abc",
    # More names than a scanner keeps made, in dictionaries and out.
    "many-names": b" ".join(b"/N%d <</K%d /V%d>> BDC EMC" % (i, i, i) for i in range(5000)),
}


def random_dictionary(rng: random.Random) -> bytes:
    if rng.random() < 0.05:
        return rng.choice(DICTIONARIES)
    parts = [b"<<"]
    for _ in range(rng.randint(0, 4)):
        parts.append(rng.choice(SPACES[:5]) if rng.random() < 0.8 else rng.choice(SPACES))
        parts.append(rng.choice(NAMES[:4]) if rng.random() < 0.85 else rng.choice(NAMES))
        parts.append(rng.choice(SPACES[:5]) if rng.random() < 0.85 else rng.choice(SPACES))
        roll = rng.random()
        if roll < 0.3:
            parts.append(rng.choice(NUMBERS[:13]) if rng.random() < 0.8 else rng.choice(NUMBERS))
        elif roll < 0.5:
            parts.append(rng.choice(NAMES))
        elif roll < 0.75:
            parts.append(rng.choice(STRINGS))
        elif roll < 0.85:
            parts.append(rng.choice((b"true", b"false", b"null", b"1 0 R", b"[1 /A]")))
        else:
            parts.append(rng.choice(DICTIONARIES))
    parts.append(rng.choice(SPACES[:5]) if rng.random() < 0.8 else rng.choice(SPACES))
    if rng.random() < 0.97:
        parts.append(b">>")
    return b"".join(parts)


def random_content(rng: random.Random) -> bytes:
    parts = [b"BT /F1 10 Tf"] if rng.random() < 0.7 else []
    for _ in range(rng.randint(1, 30)):
        roll = rng.random()
        if roll < 0.3:
            parts.append(
                rng.choice((b"/P", b"/Span", b"/Artifact")) + b" " + random_dictionary(rng)
            )
            parts.append(rng.choice((b"BDC", b"DP", b"BDC EMC", b"Tj")))
        elif roll < 0.45:
            parts.append(rng.choice(STRINGS) + b" " + rng.choice((b"Tj", b"'", b"TJ")))
        elif roll < 0.55:
            parts.append(
                b"[" + b" ".join(rng.choice(STRINGS + NUMBERS[:12]) for _ in range(3)) + b"] TJ"
            )
        elif roll < 0.8:
            parts.append(b" ".join(rng.choice(NUMBERS) for _ in range(rng.randint(0, 6))))
            parts.append(rng.choice(OPERATORS))
        else:
            parts.append(rng.choice(NAMES + STRINGS + NUMBERS + OPERATORS))
        parts.append(rng.choice(SPACES))
    content = b" ".join(parts)
    if rng.random() < 0.05:
        content = content[: rng.randint(0, len(content))]
    return content


def form_pdf(content: bytes) -> bytes:
    """A page whose content is drawn again in a form, with a Type3 font and an image."""
    form = b"q " + content + b" Q"
    glyph = b"0 0 0 0 1 1 d1 /P <</MCID 9>> BDC 0 0 1 1 re f EMC"
    return serialize_pdf(
        {
            1: b"<< /Type /Catalog /Pages 2 0 R >>",
            2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            3: b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << "
            b"/Font << /F1 5 0 R /T3 7 0 R >> /XObject << /Fm1 6 0 R /Im0 9 0 R >> >> "
            b"/Contents 4 0 R >>",
            4: b"<< /Length %d >>\nstream\n" % len(content)
            + content
            + b" BT /T3 12 Tf (a) Tj ET\nendstream",
            5: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            6: b"<< /Type /XObject /Subtype /Form /BBox [0 0 200 200] "
            b"/Resources << /Font << /F1 5 0 R >> >> /Length %d >>\nstream\n"
            % len(form)
            + form
            + b"\nendstream",
            7: b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] /FontMatrix "
            b"[0.001 0 0 0.001 0 0] /CharProcs << /a 8 0 R >> /Encoding << /Differences "
            b"[97 /a] >> /FirstChar 97 /LastChar 97 /Widths [1000] >>",
            8: b"<< /Length %d >>\nstream\n" % len(glyph) + glyph + b"\nendstream",
            9: b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 "
            b"/ColorSpace /DeviceGray /Length 1 >>\nstream\n\x80\nendstream",
        }
    )


# --- Proofs that the native operands ran -----------------------------------------------------


def native_reads(content: bytes) -> tuple[int, int]:
    """Calls to the Python lexer and to PdfString.__init__ while scanning content."""
    init_calls = 0

    def profile(frame: Any, event: str, _arg: object) -> None:
        nonlocal init_calls
        if event == "call" and frame.f_code is PdfString.__init__.__code__:
            init_calls += 1

    FALLBACK_CALLS[0] = 0
    lexer = PdfLexer(content)
    sys.setprofile(profile)
    try:
        for _ in iter_content_operations(lexer):
            pass
    finally:
        sys.setprofile(None)
    return FALLBACK_CALLS[0], init_calls


class UpperString:
    """A string class laid out as PdfString, whose __init__ does more than store."""

    __slots__ = ("data", "is_literal")

    def __init__(self, data: bytes, *, is_literal: bool | None = None) -> None:
        self.data = data.upper()
        self.is_literal = is_literal


STRING_OPERANDS = b"(ab) Tj <6162> Tj [(ab) 1 <6162>] TJ /P <</A (ab) /B <6162>>> BDC"


def called_strings() -> list[str]:
    """A class is filled directly only when the caller vouches for it; any other is called."""
    failures: list[str] = []
    for fill_slots in (False, True):
        with native_operands(True):
            scanner = scanner_kernel.ContentScanner(
                STRING_OPERANDS, frozenset(), frozenset(), PdfName.of
            )
            scanner.enable_strings(UpperString, fill_slots=fill_slots)
            found: list[bytes] = []
            while isinstance(result := scanner.next_operation(), tuple):
                for operand in result[1]:
                    if isinstance(operand, dict):
                        operand = list(operand.values())
                    found.extend(
                        item.data
                        for item in (operand if isinstance(operand, list) else (operand,))
                        if isinstance(item, UpperString)
                    )
        # Vouched for, the slots hold the bytes as read: what fill_slots promises is the same.
        expected = [b"ab" if fill_slots else b"AB"] * 6
        if found != expected:
            failures.append(f"UpperString, fill_slots={fill_slots}: {found!r}")
    return failures


def budget_checkpoints() -> list[str]:
    """pypdf's budgeted reader gets each dictionary back from a stream longer than its budget,
    as pypdf charges it, and reads the same operations and error either way."""
    failures: list[str] = []
    data = b" ".join(b"/P <</MCID %d /Lang (en)>> BDC EMC" % i for i in range(200))
    for remaining, native in ((len(data) - 1, False), (len(data), True), (300, False)):
        reads: list[int] = []
        streams: list[list[object]] = []
        for enabled in (True, False):
            with native_operands(enabled):
                work = _generic_content._ParsingWork()
                work.remaining = remaining
                calls = [0]
                parse = _generic_content.parse_content_token

                def counted(lexer: Any, parse: Any = parse, calls: list[int] = calls) -> Any:
                    calls[0] += 1
                    return parse(lexer)

                _generic_content.parse_content_token = counted  # type: ignore[assignment]  # ty: ignore[invalid-assignment]
                try:
                    streams.append(
                        collected(_generic_content._scanned_operations(data, work), lambda: 0)
                    )
                finally:
                    _generic_content.parse_content_token = parse
                reads.append(calls[0])
        if streams[0] != streams[1]:
            failures.append(f"budget {remaining}: the operations differ")
        if (reads[0] < reads[1]) != native:
            failures.append(
                f"budget {remaining} of a {len(data)}-byte stream: {reads[0]} lexer reads "
                f"natively, {reads[1]} handled"
            )
    return failures


def comparisons_sensitive() -> list[str]:
    """The keys tell apart what the scanner must keep apart."""
    pairs = (
        (PdfString(b"a", is_literal=True), PdfString(b"a", is_literal=False)),
        (PdfString(b"a", is_literal=True), PdfString(b"a", is_literal=None)),
        ({PdfName.of(b"A"): 1, PdfName.of(b"B"): 2}, {PdfName.of(b"B"): 2, PdfName.of(b"A"): 1}),
        ({PdfName.of(b"A"): 1}, {PdfName.of(b"A"): 1.0}),
        ({PdfName.of(b"A"): 1}, {"A": 1}),
        ((1,), (True,)),
        ((0.0,), (-0.0,)),
        ((PdfName.of(b"A"),), ("A",)),
        ((PdfString(b"a"),), (b"a",)),
    )
    return [f"{left!r} and {right!r} compare equal" for left, right in pairs
            if operand_key(left) == operand_key(right)]  # fmt: skip


def main(argv: list[str]) -> int:
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    count = int(argv[0]) if argv else 300
    failures: list[str] = comparisons_sensitive() + called_strings() + budget_checkpoints()
    ContentFallback.__call__ = counted_fallback(ContentFallback.__call__)  # type: ignore[method-assign]  # ty: ignore[invalid-assignment]

    probe = b"/P <</MCID 0 /Lang (en)>> BDC (a) Tj [(b) 1 (c)] TJ EMC"
    with native_operands(True):
        on = native_reads(probe)
    with native_operands(False):
        off = native_reads(probe)
    # The lexer is handed the end of the stream either way, and off, the dictionary too; the
    # probe's dictionary holds one string and its operands three.
    if on != (1, 0) or off != (2, 4):
        failures.append(
            f"lexer reads and PdfString calls: {on} with the native operands, {off} without"
        )

    files: dict[str, tuple[int, int]] = dict.fromkeys(STEADY, STEADY_PAGES)
    for pattern in FIRST_PAGES:
        for path in sorted(UPSTREAM.glob(pattern)):
            files.setdefault(str(path.relative_to(UPSTREAM)), FIRST_PAGES_READ)
    passwords = dict(ENCRYPTED)
    checked = streams = 0
    seen: set[bytes] = set()
    native_dictionaries = [0, 0]
    for name, (captured_pages, read_pages) in files.items():
        path = UPSTREAM / name
        if not path.exists():
            continue
        data = path.read_bytes()
        password = passwords.get(name, "")
        found = capture_difference(data, captured_pages, password, UPSTREAM_FACADES)
        checked += 1
        if found is not None:
            failures.append(f"{name}: {found}")
        for content in page_contents(data, read_pages, password):
            digest = hashlib.sha256(content).digest()
            if digest in seen:
                continue
            seen.add(digest)
            streams += 1
            counted = fallback_counts(content)
            native_dictionaries[0] += counted[1] - counted[0]
            native_dictionaries[1] += counted[1]
            found = stream_difference(content)
            if found is not None:
                failures.append(f"{name} stream {streams}: {found}")
    for label, content in EDGE_CASES.items():
        for data in (one_page_pdf(content), form_pdf(content)):
            found = capture_difference(data, 1)
            if found is not None:
                failures.append(f"{label}: {found}")
        found = stream_difference(content)
        if found is not None:
            failures.append(f"{label}: {found}")
    for dictionary in DICTIONARIES:
        found = stream_difference(b"/P " + dictionary + b" BDC EMC")
        if found is not None:
            failures.append(f"{dictionary!r}: {found}")
    rng = random.Random(0)
    for index in range(count):
        content = random_content(rng)
        found = stream_difference(content)
        if found is None and index % 4 == 0:
            found = capture_difference(form_pdf(content), 1)
        if found is not None:
            failures.append(f"{content!r:.160}: {found}")
    if native_dictionaries[0] <= 0:
        failures.append("no upstream dictionary operand was read natively")
    print(
        f"{checked} files ({streams} content streams, {native_dictionaries[0]} of "
        f"{native_dictionaries[1]} lexer reads made native), {len(EDGE_CASES)} edge cases, "
        f"{len(DICTIONARIES)} dictionaries and {count} random contents: {len(failures)} differ"
    )
    for failure in failures[:10]:
        print(failure)
    return 1 if failures else 0


def page_contents(data: bytes, pages: int, password: str) -> list[bytes]:
    """The content of each of the first pages, as the capture joins its streams."""
    contents: list[bytes] = []
    try:
        with PdfDocument.open(data, password=password) as document:
            for page in document.pages[:pages]:
                with contextlib.suppress(Exception):
                    contents.append(b"\n".join(bytes(s.data) for s in page.content_streams))
    except Exception:  # noqa: BLE001, S110
        pass
    return contents


def fallback_counts(content: bytes) -> tuple[int, int]:
    """The Python lexer reads of core's reader, with the native operands on and off."""
    counts = []
    for enabled in (True, False):
        with native_operands(enabled):
            FALLBACK_CALLS[0] = 0
            lexer = PdfLexer(content)
            with contextlib.suppress(Exception):
                for _ in iter_content_operations(lexer):
                    pass
            counts.append(FALLBACK_CALLS[0])
    return counts[0], counts[1]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
