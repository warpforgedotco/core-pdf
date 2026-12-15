# SPDX-License-Identifier: AGPL-3.0-only

"""Check the compiled reading of cross-reference tables and streams against the Python loops.

core and the pypdf facade read a table whose rows all have the standard's form, and a stream
whose fields have at most 8 bytes, with the kernels of ``core_pdf_cythonized._xref_entries``,
and anything else an entry at a time in Python. Both ways must give the same entries, in the
same order and of the same types, and the facade the same warnings and errors too. This reads
the upstream PDFs, the same files with their tables damaged, and random tables and streams
both ways, and fails on a difference.

uv run --all-packages --group test python scripts/check_xref_entries.py
uv run --all-packages --group test python scripts/check_xref_entries.py --rounds 20 file.pdf
"""

from __future__ import annotations

import argparse
import contextlib
import io
import logging
import os
import random
import re
import sys
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

from core_pdf.impl.recovery import xref as recovery_xref
from core_pdf.impl.spec.s_07_syntax import xref as spec_xref
from core_pdf.impl.spec.s_07_syntax.stream import PdfStream
from core_pdf.impl.spec.s_07_syntax.xref import PdfXRefEntry
from core_pdf_compat import pypdf
from core_pdf_compat.pypdf import _reader_scan
from core_pdf_compat.pypdf._reader_scan import XrefScan

CORPUS = ("tests/upstream/**/*.pdf",)
SIZE_LIMIT = 4_000_000
ADDRESS = re.compile(r"(IndirectObject\(\d+, \d+), \d+")
TABLE = re.compile(rb"xref\s{1,9}\d{1,20} \d{1,20}\s{1,9}")
LINE_ENDS = (b" \n", b" \r", b"\r\n")
# Whole tables and streams around the sizes where an object number stops fitting a key.
STARTS = (0, 0, 0, 1, 7, 70000, (1 << 46) - 20, 1 << 46, 1 << 63, 1 << 70)


@contextlib.contextmanager
def python_loops() -> Generator[None]:
    """Reads every table and stream an entry at a time."""
    with (
        patch.object(spec_xref, "xref_table_entries", lambda *_: None),
        patch.object(recovery_xref, "xref_table_entries", lambda *_: None),
        patch.object(recovery_xref, "XREF_STREAM_KEY_LIMIT", -1),
        patch.object(_reader_scan, "pypdf_table_entries", lambda *_: False),
        patch.object(_reader_scan, "XREF_NUMBER_LIMIT", -1),
    ):
        yield


def plain(value: Any) -> Any:
    """value with the types of its numbers and the order of its dictionaries in its repr."""
    if isinstance(value, dict):
        return [(plain(key), plain(item)) for key, item in value.items()]
    if type(value) is PdfXRefEntry:
        return "entry", hash(value) == hash(tuple(value)), [plain(item) for item in value]
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if isinstance(value, int) and not isinstance(value, bool):
        # An entry read alone has the NumberObject its subsection starts with for its number.
        return int(value)
    return type(value).__name__, value


class Collected(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(ADDRESS.sub(r"\1", f"{record.name}: {record.getMessage()}"))


def result(read: Callable[[], Any]) -> str:
    """What read returns or raises, and what it logs."""
    collected = Collected()
    logger = logging.getLogger("core_pdf_compat")
    logger.addHandler(collected)
    try:
        value = ADDRESS.sub(r"\1", repr(read()))
    except Exception as error:  # noqa: BLE001 - both ways must fail alike, however they do.
        value = ADDRESS.sub(r"\1", f"{type(error).__name__}: {error}")
    finally:
        logger.removeHandler(collected)
    return f"{value} {collected.messages}"


def differs(read: Callable[[], Any]) -> str | None:
    compiled = result(read)
    with python_loops():
        python = result(read)
    if compiled == python:
        return None
    at = next(
        (i for i, (a, b) in enumerate(zip(python, compiled)) if a != b),
        min(len(python), len(compiled)),
    )
    start = max(0, at - 80)
    return f"\n  python   ...{python[start : at + 200]}\n  compiled ...{compiled[start : at + 200]}"


def facade_tables(data: bytes, strict: bool) -> Callable[[], Any]:
    def read() -> Any:
        reader: Any = pypdf.PdfReader(io.BytesIO(data), strict=strict)
        return plain((reader.xref, reader.xref_free_entry, reader.xref_objStm)), reader.trailer

    return read


def core_sections(data: bytes) -> Callable[[], Any]:
    """Every section core's scanners read at a place that looks like one."""
    starts = [match.start() for match in re.finditer(rb"(?<!start)xref", data)]
    starts += [
        match.start()
        for match in re.finditer(rb"(?<!\d)\d{1,10} \d{1,5} obj(?=[^>]{0,200}/XRef)", data)
    ]

    def read() -> Any:
        sections: list[Any] = []
        for start in starts[:8]:
            for scanner in (recovery_xref.XRefScanner, spec_xref.XRefScanner):
                try:
                    section = scanner.parse_section_at(data, start)
                except Exception as error:  # noqa: BLE001 - as in result.
                    sections.append(f"{type(error).__name__}: {error}")
                else:
                    sections.append(plain(section.entries))
        return sections

    return read


def damaged(data: bytes, source: random.Random) -> bytes:
    tables = [match.end() for match in TABLE.finditer(data)]
    if not tables:
        return data
    changed = bytearray(data)
    for _ in range(source.choice((1, 1, 3))):
        at = source.choice(tables) + source.randrange(200)
        if at < len(changed):
            changed[at] = source.choice(b"0123456789 fn\r\nx")
    return bytes(changed)


def row(source: random.Random) -> bytes:
    generation = source.choice((0, 0, 0, 1, 65535, source.randrange(65536)))
    if source.random() < 0.01:
        generation = source.randrange(100000)
    text = b"%010d %05d " % (source.randrange(10**10), generation)
    return text + source.choice((b"n", b"n", b"f")) + source.choice(LINE_ENDS)


def random_table(source: random.Random) -> bytes:
    """A file of one cross-reference table and no objects."""
    data = b"%PDF-1.4\nxref\n"
    for _ in range(source.choice((1, 1, 2, 3))):
        count = source.choice((0, 1, 2, 30))
        data += b"%d %d\n" % (source.choice(STARTS), count)
        rows = bytearray(b"".join(row(source) for _ in range(count)))
        if rows and source.random() < 0.3:
            rows[source.randrange(len(rows))] = source.choice(b"0129 fnx\r\n\x00")
        data += rows
    return data + b"trailer\n<</Size 9/Root 1 0 R>>\nstartxref\n9\n%%EOF\n"


def random_stream(source: random.Random) -> tuple[bytes, list[int], list[int], int]:
    """The data, field widths, subsections and Size of a cross-reference stream."""
    widths = [source.choice((0, 1, 1, 1, 2)), source.randrange(10), source.choice((0, 1, 2, 2, 8))]
    index: list[int] = []
    for _ in range(source.choice((1, 1, 2, 4))):
        index += [source.choice(STARTS), source.choice((0, 1, 5, 40))]
    data = b""
    for _ in range(sum(index[1::2])):
        kind = source.choice((0, 1, 1, 1, 2, 2, 3)) if source.random() < 0.98 else 255
        data += kind.to_bytes(widths[0]) if widths[0] else b""
        value = source.randbytes(widths[1])
        data += value if source.random() < 0.5 else bytes(len(value))
        small = source.choice((0, 0, 1, 255))
        data += small.to_bytes(widths[2]) if widths[2] else b""
    if source.random() < 0.2:
        data = data[: source.randrange(len(data) + 1)]
    return data, widths, index, source.choice((1, 10, 100, 100000, 1 << 50))


def stream_reads(source: random.Random) -> Iterator[tuple[str, Callable[[], Any]]]:
    data, widths, index, size = random_stream(source)
    dictionary = {"Type": "XRef", "Size": size, "W": widths, "Index": index}
    scanner = recovery_xref.XRefScanner

    def core() -> Any:
        stream = PdfStream(dictionary, data)
        return plain(scanner.parse_stream(stream)[0])

    def facade(strict: bool) -> Callable[[], Any]:
        def read() -> Any:
            scan: Any = XrefScan.__new__(XrefScan)
            scan.strict = strict
            # Some objects the newer sections already gave.
            scan.xref = {0: {1: 5, 8: 9}}
            scan.xref_objStm = {2: (3, 4)}
            try:
                pairs = scan._sanitized_pairs(index, widths, len(data))
                scan._read_subsections(pairs, widths, data)
            except Exception as error:  # noqa: BLE001 - what was read before it must match too.
                return plain((scan.xref, scan.xref_objStm)), f"{type(error).__name__}: {error}"
            return plain((scan.xref, scan.xref_objStm))

        return read

    yield "core", core
    yield "facade", facade(False)
    yield "strict facade", facade(True)


def file_reads(data: bytes) -> Iterator[tuple[str, Callable[[], Any]]]:
    yield "core", core_sections(data)
    yield "facade", facade_tables(data, False)
    yield "strict facade", facade_tables(data, True)


def check_file(path: str, rounds: int) -> tuple[int, list[str]]:
    logging.getLogger("core_pdf_compat").propagate = False
    data = Path(path).read_bytes()
    source = random.Random(f"{Path(path).name} {len(data)}")
    count = 0
    problems = []
    for turn in range(rounds + 1):
        content = damaged(data, source) if turn else data
        for name, read in file_reads(content):
            count += 1
            if found := differs(read):
                problems.append(f"{path} damage {turn}, {name}:{found}")
    return count, problems


def check_random(seed: int) -> tuple[int, list[str]]:
    logging.getLogger("core_pdf_compat").propagate = False
    source = random.Random(seed)
    count = 0
    problems = []
    for turn in range(250):
        for name, read in (*file_reads(random_table(source)), *stream_reads(source)):
            count += 1
            if found := differs(read):
                problems.append(f"random {seed} {turn}, {name}:{found}")
    return count, problems


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=1, help="damaged copies of each file")
    parser.add_argument("files", nargs="*")
    options = parser.parse_args(argv)
    paths = options.files or sorted(
        path.as_posix()
        for pattern in CORPUS
        for path in Path().glob(pattern)
        if path.is_file() and path.stat().st_size <= SIZE_LIMIT
    )
    if not paths:
        print("no files: check out the submodules")
        return 1
    with ProcessPoolExecutor(os.process_cpu_count()) as pool:
        files = pool.map(check_file, paths, [options.rounds] * len(paths), chunksize=2)
        randoms = pool.map(check_random, range(16))
        results = [*files, *randoms]
    problems = [problem for _, found in results for problem in found]
    for problem in problems[:20]:
        print(problem)
    count = sum(read for read, _ in results)
    print(f"{count} reads of {len(paths)} files and random tables: {len(problems)} differ")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
