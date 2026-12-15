# SPDX-License-Identifier: AGPL-3.0-only

"""Check that core finds the pages and the text MuPDF finds, on the upstream PDFs.

uv run --all-packages --group test --with pymupdf==1.28.2 python scripts/check_mupdf_text.py \
    [--write] [file ...]

The other comparisons hold each facade to the library it follows. This one holds core to an
independent reader, for what it loses without an error: a page it does not find, or text it
does not read. The files are the PDFs of the pdfminer.six, pdfplumber and pypdf checkouts, and
those tests/compat/pypdf_test_files.tsv lists, which scripts/fetch_pypdf_test_files.py
downloads.

For each file it compares the number of pages, and the characters of the first PAGES pages,
whatever their order: the two readers place words differently, and some PDFs give a character
no meaning both agree on. Characters are compared after NFKC, without white-space. A page
differs when core lacks more than SHARE of MuPDF's characters, and at least FEWEST of them.
Text that core alone finds is not a difference.

MuPDF gives a blank page for one the page tree lists and the file does not have, which is not
counted, and opens an image, whatever its name, as a page, which is not compared.

tests/compat/mupdf_differences.tsv lists the differences known, a file and what differs in
each row, with the reason where it is known. A difference it does not list fails the check,
and so does one it lists that is gone, so the list stays true; --write writes it again,
keeping the reasons. Each file is read in a process of its own, as PyMuPDF can crash on one.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

PATTERNS = (
    "tests/upstream/pdfminer.six/**/*.pdf",
    "tests/upstream/pdfplumber/**/*.pdf",
    "tests/upstream/pypdf/**/*.pdf",
)
DOWNLOADS = Path("tests/compat/pypdf_test_files.tsv")
DOWNLOAD_CACHE = Path("tests/upstream/pypdf/tests/pdf_cache")
KNOWN = Path("tests/compat/mupdf_differences.tsv")
PAGES = 5
SHARE = 0.05
FEWEST = 10
TIMEOUT = 120
# Fewer files than this means a checkout or the downloads are missing.
FEWEST_FILES = 500
UNEXPLAINED = "not looked into"

# What one reader finds: the number of pages, or why there is none, and for each of the first
# PAGES the count of each character, or the error reading it raised.
type Reading = tuple[int | str, list[dict[str, int] | str]]


def characters(text: str) -> dict[str, int]:
    return Counter("".join(unicodedata.normalize("NFKC", text).split()))


def core_reading(path: str) -> Reading:
    from core_pdf import PdfDocument  # noqa: PLC0415

    pages: list[dict[str, int] | str] = []
    try:
        with PdfDocument.open(path) as document:
            count = len(document.pages)
            for index in range(min(PAGES, count)):
                try:
                    runs = document.pages[index].chars
                    pages.append(characters("".join(run.text for run in runs)))
                except Exception as error:  # noqa: BLE001
                    pages.append(type(error).__name__)
    except Exception as error:  # noqa: BLE001
        return type(error).__name__, []
    return count, pages


def mupdf_reading(path: str) -> Reading:
    import pymupdf  # ty: ignore[unresolved-import]  # noqa: PLC0415

    pymupdf.TOOLS.mupdf_display_errors(False)
    document = pymupdf.open(path)
    if not document.is_pdf:
        return "not a PDF", []
    if document.needs_pass:
        return "locked", []
    present = [index for index in range(len(document)) if page_exists(document, index)]
    return len(present), [characters(document[index].get_text()) for index in present[:PAGES]]


def page_exists(document: Any, index: int) -> bool:
    """Whether the file has the page's object. MuPDF gives a blank page for one it lacks."""
    try:
        return document.xref_object(document.page_xref(index)) != "null"
    except RuntimeError:
        return True  # There, but too damaged to print.


def read_one(path: str) -> None:
    """Print each reading as a line. MuPDF's comes last, so that it can crash."""
    print(json.dumps(core_reading(path)), flush=True)
    with contextlib.suppress(Exception):
        print(json.dumps(mupdf_reading(path)), flush=True)


def readings(path: str) -> list[Reading]:
    command = [sys.executable, __file__, "--read", path]
    try:
        output = subprocess.run(command, capture_output=True, timeout=TIMEOUT, check=False).stdout
    except subprocess.TimeoutExpired as error:
        output = error.stdout or b""
    return [tuple(json.loads(line)) for line in output.splitlines()]  # type: ignore[misc]


def difference(core: Reading, mupdf: Reading) -> str:
    """What core does not find and MuPDF does, or nothing."""
    core_count, core_pages = core
    mupdf_count, mupdf_pages = mupdf
    if isinstance(mupdf_count, str):
        return ""
    if isinstance(core_count, str):
        return f"does not open: {core_count}"
    if core_count < mupdf_count:
        return f"{core_count} of {mupdf_count} pages"
    if core_count > mupdf_count:
        return ""  # The pages of a damaged file MuPDF finds fewer of need not be the same ones.
    raised = []
    lacking = []
    for number, (ours, theirs) in enumerate(zip(core_pages, mupdf_pages, strict=True), 1):
        assert isinstance(theirs, dict)
        if isinstance(ours, str):
            raised.append(f"page {number} raises {ours}")
            continue
        lacked = (Counter(theirs) - Counter(ours)).total()
        if lacked >= FEWEST and lacked > SHARE * sum(theirs.values()):
            lacking.append(str(number))
    if lacking:
        raised.append(f"text of page {' '.join(lacking)}")
    return ", ".join(raised)


def files() -> list[str]:
    listed = {line.split("\t")[0] for line in DOWNLOADS.read_text().splitlines()}
    return sorted(
        path.as_posix()
        for pattern in PATTERNS
        for path in Path().glob(pattern)
        if path.is_file() and (path.parent != DOWNLOAD_CACHE or path.name in listed)
    )


def known_differences() -> dict[str, tuple[str, str]]:
    if not KNOWN.exists():
        return {}
    rows = (line.split("\t") for line in KNOWN.read_text().splitlines() if line)
    return {path: (what, reason) for path, what, reason in rows}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--read", help=argparse.SUPPRESS)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("files", nargs="*")
    options = parser.parse_args(argv)
    if options.read is not None:
        read_one(options.read)
        return 0

    paths = options.files or files()
    if not options.files and len(paths) < FEWEST_FILES:
        print(f"only {len(paths)} files: check out the submodules and fetch pypdf's test files")
        return 1
    with ThreadPoolExecutor(os.process_cpu_count()) as pool:
        found = dict(zip(paths, pool.map(readings, paths), strict=True))

    problems = []
    differences = {}
    compared = unread = 0
    for path, read in found.items():
        if not read:
            problems.append(f"{path}: core crashes or hangs")
        elif len(read) == 1:
            unread += 1
        else:
            compared += 1
            if what := difference(read[0], read[1]):
                differences[path] = what
    known = known_differences()
    if options.write:
        rows = {
            path: (what, known.get(path, ("", UNEXPLAINED))[1])
            for path, what in differences.items()
        }
        # A row goes only when a comparison shows the difference is gone.
        kept = {path: row for path, row in known.items() if len(found.get(path, ())) < 2}
        KNOWN.write_text(
            "".join("\t".join((path, *row)) + "\n" for path, row in sorted((rows | kept).items()))
        )
    else:
        for path in found:
            listed = known.get(path, ("", ""))[0]
            what = differences.get(path, "")
            if what != listed:
                problems.append(f"{path}: {what or 'no difference'}; listed: {listed or 'none'}")
        if not options.files:
            problems.extend(f"{path}: listed, but not there" for path in known.keys() - found)
    print(
        f"{compared} files compared, {unread} MuPDF does not read: "
        f"{len(differences)} differ, {len(problems)} problems"
    )
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
