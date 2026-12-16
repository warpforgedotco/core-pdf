# SPDX-License-Identifier: AGPL-3.0-only

"""Check that pdfplumber's chars written from placed runs are exactly the chars written from
glyph observations.

core_pdf_compat.pdfplumber captures a page for its chars alone without a GlyphObservation
for each glyph of a run: the capture keeps the run as placed, and plumber_char_dicts writes
its chars from that. A capture for anything else observes every glyph, as it always has.
This makes the chars of the first pages of the upstream test PDFs both ways and compares
every key and value, floats to the bit, and then checks that a capture asked for after the
chars observes as many glyphs as one made first. It fails on the first file that differs,
or if no run was kept as placed.

plumber_char_dicts keeps what it works out for a glyph in a memo the document's pages
share. Each way here keeps its own: the placed chars use one memo across a file's pages, as
the facade does, and the observed chars use a new memo for each page, so they are worked
out from the glyphs alone, as before there was a memo. A third way, observed with a memo
across the file's pages, covers the observed path's use of it. The dicts are compared in
their key order, so a key out of place differs too. pdfplumber's objects ask for the chars
without their seqno and for the least of them instead; each way also makes them so, and
fails unless they are the chars made with it, less that key, and the least is theirs.

uv run --all-packages python scripts/check_plumber_direct_chars.py [pages per file]
"""

from __future__ import annotations

import glob
import logging
import struct
import sys
import warnings
from typing import Any

from core_pdf_compat import pdfplumber

CORPUS = (
    "tests/upstream/pdfminer.six/samples/**/*.pdf",
    "tests/upstream/pdfplumber/tests/pdfs/*.pdf",
    "tests/upstream/pypdf/sample-files/**/*.pdf",
)


def exact(value: object) -> object:
    # Packed, so even NaNs whose payloads differ compare unequal.
    if type(value) is float:
        return struct.pack(">d", value)
    if isinstance(value, (tuple, list)):
        return tuple(exact(item) for item in value)
    return (type(value).__name__, repr(value))


# The pages whose chars made without their seqno are not the chars made with it.
SEQNO_DIFFERENCES: list[str] = []


def without_seqno(
    made: list[dict[str, Any]], unseq: list[dict[str, Any]], least: list[int]
) -> bool:
    """Whether unseq, the chars made asking for their least seqno, are made without their
    seqno and otherwise as they are, and the least seqno is theirs."""
    expected = [{key: value for key, value in char.items() if key != "seqno"} for char in made]
    shown = [[(key, exact(value)) for key, value in char.items()] for char in unseq]
    wanted = [[(key, exact(value)) for key, value in char.items()] for char in expected]
    return shown == wanted and least == ([min(char["seqno"] for char in made)] if made else [])


def chars(page: Any, memo: tuple[dict[Any, Any], ...], *, direct: bool) -> tuple[object, int, int]:
    """The page's chars made one way with memo, how many glyphs its runs kept as placed
    hold, and how many glyphs a capture asked for afterwards observes. The chars made
    without their seqno, as pdfplumber's objects ask for them, must be the same chars."""
    adapter = page._adapter  # noqa: SLF001
    adapter.drop_capture()
    adapter.char_memo = memo
    made = adapter.char_objects(page.initial_doctop, direct=direct)
    least: list[int] = []
    unseq = adapter.char_objects(page.initial_doctop, direct=direct, least_seqno=least)
    if not without_seqno(made, unseq, least):
        SEQNO_DIFFERENCES.append(f"{page.pdf.path} page {page.page_number}")
    placed = sum(len(run[2]) for run in adapter._direct_runs or ())  # noqa: SLF001
    observed = len(adapter.pdfminer_program().glyphs)
    adapter.drop_capture()
    return (
        tuple(tuple((key, exact(value)) for key, value in char.items()) for char in made),
        placed,
        observed,
    )


def all_ways(path: str, pages: int) -> tuple[list[list[object]], int]:
    """The chars of each page as placed with a memo for the file, as observed with a new
    memo for each page, and as observed with a memo for the file."""
    ways: list[list[object]] = [[], [], []]
    placed = 0
    file_memos: tuple[tuple[dict[Any, Any], ...], ...] = (({}, {}, {}), ({}, {}, {}))
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages[:pages]:
                for direct, memo, results in (
                    (True, file_memos[0], ways[0]),
                    (False, ({}, {}, {}), ways[1]),
                    (False, file_memos[1], ways[2]),
                ):
                    try:
                        made, kept, observed = chars(page, memo, direct=direct)
                    except Exception as error:  # noqa: BLE001
                        results.append(("raised", type(error).__name__, str(error)))
                    else:
                        results.append((made, observed))
                        placed += kept
    except Exception as error:  # noqa: BLE001
        for results in ways:
            results.append(("raised opening", type(error).__name__, str(error)))
    return ways, placed


def main(argv: list[str]) -> int:
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    pages_per_file = int(argv[0]) if argv else 10
    paths = sorted({path for pattern in CORPUS for path in glob.glob(pattern, recursive=True)})
    differences = []
    pages = 0
    placed = 0
    for path in paths:
        ways, kept = all_ways(path, pages_per_file)
        pages += len(ways[0])
        placed += kept
        if ways[0] != ways[1] or ways[2] != ways[1]:
            differences.append(path)
    print(
        f"{pages} pages of {len(paths)} files, {placed} chars' glyphs kept as placed:",
        f"{len(differences)} differ",
    )
    for difference in differences[:10]:
        print(difference)
    print(f"{len(SEQNO_DIFFERENCES)} pages' chars differ made without their seqno")
    for difference in SEQNO_DIFFERENCES[:10]:
        print(difference)
    return 1 if differences or SEQNO_DIFFERENCES or not placed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
