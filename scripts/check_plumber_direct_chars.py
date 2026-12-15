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


def chars(page: Any, *, direct: bool) -> tuple[object, int, int]:
    """The page's chars made one way, how many glyphs its runs kept as placed hold, and how
    many glyphs a capture asked for afterwards observes."""
    adapter = page._adapter  # noqa: SLF001
    adapter.drop_capture()
    made = adapter.char_objects(page.initial_doctop, direct=direct)
    placed = sum(len(run[2]) for run in adapter._direct_runs or ())  # noqa: SLF001
    observed = len(adapter.pdfminer_program().glyphs)
    adapter.drop_capture()
    return (
        tuple(tuple(sorted((key, exact(value)) for key, value in char.items())) for char in made),
        placed,
        observed,
    )


def both_ways(path: str, pages: int) -> tuple[list[object], list[object], int]:
    as_placed: list[object] = []
    as_observed: list[object] = []
    placed = 0
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages[:pages]:
                for direct, results in ((True, as_placed), (False, as_observed)):
                    try:
                        made, kept, observed = chars(page, direct=direct)
                    except Exception as error:  # noqa: BLE001
                        results.append(("raised", type(error).__name__, str(error)))
                    else:
                        results.append((made, observed))
                        placed += kept
    except Exception as error:  # noqa: BLE001
        as_placed.append(("raised opening", type(error).__name__, str(error)))
        as_observed.append(("raised opening", type(error).__name__, str(error)))
    return as_placed, as_observed, placed


def main(argv: list[str]) -> int:
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    pages_per_file = int(argv[0]) if argv else 10
    paths = sorted({path for pattern in CORPUS for path in glob.glob(pattern, recursive=True)})
    differences = []
    pages = 0
    placed = 0
    for path in paths:
        as_placed, as_observed, kept = both_ways(path, pages_per_file)
        pages += len(as_placed)
        placed += kept
        if as_placed != as_observed:
            differences.append(path)
    print(
        f"{pages} pages of {len(paths)} files, {placed} chars' glyphs kept as placed:",
        f"{len(differences)} differ",
    )
    for difference in differences[:10]:
        print(difference)
    return 1 if differences or not placed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
