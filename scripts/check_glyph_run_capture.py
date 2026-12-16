# SPDX-License-Identifier: AGPL-3.0-only

"""Check that the pdfminer and pdfplumber captures show a TJ array as one glyph run exactly
as they show it one glyph at a time.

The captures place each glyph of a horizontal TJ array themselves and show the array in one
TextState.show_glyph_run call, which captures every glyph as show_text captures it alone.
This captures the first pages of the upstream test PDFs both ways, the second with
show_glyph_run declining, so that each run is shown a glyph at a time, and compares every
glyph observation, glyph matrix, layout event, drawing and pdfplumber char mark; it fails
on the first page that differs.

pdfminer's capture is compared twice: in full (LAYOUT_ONLY off), every field as above, and
as pdfminer_page_program makes it for the layout alone, which keeps a run it can as placed
(PlacedRun) and makes no clip records. There each placed glyph is expanded into what
pdfminer_chars derives from the run -- its style, its text, its decoded glyph's codes and
the char matrix run_matrices makes from the run's cursors -- and compared with the
observation and matrix the glyph shown alone gets, which must also have a baseline, a box
of floats, and a sequence number and cluster of its own, as pdfminer_chars assumes. Every
other glyph, event and the drawings are compared as above.

uv run --all-packages python scripts/check_glyph_run_capture.py [pages per file]
"""

from __future__ import annotations

import glob
import logging
import re
import sys
import warnings
from typing import Any

from core_pdf import PdfDocument
from core_pdf.impl.capture.glyphs import run_matrices
from core_pdf.impl.capture.recording import TextState
from core_pdf_compat.pdfminer import _capture as pdfminer_capture
from core_pdf_compat.pdfminer._capture import PlacedRun, pdfminer_page_program
from core_pdf_compat.pdfplumber._capture import plumber_page_capture

CORPUS = (
    "tests/upstream/pdfplumber/tests/pdfs/*.pdf",
    "tests/upstream/pdfminer.six/samples/**/*.pdf",
)
ADDRESS = re.compile(r" at 0x[0-9a-f]+|0x[0-9a-f]{6,}")
PLAIN = (int, float, str, bytes, tuple, type(None), bool)


def observation(glyph: Any, fields: list[str]) -> tuple[Any, ...]:
    values = []
    for name in fields:
        value = getattr(glyph, name, None)
        values.append(value if isinstance(value, PLAIN) else ADDRESS.sub("@", repr(value)))
    return tuple(values)


# What pdfminer_chars reads of a glyph it writes the char of from a placed run.
PLACED_FIELDS = ["style", "text", "code_bytes", "char_code", "cid", "unicode_source", "alternates"]


def placed_glyph(run: Any, offset: int) -> tuple[Any, ...]:
    """A placed run's glyph as pdfminer_chars reads it: its PLACED_FIELDS, the facts about
    its observation pdfminer_chars takes as given, and its char matrix."""
    decoded = run.glyphs[offset]
    values = (
        run.style,
        run.texts[offset],
        decoded.code_bytes,
        decoded.char_code,
        decoded.cid,
        decoded.unicode_source,
        decoded.alternates,
    )
    matrices: dict[int, Any] = {}
    run_matrices(matrices, 0, [run.cursors[offset]], run.line_ctm)
    return (
        "placed",
        tuple(v if isinstance(v, PLAIN) else ADDRESS.sub("@", repr(v)) for v in values),
        (True, True, True),
        matrices[0],
    )


def observed_as_placed(glyphs: Any, index: int, matrices: dict[int, Any]) -> tuple[Any, ...]:
    """The glyph observation at index as placed_glyph gives a placed glyph: its
    PLACED_FIELDS; whether it has a baseline, a box of four floats, and a sequence number
    and cluster no neighbour shares; and its char matrix."""
    glyph = glyphs[index]
    box = glyph.advance_bbox
    neighbours = [glyphs[at] for at in (index - 1, index + 1) if 0 <= at < len(glyphs)]
    alone = all(
        getattr(other, "seqno", None) != glyph.seqno
        and getattr(other, "cluster_key", None) != glyph.cluster_key
        for other in neighbours
    )
    return (
        "placed",
        observation(glyph, PLACED_FIELDS),
        (
            glyph.baseline is not None,
            isinstance(box, tuple) and len(box) == 4 and all(type(v) is float for v in box),
            alone,
        ),
        matrices.get(index),
    )


def program(captured: Any, placed: set[int] | None = None) -> tuple[Any, ...]:
    """The program's glyphs, matrices, events and drawings. A glyph whose index is in
    placed (a placed run's glyph in the other capture) is given as placed_glyph gives it."""
    glyphs = captured.glyphs
    observed = [glyph for glyph in glyphs if type(glyph) is not PlacedRun]
    fields = (
        [
            name
            for cls in type(observed[0]).__mro__
            for name in getattr(cls, "__slots__", ())
            if not name.startswith("__")
        ]
        if observed
        else []
    )
    placed = placed or set()
    matrices = dict(captured.glyph_matrices)
    listed = []
    for index, glyph in enumerate(glyphs):
        if type(glyph) is PlacedRun:
            listed.append(placed_glyph(glyph, index - glyph.start))
        elif index in placed:
            listed.append(observed_as_placed(glyphs, index, matrices))
        else:
            listed.append(observation(glyph, fields))
    # A placed glyph's matrix is compared with its glyph; the others' as before.
    unplaced = tuple(
        (index, matrix)
        for index, matrix in sorted(matrices.items())
        if index not in placed and not isinstance(glyphs[index], PlacedRun)
    )
    events = []
    for event in captured.layout_events:
        if event[0] == "glyphs":
            # A run records its glyphs as one range; one glyph at a time records each alone.
            events.extend(("glyph", index) for index in range(event[1], event[2]))
        elif event[0] == "image":
            # An inline image is named by its object's id, which each capture makes anew.
            events.append(ADDRESS.sub("@", repr(event[2:])))
        else:
            events.append(ADDRESS.sub("@", repr(event)))
    return (tuple(listed), unplaced, tuple(events), len(captured.drawings))


def full_pdfminer(page: Any) -> tuple[Any, ...]:
    pdfminer_capture.LAYOUT_ONLY = False
    try:
        return program(pdfminer_page_program(page))
    finally:
        pdfminer_capture.LAYOUT_ONLY = True


def layout_pdfminer(page: Any, placed: set[int]) -> tuple[Any, ...]:
    """The layout-only pdfminer capture, adding the indices of its placed glyphs to placed
    (shown as runs), or reading them from it (shown a glyph at a time)."""
    captured = pdfminer_page_program(page)
    placed.update(index for index, glyph in enumerate(captured.glyphs) if type(glyph) is PlacedRun)
    return program(captured, placed)


def capture(page: Any, placed: set[int]) -> tuple[Any, ...]:
    out: list[Any] = []
    for name, run in (
        ("pdfminer", lambda: full_pdfminer(page)),
        ("pdfminer layout", lambda: layout_pdfminer(page, placed)),
        ("pdfplumber", lambda: plumber(page)),
    ):
        try:
            out.append(run())
        except Exception as error:  # noqa: BLE001
            out.append((name, "error", type(error).__name__, str(error)[:120]))
    return tuple(out)


def plumber(page: Any) -> tuple[Any, ...]:
    captured, paths, marks, _ = plumber_page_capture(page)
    return program(captured), ADDRESS.sub("@", repr(marks)), len(paths)


def declined(*_args: Any, **_kwargs: Any) -> None:
    return None


def main(argv: list[str]) -> int:
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    pages_per_file = int(argv[0]) if argv else 10
    paths = sorted({path for pattern in CORPUS for path in glob.glob(pattern, recursive=True)})
    if not paths:
        print("no upstream test PDFs: run git submodule update --init --recursive --depth 1")
        return 1
    shown_as_runs = 0
    kept_as_placed = 0
    show_glyph_run = TextState.show_glyph_run

    def counted(self: TextState, *args: Any, **kwargs: Any) -> Any:
        nonlocal shown_as_runs
        shown = show_glyph_run(self, *args, **kwargs)
        shown_as_runs += shown is not None
        return shown

    pages = 0
    failures = []
    for path in paths:
        try:
            document = PdfDocument.open(path)
            file_pages = list(document.pages)[:pages_per_file]
        except Exception:  # noqa: BLE001, S112
            continue
        for number, page in enumerate(file_pages):
            pages += 1
            TextState.show_glyph_run = counted  # type: ignore[method-assign]
            try:
                placed: set[int] = set()
                as_runs = capture(page, placed)
            finally:
                TextState.show_glyph_run = show_glyph_run  # type: ignore[method-assign]
            kept_as_placed += len(placed)
            # Declined, every run is shown a glyph at a time with show_text.
            TextState.show_glyph_run = declined  # type: ignore[method-assign]
            try:
                by_glyph = capture(page, placed)
            finally:
                TextState.show_glyph_run = show_glyph_run  # type: ignore[method-assign]
            if as_runs != by_glyph:
                failures.append(f"{path} page {number + 1}")
    print(
        f"{pages} pages of {len(paths)} files, {shown_as_runs} TJ arrays shown as runs",
        f"({kept_as_placed} glyphs kept as placed by pdfminer's layout capture):",
        f"{len(failures)} differ",
    )
    for failure in failures[:10]:
        print(failure)
    return 1 if failures or not shown_as_runs or not kept_as_placed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
