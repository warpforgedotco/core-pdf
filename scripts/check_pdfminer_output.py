"""Check that the pdfminer.six facade extracts what pdfminer.six does, on the upstream PDFs.

uv run --all-packages --with "pdfminer.six==20260107" python scripts/check_pdfminer_output.py

The files are every PDF under tests/upstream but pypdf's downloads in pdf_cache, which CI
does not fetch for this check; symbolic links are left out, as each names a file covered
under its own name or none. A file pdfminer takes over SECONDS_PER_FILE to read is not
compared, and is printed as such; one the facade takes that long over fails the check.

Each file goes through the real pdfminer and the facade the same way, with default LAParams
and at most MAX_PAGES (5) pages, and two things are compared:

text: pdfminer.high_level.extract_text, page by page (split on the form feed).
layout: the tree extract_pages yields, one record per object, depth first: the class name
    and bbox of every LTTextBox, LTTextLine, LTFigure, LTImage, LTRect, LTLine and LTCurve,
    and for every LTChar its text, fontname, size and bbox. LTAnno records carry their text.
    Numbers match when they are within TOLERANCE of each other.
turned: the first TURNED_PAGES pages as extract_text_to_fp writes them to a binary stream
    with a rotation of 90 added to the page's own, default LAParams and a codec of latin-1,
    which pdfminer's text output does not use. The bytes are compared as each page's text
    boxes in any order: a turned page's lines are a character each, so its boxes tie, and
    pdfminer orders those by id() (see below).
vertical: the text boxes of the first VERTICAL_PAGES pages laid out with detect_vertical,
    each by its class (LTTextBoxHorizontal or LTTextBoxVertical), box and text, in any order.

When one side raises, the other must raise an exception of the same class name and message,
at the same page. The first difference in a file is printed.

Every difference fails the check unless DEPARTURES lists it, with the reason the facade does
not follow pdfminer there. A listed file that matches fails it too, so the list stays true.

pdfminer orders text boxes by merging the closest pair first, and breaks ties between equal
distances by id(), a memory address, so for TIES files its own box order changes from run to
run. There a file passes when its pages hold the same text boxes (each compared record by
record, as above) in any order, and the same characters of text; it is counted under "ties in
any order" whether or not this run's order matched, so the summary is the same on every run.
Pass file names to check only those.
"""

import collections
import glob
import io
import logging
import math
import os
import signal
import sys
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pdfminer.high_level as real_high_level  # ty: ignore[unresolved-import]
import pdfminer.layout as real_layout  # ty: ignore[unresolved-import]

import core_pdf_compat.pdfminer as facade_high_level
from core_pdf_compat.pdfminer import layout as facade_layout

# Every PDF in the upstream checkouts but pypdf's downloads, which CI does not fetch for this
# check. Symbolic links are left out: each points at a file covered under its own name, or at
# none.
PATTERN = "tests/upstream/**/*.pdf"
DOWNLOADS = "tests/upstream/pypdf/tests/pdf_cache/"
MAX_PAGES = 5
TURNED_PAGES = 1
VERTICAL_PAGES = 2
TOLERANCE = 1e-3
SECONDS_PER_FILE = 120
# (check, file name) -> why the facade does not follow pdfminer there.
DEPARTURES: dict[tuple[str, str], str] = {}
# Files with text boxes at equal distances, where pdfminer's order follows memory addresses.
# Running pdfminer alone a dozen times over each, with other allocations in between, gives
# more than one order, or its order changed between runs of this check, or replacing id()
# in pdfminer.layout with -id() changes its order.
TIES = frozenset(
    {
        "DA-619p.pdf",
        "GeoBase_NHNC1_Data_Model_UML_EN.pdf",
        "GeoTopo-komprimiert.pdf",
        "GeoTopo.pdf",
        "billionaires_page.pdf",
        # Page 5: Linux CI and macOS order two one-letter boxes at x 530.942 differently.
        "issue-848.pdf",
        "issue-90-example.pdf",
        "kampo.pdf",
        "mathpaper.pdf",
        "nics-background-checks-2015-11-rotated.pdf",
        "partial_intersections_ok.pdf",
    }
)

Record = tuple[Any, ...]


class Timeout(Exception):
    pass


def records(item: Any, depth: int, layout: Any) -> Iterator[Record]:
    name = type(item).__name__
    if isinstance(item, layout.LTChar):
        yield (depth, name, item.get_text(), item.fontname, item.size, *item.bbox)
        return
    if isinstance(item, layout.LTAnno):
        yield (depth, name, item.get_text())
        return
    yield (depth, name, *getattr(item, "bbox", ()))
    if hasattr(type(item), "__iter__"):
        for child in item:
            yield from records(child, depth + 1, layout)


def layout_pages(module: Any, layout: Any, path: str) -> list[list[Record] | str]:
    """Each page's records, and the exception class name last if extraction raised."""
    pages: list[list[Record] | str] = []
    try:
        pages.extend(
            list(records(page, 0, layout))
            for page in module.extract_pages(path, maxpages=MAX_PAGES)
        )
    except Timeout:
        raise
    except Exception as error:  # noqa: BLE001
        pages.append(raised(error))
    return pages


def text_pages(module: Any, path: str) -> list[str]:
    try:
        text = module.extract_text(path, maxpages=MAX_PAGES)
    except Timeout:
        raise
    except Exception as error:  # noqa: BLE001
        return [f"<raised {raised(error)}>"]
    return text.split("\f")


def turned_pages(module: Any, layout: Any, path: str) -> list[list[bytes] | str]:
    """Each page's text boxes as extract_text_to_fp writes them turned, in sorted order."""
    output = io.BytesIO()
    try:
        with Path(path).open("rb") as file:
            module.extract_text_to_fp(
                file,
                output,
                codec="latin-1",
                laparams=layout.LAParams(),
                maxpages=TURNED_PAGES,
                rotation=90,
            )
    except Timeout:
        raise
    except Exception as error:  # noqa: BLE001
        return [f"<raised {raised(error)}>"]
    return [sorted(page.split(b"\n\n")) for page in output.getvalue().split(b"\f")]


def first_turned_difference(expected: list[bytes] | str, actual: list[bytes] | str) -> str | None:
    if expected == actual:
        return None
    if isinstance(expected, str) or isinstance(actual, str):
        return f"pdfminer {short(expected)}, facade {short(actual)}"
    missing = next((box for box in expected if box not in actual), None)
    added = next((box for box in actual if box not in expected), None)
    return (
        f"{len(expected)} text boxes in pdfminer, {len(actual)} in the facade; "
        f"only pdfminer {short(missing)}, only the facade {short(added)}"
    )


def vertical_pages(module: Any, layout: Any, path: str) -> list[list[Any] | str]:
    """Each page's text boxes laid out with detect_vertical: class, box and text, sorted."""
    pages: list[list[Any] | str] = []
    try:
        for page in module.extract_pages(
            path, maxpages=VERTICAL_PAGES, laparams=layout.LAParams(detect_vertical=True)
        ):
            boxes = [
                (
                    type(item).__name__,
                    tuple(round(value, 3) for value in item.bbox),
                    item.get_text(),
                )
                for item in page
                if isinstance(item, layout.LTTextBox)
            ]
            pages.append(sorted(boxes))
    except Timeout:
        raise
    except Exception as error:  # noqa: BLE001
        pages.append(raised(error))
    return pages


def first_box_difference(expected: list[Any] | str, actual: list[Any] | str) -> str | None:
    if expected == actual:
        return None
    if isinstance(expected, str) or isinstance(actual, str):
        return f"pdfminer {short(expected)}, facade {short(actual)}"
    missing = next((box for box in expected if box not in actual), None)
    added = next((box for box in actual if box not in expected), None)
    return (
        f"{len(expected)} text boxes in pdfminer, {len(actual)} in the facade; "
        f"only pdfminer {short(missing)}, only the facade {short(added)}"
    )


def raised(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def upstream_pdfs() -> list[str]:
    return sorted(
        path
        for path in glob.glob(PATTERN, recursive=True)
        if not path.startswith(DOWNLOADS) and not os.path.islink(path)
    )


def same_value(expected: Any, actual: Any) -> bool:
    if isinstance(expected, float | int) and isinstance(actual, float | int):
        return math.isclose(expected, actual, rel_tol=0.0, abs_tol=TOLERANCE)
    return bool(expected == actual)


def same_record(expected: Record, actual: Record) -> bool:
    return len(expected) == len(actual) and all(map(same_value, expected, actual, strict=True))


def first_layout_difference(expected: list[Record] | str, actual: list[Record] | str) -> str | None:
    if isinstance(expected, str) or isinstance(actual, str):
        return None if expected == actual else f"pdfminer {short(expected)}, facade {short(actual)}"
    for index, (left, right) in enumerate(zip(expected, actual, strict=False)):
        if not same_record(left, right):
            return f"record {index}: pdfminer {short(left)}, facade {short(right)}"
    if len(expected) != len(actual):
        at = min(len(expected), len(actual))
        extra = expected[at] if len(expected) > at else actual[at]
        side = "pdfminer" if len(expected) > at else "facade"
        return f"{len(expected)} vs {len(actual)} records; {side} has more, first {short(extra)}"
    return None


def first_text_difference(expected: str, actual: str) -> str | None:
    if expected == actual:
        return None
    at = next(
        (i for i, (x, y) in enumerate(zip(expected, actual, strict=False)) if x != y),
        min(len(expected), len(actual)),
    )
    start = max(at - 10, 0)
    return (
        f"at char {at}: pdfminer {expected[start : at + 30]!r}, facade {actual[start : at + 30]!r}"
    )


def top_level_items(page: list[Record]) -> list[list[Record]]:
    """A page's records, split into the subtrees of its top-level objects."""
    items: list[list[Record]] = []
    for record in page[1:]:
        if record[0] == 1:
            items.append([])
        items[-1].append(record)
    return items


def same_boxes_in_any_order(expected: list[Record] | str, actual: list[Record] | str) -> bool:
    if isinstance(expected, str) or isinstance(actual, str):
        return expected == actual
    if not expected or not actual or not same_record(expected[0], actual[0]):
        return False
    remaining = top_level_items(actual)
    for item in top_level_items(expected):
        match = next(
            (
                index
                for index, other in enumerate(remaining)
                if len(other) == len(item) and all(map(same_record, item, other, strict=True))
            ),
            None,
        )
        if match is None:
            return False
        remaining.pop(match)
    return not remaining


def same_characters(expected: list[Record] | str, actual: list[Record] | str) -> bool:
    return collections.Counter(expected) == collections.Counter(actual)


def short(value: Any) -> str:
    if isinstance(value, tuple):
        value = tuple(round(item, 3) if isinstance(item, float) else item for item in value)
    return repr(value)[:160]


def compare_pages(
    expected: list[Any], actual: list[Any], differ: Callable[[Any, Any], str | None]
) -> tuple[int, int, str | None]:
    """Identical pages, different pages, and the first difference."""
    same = different = 0
    first: str | None = None
    for index in range(max(len(expected), len(actual))):
        left = expected[index] if index < len(expected) else "<no page>"
        right = actual[index] if index < len(actual) else "<no page>"
        difference = differ(left, right)
        if difference is None:
            same += 1
        else:
            different += 1
            first = first or f"page {index + 1} {difference}"
    return same, different, first


def on_alarm(signum: int, frame: Any) -> None:
    raise Timeout


def timed[T](function: Callable[[], T]) -> T:
    """function(), or Timeout when it runs over SECONDS_PER_FILE."""
    signal.alarm(SECONDS_PER_FILE)
    try:
        return function()
    finally:
        signal.alarm(0)


def main(names: list[str]) -> int:
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    signal.signal(signal.SIGALRM, on_alarm)
    counts: collections.Counter[str] = collections.Counter()
    problems: list[str] = []
    paths = upstream_pdfs()
    if names:
        paths = [path for path in paths if Path(path).name in names]
    for path in paths:
        try:
            expected_text, expected_layout, expected_turned, expected_vertical = timed(
                lambda path=path: (
                    text_pages(real_high_level, path),
                    layout_pages(real_high_level, real_layout, path),
                    turned_pages(real_high_level, real_layout, path),
                    vertical_pages(real_high_level, real_layout, path),
                )
            )
        except Timeout:
            counts["files: pdfminer hangs, not compared"] += 1
            problems.append(f"not compared {path}: pdfminer takes over {SECONDS_PER_FILE}s")
            continue
        try:
            actual_text, actual_layout, actual_turned, actual_vertical = timed(
                lambda path=path: (
                    text_pages(facade_high_level, path),
                    layout_pages(facade_high_level, facade_layout, path),
                    turned_pages(facade_high_level, facade_layout, path),
                    vertical_pages(facade_high_level, facade_layout, path),
                )
            )
        except Timeout:
            counts["files: TIMED OUT"] += 1
            problems.append(f"{path}: the facade takes over {SECONDS_PER_FILE}s")
            continue
        results: dict[str, tuple[list[Any], list[Any], Callable[[Any, Any], str | None]]] = {
            "text": (expected_text, actual_text, first_text_difference),
            "layout": (expected_layout, actual_layout, first_layout_difference),
            "turned": (expected_turned, actual_turned, first_turned_difference),
            "vertical": (expected_vertical, actual_vertical, first_box_difference),
        }
        for check, (expected, actual, differ) in results.items():
            same, different, first = compare_pages(expected, actual, differ)
            listed = DEPARTURES.get((check, Path(path).name))
            if check in {"text", "layout"} and Path(path).name in TIES:
                # Counted the same whether pdfminer's id()-ordered ties happened to match this
                # run or not, so the summary does not change from run to run.
                reordered = same_boxes_in_any_order if check == "layout" else same_characters
                if len(expected) == len(actual) and all(
                    map(reordered, expected, actual, strict=True)
                ):
                    counts[f"{check} files: same boxes, ties in any order"] += 1
                    counts[f"{check} pages: same boxes, ties in any order"] += same + different
                    continue
            counts[f"{check} pages: identical"] += same
            if first is None:
                counts[f"{check} files: identical"] += 1
                if listed is not None:
                    counts[f"{check} files: LISTED BUT IDENTICAL"] += 1
                    problems.append(f"{check} {path}: listed as a departure but identical")
            elif listed is not None:
                counts[f"{check} files: differ, listed departure"] += 1
                counts[f"{check} pages: differ, listed departure"] += different
            else:
                counts[f"{check} files: DIFFER"] += 1
                counts[f"{check} pages: DIFFER"] += different
                problems.append(f"{check} {path} {first}"[:400])
    print(f"at most {MAX_PAGES} pages per file, {len(paths)} files")
    for key, count in sorted(counts.items()):
        print(f"{count:>6}  {key}")
    for problem in problems:
        print(problem)
    failed = any(key.split(": ", 1)[1].isupper() for key in counts)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
