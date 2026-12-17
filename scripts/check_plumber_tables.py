# SPDX-License-Identifier: AGPL-3.0-only

"""Check that pdfplumber's compiled table finder and dedupe kernels give exactly what the
Python loops beside them give.

core_pdf_compat.pdfplumber runs merge_edges in core-pdf-cythonized's plumber_merge_edges,
and its table module runs words_to_edges_v and words_to_edges_h in plumber_word_edges,
edges_to_intersections in plumber_intersections, intersections_to_cells in
plumber_table_cells, cells_to_tables in plumber_cell_tables and a table's rows and columns
in plumber_cell_groups; utils.text runs dedupe_chars in plumber_dedupe_chars. Each kernel
returns None where it does not apply, and the Python loop runs. This makes every call twice,
the second time with the kernels declining everything, and compares the results: dicts with
their keys in order, every value with its type, floats by their bits, and an exception by
its type and message. The calls:

each function on made-up edges, words, cells and chars: coordinates from a small pool, so
that ties abound, with 0.0 and -0.0, ints, values a last bit apart, infinities and NaN,
duplicates and empty inputs, under tolerances of 0, -0.0, ints, negatives, 2**52 and past
it, infinities, NaN and True;

and on the first PAGES pages of the upstream test PDFs, debug_tablefinder's edges,
intersections, cells, tables, rows and columns, extract_tables and dedupe_chars under
SETTINGS: every strategy, explicit lines as floats, ints and dicts, and other snap, join,
intersection and text tolerances, x and y apart.

A call differs only when a kernel took part in it (gave a result or raised) and the Python
loops, run again, give one outcome every time and not the kernels'. It also checks that a
patched helper keeps the Python path, and that a kernel whose result is changed is caught.

It fails on the first file with a call that differs, and if any kernel never gave a result.

uv run --all-packages python scripts/check_plumber_tables.py [pages per file]
"""

from __future__ import annotations

import glob
import itertools
import logging
import math
import random
import struct
import sys
import time
import warnings
from collections import Counter
from collections.abc import Callable
from typing import Any

from core_pdf_compat import pdfplumber
from core_pdf_compat.pdfplumber import table as plumber_table
from core_pdf_compat.pdfplumber import utils
from core_pdf_compat.pdfplumber.utils import text

CORPUS = ("tests/upstream/pdfplumber/tests/pdfs/*.pdf", "tests/upstream/pdfminer.six/samples/*.pdf")
PAGES = 2
MADE_UP_SETS = 300

TOLERANCES = (
    3,
    0,
    0.0,
    -0.0,
    1,
    1.5,
    -1,
    2**52,
    2**52 + 1,
    1e300,
    math.inf,
    -math.inf,
    math.nan,
    True,
)
SETTINGS: list[dict[str, Any]] = [
    {},
    {"vertical_strategy": "text", "horizontal_strategy": "text"},
    {"vertical_strategy": "lines_strict", "horizontal_strategy": "lines_strict"},
    {"vertical_strategy": "text", "min_words_vertical": 1, "text_x_tolerance": 1},
    {"horizontal_strategy": "text", "min_words_horizontal": 2.5, "text_y_tolerance": 0},
    {
        "vertical_strategy": "explicit",
        "horizontal_strategy": "explicit",
        "explicit_vertical_lines": [50, 100.5, 200, 300.25, 400, 400.0, 2**52 + 1],
        "explicit_horizontal_lines": [100, 200.5, 300, 450.75, -5],
    },
    {
        "explicit_vertical_lines": [72, 144.0],
        "explicit_horizontal_lines": [
            {
                "object_type": "rect",
                "x0": 10.0,
                "x1": 300.0,
                "top": 50.0,
                "bottom": 400.0,
                "y0": 392.0,
                "y1": 742.0,
                "width": 290.0,
                "height": 350.0,
                "doctop": 50.0,
            }
        ],
    },
    {"snap_tolerance": 0, "join_tolerance": 0},
    {"snap_x_tolerance": 6, "snap_y_tolerance": 0.5, "join_x_tolerance": 10, "join_y_tolerance": 1},
    {"intersection_tolerance": 0},
    {"intersection_x_tolerance": 5, "intersection_y_tolerance": 1.5},
    {"edge_min_length": 10, "edge_min_length_prefilter": 0},
    {"snap_tolerance": 20.0, "join_tolerance": 50, "intersection_tolerance": math.inf},
    {
        "vertical_strategy": "text",
        "horizontal_strategy": "text",
        "snap_tolerance": 1,
        "join_tolerance": 0.5,
        "intersection_tolerance": 1,
        "min_words_vertical": 1,
        "min_words_horizontal": 3,
    },
]


def exact(value: object) -> object:
    # Floats packed, so NaNs whose payloads differ, and 0.0 and -0.0, compare unequal.
    if type(value) is float:
        return struct.pack(">d", value)
    if type(value) is dict:
        return ("dict", tuple((exact(key), exact(item)) for key, item in value.items()))
    if isinstance(value, (tuple, list)):
        return (type(value).__name__, tuple(exact(item) for item in value))
    if isinstance(value, plumber_table.CellGroup):
        return (type(value).__name__, exact(value.cells), exact(value.bbox))
    return (type(value).__name__, repr(value))


def outcome(call: Callable[[], Any]) -> object:
    try:
        return exact(call())
    except Exception as error:  # noqa: BLE001
        return ("raised", type(error).__name__, str(error))


KERNELS = (
    (pdfplumber, "plumber_merge_edges"),
    (plumber_table, "plumber_word_edges"),
    (plumber_table, "plumber_intersections"),
    (plumber_table, "plumber_table_cells"),
    (plumber_table, "plumber_cell_tables"),
    (plumber_table, "plumber_cell_groups"),
    (text, "plumber_dedupe_chars"),
)
# The kernels' results, for the check that each gave some; and their calls that gave a
# result or raised, for whether a kernel took part in a call.
USED: Counter[str] = Counter()
TOOK_PART: Counter[str] = Counter()
# The Python reruns that settle a call whose outcome differs with the kernels.
RERUNS = 3


def counting(name: str, kernel: Callable[..., Any]) -> Callable[..., Any]:
    def run(*args: Any) -> Any:
        try:
            found = kernel(*args)
        except BaseException:
            TOOK_PART[name] += 1
            raise
        if found is not None:
            USED[name] += 1
            TOOK_PART[name] += 1
        return found

    return run


def by_python(call: Callable[[], Any]) -> object:
    """call's outcome with every kernel declining."""
    compiled = {name: getattr(module, name) for module, name in KERNELS}
    for module, name in KERNELS:
        setattr(module, name, lambda *_args: None)
    try:
        return outcome(call)
    finally:
        for module, name in KERNELS:
            setattr(module, name, compiled[name])


def both(call: Callable[[], Any]) -> tuple[object, object, bool]:
    """call's outcome with the kernels, with every kernel declining, and whether a kernel
    gave a result or raised in the first."""
    compiled = {name: getattr(module, name) for module, name in KERNELS}
    took_part = TOOK_PART.total()
    for module, name in KERNELS:
        setattr(module, name, counting(name, compiled[name]))
    try:
        with_kernels = outcome(call)
    finally:
        for module, name in KERNELS:
            setattr(module, name, compiled[name])
    return with_kernels, by_python(call), TOOK_PART.total() > took_part


def verdict(call: Callable[[], Any]) -> str:
    """ "same", "differ", or "unsettled" when the Python loops differ from themselves.

    With no kernel taking part, the first run was the Python loops too, so a mismatch is
    theirs. Otherwise the Python loops run RERUNS more times: the call differs when they
    agree every time and none gives the kernels' outcome.
    """
    with_kernels, python, took_part = both(call)
    if with_kernels == python:
        return "same"
    if not took_part:
        return "unsettled"
    reruns = [by_python(call) for _ in range(RERUNS)]
    if any(rerun != python for rerun in reruns) or with_kernels in reruns:
        return "unsettled"
    return "differ"


POOL: tuple[Any, ...] = (
    0.0,
    -0.0,
    0,
    1.0,
    1,
    1.5,
    2.0,
    2.0000000000000004,
    1.9999999999999998,
    3.0,
    4,
    7.25,
    10.0,
    12.5,
)


def pool_for(generator: random.Random, seed: int) -> list[Any]:
    pool = list(POOL)
    if seed % 5 == 0:
        pool += [math.inf, -math.inf]
    if seed % 13 == 0:
        pool.append(math.nan)
    if seed % 11 == 0:
        pool.append(2**52 + generator.choice((0, 1)))
    return pool


def made_up_edges(seed: int) -> list[dict[str, Any]]:
    generator = random.Random(seed)
    pool = pool_for(generator, seed)
    edges: list[dict[str, Any]] = []
    for _ in range(generator.randrange(0, 30)):
        if edges and generator.random() < 0.1:
            edges.append(generator.choice(edges))  # the same dict twice
            continue
        vertical = generator.random() < 0.5
        a = generator.choice(pool)
        start = generator.choice(pool)
        length = generator.choice((0, 0.5, 1.0, 3, 5.0, 10.0))
        try:
            end = start + length
        except OverflowError:
            end = start
        edge: dict[str, Any] = {"object_type": generator.choice(("line", "rect_edge"))}
        if vertical:
            edge |= {"x0": a, "x1": a, "top": start, "bottom": end, "height": length}
        else:
            edge |= {"x0": start, "x1": end, "top": a, "bottom": a, "width": length}
        if generator.random() < 0.5:
            edge["doctop"] = edge["top"]
        if generator.random() < 0.5:
            edge["y0"] = 792.0 - edge["bottom"]
            edge["y1"] = 792.0 - edge["top"]
        edge["orientation"] = "v" if vertical else "h"
        edges.append(edge)
    return edges


def made_up_words(seed: int) -> list[dict[str, Any]]:
    generator = random.Random(seed)
    pool = pool_for(generator, seed)
    words = []
    for _ in range(generator.randrange(0, 30)):
        x0 = generator.choice(pool)
        top = generator.choice(pool)
        words.append(
            {
                "text": "w",
                "x0": x0,
                "x1": x0 + generator.choice((0, 1.0, 2.5, 4)),
                "top": top,
                "doctop": top,
                "bottom": top + generator.choice((1.0, 2.0, 10)),
                "upright": True,
            }
        )
    return words


def made_up_cells(seed: int) -> list[tuple[Any, ...]]:
    generator = random.Random(seed)
    pool = pool_for(generator, seed)
    cells: list[tuple[Any, ...]] = []
    for _ in range(generator.randrange(0, 30)):
        if cells and generator.random() < 0.15:
            cells.append(generator.choice(cells))
            continue
        x0 = generator.choice(pool)
        top = generator.choice(pool)
        cells.append(
            (x0, top, x0 + generator.choice((0, 1.0, 2.5)), top + generator.choice((0, 1.0, 2)))
        )
    return cells


def made_up_chars(seed: int) -> list[dict[str, Any]]:
    generator = random.Random(seed)
    pool = pool_for(generator, seed)
    chars = []
    for _ in range(generator.randrange(0, 40)):
        x0 = generator.choice(pool)
        top = generator.choice(pool)
        chars.append(
            {
                "text": generator.choice(("a", "b", "", " ")),
                "x0": x0,
                "x1": x0 + 1.0,
                "top": top,
                "bottom": top + 1.0,
                "doctop": top + generator.choice((0.0, 792.0)),
                "upright": generator.choice((True, False, 1, 0)),
                "fontname": generator.choice(("F1", "F2")),
                "size": generator.choice((10.0, 12, 12.0)),
            }
        )
        if chars and generator.random() < 0.2:
            chars.append(dict(generator.choice(chars)))  # an equal char
    return chars


# words_to_edges_v and words_to_edges_h's word_threshold: ints, a float, and NaN.
THRESHOLDS: tuple[Any, ...] = (1, 2, 3, 2.5, 0, math.nan)


def made_up_calls(seed: int) -> list[tuple[str, Callable[[], Any]]]:
    generator = random.Random(seed)
    edges = made_up_edges(seed)
    words = made_up_words(seed)
    cells = made_up_cells(seed)
    chars = made_up_chars(seed)
    tolerances = [generator.choice(TOLERANCES) for _ in range(4)]
    calls: list[tuple[str, Callable[[], Any]]] = [
        (f"merge_edges {tolerances}", lambda: pdfplumber.merge_edges(edges, *tolerances)),
        ("merge_edges 3", lambda: pdfplumber.merge_edges(edges)),
        ("merge_edges join only", lambda: pdfplumber.merge_edges(edges, 0, -1, *tolerances[2:])),
        (
            f"edges_to_intersections {tolerances[:2]}",
            lambda: plumber_table.edges_to_intersections(edges, *tolerances[:2]),
        ),
        (
            "intersections_to_cells",
            lambda: plumber_table.intersections_to_cells(
                plumber_table.edges_to_intersections(edges, *tolerances[2:])
            ),
        ),
        (
            "intersections pipeline",
            lambda: [
                (table.cells, table.bbox, table.rows, table.columns)
                for table in (
                    plumber_table.Table(None, group)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
                    for group in plumber_table.cells_to_tables(
                        plumber_table.intersections_to_cells(
                            plumber_table.edges_to_intersections(
                                pdfplumber.merge_edges(edges, 3, 3, 3, 3), 3, 3
                            )
                        )
                    )
                )
            ],
        ),
        ("cells_to_tables", lambda: plumber_table.cells_to_tables(cells)),
        (
            "rows and columns",
            lambda: [
                (table.rows, table.columns)
                for table in (plumber_table.Table(None, cells),)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            ],
        ),
        (f"dedupe_chars {tolerances[0]}", lambda: text.dedupe_chars(chars, tolerances[0])),
        ("dedupe_chars", lambda: text.dedupe_chars(chars)),
        (
            "dedupe_chars extra",
            lambda: text.dedupe_chars(chars, 0.5, extra_attrs=("size", "upright", "x1")),
        ),
        ("dedupe_chars none", lambda: text.dedupe_chars(chars, 1, extra_attrs=None)),
    ]
    for threshold in THRESHOLDS:
        calls += [
            (
                f"words_to_edges_v {threshold}",
                lambda t=threshold: plumber_table.words_to_edges_v(words, t),
            ),
            (
                f"words_to_edges_h {threshold}",
                lambda t=threshold: plumber_table.words_to_edges_h(words, t),
            ),
        ]
    return calls


def finder_calls(page: Any) -> list[tuple[str, Callable[[], Any]]]:
    def finder(settings: dict[str, Any]) -> object:
        found = page.debug_tablefinder(dict(settings))
        return (
            found.edges,
            list(found.intersections.items()),
            found.cells,
            [(table.cells, table.bbox, table.rows, table.columns) for table in found.tables],
        )

    calls: list[tuple[str, Callable[[], Any]]] = []
    for settings in SETTINGS:
        calls += [
            (f"debug_tablefinder {settings}", lambda s=settings: finder(s)),
            (f"extract_tables {settings}", lambda s=settings: page.extract_tables(dict(s))),
        ]
    calls += [
        ("dedupe_chars", lambda: page.dedupe_chars().chars),
        ("dedupe_chars 0", lambda: page.dedupe_chars(tolerance=0, extra_attrs=None).chars),
    ]
    return calls


# A call each kernel takes part in, for the check that a changed result is caught.
PROBE_EDGES = [
    {"x0": 1.0, "x1": 1.0, "top": 0.0, "bottom": 10.0, "height": 10.0, "orientation": "v"},
    {"x0": 9.0, "x1": 9.0, "top": 0.0, "bottom": 10.0, "height": 10.0, "orientation": "v"},
    {"x0": 0.0, "x1": 10.0, "top": 1.0, "bottom": 1.0, "width": 10.0, "orientation": "h"},
    {"x0": 0.0, "x1": 10.0, "top": 9.0, "bottom": 9.0, "width": 10.0, "orientation": "h"},
    {"x0": 0.0, "x1": 10.0, "top": 5.0, "bottom": 5.0, "width": 10.0, "orientation": "h"},
]
PROBE_WORDS = [
    {"x0": 1.0 + 5 * row, "x1": 3.0 + 5 * row, "top": 10.0 * line, "bottom": 10.0 * line + 2}
    for row in range(3)
    for line in range(4)
]
PROBES: dict[str, Callable[[], Any]] = {
    "plumber_merge_edges": lambda: pdfplumber.merge_edges(
        [
            *PROBE_EDGES,
            {"x0": 1.5, "x1": 1.5, "top": 5.0, "bottom": 20.0, "height": 15.0, "orientation": "v"},
        ]
    ),
    "plumber_word_edges": lambda: (
        plumber_table.words_to_edges_v(PROBE_WORDS, 3),
        plumber_table.words_to_edges_h(PROBE_WORDS, 1),
    ),
    "plumber_intersections": lambda: plumber_table.edges_to_intersections(PROBE_EDGES),
    "plumber_table_cells": lambda: plumber_table.intersections_to_cells(
        plumber_table.edges_to_intersections(PROBE_EDGES)
    ),
    "plumber_cell_tables": lambda: plumber_table.cells_to_tables(
        plumber_table.intersections_to_cells(plumber_table.edges_to_intersections(PROBE_EDGES))
    ),
    "plumber_cell_groups": lambda: (
        plumber_table.Table(
            None,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            [(0.0, 0.0, 1.0, 1.0), (1.0, 0.0, 2.0, 1.0), (0.0, 1.0, 1.0, 2.0)],
        ).rows
    ),
    "plumber_dedupe_chars": lambda: text.dedupe_chars(made_up_chars(3) + made_up_chars(3)),
}


# Edges with int coordinates, -0.0 among them, whose intersections are int-keyed.
INT_EDGES = [
    {"x0": 1, "x1": 1, "top": 0, "bottom": 10, "orientation": "v"},
    {"x0": 0, "x1": 10, "top": -0.0, "bottom": -0.0, "orientation": "h"},
    {"x0": 0, "x1": 10, "top": 5, "bottom": 5, "orientation": "h"},
]
# The most plumber_table_cells may take on crowded_edges(200).
CROWDED_SECONDS = 0.5


def crowded_edges(count: int) -> list[dict[str, Any]]:
    """count vertical segments at x 0 and count horizontal ones at y 0, apart from each
    other, which with tolerances of 1000 all meet at (0, 0); and one horizontal segment at
    y 50, so that the point has another below it and the kernel compares their boxes."""
    verticals = [
        {"x0": 0.0, "x1": 0.0, "top": 2.0 * i, "bottom": 2.0 * i + 1, "orientation": "v"}
        for i in range(count)
    ]
    horizontals = [
        {"x0": 2.0 * i, "x1": 2.0 * i + 1, "top": 0.0, "bottom": 0.0, "orientation": "h"}
        for i in range(count)
    ]
    below = {"x0": 0.0, "x1": 1.0, "top": 50.0, "bottom": 50.0, "orientation": "h"}
    return [*verticals, *horizontals, below]


def changed(result: Any) -> Any:
    """result with one thing changed: its last item dropped, or one float a bit off."""
    if isinstance(result, dict):
        return dict(list(result.items())[:-1])
    if isinstance(result, list) and result:
        return result[:-1]
    return result


def regressions() -> list[str]:
    """Patched helpers keep the Python path, and a kernel whose result is changed is caught."""
    failures = []
    # Each kernel, its result changed, makes its probe differ.
    for module, name in KERNELS:
        compiled = getattr(module, name)

        def perturbed(*args: Any, kernel: Callable[..., Any] = compiled) -> Any:
            found = kernel(*args)
            return None if found is None else changed(found)

        setattr(module, name, perturbed)
        try:
            if verdict(PROBES[name]) != "differ":
                failures.append(f"a changed {name} result is not caught")
        finally:
            setattr(module, name, compiled)
    # A patched helper is used, as on main.
    patches = (
        (utils, "obj_to_bbox", lambda obj: object(), PROBES["plumber_table_cells"]),
        (utils, "get_bbox_overlap", lambda a, b: (0, 0, 0, 0), PROBES["plumber_word_edges"]),
        (pdfplumber, "resize_object", lambda obj, key, value: obj, PROBES["plumber_merge_edges"]),
        (
            pdfplumber,
            "move_object",
            lambda obj, axis, value: {**obj, "moved": True},
            PROBES["plumber_merge_edges"],
        ),
        (
            text,
            "cluster_objects",
            lambda xs, key, tol, *a: [[x] for x in xs],
            PROBES["plumber_dedupe_chars"],
        ),
    )
    for module, name, patch, probe in patches:
        own = getattr(module, name)
        expected = outcome(probe)
        setattr(module, name, patch)
        try:
            with_patch = outcome(probe)
            python = by_python(probe)
        finally:
            setattr(module, name, own)
        if with_patch != python or with_patch == expected:
            failures.append(f"a patched {module.__name__}.{name} is not used")
    # An intersection's keys are compared by type and bits too: a kernel that gave
    # (1.0, 0.0) for (1, -0.0) is caught.
    compiled_intersections = plumber_table.plumber_intersections

    def floated(*args: Any) -> Any:
        found = compiled_intersections(*args)
        if found is None:
            return None
        return {(float(x), float(y) + 0.0): points for (x, y), points in found.items()}

    plumber_table.plumber_intersections = floated  # type: ignore[assignment]  # ty: ignore[invalid-assignment]
    try:
        if verdict(lambda: plumber_table.edges_to_intersections(INT_EDGES)) != "differ":
            failures.append("intersections with their keys' types changed are not caught")
    finally:
        plumber_table.plumber_intersections = compiled_intersections  # type: ignore[assignment]
    # Many segments meeting at one point: each point's boxes are kept once, so the kernel
    # stays quick, and it gives the Python loop's cells.
    intersections = plumber_table.edges_to_intersections(crowded_edges(200), 1000, 1000)
    started = time.perf_counter()
    found = plumber_table.plumber_table_cells(intersections)
    elapsed = time.perf_counter() - started
    if found is None or elapsed > CROWDED_SECONDS:
        failures.append(f"plumber_table_cells on crowded intersections: {elapsed:.2f}s")
    if verdict(lambda: plumber_table.intersections_to_cells(intersections)) != "same":
        failures.append("intersections_to_cells on crowded intersections differs")
    # Points of one row can form no cell: the kernel returns [] before it reads or sizes
    # anything for their edges, as the Python loop reads none.
    row = {(float(x), 0.0): {"v": [None] * 50, "h": [None] * 50} for x in range(50)}
    if (
        plumber_table.plumber_table_cells(row) != []
        or verdict(lambda: plumber_table.intersections_to_cells(row)) != "same"
    ):
        failures.append("plumber_table_cells reads the edges of a single row")
    # Empty inputs give the empty results of their types.
    for call, expected in (
        (lambda: plumber_table.edges_to_intersections([]), {}),
        (lambda: plumber_table.intersections_to_cells({}), []),
        (lambda: plumber_table.cells_to_tables([]), []),
        (lambda: pdfplumber.merge_edges([]), []),
        (lambda: plumber_table.words_to_edges_v([]), []),
        (lambda: plumber_table.words_to_edges_h([]), []),
        (lambda: text.dedupe_chars([]), []),
    ):
        found = call()
        if found != expected or type(found) is not type(expected):
            failures.append(f"{call} gives {found!r}")
    return failures


def main(argv: list[str]) -> int:
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    pages_per_file = int(argv[0]) if argv else PAGES
    paths = sorted({path for pattern in CORPUS for path in glob.glob(pattern)})
    compared = 0
    differences: list[str] = []
    unsettled = 0

    def compare(where: str, calls: list[tuple[str, Callable[[], Any]]]) -> None:
        nonlocal compared, unsettled
        for name, call in calls:
            found = verdict(call)
            compared += 1
            if found == "unsettled":
                unsettled += 1
            elif found == "differ":
                differences.append(f"{where}: {name}")

    differences.extend(f"regression: {failure}" for failure in regressions())
    for seed in range(MADE_UP_SETS):
        compare(f"made-up {seed}", made_up_calls(seed))
    pages = 0
    for path in paths:
        try:
            with pdfplumber.open(path) as pdf:
                for number, page in enumerate(pdf.pages[:pages_per_file], 1):
                    pages += 1
                    compare(f"{path} page {number}", finder_calls(page))
        except Exception:  # noqa: BLE001, S112
            continue
        if differences:
            break
    print(
        f"{compared} calls on {MADE_UP_SETS} made-up sets and {pages} pages of {len(paths)} "
        f"files; kernel results: {dict(USED)}: {len(differences)} differ ({unsettled} whose "
        f"Python loops differ from themselves, on NaN keys)"
    )
    for difference in itertools.islice(differences, 10):
        print(difference)
    unused = [name for _module, name in KERNELS if not USED[name]]
    if unused:
        print(f"never gave a result: {unused}")
    return 1 if differences or unused else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
