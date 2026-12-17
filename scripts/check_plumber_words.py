# SPDX-License-Identifier: AGPL-3.0-only

"""Check that pdfplumber's compiled word, text, cluster and cell kernels give exactly what
the Python loops beside them give.

core_pdf_compat.pdfplumber runs WordExtractor's chars-to-lines-to-words loops, extract_text's
lines and to_textmap's text in core-pdf-cythonized's plumber_words, cluster_objects with an
itemgetter key in plumber_clusters, and Table.extract's selection of each cell's chars in
plumber_cell_chars. Each kernel returns None where it does not apply, and the Python loop
runs. This makes every call twice, the second time with the kernels declining everything,
and compares the results: dicts with their keys in order, every value with its type, floats
by their bits, and an exception by its type and message. The calls:

extract_words (and with return_chars), extract_wordmap, extract_text, extract_text with
layout, chars_to_text, cluster_objects and dedupe_chars, under OPTIONS: unusual tolerances
(0, -0.0, negative, ints, 2**53 and past it, huge, infinite, NaN, True), every valid pair of
line and char directions, upright and rotated, blank chars kept, punctuation split,
ligatures kept, text flow, extra_attrs, render directions, and layout densities, shifts,
widths and boxes, some of them ints;

on the chars of the first PAGES pages of the upstream test PDFs, and on made-up chars:
coordinates from a small pool, so that ties abound, with 0.0 and -0.0, infinities and
values a last bit apart, upright True, False, 1 and 0 mixed, and texts empty, blank, a
newline, a ligature or punctuation; and some with NaN coordinates;

and extract_tables, by lines and by text, with layout and with other tolerances, on the
same pages.

pdfplumber's own clustering is not deterministic on NaN keys: make_cluster_dict puts the
keys in a set, and a NaN hashes by its identity, so their order is where they sit in memory.
So a call differs only when a kernel took part in it (gave a result or raised) and the
Python loops, run again, give one outcome every time and not the kernels'; the calls whose
Python loops differ from themselves are counted apart.

It fails on the first file with a call that differs, and if any kernel never gave a result.

uv run --all-packages python scripts/check_plumber_words.py [pages per file]
"""

from __future__ import annotations

import glob
import itertools
import logging
import math
import random
import struct
import sys
import types
import warnings
from collections import Counter
from collections.abc import Callable
from typing import Any

from core_pdf_compat import pdfplumber
from core_pdf_compat.pdfplumber import table as plumber_table
from core_pdf_compat.pdfplumber.utils import clustering, text

CORPUS = ("tests/upstream/pdfplumber/tests/pdfs/*.pdf", "tests/upstream/pdfminer.six/samples/*.pdf")
PAGES = 2
MADE_UP_SETS = 400
# The regression cases open these by name: glob's order follows the file system, and the corpus
# holds an empty, a password-protected and a pageless file.
REGRESSION_PDF = "tests/upstream/pdfplumber/tests/pdfs/150109DSP-Milw-505-90D.pdf"
OTHER_REGRESSION_PDF = "tests/upstream/pdfplumber/tests/pdfs/2023-06-20-PV.pdf"

DIRECTIONS = ("ttb", "btt", "ltr", "rtl")
DIRECTION_PAIRS = [
    (line, char) for line in DIRECTIONS for char in DIRECTIONS if set(line) != set(char)
]
TOLERANCES = (
    3,
    0,
    0.0,
    -0.0,
    1,
    1.5,
    -1,
    -2.5,
    2**53,
    2**53 + 1,
    1e300,
    math.inf,
    -math.inf,
    math.nan,
    True,
)

OPTIONS: list[dict[str, Any]] = [
    {},
    *(
        {"x_tolerance": x, "y_tolerance": y}
        for x, y in zip(TOLERANCES, reversed(TOLERANCES), strict=True)
    ),
    *({"x_tolerance": t, "y_tolerance": t} for t in TOLERANCES),
    *(
        {
            "line_dir": line,
            "char_dir": char,
            "line_dir_rotated": rotated_line,
            "char_dir_rotated": rotated_char,
        }
        for (line, char), (rotated_line, rotated_char) in zip(
            DIRECTION_PAIRS, DIRECTION_PAIRS[3:] + DIRECTION_PAIRS[:3], strict=True
        )
    ),
    {"line_dir": "btt", "char_dir": "rtl"},
    {"keep_blank_chars": True},
    {"keep_blank_chars": True, "split_at_punctuation": True},
    {"split_at_punctuation": "-.,"},
    {"split_at_punctuation": ""},
    {"expand_ligatures": False},
    {"use_text_flow": True},
    {"extra_attrs": ["fontname", "size"]},
    {"extra_attrs": []},
    {"x_tolerance_ratio": 0.2},
    {"line_dir_render": "btt", "char_dir_render": "rtl"},
    {"line_dir_render": "ttb", "char_dir_render": "ltr", "x_tolerance": 0},
    {"layout": True},
    {"layout": True, "x_density": 1, "y_density": 2.5, "x_shift": 3, "y_shift": -1.5},
    {"layout": True, "x_density": 5, "y_density": 10, "x_tolerance": 1, "y_tolerance": 0},
    {"layout": True, "layout_width_chars": 40, "layout_height_chars": 7},
    {"layout": True, "layout_width_chars": 3, "layout_height_chars": 1},
    {"layout": True, "layout_bbox": (0, 0, 612, 792), "layout_width": 612, "layout_height": 792},
    {"layout": True, "layout_bbox": (10.5, -3.25, 100.0, 50.0), "layout_width": 50.5},
    {"layout": True, "line_dir": "ltr", "char_dir": "ttb"},
    {"layout": True, "line_dir": "btt", "char_dir": "rtl", "y_tolerance": 1.5},
    {"layout": True, "expand_ligatures": False, "keep_blank_chars": True},
    {"layout": 1, "x_density": 0},
    {"layout": True, "x_density": math.inf},
    {"layout": True, "y_density": 0.5, "x_density": 0.25},
    {"layout": True, "layout_width": 100, "layout_width_chars": 10},
]
# The options the pages are read with: the made-up chars, which are few, get all of them.
PAGE_OPTIONS = [
    OPTIONS[0],
    {"x_tolerance": 0, "y_tolerance": 0},
    {"x_tolerance": 1.5, "y_tolerance": 2**53},
    {"x_tolerance": -1, "y_tolerance": math.inf},
    {"line_dir": "btt", "char_dir": "rtl"},
    {"line_dir": "ltr", "char_dir": "ttb", "line_dir_rotated": "btt", "char_dir_rotated": "rtl"},
    {"keep_blank_chars": True, "split_at_punctuation": True},
    {"expand_ligatures": False},
    {"line_dir_render": "btt", "char_dir_render": "rtl"},
    {"layout": True},
    {"layout": True, "x_density": 5, "y_density": 10, "x_shift": 3, "y_shift": -1.5},
    {
        "layout": True,
        "layout_width_chars": 40,
        "layout_height_chars": 7,
        "line_dir": "btt",
        "char_dir": "rtl",
    },
]
CLUSTERS = [
    ("x0", 0, False),
    ("x0", 1.5, False),
    ("top", 3, True),
    ("top", -1, False),
    ("doctop", 0.5, True),
    ("bottom", math.inf, False),
    ("x1", math.nan, False),
    ("x0", 2**53 + 1, False),
]
TABLE_SETTINGS: list[dict[str, Any]] = [
    {},
    {"vertical_strategy": "text", "horizontal_strategy": "text"},
    {"text_layout": True},
    {"text_x_tolerance": 0, "text_y_tolerance": 1.5},
    {"text_keep_blank_chars": True, "text_line_dir_render": "btt"},
]


def exact(value: object) -> object:
    # Floats packed, so NaNs whose payloads differ, and 0.0 and -0.0, compare unequal.
    if type(value) is float:
        return struct.pack(">d", value)
    if type(value) is dict:
        return ("dict", tuple((key, exact(item)) for key, item in value.items()))
    if isinstance(value, (tuple, list)):
        return (type(value).__name__, tuple(exact(item) for item in value))
    return (type(value).__name__, repr(value))


def outcome(call: Callable[[], Any]) -> object:
    try:
        return exact(call())
    except Exception as error:  # noqa: BLE001
        return ("raised", type(error).__name__, str(error))


KERNELS = (
    (text, "plumber_words"),
    (clustering, "plumber_clusters"),
    (plumber_table, "plumber_cell_chars"),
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

    With no kernel taking part (giving a result or raising), the first run was the Python
    loops too, so a mismatch is theirs. Otherwise the Python loops run RERUNS more times: the
    call differs when they agree every time and none gives the kernels' outcome.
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


class Flipping(dict[str, Any]):
    """A row whose x0 is first one value, then the other: main read each key twice."""

    def __init__(self, name: str, values: tuple[int, int]) -> None:
        super().__init__(name=name)
        self.x0s = values
        self.reads = 0

    def __getitem__(self, key: str) -> Any:
        if key != "x0":
            return super().__getitem__(key)
        self.reads += 1
        return self.x0s[min(self.reads, 2) - 1]


def infinite_char(
    x0: float, x1: float, top: float, bottom: float, height: float, upright: bool
) -> dict[str, Any]:
    return {
        "text": "a",
        "x0": x0,
        "x1": x1,
        "top": top,
        "bottom": bottom,
        "doctop": 0.0,
        "height": height,
        "width": 5.0,
        "upright": upright,
        "fontname": "F1",
        "size": 10.0,
    }


def infinite_keys() -> list[str]:
    """Chars whose infinite coordinates make a NaN key: the kernel must decline the btt
    char key -(top + height) for top -inf and height inf, below and above the length where
    the sorts change from insertion to qsort; in every direction, its result must be the
    Python loops'. A cell's midpoint (x0 + x1) / 2 of -inf and inf is NaN, which fails every
    comparison in the kernel as in numpy."""
    failures = []
    for (line, char), (rotated_line, rotated_char) in itertools.product(DIRECTION_PAIRS, repeat=2):
        options: dict[str, Any] = {
            "line_dir": line,
            "char_dir": char,
            "line_dir_rotated": rotated_line,
            "char_dir_rotated": rotated_char,
        }
        for upright, count in itertools.product((True, False), (5, 30)):
            chars = [
                infinite_char(5.0 * index, 5.0 * index + 5.0, 0.0, 10.0, 10.0, upright)
                for index in range(count)
            ]
            chars[count // 2] = infinite_char(
                -math.inf, math.inf, -math.inf, 10.0, math.inf, upright
            )
            btt = (char if upright else rotated_char) == "btt"
            found = text.WordExtractor(**options).compiled(chars, 0)
            if btt and found is not None:
                failures.append(f"plumber_words orders a NaN btt key: {options} {upright} {count}")
            for name, call in (
                ("extract_words", lambda o=options, c=chars: text.extract_words(c, **o)),
                ("extract_text", lambda o=options, c=chars: text.extract_text(c, **o)),
                ("chars_to_text", lambda o=options, c=chars: text.chars_to_text(c, **o)),
                (
                    "chars_to_text layout",
                    lambda o=options, c=chars: text.chars_to_text(c, layout=True, **o),
                ),
            ):
                if verdict(call) != "same":
                    failures.append(f"{name} on infinite chars: {options} {upright} {count}")
    cells = [(0.0, 0.0, 50.0, 50.0), (50.0, 0.0, 100.0, 50.0), (0.0, 50.0, 50.0, 100.0)]
    page = types.SimpleNamespace(
        chars=[
            infinite_char(-math.inf, math.inf, 10.0, 20.0, 10.0, True),
            infinite_char(10.0, 20.0, -math.inf, math.inf, math.inf, True),
            infinite_char(10.0, 20.0, 10.0, 20.0, 10.0, True),
            infinite_char(60.0, math.inf, 10.0, 20.0, 10.0, True),
            infinite_char(-math.inf, 20.0, 60.0, 70.0, 10.0, True),
        ]
    )
    table = plumber_table.Table(page, cells)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    selected = plumber_table.plumber_cell_chars(
        page.chars, [(row.bbox, row.cells) for row in table.rows]
    )
    if selected is None or verdict(table.extract) != "same":
        failures.append("Table.extract on infinite midpoints")
    return failures


def regressions() -> list[str]:
    """Cases from review of the kernels, each against what pdfplumber 0.11.11 and main do."""
    failures = []
    with pdfplumber.open(REGRESSION_PDF) as pdf:
        page = pdf.pages[0]
        # A subclass's get_textmap gives extract_text's text.
        original = type(page)

        class Overridden(original):  # type: ignore[misc, valid-type]
            def get_textmap(self, **_kwargs: Any) -> Any:
                return text.TextMap([("x", None)], "ttb", "ltr")

        page.__class__ = Overridden
        if page.extract_text() != "x":
            failures.append("extract_text bypasses an overridden get_textmap")
        page.__class__ = original
        # So does one set on the instance, and a patch of Page's own.
        page.get_textmap = lambda **_kwargs: text.TextMap([("y", None)], "ttb", "ltr")
        if page.extract_text() != "y":
            failures.append("extract_text bypasses a get_textmap set on the page")
        del page.get_textmap
        # And another page's own get_textmap set on this one gives that page's text.
        with pdfplumber.open(OTHER_REGRESSION_PDF) as other_pdf:
            other = other_pdf.pages[0]
            page.get_textmap = other.get_textmap
            if page.extract_text() != other.extract_text():
                failures.append("extract_text bypasses another page's get_textmap set on the page")
            del page.get_textmap
        own = pdfplumber.Page.get_textmap
        pdfplumber.Page.get_textmap = lambda self, **_kwargs: text.TextMap(  # type: ignore[method-assign]  # noqa: ARG005
            [("z", None)], "ttb", "ltr"
        )
        try:
            if page.extract_text() != "z":
                failures.append("extract_text bypasses a patched Page.get_textmap")
        finally:
            pdfplumber.Page.get_textmap = own  # type: ignore[method-assign]
        # A table of cells without chars reads no text options.
        empty = plumber_table.Table(page, [(-100.0, -100.0, -90.0, -90.0)])
        if outcome(lambda: empty.extract(line_dir=[])) != exact([[""]]):
            failures.append("extract of empty cells reads the text options")

    # Rows whose __getitem__ changes are clustered from both reads, as main did: x0 is 0 then
    # 1 for a and 1 then 0 for b, which clusters b first.
    def flipping() -> object:
        rows = [Flipping("a", (0, 1)), Flipping("b", (1, 0))]
        return [
            [row["name"] for row in group] for group in clustering.cluster_objects(rows, "x0", 0)
        ]

    if outcome(flipping) != exact([["b"], ["a"]]) or verdict(flipping) != "same":
        failures.append("cluster_objects reads a dict subclass's keys once")
    failures += infinite_keys()
    # The text modes give "" for no chars, the word modes [].
    layout = (False, 0, 0, (0.0, 0.0, 0.0, 0.0), 0, 0, 7.25, 13, 3, "ttb", "ltr", {})
    for mode, expected in ((0, []), (1, []), (2, []), (3, ""), (4, "")):
        found = text.plumber_words(
            [], 3, 3, False, "", {}, "ttb", "ltr", "ltr", "ttb", mode, "ttb", layout
        )
        if found != expected or type(found) is not type(expected):
            failures.append(f"plumber_words mode {mode} gives {found!r} for no chars")
    # A kernel that raises where Python does not is a difference, though USED never saw it.
    compiled = text.plumber_words

    def raising(*_args: Any) -> Any:
        raise RuntimeError

    text.plumber_words = raising  # type: ignore[assignment]  # ty: ignore[invalid-assignment]
    try:
        if verdict(lambda: text.extract_words(made_up(3)[:5])) != "differ":
            failures.append("a kernel that raises is not a difference")
    finally:
        text.plumber_words = compiled  # type: ignore[assignment]
    return failures


def char_calls(
    chars: list[dict[str, Any]], options_list: list[dict[str, Any]]
) -> list[tuple[str, Callable[[], Any]]]:
    calls: list[tuple[str, Callable[[], Any]]] = []
    for options in options_list:
        extractor_options = {k: v for k, v in options.items() if k in text.WORD_EXTRACTOR_KWARGS}
        calls += [
            (
                f"extract_words {options}",
                lambda o=extractor_options: text.extract_words(chars, **o),
            ),
            (
                f"extract_words return_chars {options}",
                lambda o=extractor_options: text.extract_words(chars, True, **o),
            ),
            (
                f"extract_wordmap {options}",
                lambda o=extractor_options: text.WordExtractor(**o).extract_wordmap(chars).tuples,
            ),
            (f"extract_text {options}", lambda o=options: text.extract_text(chars, **o)),
            (f"chars_to_text {options}", lambda o=options: text.chars_to_text(chars, **o)),
        ]
    for key, tolerance, preserve in CLUSTERS:
        calls.append(
            (
                f"cluster_objects {key} {tolerance} {preserve}",
                lambda k=key, t=tolerance, p=preserve: clustering.cluster_objects(chars, k, t, p),
            )
        )
    calls.append(("dedupe_chars", lambda: text.dedupe_chars(chars)))
    calls.append(
        ("dedupe_chars 0", lambda: text.dedupe_chars(chars, tolerance=0, extra_attrs=None))
    )
    return calls


POOL = (
    0.0,
    -0.0,
    1.0,
    1.5,
    2.0,
    2.0000000000000004,
    1.9999999999999998,
    3.0,
    7.25,
    10.0,
    12.5,
    100.0,
)
TEXTS = ("a", "b", "c", " ", "", "\n", "\t", "ﬁ", "-", ".", "xy")


def made_up(seed: int) -> list[dict[str, Any]]:
    generator = random.Random(seed)
    pool = list(POOL)
    if seed % 5 == 0:
        pool += [math.inf, -math.inf]
    if seed % 17 == 0:
        pool.append(math.nan)
    chars = []
    for _ in range(generator.randrange(0, 40)):
        x0 = generator.choice(pool)
        top = generator.choice(pool)
        width = generator.choice((0.0, 1.0, 1.5, 2.5, 5.0))
        height = generator.choice((1.0, 2.0, 10.0))
        upright = generator.choice((True, True, True, False, 1, 0))
        chars.append(
            {
                "text": generator.choice(TEXTS),
                "x0": x0,
                "x1": x0 + width,
                "top": top,
                "bottom": top + height,
                "doctop": top + generator.choice((0.0, 792.0)),
                "height": height,
                "width": width,
                "upright": upright,
                "fontname": generator.choice(("F1", "F2")),
                "size": generator.choice((10.0, 12.0)),
            }
        )
    return chars


def table_calls(page: Any) -> list[tuple[str, Callable[[], Any]]]:
    return [
        (f"extract_tables {settings}", lambda s=settings: page.extract_tables(s))
        for settings in TABLE_SETTINGS
    ]


def main(argv: list[str]) -> int:
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    pages_per_file = int(argv[0]) if argv else PAGES
    paths = sorted({path for pattern in CORPUS for path in glob.glob(pattern)})
    compared = 0
    differences: list[str] = []
    # Calls whose Python loops differ from themselves. make_cluster_dict puts the keys in a
    # set, and since Python 3.10 a NaN hashes by its identity, so pdfplumber orders NaN keys
    # by where they sit in memory: on the made-up NaN chars, two runs of the same call can
    # differ. A call differs only if its Python loops give one outcome twice over.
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
        compare(f"made-up chars {seed}", char_calls(made_up(seed), OPTIONS))
    pages = 0
    for path in paths:
        try:
            with pdfplumber.open(path) as pdf:
                for number, page in enumerate(pdf.pages[:pages_per_file], 1):
                    chars = page.chars
                    pages += 1
                    compare(
                        f"{path} page {number}", char_calls(chars, PAGE_OPTIONS) + table_calls(page)
                    )
        except Exception:  # noqa: BLE001, S112
            continue
        if differences:
            break
    print(
        f"{compared} calls on {MADE_UP_SETS} made-up char lists and {pages} pages of "
        f"{len(paths)} files; kernel results: {dict(USED)}: {len(differences)} differ "
        f"({unsettled} whose Python loops differ from themselves, on NaN keys)"
    )
    for difference in itertools.islice(differences, 10):
        print(difference)
    unused = [name for _module, name in KERNELS if not USED[name]]
    if unused:
        print(f"never gave a result: {unused}")
    return 1 if differences or unused else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
