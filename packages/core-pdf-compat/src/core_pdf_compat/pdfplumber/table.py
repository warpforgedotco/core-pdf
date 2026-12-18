# The table finder is ported from pdfplumber, Copyright (c) 2015, Jeremy Singer-Vine,
# under the MIT License.
from __future__ import annotations

import itertools
from bisect import bisect_left, bisect_right
from collections import deque
from collections.abc import Iterable, Mapping
from heapq import heappop, heappush
from operator import itemgetter
from typing import Any

lazy import numpy

lazy from core_pdf_cythonized._chars import plumber_cell_chars
lazy from core_pdf_cythonized._plumber_tables import (
    plumber_cell_groups,
    plumber_cell_tables,
    plumber_intersections,
    plumber_table_cells,
    plumber_word_edges,
)

from . import BBox, ObjectDict, Page, merge_edges, obj_to_bbox, utils

DEFAULT_SNAP_TOLERANCE = 3
DEFAULT_JOIN_TOLERANCE = 3
DEFAULT_MIN_WORDS_VERTICAL = 3
DEFAULT_MIN_WORDS_HORIZONTAL = 1


def join_edge_group(
    edges: Iterable[ObjectDict], orientation: str, tolerance: float = DEFAULT_JOIN_TOLERANCE
) -> list[ObjectDict]:
    """
    Given a list of edges along the same infinite line, join those that
    are within `tolerance` pixels of one another.
    """
    if orientation == "h":
        min_prop, max_prop = "x0", "x1"
    elif orientation == "v":
        min_prop, max_prop = "top", "bottom"
    else:
        raise ValueError("Orientation must be 'v' or 'h'")

    sorted_edges = sorted(edges, key=itemgetter(min_prop))
    joined: list[ObjectDict] = [sorted_edges[0]]
    for e in sorted_edges[1:]:
        last = joined[-1]
        if e[min_prop] <= (last[max_prop] + tolerance):
            if e[max_prop] > last[max_prop]:
                # Extend current edge to new extremity
                joined[-1] = utils.resize_object(last, max_prop, e[max_prop])
        else:
            # Edge is separate from previous edges
            joined.append(e)

    return joined


# The helpers words_to_edges_h and words_to_edges_v call, as defined.
_WORD_HELPERS = tuple(
    (name, getattr(utils, name))
    for name in (
        "cluster_objects",
        "objects_to_bbox",
        "objects_to_rect",
        "bbox_to_rect",
        "get_bbox_overlap",
        "obj_to_bbox",
        "merge_bboxes",
    )
)


def _word_helpers_defined() -> bool:
    """Whether utils' helpers are those defined, so that plumber_word_edges, which finds the
    edges as words_to_edges_h and words_to_edges_v do with them, applies. It declines (None)
    words that are not dicts, coordinates and thresholds that are not floats other than NaN
    or ints within 2**52, and NaN centers."""
    return all(getattr(utils, name) is helper for name, helper in _WORD_HELPERS)


def words_to_edges_h(
    words: list[ObjectDict], word_threshold: int = DEFAULT_MIN_WORDS_HORIZONTAL
) -> list[ObjectDict]:
    """
    Find (imaginary) horizontal lines that connect the tops
    of at least `word_threshold` words.
    """
    if type(words) is list and _word_helpers_defined():
        found = plumber_word_edges(words, word_threshold, False)
        if found is not None:
            return found
    by_top = utils.cluster_objects(words, itemgetter("top"), 1)
    large_clusters = filter(lambda x: len(x) >= word_threshold, by_top)
    rects = list(map(utils.objects_to_rect, large_clusters))
    if len(rects) == 0:
        return []
    min_x0 = min(map(itemgetter("x0"), rects))
    max_x1 = max(map(itemgetter("x1"), rects))

    edges = []
    for r in rects:
        edges += [
            # Top of text
            {
                "x0": min_x0,
                "x1": max_x1,
                "top": r["top"],
                "bottom": r["top"],
                "width": max_x1 - min_x0,
                "orientation": "h",
            },
            # For each detected row, we also add the 'bottom' line.  This will
            # generate extra edges, (some will be redundant with the next row
            # 'top' line), but this catches the last row of every table.
            {
                "x0": min_x0,
                "x1": max_x1,
                "top": r["bottom"],
                "bottom": r["bottom"],
                "width": max_x1 - min_x0,
                "orientation": "h",
            },
        ]

    return edges


def words_to_edges_v(
    words: list[ObjectDict], word_threshold: int = DEFAULT_MIN_WORDS_VERTICAL
) -> list[ObjectDict]:
    """
    Find (imaginary) vertical lines that connect the left, right, or
    center of at least `word_threshold` words.
    """
    if type(words) is list and _word_helpers_defined():
        found = plumber_word_edges(words, word_threshold, True)
        if found is not None:
            return found
    # Find words that share the same left, right, or centerpoints
    by_x0 = utils.cluster_objects(words, itemgetter("x0"), 1)
    by_x1 = utils.cluster_objects(words, itemgetter("x1"), 1)

    def get_center(word: ObjectDict) -> float:
        return float(word["x0"] + word["x1"]) / 2

    by_center = utils.cluster_objects(words, get_center, 1)
    clusters = by_x0 + by_x1 + by_center

    # Find the points that align with the most words
    sorted_clusters = sorted(clusters, key=lambda x: -len(x))
    large_clusters = filter(lambda x: len(x) >= word_threshold, sorted_clusters)

    # For each of those points, find the bboxes fitting all matching words
    bboxes = list(map(utils.objects_to_bbox, large_clusters))

    # Iterate through those bboxes, condensing overlapping bboxes
    condensed_bboxes: list[Any] = []
    for bbox in bboxes:
        overlap = any(utils.get_bbox_overlap(bbox, c) for c in condensed_bboxes)
        if not overlap:
            condensed_bboxes.append(bbox)

    if len(condensed_bboxes) == 0:
        return []

    condensed_rects = map(utils.bbox_to_rect, condensed_bboxes)
    sorted_rects = sorted(condensed_rects, key=itemgetter("x0"))

    max_x1 = max(map(itemgetter("x1"), sorted_rects))
    min_top = min(map(itemgetter("top"), sorted_rects))
    max_bottom = max(map(itemgetter("bottom"), sorted_rects))

    return [
        {
            "x0": b["x0"],
            "x1": b["x0"],
            "top": min_top,
            "bottom": max_bottom,
            "height": max_bottom - min_top,
            "orientation": "v",
        }
        for b in sorted_rects
    ] + [
        {
            "x0": max_x1,
            "x1": max_x1,
            "top": min_top,
            "bottom": max_bottom,
            "height": max_bottom - min_top,
            "orientation": "v",
        }
    ]


def _in_order(bounds: list[float]) -> bool:
    """Whether bisection can search `bounds`: Python numbers, none less than the one before."""
    return all(isinstance(bound, (int, float)) for bound in bounds) and all(
        lower <= upper for lower, upper in itertools.pairwise(bounds)
    )


def edges_to_intersections(
    edges: list[ObjectDict], x_tolerance: float = 1, y_tolerance: float = 1
) -> dict[tuple[float, float], dict[str, list[Any]]]:
    """
    Given a list of edges, return the points at which they intersect
    within `tolerance` pixels.
    """
    # The kernel finds them as below; it declines (None) edges that are not dicts, and
    # coordinates or tolerances that are not floats other than NaN or ints within 2**52.
    if type(edges) is list:
        found = plumber_intersections(edges, x_tolerance, y_tolerance)
        if found is not None:
            return found
    intersections: dict[tuple[float, float], dict[str, list[Any]]] = {}
    v_edges, h_edges = [list(filter(lambda x: x["orientation"] == o, edges)) for o in ("v", "h")]
    if not v_edges:
        return intersections
    v_edges.sort(key=itemgetter("x0", "top"))
    h_edges.sort(key=itemgetter("top", "x0"))

    # With h_edges sorted by top, the two y comparisons below hold for one run of them, found by
    # bisection. Every edge of the run still gets the full test, in the same order, so the
    # bisection only has to never leave out an edge that would pass. It is used when both
    # bounds are in order, which a NaN, or infinite edges with an infinite tolerance, can break,
    # and are Python numbers; otherwise every edge is tested.
    max_tops = [h["top"] + y_tolerance for h in h_edges]
    min_bottoms: list[float] = []
    bisectable = _in_order(max_tops)
    if bisectable:
        min_bottoms = [h["top"] - y_tolerance for h in h_edges]
        bisectable = _in_order(min_bottoms)

    for v in v_edges:
        nearby = h_edges
        if bisectable:
            start = bisect_left(max_tops, v["top"])
            # v["bottom"] is read only if some edge passes the first comparison.
            if start == len(h_edges) or not (v["top"] <= max_tops[start]):
                continue
            nearby = h_edges[start : bisect_right(min_bottoms, v["bottom"], lo=start)]
        for h in nearby:
            if (
                (v["top"] <= (h["top"] + y_tolerance))
                and (v["bottom"] >= (h["top"] - y_tolerance))
                and (v["x0"] >= (h["x0"] - x_tolerance))
                and (v["x0"] <= (h["x1"] + x_tolerance))
            ):
                vertex = (v["x0"], h["top"])
                if vertex not in intersections:
                    intersections[vertex] = {"v": [], "h": []}
                intersections[vertex]["v"].append(v)
                intersections[vertex]["h"].append(h)
    return intersections


class _EdgeBoxes(dict[tuple[float, float], set[BBox]]):
    """
    The bboxes of the edges of one orientation at each intersection, built
    the first time a point is looked up.
    """

    def __init__(
        self, intersections: dict[tuple[float, float], dict[str, list[Any]]], orientation: str
    ):
        super().__init__()
        self.intersections = intersections
        self.orientation = orientation

    def __missing__(self, point: tuple[float, float]) -> set[BBox]:
        boxes = set(map(utils.obj_to_bbox, self.intersections[point][self.orientation]))
        self[point] = boxes
        return boxes


def intersections_to_cells(
    intersections: dict[tuple[float, float], dict[str, list[Any]]],
) -> list[BBox]:
    """
    Given a list of points (`intersections`), return all rectangular "cells"
    that those points describe.

    `intersections` should be a dictionary with (x0, top) tuples as keys,
    and a list of edge objects as values. The edge objects should correspond
    to the edges that touch the intersection.
    """

    # The kernel finds the cells as below, comparing the edges' bboxes as obj_to_bbox makes
    # them, so only while utils' is the one defined; it declines (None) intersections not as
    # edges_to_intersections makes them, and coordinates that are not floats other than NaN
    # or ints within 2**52.
    if utils.obj_to_bbox is obj_to_bbox:
        found = plumber_table_cells(intersections)
        if found is not None:
            return found

    v_boxes = _EdgeBoxes(intersections, "v")
    h_boxes = _EdgeBoxes(intersections, "h")

    def edge_connects(p1: tuple[float, float], p2: tuple[float, float]) -> bool:
        return (p1[0] == p2[0] and not v_boxes[p1].isdisjoint(v_boxes[p2])) or (
            p1[1] == p2[1] and not h_boxes[p1].isdisjoint(h_boxes[p2])
        )

    points = sorted(intersections.keys())

    # The points with each x0 and with each top, in the order of `points`. Each point is taken
    # off the front of both as it is reached, which leaves those directly below and directly
    # right of it, in order. A NaN can match itself as a key here, so the coordinates are still
    # compared below.
    columns: dict[float, deque[tuple[float, float]]] = {}
    rows: dict[float, deque[tuple[float, float]]] = {}
    for pt in points:
        columns.setdefault(pt[0], deque()).append(pt)
        rows.setdefault(pt[1], deque()).append(pt)

    def find_smallest_cell(pt: tuple[float, float]) -> BBox | None:
        below = columns[pt[0]]
        right = rows[pt[1]]
        below.popleft()
        right.popleft()
        # These two scans pass over many points, so each writes out edge_connects for the one
        # direction its points can connect in.
        for below_pt in below:
            if pt[0] != below_pt[0] or v_boxes[pt].isdisjoint(v_boxes[below_pt]):
                continue

            for right_pt in right:
                if pt[1] != right_pt[1] or h_boxes[pt].isdisjoint(h_boxes[right_pt]):
                    continue

                bottom_right = (right_pt[0], below_pt[1])

                if (
                    (bottom_right in intersections)
                    and edge_connects(bottom_right, right_pt)
                    and edge_connects(bottom_right, below_pt)
                ):
                    return (pt[0], pt[1], bottom_right[0], bottom_right[1])
        return None

    return list(filter(None, map(find_smallest_cell, points)))


def cells_to_tables(cells: list[BBox]) -> list[list[BBox]]:
    """
    Given a list of bounding boxes (`cells`), return a list of tables that
    hold those cells most simply (and contiguously).
    """

    def bbox_to_corners(
        bbox: BBox,
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
        x0, top, x1, bottom = bbox
        return ((x0, top), (x0, bottom), (x1, top), (x1, bottom))

    # The kernel groups the cells as below; it declines (None) cells that are not tuples of
    # four floats other than NaN or ints within 2**52.
    found = plumber_cell_tables(cells)
    if found is not None:
        return found

    cells = list(cells)
    corners = list(map(bbox_to_corners, cells))

    # A table grows in passes over the cells not yet in one, in order. Each pass adds every cell
    # that shares a corner with the table so far, counting the cells added earlier in that pass.
    # So when a new cell is added, the cells at its corners that come after it join in the same
    # pass, and those before it in the next.

    # The places in `cells` of the cells with the same corners, and the cells at each corner.
    places: dict[tuple[tuple[float, float], ...], list[int]] = {}
    cells_at: dict[tuple[float, float], list[tuple[tuple[float, float], ...]]] = {}
    for place, cell_corners in enumerate(corners):
        if cell_corners in places:
            places[cell_corners].append(place)
            continue
        places[cell_corners] = [place]
        for corner in cell_corners:
            cells_at.setdefault(corner, []).append(cell_corners)

    tables = []
    for first_corners in corners:
        if first_corners not in places:
            continue
        # The first cell in no table starts one, and any duplicates of it follow in the same
        # pass. `this_pass` is a heap, as a sorted list is.
        this_pass = places.pop(first_corners)
        next_pass: list[int] = []
        table: list[BBox] = []
        while this_pass:
            place = heappop(this_pass)
            table.append(cells[place])
            for corner in corners[place]:
                # Popped, as the cells at a corner join when it is first reached.
                for touching in cells_at.pop(corner, ()):
                    duplicates = places.pop(touching, None)
                    if duplicates is None:
                        continue
                    later = duplicates[bisect_right(duplicates, place) :]
                    for later_place in later:
                        heappush(this_pass, later_place)
                    # pdfplumber removes the first equal cell from those remaining, not the one
                    # it added, so as many of the first duplicates go as were added in this
                    # pass, and the next pass adds the rest. Without duplicates, that is the
                    # cell itself if it comes before `place`.
                    next_pass.extend(duplicates[len(later) :])
            if not this_pass:
                this_pass, next_pass = sorted(next_pass), []
        tables.append(table)

    # Sort the tables top-to-bottom-left-to-right based on the value of the
    # topmost-and-then-leftmost coordinate of a table.
    _sorted = sorted(tables, key=lambda t: min((c[1], c[0]) for c in t))
    return [t for t in _sorted if len(t) > 1]


class CellGroup:
    def __init__(self, cells: list[BBox | None]):
        self.cells = cells
        self.bbox = (
            min(map(itemgetter(0), filter(None, cells))),
            min(map(itemgetter(1), filter(None, cells))),
            max(map(itemgetter(2), filter(None, cells))),
            max(map(itemgetter(3), filter(None, cells))),
        )


class Row(CellGroup):
    pass


class Column(CellGroup):
    pass


class Table:
    def __init__(self, page: Page, cells: list[BBox]):
        self.page = page
        self.cells = cells

    @property
    def bbox(self) -> BBox:
        c = self.cells
        return (
            min(map(itemgetter(0), c)),
            min(map(itemgetter(1), c)),
            max(map(itemgetter(2), c)),
            max(map(itemgetter(3), c)),
        )

    def _get_rows_or_cols(self, kind: type[CellGroup]) -> list[CellGroup]:
        axis = 0 if kind is Row else 1
        antiaxis = int(not axis)

        # The kernel groups the cells as below; it declines (None) cells that are not tuples
        # of four whose first two are floats other than NaN or ints within 2**52.
        groups = plumber_cell_groups(self.cells, axis)
        if groups is not None:
            return [kind(cells) for cells in groups]

        # Sort first by top/x0, then by x0/top
        _sorted = sorted(self.cells, key=itemgetter(antiaxis, axis))

        # Sort get all x0s/tops
        xs = sorted(set(map(itemgetter(axis), self.cells)))

        # Group by top/x0
        grouped = itertools.groupby(_sorted, itemgetter(antiaxis))

        rows = []
        # for y/x, row/column-cells ...
        for _, row_cells in grouped:
            xdict = {cell[axis]: cell for cell in row_cells}
            row = kind([xdict.get(x) for x in xs])
            rows.append(row)
        return rows

    @property
    def rows(self) -> list[CellGroup]:
        return self._get_rows_or_cols(Row)

    @property
    def columns(self) -> list[CellGroup]:
        return self._get_rows_or_cols(Column)

    def extract(self, **kwargs: Any) -> list[list[str | None]]:

        chars = self.page.chars
        rows = self.rows
        # The kernel selects each cell's chars as the loop below does, in one pass over the
        # chars for each row; it declines (None) chars or boxes that are not floats.
        selected = (
            plumber_cell_chars(chars, [(row.bbox, row.cells) for row in rows])
            if type(chars) is list
            else None
        )
        if selected is not None:
            return self._extract_selected(rows, selected, kwargs)
        table_arr = []

        # pdfplumber's char_in_bbox recomputes each char's midpoints for every row and then
        # every cell. They are computed once here, with the same expressions, and each row and
        # cell selects its chars with the same four comparisons, vectorized: chars keep their
        # order, and a NaN midpoint fails every comparison as it does in Python.
        h_mids = numpy.array([(char["x0"] + char["x1"]) / 2 for char in chars], dtype=float)
        v_mids = numpy.array([(char["top"] + char["bottom"]) / 2 for char in chars], dtype=float)

        def inside(indices: numpy.ndarray[Any, Any], bbox: BBox) -> numpy.ndarray[Any, Any]:
            x0, top, x1, bottom = bbox
            h = h_mids[indices]
            v = v_mids[indices]
            return indices[(h >= x0) & (h < x1) & (v >= top) & (v < bottom)]

        every_char = numpy.arange(len(chars))
        for row in rows:
            arr = []
            row_indices = inside(every_char, row.bbox)

            for cell in row.cells:
                if cell is None:
                    cell_text = None
                else:
                    cell_chars = [chars[index] for index in inside(row_indices, cell).tolist()]

                    if len(cell_chars):
                        if "layout" in kwargs:
                            kwargs["layout_width"] = cell[2] - cell[0]
                            kwargs["layout_height"] = cell[3] - cell[1]
                            kwargs["layout_bbox"] = cell
                        cell_text = utils.extract_text(cell_chars, **kwargs)
                    else:
                        cell_text = ""
                arr.append(cell_text)
            table_arr.append(arr)

        return table_arr

    @staticmethod
    def _extract_selected(
        rows: list[CellGroup], selected: list[list[list[ObjectDict] | None]], kwargs: Any
    ) -> list[list[str | None]]:
        # extract's loop over chars already selected. One extractor, made at the first cell
        # with chars as extract_text first reads the options there, gives every cell's text
        # where extract_text would give the kernel's; any cell it declines goes through
        # extract_text, which makes its own.
        extractor: Any = None
        made = False
        table_arr = []
        for row, row_chars in zip(rows, selected, strict=True):
            arr = []
            for cell, cell_chars in zip(row.cells, row_chars, strict=True):
                if cell is None or cell_chars is None:
                    cell_text = None
                elif len(cell_chars):
                    if "layout" in kwargs:
                        kwargs["layout_width"] = cell[2] - cell[0]
                        kwargs["layout_height"] = cell[3] - cell[1]
                        kwargs["layout_bbox"] = cell
                    if not made:
                        extractor = utils.text.compiled_text_extractor(kwargs)
                        made = True
                    cell_text = None if extractor is None else extractor.compiled_text(cell_chars)
                    if cell_text is None:
                        cell_text = utils.extract_text(cell_chars, **kwargs)
                else:
                    cell_text = ""
                arr.append(cell_text)
            table_arr.append(arr)
        return table_arr


TABLE_STRATEGIES = ["lines", "lines_strict", "text", "explicit"]
NON_NEGATIVE_SETTINGS = [
    "snap_tolerance",
    "snap_x_tolerance",
    "snap_y_tolerance",
    "join_tolerance",
    "join_x_tolerance",
    "join_y_tolerance",
    "edge_min_length",
    "edge_min_length_prefilter",
    "min_words_vertical",
    "min_words_horizontal",
    "intersection_tolerance",
    "intersection_x_tolerance",
    "intersection_y_tolerance",
]


class UnsetFloat(float):
    pass


UNSET = UnsetFloat(0)


class TableSettings:
    vertical_strategy: str = "lines"
    horizontal_strategy: str = "lines"
    explicit_vertical_lines: list[ObjectDict | float] | None = None
    explicit_horizontal_lines: list[ObjectDict | float] | None = None
    snap_tolerance: float = DEFAULT_SNAP_TOLERANCE
    snap_x_tolerance: float = UNSET
    snap_y_tolerance: float = UNSET
    join_tolerance: float = DEFAULT_JOIN_TOLERANCE
    join_x_tolerance: float = UNSET
    join_y_tolerance: float = UNSET
    edge_min_length: float = 3
    edge_min_length_prefilter: float = 1
    min_words_vertical: int = DEFAULT_MIN_WORDS_VERTICAL
    min_words_horizontal: int = DEFAULT_MIN_WORDS_HORIZONTAL
    intersection_tolerance: float = 3
    intersection_x_tolerance: float = UNSET
    intersection_y_tolerance: float = UNSET
    text_settings: dict[str, Any]

    def __init__(self, **values: Any) -> None:
        self.text_settings = dict(values.pop("text_settings", None) or {})
        for name, value in values.items():
            if not hasattr(type(self), name):
                raise TypeError(f"Unknown table setting: {name}")
            setattr(self, name, value)
        self._normalize()

    def _normalize(self) -> None:
        for setting in NON_NEGATIVE_SETTINGS:
            if (getattr(self, setting) or 0) < 0:
                raise ValueError(f"Table setting '{setting}' cannot be negative")

        for orientation in ["horizontal", "vertical"]:
            strategy = getattr(self, orientation + "_strategy")
            if strategy not in TABLE_STRATEGIES:
                raise ValueError(
                    f"{orientation}_strategy must be one of{{{','.join(TABLE_STRATEGIES)}}}"
                )

        for attr in ["x_tolerance", "y_tolerance"]:
            if attr not in self.text_settings:
                self.text_settings[attr] = self.text_settings.get("tolerance", 3)

        if "tolerance" in self.text_settings:
            del self.text_settings["tolerance"]

        for attr, fallback in [
            ("snap_x_tolerance", "snap_tolerance"),
            ("snap_y_tolerance", "snap_tolerance"),
            ("join_x_tolerance", "join_tolerance"),
            ("join_y_tolerance", "join_tolerance"),
            ("intersection_x_tolerance", "intersection_tolerance"),
            ("intersection_y_tolerance", "intersection_tolerance"),
        ]:
            if getattr(self, attr) is UNSET:
                setattr(self, attr, getattr(self, fallback))

    @classmethod
    def resolve(cls, settings: Mapping[str, Any] | TableSettings | None) -> TableSettings:
        if settings is None:
            return cls()
        if isinstance(settings, cls):
            return settings
        if isinstance(settings, Mapping):
            core_settings: dict[str, Any] = {}
            text_settings = {}
            for k, v in settings.items():
                if k[:5] == "text_":
                    text_settings[k[5:]] = v
                else:
                    core_settings[k] = v
            core_settings["text_settings"] = text_settings
            return cls(**core_settings)
        raise ValueError(f"Cannot resolve settings: {settings}")


class TableFinder:
    """
    Given a PDF page, find plausible table structures.

    Largely borrowed from Anssi Nurminen's master's thesis:
    http://dspace.cc.tut.fi/dpub/bitstream/handle/123456789/21520/Nurminen.pdf?sequence=3

    ... and inspired by Tabula:
    https://github.com/tabulapdf/tabula-extractor/issues/16
    """

    def __init__(self, page: Page, settings: Mapping[str, Any] | TableSettings | None = None):
        self.page = page
        self.settings = TableSettings.resolve(settings)
        self.edges = self.get_edges()
        self.intersections = edges_to_intersections(
            self.edges,
            self.settings.intersection_x_tolerance,
            self.settings.intersection_y_tolerance,
        )
        self.cells = intersections_to_cells(self.intersections)
        self.tables = [Table(self.page, cell_group) for cell_group in cells_to_tables(self.cells)]

    def get_edges(self) -> list[ObjectDict]:
        settings = self.settings

        for orientation in ["vertical", "horizontal"]:
            strategy = getattr(settings, orientation + "_strategy")
            if strategy == "explicit":
                lines = getattr(settings, "explicit_" + orientation + "_lines")
                if len(lines) < 2:
                    raise ValueError(
                        f"If {orientation}_strategy == 'explicit', "
                        f"explicit_{orientation}_lines "
                        f"must be specified as a list/tuple of two or more "
                        f"floats/ints."
                    )

        v_strat = settings.vertical_strategy
        h_strat = settings.horizontal_strategy

        if v_strat == "text" or h_strat == "text":
            words = self.page.extract_words(**settings.text_settings)

        v_explicit: list[ObjectDict] = []
        for desc in settings.explicit_vertical_lines or []:
            if isinstance(desc, dict):
                v_explicit.extend(e for e in utils.obj_to_edges(desc) if e["orientation"] == "v")
            else:
                v_explicit.append(
                    {
                        "x0": desc,
                        "x1": desc,
                        "top": self.page.bbox[1],
                        "bottom": self.page.bbox[3],
                        "height": self.page.bbox[3] - self.page.bbox[1],
                        "orientation": "v",
                    }
                )

        if v_strat == "lines":
            v_base = utils.filter_edges(
                self.page.edges, "v", min_length=settings.edge_min_length_prefilter
            )
        elif v_strat == "lines_strict":
            v_base = utils.filter_edges(
                self.page.edges,
                "v",
                edge_type="line",
                min_length=settings.edge_min_length_prefilter,
            )
        elif v_strat == "text":
            v_base = words_to_edges_v(words, word_threshold=settings.min_words_vertical)
        elif v_strat == "explicit":
            v_base = []

        v = v_base + v_explicit

        h_explicit: list[ObjectDict] = []
        for desc in settings.explicit_horizontal_lines or []:
            if isinstance(desc, dict):
                h_explicit.extend(e for e in utils.obj_to_edges(desc) if e["orientation"] == "h")
            else:
                h_explicit.append(
                    {
                        "x0": self.page.bbox[0],
                        "x1": self.page.bbox[2],
                        "width": self.page.bbox[2] - self.page.bbox[0],
                        "top": desc,
                        "bottom": desc,
                        "orientation": "h",
                    }
                )

        if h_strat == "lines":
            h_base = utils.filter_edges(
                self.page.edges, "h", min_length=settings.edge_min_length_prefilter
            )
        elif h_strat == "lines_strict":
            h_base = utils.filter_edges(
                self.page.edges,
                "h",
                edge_type="line",
                min_length=settings.edge_min_length_prefilter,
            )
        elif h_strat == "text":
            h_base = words_to_edges_h(words, word_threshold=settings.min_words_horizontal)
        elif h_strat == "explicit":
            h_base = []

        h = h_base + h_explicit

        edges = list(v) + list(h)

        edges = merge_edges(
            edges,
            snap_x_tolerance=settings.snap_x_tolerance,
            snap_y_tolerance=settings.snap_y_tolerance,
            join_x_tolerance=settings.join_x_tolerance,
            join_y_tolerance=settings.join_y_tolerance,
        )

        return utils.filter_edges(edges, min_length=settings.edge_min_length)


__all__ = (
    "Column",
    "Row",
    "Table",
    "TableFinder",
    "TableSettings",
    "cells_to_tables",
    "edges_to_intersections",
    "intersections_to_cells",
    "join_edge_group",
    "merge_edges",
    "words_to_edges_h",
    "words_to_edges_v",
)
