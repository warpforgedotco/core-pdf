# SPDX-License-Identifier: AGPL-3.0-only

"""pdfplumber's table finder, as core_pdf_compat.pdfplumber.table's Python loops run it: the
edges words align on, the merging of edges, their intersections, the cells and tables they
make and a table's rows and columns; and dedupe_chars, which clusters as the finder does.

Each kernel compares, sorts and adds coordinates as doubles, so it takes only numbers whose
comparisons and sums the doubles give exactly as Python does: floats other than NaN, whose
identity Python's sets, dicts and tuple comparisons see, and ints within 2**52, whose sums a
double holds. It returns None for anything else, and the Python loop runs.
"""

import cython
from cython.cimports.cpython.dict import PyDict_GetItemWithError, PyDict_SetItem
from cython.cimports.cpython.object import PyObject
from cython.cimports.libc.math import isnan
from cython.cimports.libc.stdint import uint64_t
from cython.cimports.libc.stdlib import free, malloc, qsort, realloc
from cython.cimports.libc.string import memcpy

# An int a double holds exactly, and whose sums and differences with another such int a
# double also holds exactly, as Python's int arithmetic keeps them.
EXACT_INT = cython.declare(object, 2**52)

# A point or box: up to four coordinates, sorted on them, then on index, a total order.
Keyed = cython.struct(
    a=cython.double, b=cython.double, c=cython.double, d=cython.double, index=cython.Py_ssize_t
)


@cython.cfunc
@cython.inline
def exact_number(value: object, out: cython.p_double) -> cython.bint:
    # A float other than NaN, or an int within EXACT_INT.
    if type(value) is float:
        out[0] = cython.cast(cython.double, value)
        return not isnan(out[0])
    if type(value) is int and -EXACT_INT <= value <= EXACT_INT:
        out[0] = cython.cast(cython.double, value)
        return True
    return False


@cython.cfunc
@cython.inline
def dict_number(record: dict, key: str, out: cython.p_double) -> cython.bint:
    # record[key] when it is such a number; False when it is missing or anything else.
    found: cython.pointer[PyObject] = PyDict_GetItemWithError(record, key)
    if found is cython.NULL:
        return False
    return exact_number(cython.cast(object, found), out)


# A table that numbers pairs of 64-bit keys in the order they are first seen: open
# addressing, a slot empty while its number is -1.
Interner = cython.struct(
    keys=cython.pointer[uint64_t],
    numbers=cython.p_Py_ssize_t,
    mask=cython.Py_ssize_t,
    count=cython.Py_ssize_t,
)


@cython.cfunc
@cython.exceptval(check=False)
def interner_open(table: cython.pointer[Interner], size: cython.Py_ssize_t) -> cython.bint:
    # An empty table of size slots, a power of two; False when it cannot be had.
    slot: cython.Py_ssize_t
    table.keys = cython.cast(cython.pointer[uint64_t], malloc(2 * size * cython.sizeof(uint64_t)))
    table.numbers = cython.cast(
        cython.p_Py_ssize_t, malloc(size * cython.sizeof(cython.Py_ssize_t))
    )
    table.mask = size - 1
    table.count = 0
    if table.keys is cython.NULL or table.numbers is cython.NULL:
        return False
    for slot in range(size):
        table.numbers[slot] = -1
    return True


@cython.cfunc
@cython.exceptval(check=False)
def interner_close(table: cython.pointer[Interner]) -> cython.void:
    free(table.keys)
    free(table.numbers)
    table.keys = cython.NULL
    table.numbers = cython.NULL


@cython.cfunc
@cython.inline
@cython.exceptval(check=False)
def slot_of(
    table: cython.pointer[Interner], first: uint64_t, second: uint64_t
) -> cython.Py_ssize_t:
    # The slot holding (first, second), or the empty one where it goes.
    mixed: uint64_t = first * cython.cast(uint64_t, 0x9E3779B97F4A7C15) ^ (
        second + cython.cast(uint64_t, 0x632BE59BD9B4E019) + (first << 6) + (first >> 2)
    )
    mixed ^= mixed >> 31
    mixed *= cython.cast(uint64_t, 0xBF58476D1CE4E5B9)
    mixed ^= mixed >> 29
    slot: cython.Py_ssize_t = cython.cast(
        cython.Py_ssize_t, mixed & cython.cast(uint64_t, table.mask)
    )
    while table.numbers[slot] != -1:
        if table.keys[2 * slot] == first and table.keys[2 * slot + 1] == second:
            return slot
        slot = (slot + 1) & table.mask
    return slot


@cython.cfunc
@cython.exceptval(check=False)
def intern(table: cython.pointer[Interner], first: uint64_t, second: uint64_t) -> cython.Py_ssize_t:
    """The number of (first, second): the one it was given, or the next. The table doubles
    when half full, so it grows with the distinct pairs; -1 when it cannot."""
    slot: cython.Py_ssize_t = slot_of(table, first, second)
    old: Interner
    index: cython.Py_ssize_t
    if table.numbers[slot] != -1:
        return table.numbers[slot]
    if 2 * (table.count + 1) > table.mask + 1:
        old = table[0]
        if not interner_open(table, 2 * (old.mask + 1)):
            interner_close(table)
            table[0] = old
            return -1
        for index in range(old.mask + 1):
            if old.numbers[index] != -1:
                slot = slot_of(table, old.keys[2 * index], old.keys[2 * index + 1])
                table.keys[2 * slot] = old.keys[2 * index]
                table.keys[2 * slot + 1] = old.keys[2 * index + 1]
                table.numbers[slot] = old.numbers[index]
        table.count = old.count
        free(old.keys)
        free(old.numbers)
        slot = slot_of(table, first, second)
    table.keys[2 * slot] = first
    table.keys[2 * slot + 1] = second
    table.numbers[slot] = table.count
    table.count += 1
    return table.count - 1


@cython.cfunc
@cython.inline
@cython.exceptval(check=False)
def number_bits(value: cython.double) -> uint64_t:
    # The bits of a double that is not NaN, 0.0 and -0.0 alike, as == has them.
    bits: uint64_t = 0
    if value == 0.0:
        value = 0.0
    memcpy(cython.address(bits), cython.address(value), cython.sizeof(cython.double))
    return bits


@cython.cfunc
@cython.nogil
@cython.exceptval(check=False)
def _compare_keyed(
    left: cython.pointer[cython.const[cython.void]],
    right: cython.pointer[cython.const[cython.void]],
) -> cython.int:
    p: cython.pointer[cython.const[Keyed]] = cython.cast(cython.pointer[cython.const[Keyed]], left)
    q: cython.pointer[cython.const[Keyed]] = cython.cast(cython.pointer[cython.const[Keyed]], right)
    if p.a != q.a:
        return -1 if p.a < q.a else 1
    if p.b != q.b:
        return -1 if p.b < q.b else 1
    if p.c != q.c:
        return -1 if p.c < q.c else 1
    if p.d != q.d:
        return -1 if p.d < q.d else 1
    return (p.index > q.index) - (p.index < q.index)


@cython.cfunc
@cython.exceptval(check=False)
def sort_keyed(items: cython.pointer[Keyed], count: cython.Py_ssize_t) -> cython.void:
    # A total order, so the result is the one order Python's stable sort gives the same keys.
    if count > 1:
        qsort(items, count, cython.sizeof(Keyed), _compare_keyed)


@cython.cfunc
@cython.exceptval(check=False)
def distinct_ids(ids: cython.p_Py_ssize_t, count: cython.Py_ssize_t) -> cython.Py_ssize_t:
    """Sorts ids and keeps each once, as the set of an intersection's boxes holds them;
    returns how many remain."""
    position: cython.Py_ssize_t
    kept: cython.Py_ssize_t = 0
    if count > 1:
        qsort(ids, count, cython.sizeof(cython.Py_ssize_t), _compare_places)
    for position in range(count):
        if kept == 0 or ids[position] != ids[kept - 1]:
            ids[kept] = ids[position]
            kept += 1
    return kept


@cython.cfunc
@cython.inline
@cython.exceptval(check=False)
def share(
    ids: cython.p_Py_ssize_t,
    starts: cython.p_Py_ssize_t,
    first: cython.Py_ssize_t,
    second: cython.Py_ssize_t,
) -> cython.bint:
    # Whether segments first and second of ids, each sorted, hold a common id.
    i: cython.Py_ssize_t = starts[first]
    i_end: cython.Py_ssize_t = starts[first + 1]
    j: cython.Py_ssize_t = starts[second]
    j_end: cython.Py_ssize_t = starts[second + 1]
    while i < i_end and j < j_end:
        if ids[i] == ids[j]:
            return True
        if ids[i] < ids[j]:
            i += 1
        else:
            j += 1
    return False


@cython.cfunc
@cython.exceptval(check=False)
def find_point(
    by_row: cython.pointer[Keyed], count: cython.Py_ssize_t, y: cython.double, x: cython.double
) -> cython.Py_ssize_t:
    # The point at (x, y) in points sorted by (y, x), or -1.
    low: cython.Py_ssize_t = 0
    high: cython.Py_ssize_t = count
    middle: cython.Py_ssize_t
    while low < high:
        middle = (low + high) >> 1
        if by_row[middle].a < y or (by_row[middle].a == y and by_row[middle].b < x):
            low = middle + 1
        else:
            high = middle
    if low < count and by_row[low].a == y and by_row[low].b == x:
        return by_row[low].index
    return -1


def plumber_table_cells(intersections: object):
    """pdfplumber's intersections_to_cells: for each intersection, in sorted order, the
    smallest cell whose corners it and the points below, right and below-right of it make,
    each two joined by a common edge (one whose bbox, (x0, top, x1, bottom), both have), as
    (x0, top, x1, bottom) of the points' own coordinates.

    None, for the Python loop, unless intersections is a dict of (x, y) tuples to dicts
    whose "v" and "h" are lists of dicts, every coordinate a float other than NaN or an int
    within 2**52.
    """
    if type(intersections) is not dict:
        return None
    count: cython.Py_ssize_t = len(cython.cast(dict, intersections))
    if count == 0:
        return []
    keys: list = []
    groups: list = []
    total: cython.Py_ssize_t = 0
    value = cython.declare(cython.double)
    first_value = cython.declare(cython.double)
    for key, entry in cython.cast(dict, intersections).items():
        if type(key) is not tuple or len(cython.cast(tuple, key)) != 2:
            return None
        if not (
            exact_number(cython.cast(tuple, key)[0], cython.address(first_value))
            and exact_number(cython.cast(tuple, key)[1], cython.address(value))
        ):
            return None
        if type(entry) is not dict:
            return None
        for orientation in ("v", "h"):
            found: cython.pointer[PyObject] = PyDict_GetItemWithError(
                cython.cast(dict, entry), orientation
            )
            if found is cython.NULL or type(cython.cast(object, found)) is not list:
                return None
            groups.append(cython.cast(object, found))
            total += len(cython.cast(list, cython.cast(object, found)))
        keys.append(key)

    points: cython.pointer[Keyed] = cython.NULL
    by_row: cython.pointer[Keyed] = cython.NULL
    ids: cython.p_Py_ssize_t = cython.NULL
    box_of: cython.p_Py_ssize_t = cython.NULL
    grown: cython.p_Py_ssize_t
    objects = cython.declare(Interner)
    corners = cython.declare(Interner)
    boxes_seen = cython.declare(Interner)
    seen: cython.Py_ssize_t
    number: cython.Py_ssize_t
    first_corner: cython.Py_ssize_t
    second_corner: cython.Py_ssize_t
    capacity: cython.Py_ssize_t
    held: cython.Py_ssize_t = 0
    longest: cython.Py_ssize_t = 0
    starts: cython.p_Py_ssize_t = cython.NULL
    row_of: cython.p_Py_ssize_t
    xs: cython.p_double = cython.NULL
    ys: cython.p_double
    index: cython.Py_ssize_t
    group: cython.Py_ssize_t
    slot: cython.Py_ssize_t
    position: cython.Py_ssize_t
    below: cython.Py_ssize_t
    right: cython.Py_ssize_t
    corner: cython.Py_ssize_t
    pt: cython.Py_ssize_t
    below_pt: cython.Py_ssize_t
    right_pt: cython.Py_ssize_t
    x0 = cython.declare(cython.double)
    top = cython.declare(cython.double)
    x1 = cython.declare(cython.double)
    bottom = cython.declare(cython.double)
    objects.keys = cython.NULL
    objects.numbers = cython.NULL
    corners.keys = cython.NULL
    corners.numbers = cython.NULL
    boxes_seen.keys = cython.NULL
    boxes_seen.numbers = cython.NULL
    try:
        # Everything first sized from the points alone.
        points = cython.cast(cython.pointer[Keyed], malloc((2 * count + 1) * cython.sizeof(Keyed)))
        starts = cython.cast(
            cython.p_Py_ssize_t, malloc((3 * count + 2) * cython.sizeof(cython.Py_ssize_t))
        )
        xs = cython.cast(cython.p_double, malloc((2 * count + 1) * cython.sizeof(cython.double)))
        if points is cython.NULL or starts is cython.NULL or xs is cython.NULL:
            return None
        by_row = points + count
        # starts: where each point's "v" and "h" segment of ids starts, and where the last
        # ends; row_of: each point's place in by_row.
        row_of = starts + 2 * count + 1
        ys = xs + count
        for index in range(count):
            key = keys[index]
            exact_number(cython.cast(tuple, key)[0], cython.address(xs[index]))
            exact_number(cython.cast(tuple, key)[1], cython.address(ys[index]))
            points[index].a = xs[index]
            points[index].b = ys[index]
            points[index].c = 0.0
            points[index].d = 0.0
            points[index].index = index
            by_row[index].a = ys[index]
            by_row[index].b = xs[index]
            by_row[index].c = 0.0
            by_row[index].d = 0.0
            by_row[index].index = index
        # The keys are distinct, so neither order has ties.
        sort_keyed(points, count)
        # A cell needs a point with another below it, at its x. Without one the Python loop
        # finds no cell, and reads no edge.
        for position in range(1, count):
            if points[position].a == points[position - 1].a:
                break
        else:
            return []
        sort_keyed(by_row, count)
        for position in range(count):
            row_of[by_row[position].index] = position

        # Each edge's box gets a number, equal boxes the same one: an edge object is read
        # once, and its box numbered by its corners (x0, top) and (x1, bottom). The tables,
        # box_of and ids grow with what they hold: distinct edges and boxes, and each
        # point's distinct boxes, as the Python loop's sets hold them.
        for group in range(2 * count):
            if len(cython.cast(list, groups[group])) > longest:
                longest = len(cython.cast(list, groups[group]))
        capacity = 2 * count + longest + 16
        ids = cython.cast(cython.p_Py_ssize_t, malloc(capacity * cython.sizeof(cython.Py_ssize_t)))
        box_of = cython.cast(cython.p_Py_ssize_t, malloc(16 * cython.sizeof(cython.Py_ssize_t)))
        if (
            ids is cython.NULL
            or box_of is cython.NULL
            or not interner_open(cython.address(objects), 16)
            or not interner_open(cython.address(corners), 16)
            or not interner_open(cython.address(boxes_seen), 16)
        ):
            return None
        held = 16
        slot = 0
        for group in range(2 * count):
            starts[group] = slot
            if slot + len(cython.cast(list, groups[group])) > capacity:
                capacity = 2 * capacity + len(cython.cast(list, groups[group]))
                grown = cython.cast(
                    cython.p_Py_ssize_t, realloc(ids, capacity * cython.sizeof(cython.Py_ssize_t))
                )
                if grown is cython.NULL:
                    return None
                ids = grown
            for edge in cython.cast(list, groups[group]):
                seen = objects.count
                number = intern(
                    cython.address(objects),
                    cython.cast(
                        uint64_t, cython.cast(cython.size_t, cython.cast(cython.p_void, edge))
                    ),
                    0,
                )
                if number < 0:
                    return None
                if number == seen:
                    if type(edge) is not dict:
                        return None
                    if not (
                        dict_number(cython.cast(dict, edge), "x0", cython.address(x0))
                        and dict_number(cython.cast(dict, edge), "top", cython.address(top))
                        and dict_number(cython.cast(dict, edge), "x1", cython.address(x1))
                        and dict_number(cython.cast(dict, edge), "bottom", cython.address(bottom))
                    ):
                        return None
                    if number == held:
                        grown = cython.cast(
                            cython.p_Py_ssize_t,
                            realloc(box_of, 2 * held * cython.sizeof(cython.Py_ssize_t)),
                        )
                        if grown is cython.NULL:
                            return None
                        box_of = grown
                        held *= 2
                    first_corner = intern(
                        cython.address(corners), number_bits(x0), number_bits(top)
                    )
                    second_corner = intern(
                        cython.address(corners), number_bits(x1), number_bits(bottom)
                    )
                    if first_corner < 0 or second_corner < 0:
                        return None
                    box_of[number] = intern(
                        cython.address(boxes_seen),
                        cython.cast(uint64_t, first_corner),
                        cython.cast(uint64_t, second_corner),
                    )
                    if box_of[number] < 0:
                        return None
                ids[slot] = box_of[number]
                slot += 1
            slot = starts[group] + distinct_ids(ids + starts[group], slot - starts[group])
        starts[2 * count] = slot

        cells: list = []
        for position in range(count):
            pt = points[position].index
            found_cell: cython.bint = False
            # The points directly below pt follow it in points, and those directly right
            # of it follow it in by_row, each in the order the Python loop takes them.
            below = position + 1
            while below < count and points[below].a == xs[pt]:
                below_pt = points[below].index
                below += 1
                if not share(ids, starts, 2 * pt, 2 * below_pt):
                    continue
                right = row_of[pt] + 1
                while right < count and by_row[right].a == ys[pt]:
                    right_pt = by_row[right].index
                    right += 1
                    if not share(ids, starts, 2 * pt + 1, 2 * right_pt + 1):
                        continue
                    corner = find_point(by_row, count, ys[below_pt], xs[right_pt])
                    if (
                        corner >= 0
                        and share(ids, starts, 2 * corner, 2 * right_pt)
                        and share(ids, starts, 2 * corner + 1, 2 * below_pt + 1)
                    ):
                        cells.append(
                            (
                                cython.cast(tuple, keys[pt])[0],
                                cython.cast(tuple, keys[pt])[1],
                                cython.cast(tuple, keys[right_pt])[0],
                                cython.cast(tuple, keys[below_pt])[1],
                            )
                        )
                        found_cell = True
                        break
                if found_cell:
                    break
        return cells
    finally:
        interner_close(cython.address(objects))
        interner_close(cython.address(corners))
        interner_close(cython.address(boxes_seen))
        free(points)
        free(starts)
        free(ids)
        free(box_of)
        free(xs)


@cython.cfunc
@cython.exceptval(check=False)
def heap_push(
    heap: cython.p_Py_ssize_t, size: cython.Py_ssize_t, value: cython.Py_ssize_t
) -> cython.Py_ssize_t:
    # heapq.heappush of an int; returns the new size.
    position: cython.Py_ssize_t = size
    parent: cython.Py_ssize_t
    while position > 0:
        parent = (position - 1) >> 1
        if heap[parent] <= value:
            break
        heap[position] = heap[parent]
        position = parent
    heap[position] = value
    return size + 1


@cython.cfunc
@cython.exceptval(check=False)
def heap_pop(heap: cython.p_Py_ssize_t, size: cython.Py_ssize_t) -> cython.Py_ssize_t:
    # heapq.heappop of the least int, of a heap of size items; size - 1 remain.
    least: cython.Py_ssize_t = heap[0]
    last: cython.Py_ssize_t = heap[size - 1]
    size -= 1
    position: cython.Py_ssize_t = 0
    child: cython.Py_ssize_t
    while True:
        child = 2 * position + 1
        if child >= size:
            break
        if child + 1 < size and heap[child + 1] < heap[child]:
            child += 1
        if last <= heap[child]:
            break
        heap[position] = heap[child]
        position = child
    if size > 0:
        heap[position] = last
    return least


def plumber_cell_tables(cells: object):
    """pdfplumber's cells_to_tables, as the facade's loop runs it: the tables cells make,
    each grown in passes over the cells in no table yet from the first of them, adding the
    cells that share a corner with it (equal cells as pdfplumber's list.remove takes them),
    ordered by their least (top, x0) and kept when they hold more than one cell.

    None, for the Python loop, unless cells is a list of tuples of four floats other than
    NaN or ints within 2**52.
    """
    if type(cells) is not list:
        return None
    count: cython.Py_ssize_t = len(cython.cast(list, cells))
    if count == 0:
        return []
    keyed: cython.pointer[Keyed] = cython.NULL
    work: cython.p_Py_ssize_t = cython.NULL
    box = cython.declare(cython.double[4])
    index: cython.Py_ssize_t
    k: cython.Py_ssize_t
    position: cython.Py_ssize_t
    for index in range(count):
        cell = cython.cast(list, cells)[index]
        if type(cell) is not tuple or len(cython.cast(tuple, cell)) != 4:
            return None
        for k in range(4):
            if not exact_number(cython.cast(tuple, cell)[k], cython.address(box[k])):
                return None
    corner_numbers = cython.declare(Interner)
    cell_numbers = cython.declare(Interner)
    try:
        corner_numbers.keys = cython.NULL
        corner_numbers.numbers = cython.NULL
        cell_numbers.keys = cython.NULL
        cell_numbers.numbers = cython.NULL
        keyed = cython.cast(cython.pointer[Keyed], malloc((count + 1) * cython.sizeof(Keyed)))
        work = cython.cast(
            cython.p_Py_ssize_t, malloc((24 * count + 2) * cython.sizeof(cython.Py_ssize_t))
        )
        if keyed is cython.NULL or work is cython.NULL:
            return None
        # corner_of[4 * place + k]: the id of the place's kth corner, (x0, top), (x0, bottom),
        # (x1, top), (x1, bottom); cell_of[place]: the id of its box.
        corner_of: cython.p_Py_ssize_t = work
        cell_of: cython.p_Py_ssize_t = corner_of + 4 * count
        # Each box's places, ascending: place_list[place_start[c]:place_start[c + 1]].
        place_start: cython.p_Py_ssize_t = cell_of + count
        place_list: cython.p_Py_ssize_t = place_start + count + 1
        # The boxes at each corner, in the order of their first places, a box once for each
        # of its corners there: at_list[at_start[c]:at_start[c + 1]].
        at_start: cython.p_Py_ssize_t = place_list + count
        at_list: cython.p_Py_ssize_t = at_start + 4 * count + 1
        # Whether a box's places, or a corner's boxes, have been taken.
        taken_cell: cython.p_Py_ssize_t = at_list + 4 * count
        taken_corner: cython.p_Py_ssize_t = taken_cell + count
        heap: cython.p_Py_ssize_t = taken_corner + 4 * count
        next_pass: cython.p_Py_ssize_t = heap + 2 * count
        first_place: cython.p_Py_ssize_t = next_pass + count
        corners: cython.Py_ssize_t
        boxes: cython.Py_ssize_t

        # Equal corners get one number, and equal cells, those of equal (x0, top) and
        # (x1, bottom) corners, another.
        if not (
            interner_open(cython.address(corner_numbers), 16)
            and interner_open(cython.address(cell_numbers), 16)
        ):
            return None
        for index in range(count):
            cell = cython.cast(list, cells)[index]
            for k in range(4):
                exact_number(cython.cast(tuple, cell)[k], cython.address(box[k]))
            for k in range(4):
                corner_of[4 * index + k] = intern(
                    cython.address(corner_numbers),
                    number_bits(box[0] if k < 2 else box[2]),
                    number_bits(box[1] if k % 2 == 0 else box[3]),
                )
                if corner_of[4 * index + k] < 0:
                    return None
            cell_of[index] = intern(
                cython.address(cell_numbers),
                cython.cast(uint64_t, corner_of[4 * index]),
                cython.cast(uint64_t, corner_of[4 * index + 3]),
            )
            if cell_of[index] < 0:
                return None
        corners = corner_numbers.count
        boxes = cell_numbers.count

        # Places by box: counting sort, which keeps each box's places ascending.
        for index in range(boxes + 1):
            place_start[index] = 0
        for index in range(count):
            place_start[cell_of[index] + 1] += 1
        for index in range(boxes):
            place_start[index + 1] += place_start[index]
        for index in range(boxes):
            first_place[index] = place_start[index]
        for index in range(count):
            place_list[first_place[cell_of[index]]] = index
            first_place[cell_of[index]] += 1
        for index in range(boxes):
            first_place[index] = place_list[place_start[index]]

        # Boxes by corner, from each box's first place in order of those places.
        for index in range(corners + 1):
            at_start[index] = 0
        for index in range(count):
            if first_place[cell_of[index]] == index:
                for k in range(4):
                    at_start[corner_of[4 * index + k] + 1] += 1
        for index in range(corners):
            at_start[index + 1] += at_start[index]
        for index in range(corners):
            taken_corner[index] = at_start[index]
        for index in range(count):
            if first_place[cell_of[index]] == index:
                for k in range(4):
                    position = corner_of[4 * index + k]
                    at_list[taken_corner[position]] = cell_of[index]
                    taken_corner[position] += 1
        for index in range(corners):
            taken_corner[index] = 0
        for index in range(boxes):
            taken_cell[index] = 0

        tables: list = []
        size: cython.Py_ssize_t
        pending: cython.Py_ssize_t
        place: cython.Py_ssize_t
        corner: cython.Py_ssize_t
        touching: cython.Py_ssize_t
        start: cython.Py_ssize_t
        end: cython.Py_ssize_t
        split: cython.Py_ssize_t
        later: cython.Py_ssize_t
        entry: cython.Py_ssize_t
        for index in range(count):
            if taken_cell[cell_of[index]]:
                continue
            taken_cell[cell_of[index]] = 1
            # The first box in no table starts one, its equal boxes in the same pass.
            size = 0
            for position in range(place_start[cell_of[index]], place_start[cell_of[index] + 1]):
                heap[size] = place_list[position]
                size += 1
            pending = 0
            table: list = []
            while size > 0:
                place = heap_pop(heap, size)
                size -= 1
                table.append(cython.cast(list, cells)[place])
                for k in range(4):
                    corner = corner_of[4 * place + k]
                    if taken_corner[corner]:
                        continue
                    taken_corner[corner] = 1
                    for entry in range(at_start[corner], at_start[corner + 1]):
                        touching = at_list[entry]
                        if taken_cell[touching]:
                            continue
                        taken_cell[touching] = 1
                        start = place_start[touching]
                        end = place_start[touching + 1]
                        # bisect_right(places, place): the places after place join this
                        # pass; as many places from the end as there are of those, starting
                        # past the first ones, join the next.
                        split = start
                        while split < end and place_list[split] <= place:
                            split += 1
                        later = end - split
                        for position in range(split, end):
                            size = heap_push(heap, size, place_list[position])
                        for position in range(start + later, end):
                            next_pass[pending] = place_list[position]
                            pending += 1
                if size == 0 and pending > 0:
                    sort_places(next_pass, pending)
                    for position in range(pending):
                        heap[position] = next_pass[position]
                    size = pending
                    pending = 0
            tables.append(table)

        # Ordered by the least (top, x0) of their cells; a stable sort.
        table_count: cython.Py_ssize_t = len(tables)
        top = cython.declare(cython.double)
        x0 = cython.declare(cython.double)
        for index in range(table_count):
            table = tables[index]
            for position in range(len(table)):
                cell = table[position]
                exact_number(cython.cast(tuple, cell)[1], cython.address(top))
                exact_number(cython.cast(tuple, cell)[0], cython.address(x0))
                if (
                    position == 0
                    or top < keyed[index].a
                    or (top == keyed[index].a and x0 < keyed[index].b)
                ):
                    keyed[index].a = top
                    keyed[index].b = x0
            keyed[index].c = 0.0
            keyed[index].d = 0.0
            keyed[index].index = index
        sort_keyed(keyed, table_count)
        result: list = []
        for index in range(table_count):
            table = tables[keyed[index].index]
            if len(table) > 1:
                result.append(table)
        return result
    finally:
        interner_close(cython.address(corner_numbers))
        interner_close(cython.address(cell_numbers))
        free(keyed)
        free(work)


@cython.cfunc
@cython.nogil
@cython.exceptval(check=False)
def _compare_places(
    left: cython.pointer[cython.const[cython.void]],
    right: cython.pointer[cython.const[cython.void]],
) -> cython.int:
    p: cython.Py_ssize_t = cython.cast(cython.pointer[cython.const[cython.Py_ssize_t]], left)[0]
    q: cython.Py_ssize_t = cython.cast(cython.pointer[cython.const[cython.Py_ssize_t]], right)[0]
    return (p > q) - (p < q)


@cython.cfunc
@cython.exceptval(check=False)
def sort_places(places: cython.p_Py_ssize_t, count: cython.Py_ssize_t) -> cython.void:
    if count > 1:
        qsort(places, count, cython.sizeof(cython.Py_ssize_t), _compare_places)


def plumber_intersections(edges: object, x_tolerance: object, y_tolerance: object):
    """pdfplumber's edges_to_intersections: for each vertical edge, by (x0, top), and each
    horizontal one, by (top, x0), that it meets within the tolerances (v top <= h top + y,
    v bottom >= h top - y, v x0 >= h x0 - x, v x0 <= h x1 + x), the point (v x0, h top),
    each point's dict holding its "v" and "h" edges in the order found.

    None, for the Python loop, unless edges is a list of dicts whose orientation is a str
    and, for "v" and "h" edges, whose x0, top and bottom, or top, x0 and x1, are floats other
    than NaN or ints within 2**52, and the tolerances are such numbers too.
    """
    if type(edges) is not list:
        return None
    x_tol = cython.declare(cython.double)
    y_tol = cython.declare(cython.double)
    if not (
        exact_number(x_tolerance, cython.address(x_tol))
        and exact_number(y_tolerance, cython.address(y_tol))
    ):
        return None
    count: cython.Py_ssize_t = len(cython.cast(list, edges))
    v_count: cython.Py_ssize_t = 0
    h_count: cython.Py_ssize_t = 0
    index: cython.Py_ssize_t
    for index in range(count):
        edge = cython.cast(list, edges)[index]
        if type(edge) is not dict:
            return None
        found: cython.pointer[PyObject] = PyDict_GetItemWithError(
            cython.cast(dict, edge), "orientation"
        )
        if found is cython.NULL or type(cython.cast(object, found)) is not str:
            return None
        if cython.cast(str, cython.cast(object, found)) == "v":
            v_count += 1
        elif cython.cast(str, cython.cast(object, found)) == "h":
            h_count += 1

    verticals: cython.pointer[Keyed] = cython.NULL
    horizontals: cython.pointer[Keyed] = cython.NULL
    values: cython.p_double = cython.NULL
    places: cython.p_Py_ssize_t = cython.NULL
    v_bottom: cython.p_double
    h_x1: cython.p_double
    max_tops: cython.p_double
    min_bottoms: cython.p_double
    v_place: cython.p_Py_ssize_t
    h_place: cython.p_Py_ssize_t
    v: cython.Py_ssize_t = 0
    h: cython.Py_ssize_t = 0
    x0 = cython.declare(cython.double)
    top = cython.declare(cython.double)
    other = cython.declare(cython.double)
    try:
        verticals = cython.cast(
            cython.pointer[Keyed], malloc((v_count + h_count + 1) * cython.sizeof(Keyed))
        )
        values = cython.cast(
            cython.p_double, malloc((v_count + 3 * h_count + 1) * cython.sizeof(cython.double))
        )
        places = cython.cast(
            cython.p_Py_ssize_t, malloc((v_count + h_count + 1) * cython.sizeof(cython.Py_ssize_t))
        )
        if verticals is cython.NULL or values is cython.NULL or places is cython.NULL:
            return None
        horizontals = verticals + v_count
        # Indexed by an edge's number among those of its orientation, in edges' order: the
        # value its sort key leaves out, and its place in edges.
        v_bottom = values
        h_x1 = v_bottom + v_count
        max_tops = h_x1 + h_count
        min_bottoms = max_tops + h_count
        v_place = places
        h_place = places + v_count
        for index in range(count):
            edge = cython.cast(list, edges)[index]
            orientation = cython.cast(dict, edge)["orientation"]
            if cython.cast(str, orientation) == "v":
                if not (
                    dict_number(cython.cast(dict, edge), "x0", cython.address(x0))
                    and dict_number(cython.cast(dict, edge), "top", cython.address(top))
                    and dict_number(cython.cast(dict, edge), "bottom", cython.address(other))
                ):
                    return None
                verticals[v].a = x0
                verticals[v].b = top
                verticals[v].c = 0.0
                verticals[v].d = 0.0
                verticals[v].index = v
                v_bottom[v] = other
                v_place[v] = index
                v += 1
            elif cython.cast(str, orientation) == "h":
                if not (
                    dict_number(cython.cast(dict, edge), "top", cython.address(top))
                    and dict_number(cython.cast(dict, edge), "x0", cython.address(x0))
                    and dict_number(cython.cast(dict, edge), "x1", cython.address(other))
                ):
                    return None
                horizontals[h].a = top
                horizontals[h].b = x0
                horizontals[h].c = 0.0
                horizontals[h].d = 0.0
                horizontals[h].index = h
                h_x1[h] = other
                h_place[h] = index
                h += 1
        intersections: dict = {}
        if v_count == 0:
            return intersections
        # Sorted on (x0, top) and (top, x0), ties in edges' order, as the stable sorts.
        sort_keyed(verticals, v_count)
        sort_keyed(horizontals, h_count)

        # As the Python loop does, the h edges a v edge can meet are found by bisection on
        # top + y and top - y, which ascend with top, unless one is NaN (an infinite top
        # and tolerance); every edge found still gets the full test.
        bisectable: cython.bint = True
        for index in range(h_count):
            max_tops[index] = horizontals[index].a + y_tol
            min_bottoms[index] = horizontals[index].a - y_tol
            if isnan(max_tops[index]) or isnan(min_bottoms[index]):
                bisectable = False
            elif index > 0 and (
                max_tops[index] < max_tops[index - 1] or min_bottoms[index] < min_bottoms[index - 1]
            ):
                bisectable = False

        start: cython.Py_ssize_t
        low: cython.Py_ssize_t
        high: cython.Py_ssize_t
        middle: cython.Py_ssize_t
        v_top: cython.double
        v_x: cython.double
        v_end: cython.double
        h_top: cython.double
        for v in range(v_count):
            v_x = verticals[v].a
            v_top = verticals[v].b
            v_end = v_bottom[verticals[v].index]
            start = 0
            if bisectable:
                low = 0
                high = h_count
                while low < high:
                    middle = (low + high) >> 1
                    if max_tops[middle] < v_top:
                        low = middle + 1
                    else:
                        high = middle
                start = low
            for h in range(start, h_count):
                if bisectable and not (min_bottoms[h] <= v_end):
                    break
                h_top = horizontals[h].a
                if (
                    v_top <= h_top + y_tol
                    and v_end >= h_top - y_tol
                    and v_x >= horizontals[h].b - x_tol
                    and v_x <= h_x1[horizontals[h].index] + x_tol
                ):
                    v_edge = cython.cast(list, edges)[v_place[verticals[v].index]]
                    h_edge = cython.cast(list, edges)[h_place[horizontals[h].index]]
                    vertex = (cython.cast(dict, v_edge)["x0"], cython.cast(dict, h_edge)["top"])
                    held: cython.pointer[PyObject] = PyDict_GetItemWithError(intersections, vertex)
                    if held is cython.NULL:
                        point: dict = {"v": [v_edge], "h": [h_edge]}
                        PyDict_SetItem(intersections, vertex, point)
                    else:
                        cython.cast(list, cython.cast(dict, cython.cast(object, held))["v"]).append(
                            v_edge
                        )
                        cython.cast(list, cython.cast(dict, cython.cast(object, held))["h"]).append(
                            h_edge
                        )
        return intersections
    finally:
        free(verticals)
        free(values)
        free(places)


@cython.cfunc
def edge_numbers(edge: dict, keys: tuple) -> cython.bint:
    # Whether each of keys is in edge as a float other than NaN or an int within 2**52.
    value = cython.declare(cython.double)
    for key in keys:
        if not dict_number(edge, cython.cast(str, key), cython.address(value)):
            return False
    return True


@cython.cfunc
def optional_numbers(edge: dict, key: str, keys: tuple) -> cython.bint:
    # Whether, when key is in edge, each of keys is in it as such a number.
    if PyDict_GetItemWithError(edge, key) is cython.NULL:
        return True
    return edge_numbers(edge, keys)


@cython.cfunc
def snapped(items: list, attr: str, tolerance: cython.double, vertical: cython.bint) -> object:
    """The facade's snap_objects(items, attr, tolerance): cluster_by's clusters of the
    items' attr, a value joining the distinct value before it when value <= previous +
    tolerance, the items of each in their order; each item moved, by move_object, by the
    mean of its cluster's values (Python's sum of them, over their number) less its own,
    along x (x0 and x1) for x0, or along y (top, bottom, doctop, and y0 and y1 the other way)
    for top. The values are numbers the doubles compare exactly; the arithmetic is Python's.
    """
    count: cython.Py_ssize_t = len(items)
    result: list = []
    if count == 0:
        return result
    keyed: cython.pointer[Keyed] = cython.NULL
    group_of: cython.p_Py_ssize_t = cython.NULL
    index: cython.Py_ssize_t
    position: cython.Py_ssize_t
    group: cython.Py_ssize_t
    last = cython.declare(cython.double)
    value = cython.declare(cython.double)
    try:
        keyed = cython.cast(cython.pointer[Keyed], malloc((count + 1) * cython.sizeof(Keyed)))
        group_of = cython.cast(
            cython.p_Py_ssize_t, malloc((count + 1) * cython.sizeof(cython.Py_ssize_t))
        )
        if keyed is cython.NULL or group_of is cython.NULL:
            return None
        for index in range(count):
            dict_number(cython.cast(dict, items[index]), attr, cython.address(value))
            keyed[index].a = value
            keyed[index].b = 0.0
            keyed[index].c = 0.0
            keyed[index].d = 0.0
            keyed[index].index = index
        sort_keyed(keyed, count)
        group = 0
        last = keyed[0].a
        for position in range(count):
            value = keyed[position].a
            if value != last:
                if not value <= last + tolerance:
                    group += 1
                last = value
            group_of[keyed[position].index] = group
        # The items by cluster, each cluster's in their order.
        for index in range(count):
            keyed[index].a = cython.cast(cython.double, group_of[index])
            keyed[index].b = 0.0
            keyed[index].index = index
        sort_keyed(keyed, count)
        start: cython.Py_ssize_t = 0
        end: cython.Py_ssize_t
        while start < count:
            end = start + 1
            while end < count and keyed[end].a == keyed[start].a:
                end += 1
            values: list = []
            for position in range(start, end):
                values.append(cython.cast(dict, items[keyed[position].index])[attr])
            target = sum(values) / (end - start)
            for position in range(start, end):
                item: dict = items[keyed[position].index]
                delta = target - item[attr]
                moved: dict = item.copy()
                if vertical:
                    moved["top"] = moved["top"] + delta
                    moved["bottom"] = moved["bottom"] + delta
                    if "doctop" in moved:
                        moved["doctop"] = moved["doctop"] + delta
                    if "y0" in moved:
                        moved["y0"] = moved["y0"] - delta
                        moved["y1"] = moved["y1"] - delta
                else:
                    moved["x0"] = moved["x0"] + delta
                    moved["x1"] = moved["x1"] + delta
                result.append(moved)
            start = end
        return result
    finally:
        free(keyed)
        free(group_of)


H_KEYS = cython.declare(tuple, ("x0", "x1", "top", "bottom"))
Y_KEYS = cython.declare(tuple, ("y0", "y1"))
DOCTOP_KEYS = cython.declare(tuple, ("doctop",))
Y0_KEYS = cython.declare(tuple, ("y0",))


def plumber_merge_edges(
    edges: object,
    snap_x_tolerance: object,
    snap_y_tolerance: object,
    join_x_tolerance: object,
    join_y_tolerance: object,
):
    """The facade's merge_edges: when either snap tolerance is above 0, the vertical edges
    snapped on x0 and the horizontal ones on top (see snapped), the vertical ones first;
    then the edges grouped by orientation, "h" first, and by top or x0, and each group, by
    x0 or top, joined where an edge starts within the tolerance of the end (x1 or bottom) of
    the one before, the one before extended to its end, if further, by resize_object.

    None, for the Python loop, unless edges is a list of dicts with an orientation of "h" or
    "v" whose x0, x1, top, bottom, doctop, y0 and y1, as each step reads them, are floats
    other than NaN or ints within 2**52, as the tolerances are, and no snapped edge's
    coordinate is NaN.
    """
    if type(edges) is not list:
        return None
    sx = cython.declare(cython.double)
    sy = cython.declare(cython.double)
    jx = cython.declare(cython.double)
    jy = cython.declare(cython.double)
    if not (
        exact_number(snap_x_tolerance, cython.address(sx))
        and exact_number(snap_y_tolerance, cython.address(sy))
        and exact_number(join_x_tolerance, cython.address(jx))
        and exact_number(join_y_tolerance, cython.address(jy))
    ):
        return None
    snap: cython.bint = sx > 0 or sy > 0
    verticals: list = []
    horizontals: list = []
    for edge in cython.cast(list, edges):
        if type(edge) is not dict:
            return None
        found: cython.pointer[PyObject] = PyDict_GetItemWithError(
            cython.cast(dict, edge), "orientation"
        )
        if found is cython.NULL or type(cython.cast(object, found)) is not str:
            return None
        if not edge_numbers(cython.cast(dict, edge), H_KEYS):
            return None
        if cython.cast(str, cython.cast(object, found)) == "v":
            if not optional_numbers(cython.cast(dict, edge), "y0", Y0_KEYS):
                return None
            verticals.append(edge)
        elif cython.cast(str, cython.cast(object, found)) == "h":
            if not (
                optional_numbers(cython.cast(dict, edge), "y0", Y_KEYS)
                and optional_numbers(cython.cast(dict, edge), "doctop", DOCTOP_KEYS)
            ):
                return None
            horizontals.append(edge)
        else:
            return None
    values: list
    if snap:
        snapped_v = snapped(verticals, "x0", sx, False)
        snapped_h = snapped(horizontals, "top", sy, True)
        if snapped_v is None or snapped_h is None:
            return None
        values = snapped_v + snapped_h
    else:
        values = list(cython.cast(list, edges))

    count: cython.Py_ssize_t = len(values)
    keyed: cython.pointer[Keyed] = cython.NULL
    members: cython.pointer[Keyed] = cython.NULL
    index: cython.Py_ssize_t
    position: cython.Py_ssize_t
    value = cython.declare(cython.double)
    start_value = cython.declare(cython.double)
    end_value = cython.declare(cython.double)
    try:
        keyed = cython.cast(cython.pointer[Keyed], malloc((2 * count + 1) * cython.sizeof(Keyed)))
        if keyed is cython.NULL:
            return None
        members = keyed + count
        # Grouped by (orientation, top or x0), "h" before "v", ties in their order.
        for index in range(count):
            edge = values[index]
            vertical: cython.bint = cython.cast(dict, edge)["orientation"] == "v"
            if not (
                dict_number(
                    cython.cast(dict, edge), "x0" if vertical else "top", cython.address(value)
                )
                and edge_numbers(cython.cast(dict, edge), H_KEYS)
            ):
                return None
            keyed[index].a = 1.0 if vertical else 0.0
            keyed[index].b = value
            keyed[index].c = 0.0
            keyed[index].d = 0.0
            keyed[index].index = index
        sort_keyed(keyed, count)
        result: list = []
        first: cython.Py_ssize_t = 0
        last: cython.Py_ssize_t
        size: cython.Py_ssize_t
        tolerance: cython.double
        while first < count:
            last = first + 1
            while (
                last < count and keyed[last].a == keyed[first].a and keyed[last].b == keyed[first].b
            ):
                last += 1
            vertical = keyed[first].a == 1.0
            start_key: str = "top" if vertical else "x0"
            end_key: str = "bottom" if vertical else "x1"
            tolerance = jy if vertical else jx
            # The group by its start, ties in the group's order.
            size = last - first
            for position in range(size):
                edge = values[keyed[first + position].index]
                dict_number(cython.cast(dict, edge), start_key, cython.address(value))
                members[position].a = value
                members[position].b = 0.0
                members[position].c = 0.0
                members[position].d = 0.0
                members[position].index = keyed[first + position].index
            sort_keyed(members, size)
            joined: list = []
            for position in range(size):
                edge = values[members[position].index]
                start_value = members[position].a
                if len(joined) > 0 and start_value <= end_value + tolerance:
                    dict_number(cython.cast(dict, edge), end_key, cython.address(value))
                    if value > end_value:
                        joined[len(joined) - 1] = resized(
                            joined[len(joined) - 1], end_key, cython.cast(dict, edge)[end_key]
                        )
                        end_value = value
                else:
                    joined.append(edge)
                    dict_number(cython.cast(dict, edge), end_key, cython.address(end_value))
            result.extend(joined)
            first = last
        return result
    finally:
        free(keyed)


@cython.cfunc
def resized(edge: dict, key: str, value: object) -> dict:
    # The facade's resize_object(edge, key, value) for key x1 or bottom.
    result: dict = edge.copy()
    old = result[key]
    result[key] = value
    if key == "x1":
        result["width"] = result["x1"] - result["x0"]
    else:
        result["height"] = result["bottom"] - result["top"]
        if "y0" in result:
            result["y0"] = result["y0"] + (old - value)
    return result


@cython.cfunc
@cython.exceptval(check=False)
def cluster_order(
    values: cython.p_double,
    count: cython.Py_ssize_t,
    tolerance: cython.double,
    keyed: cython.pointer[Keyed],
    order: cython.p_Py_ssize_t,
    group_of: cython.p_Py_ssize_t,
) -> cython.Py_ssize_t:
    """cluster_objects(items, key, tolerance) for items whose keys are values: order gets
    the items' indexes by cluster, each cluster's in the items' order, and group_of each
    item's cluster number. A distinct value joins the cluster of the distinct value before
    it when value <= last + tolerance (make_cluster_dict's cluster_list; a tolerance of 0
    leaves each value its own). Returns the number of clusters."""
    index: cython.Py_ssize_t
    group: cython.Py_ssize_t = 0
    last: cython.double = 0.0
    value: cython.double
    for index in range(count):
        keyed[index].a = values[index]
        keyed[index].b = 0.0
        keyed[index].c = 0.0
        keyed[index].d = 0.0
        keyed[index].index = index
    sort_keyed(keyed, count)
    for index in range(count):
        value = keyed[index].a
        if index == 0:
            last = value
        elif value != last:
            if tolerance == 0.0 or not (value <= last + tolerance):
                group += 1
            last = value
        group_of[keyed[index].index] = group
    for index in range(count):
        keyed[index].a = cython.cast(cython.double, group_of[index])
        keyed[index].index = index
    sort_keyed(keyed, count)
    for index in range(count):
        order[index] = keyed[index].index
    return group + 1 if count > 0 else 0


@cython.cfunc
@cython.exceptval(check=False)
def members_box(
    order: cython.p_Py_ssize_t,
    start: cython.Py_ssize_t,
    end: cython.Py_ssize_t,
    x0: cython.p_double,
    top: cython.p_double,
    x1: cython.p_double,
    bottom: cython.p_double,
    out: cython.p_double,
) -> cython.void:
    # objects_to_bbox of the items order[start:end]: bbox_union keeps the first least x0
    # and top and the first greatest x1 and bottom, as min and max do.
    index: cython.Py_ssize_t
    item: cython.Py_ssize_t = order[start]
    out[0] = x0[item]
    out[1] = top[item]
    out[2] = x1[item]
    out[3] = bottom[item]
    for index in range(start + 1, end):
        item = order[index]
        if x0[item] < out[0]:
            out[0] = x0[item]
        if top[item] < out[1]:
            out[1] = top[item]
        if x1[item] > out[2]:
            out[2] = x1[item]
        if bottom[item] > out[3]:
            out[3] = bottom[item]


@cython.cfunc
@cython.inline
@cython.exceptval(check=False)
def boxes_overlap(left: cython.p_double, right: cython.p_double) -> cython.bint:
    # Whether bbox_overlap(left, right) is not None.
    x0: cython.double = left[0] if not (right[0] > left[0]) else right[0]
    top: cython.double = left[1] if not (right[1] > left[1]) else right[1]
    x1: cython.double = left[2] if not (right[2] < left[2]) else right[2]
    bottom: cython.double = left[3] if not (right[3] < left[3]) else right[3]
    return not (x1 < x0 or bottom < top or (x1 == x0 and bottom == top))


def plumber_word_edges(words: object, word_threshold: object, vertical: cython.bint):
    """The facade's words_to_edges_v (vertical) or words_to_edges_h: the edges at which at
    least word_threshold words align, from the clusters of their x0s, x1s and centers,
    (x0 + x1) / 2, or of their tops, each within 1.

    None, for the Python loop, unless words is a list of dicts whose x0, x1, top and bottom
    are floats other than NaN or ints within 2**52, no center is NaN, and word_threshold is
    such a number.
    """
    if type(words) is not list:
        return None
    threshold = cython.declare(cython.double)
    if not exact_number(word_threshold, cython.address(threshold)):
        return None
    count: cython.Py_ssize_t = len(cython.cast(list, words))
    numbers: cython.p_double = cython.NULL
    work: cython.p_Py_ssize_t = cython.NULL
    keyed: cython.pointer[Keyed] = cython.NULL
    index: cython.Py_ssize_t
    for index in range(count):
        word = cython.cast(list, words)[index]
        if type(word) is not dict or not edge_numbers(cython.cast(dict, word), H_KEYS):
            return None
    try:
        # x0, x1, top, bottom, center, then four for each cluster's box.
        numbers = cython.cast(
            cython.p_double, malloc((5 * count + 12 * count + 1) * cython.sizeof(cython.double))
        )
        # Three orders and their group numbers, then cluster starts and ends.
        work = cython.cast(
            cython.p_Py_ssize_t,
            malloc((6 * count + 6 * count + 1) * cython.sizeof(cython.Py_ssize_t)),
        )
        keyed = cython.cast(cython.pointer[Keyed], malloc((3 * count + 1) * cython.sizeof(Keyed)))
        if numbers is cython.NULL or work is cython.NULL or keyed is cython.NULL:
            return None
        x0: cython.p_double = numbers
        x1: cython.p_double = x0 + count
        top: cython.p_double = x1 + count
        bottom: cython.p_double = top + count
        center: cython.p_double = bottom + count
        boxes: cython.p_double = center + count
        for index in range(count):
            word = cython.cast(list, words)[index]
            dict_number(cython.cast(dict, word), "x0", x0 + index)
            dict_number(cython.cast(dict, word), "x1", x1 + index)
            dict_number(cython.cast(dict, word), "top", top + index)
            dict_number(cython.cast(dict, word), "bottom", bottom + index)
            center[index] = (x0[index] + x1[index]) / 2.0
            if isnan(center[index]):
                return None
        orders: cython.p_Py_ssize_t = work
        groups: cython.p_Py_ssize_t = orders + 3 * count
        starts: cython.p_Py_ssize_t = groups + 3 * count
        ends: cython.p_Py_ssize_t = starts + 3 * count
        clusters: cython.Py_ssize_t = 0
        key: cython.Py_ssize_t
        keys: cython.Py_ssize_t = 3 if vertical else 1
        position: cython.Py_ssize_t
        found: cython.Py_ssize_t
        for key in range(keys):
            order: cython.p_Py_ssize_t = orders + key * count
            group_of: cython.p_Py_ssize_t = groups + key * count
            values: cython.p_double = (
                (x0 if key == 0 else (x1 if key == 1 else center)) if vertical else top
            )
            found = cluster_order(values, count, 1.0, keyed, order, group_of)
            # Each cluster's run of order, in cluster order.
            position = 0
            for index in range(found):
                starts[clusters + index] = key * count + position
                while position < count and group_of[order[position]] == index:
                    position += 1
                ends[clusters + index] = key * count + position
            clusters += found

        result: list = []
        kept: cython.Py_ssize_t = 0
        if vertical:
            # Largest first, ties in their order; those of at least word_threshold words,
            # each box kept unless it overlaps one kept before it.
            for index in range(clusters):
                keyed[index].a = -cython.cast(cython.double, ends[index] - starts[index])
                keyed[index].b = 0.0
                keyed[index].c = 0.0
                keyed[index].d = 0.0
                keyed[index].index = index
            sort_keyed(keyed, clusters)
            for position in range(clusters):
                index = keyed[position].index
                if not (cython.cast(cython.double, ends[index] - starts[index]) >= threshold):
                    continue
                box: cython.p_double = boxes + 4 * kept
                members_box(orders, starts[index], ends[index], x0, top, x1, bottom, box)
                overlapping: cython.bint = False
                for found in range(kept):
                    if boxes_overlap(box, boxes + 4 * found):
                        overlapping = True
                        break
                if not overlapping:
                    kept += 1
            if kept == 0:
                return result
            # By x0, ties in their order.
            for index in range(kept):
                keyed[index].a = boxes[4 * index]
                keyed[index].b = 0.0
                keyed[index].c = 0.0
                keyed[index].d = 0.0
                keyed[index].index = index
            sort_keyed(keyed, kept)
            max_x1: cython.double = boxes[4 * keyed[0].index + 2]
            min_top: cython.double = boxes[4 * keyed[0].index + 1]
            max_bottom: cython.double = boxes[4 * keyed[0].index + 3]
            for position in range(1, kept):
                box = boxes + 4 * keyed[position].index
                if box[2] > max_x1:
                    max_x1 = box[2]
                if box[1] < min_top:
                    min_top = box[1]
                if box[3] > max_bottom:
                    max_bottom = box[3]
            for position in range(kept):
                box = boxes + 4 * keyed[position].index
                result.append(
                    {
                        "x0": box[0],
                        "x1": box[0],
                        "top": min_top,
                        "bottom": max_bottom,
                        "height": max_bottom - min_top,
                        "orientation": "v",
                    }
                )
            result.append(
                {
                    "x0": max_x1,
                    "x1": max_x1,
                    "top": min_top,
                    "bottom": max_bottom,
                    "height": max_bottom - min_top,
                    "orientation": "v",
                }
            )
            return result

        # The clusters of at least word_threshold words, in cluster order.
        for index in range(clusters):
            if cython.cast(cython.double, ends[index] - starts[index]) >= threshold:
                members_box(
                    orders, starts[index], ends[index], x0, top, x1, bottom, boxes + 4 * kept
                )
                kept += 1
        if kept == 0:
            return result
        min_x0: cython.double = boxes[0]
        h_max_x1: cython.double = boxes[2]
        for index in range(1, kept):
            if boxes[4 * index] < min_x0:
                min_x0 = boxes[4 * index]
            if boxes[4 * index + 2] > h_max_x1:
                h_max_x1 = boxes[4 * index + 2]
        for index in range(kept):
            result.append(
                {
                    "x0": min_x0,
                    "x1": h_max_x1,
                    "top": boxes[4 * index + 1],
                    "bottom": boxes[4 * index + 1],
                    "width": h_max_x1 - min_x0,
                    "orientation": "h",
                }
            )
            result.append(
                {
                    "x0": min_x0,
                    "x1": h_max_x1,
                    "top": boxes[4 * index + 3],
                    "bottom": boxes[4 * index + 3],
                    "width": h_max_x1 - min_x0,
                    "orientation": "h",
                }
            )
        return result
    finally:
        free(numbers)
        free(work)
        free(keyed)


def plumber_cell_groups(cells: object, axis: cython.Py_ssize_t):
    """Table._get_rows_or_cols' cells of each row (axis 0) or column (axis 1): the cells
    grouped by cell[1 - axis], in order of it, each group a list with a slot for each
    distinct cell[axis] of all the cells, in order, holding the group's last cell (sorted
    by (cell[1 - axis], cell[axis]), ties in their order) with that value, or None.

    None, for the Python loop, unless cells is a list of tuples of four whose first two are
    floats other than NaN or ints within 2**52.
    """
    if type(cells) is not list or (axis != 0 and axis != 1):
        return None
    count: cython.Py_ssize_t = len(cython.cast(list, cells))
    index: cython.Py_ssize_t
    value = cython.declare(cython.double)
    for index in range(count):
        cell = cython.cast(list, cells)[index]
        if type(cell) is not tuple or len(cython.cast(tuple, cell)) != 4:
            return None
        if not (
            exact_number(cython.cast(tuple, cell)[0], cython.address(value))
            and exact_number(cython.cast(tuple, cell)[1], cython.address(value))
        ):
            return None
    result: list = []
    if count == 0:
        return result
    keyed: cython.pointer[Keyed] = cython.NULL
    column_of: cython.p_Py_ssize_t = cython.NULL
    position: cython.Py_ssize_t
    columns: cython.Py_ssize_t = 0
    try:
        keyed = cython.cast(cython.pointer[Keyed], malloc((count + 1) * cython.sizeof(Keyed)))
        column_of = cython.cast(
            cython.p_Py_ssize_t, malloc((count + 1) * cython.sizeof(cython.Py_ssize_t))
        )
        if keyed is cython.NULL or column_of is cython.NULL:
            return None
        # The distinct cell[axis] values, in order: each cell's slot.
        for index in range(count):
            exact_number(
                cython.cast(tuple, cython.cast(list, cells)[index])[axis], cython.address(value)
            )
            keyed[index].a = value
            keyed[index].b = 0.0
            keyed[index].c = 0.0
            keyed[index].d = 0.0
            keyed[index].index = index
        sort_keyed(keyed, count)
        for position in range(count):
            if position > 0 and keyed[position].a != keyed[position - 1].a:
                columns += 1
            column_of[keyed[position].index] = columns
        columns += 1
        # The cells by (cell[1 - axis], cell[axis]), ties in their order.
        for index in range(count):
            cell = cython.cast(list, cells)[index]
            exact_number(cython.cast(tuple, cell)[1 - axis], cython.address(keyed[index].a))
            exact_number(cython.cast(tuple, cell)[axis], cython.address(keyed[index].b))
            keyed[index].index = index
        sort_keyed(keyed, count)
        position = 0
        while position < count:
            row: list = [None] * columns
            first: cython.Py_ssize_t = position
            while position < count and keyed[position].a == keyed[first].a:
                index = keyed[position].index
                row[column_of[index]] = cython.cast(list, cells)[index]
                position += 1
            result.append(row)
        return result
    finally:
        free(keyed)
        free(column_of)


@cython.cfunc
@cython.inline
@cython.exceptval(check=False)
def row_before(
    rows: cython.p_double, width: cython.Py_ssize_t, p: cython.Py_ssize_t, q: cython.Py_ssize_t
) -> cython.bint:
    # Whether row p is before row q: by their values in turn, then by p and q.
    k: cython.Py_ssize_t
    for k in range(width):
        if rows[p * width + k] != rows[q * width + k]:
            return rows[p * width + k] < rows[q * width + k]
    return p < q


@cython.cfunc
@cython.exceptval(check=False)
def sort_rows(
    order: cython.p_Py_ssize_t,
    scratch: cython.p_Py_ssize_t,
    count: cython.Py_ssize_t,
    rows: cython.p_double,
    width: cython.Py_ssize_t,
) -> cython.void:
    # order, holding 0 to count - 1, sorted by row_before: a merge sort, bottom up.
    run: cython.Py_ssize_t = 1
    low: cython.Py_ssize_t
    middle: cython.Py_ssize_t
    high: cython.Py_ssize_t
    i: cython.Py_ssize_t
    j: cython.Py_ssize_t
    k: cython.Py_ssize_t
    source: cython.p_Py_ssize_t = order
    target: cython.p_Py_ssize_t = scratch
    swap: cython.p_Py_ssize_t
    while run < count:
        low = 0
        while low < count:
            middle = low + run if low + run < count else count
            high = low + 2 * run if low + 2 * run < count else count
            i = low
            j = middle
            k = low
            while i < middle and j < high:
                if row_before(rows, width, source[j], source[i]):
                    target[k] = source[j]
                    j += 1
                else:
                    target[k] = source[i]
                    i += 1
                k += 1
            while i < middle:
                target[k] = source[i]
                i += 1
                k += 1
            while j < high:
                target[k] = source[j]
                j += 1
                k += 1
            low = high
        swap = source
        source = target
        target = swap
        run *= 2
    if source is not order:
        memcpy(order, source, count * cython.sizeof(cython.Py_ssize_t))


def plumber_dedupe_chars(chars: object, tolerance: object, names: object):
    """The facade's dedupe_chars of a list: the chars grouped by their values of names
    ("upright", "text" and the extra attrs), each group clustered by doctop and each of
    those by x0, within tolerance, as cluster_objects does, and of each cluster the first
    char of the least (doctop, x0); in the order of chars.index, which finds, among the
    chars at a char's (doctop, x0), the first that is it or == it.

    None, for the Python loop, unless chars is a list of dicts, names a tuple of strs, each
    name's values all strs or all floats other than NaN, bools and ints within 2**52, the
    doctops and x0s such numbers, and the tolerance one too.
    """
    if type(chars) is not list or type(names) is not tuple:
        return None
    tol = cython.declare(cython.double)
    if not exact_number(tolerance, cython.address(tol)):
        return None
    width: cython.Py_ssize_t = len(cython.cast(tuple, names))
    for name in cython.cast(tuple, names):
        if type(name) is not str:
            return None
    count: cython.Py_ssize_t = len(cython.cast(list, chars))
    result: list = []
    if count == 0:
        return result
    rows: cython.p_double = cython.NULL
    work: cython.p_Py_ssize_t = cython.NULL
    keyed: cython.pointer[Keyed] = cython.NULL
    index: cython.Py_ssize_t
    k: cython.Py_ssize_t
    value = cython.declare(cython.double)
    found: cython.pointer[PyObject]
    # Each name's kind, 1 for numbers and 2 for strs, and its strs.
    kinds: list = [0] * width
    texts: list = [None] * width
    try:
        rows = cython.cast(
            cython.p_double, malloc(((width + 3) * count + 1) * cython.sizeof(cython.double))
        )
        work = cython.cast(
            cython.p_Py_ssize_t, malloc((8 * count + 1) * cython.sizeof(cython.Py_ssize_t))
        )
        keyed = cython.cast(cython.pointer[Keyed], malloc((count + 1) * cython.sizeof(Keyed)))
        if rows is cython.NULL or work is cython.NULL or keyed is cython.NULL:
            return None
        doctop: cython.p_double = rows + width * count
        x0: cython.p_double = doctop + count
        local: cython.p_double = x0 + count
        for index in range(count):
            char = cython.cast(list, chars)[index]
            if type(char) is not dict:
                return None
            if not (
                dict_number(cython.cast(dict, char), "doctop", doctop + index)
                and dict_number(cython.cast(dict, char), "x0", x0 + index)
            ):
                return None
            for k in range(width):
                found = PyDict_GetItemWithError(
                    cython.cast(dict, char), cython.cast(tuple, names)[k]
                )
                if found is cython.NULL:
                    return None
                item = cython.cast(object, found)
                if type(item) is str:
                    if kinds[k] == 1:
                        return None
                    if kinds[k] == 0:
                        kinds[k] = 2
                        texts[k] = {}
                    cython.cast(dict, texts[k])[item] = None
                elif type(item) is bool:
                    if kinds[k] == 2:
                        return None
                    kinds[k] = 1
                    rows[index * width + k] = 1.0 if item else 0.0
                elif exact_number(item, cython.address(value)):
                    if kinds[k] == 2:
                        return None
                    kinds[k] = 1
                    rows[index * width + k] = value
                else:
                    return None
        # A str's place among the name's strs, in Python's order of strs.
        for k in range(width):
            if kinds[k] == 2:
                places: dict = {
                    text: place for place, text in enumerate(sorted(cython.cast(dict, texts[k])))
                }
                for index in range(count):
                    rows[index * width + k] = cython.cast(
                        cython.Py_ssize_t,
                        places[
                            cython.cast(dict, cython.cast(list, chars)[index])[
                                cython.cast(tuple, names)[k]
                            ]
                        ],
                    )

        order: cython.p_Py_ssize_t = work
        scratch: cython.p_Py_ssize_t = order + count
        members: cython.p_Py_ssize_t = scratch + count
        y_order: cython.p_Py_ssize_t = members + count
        y_group: cython.p_Py_ssize_t = y_order + count
        x_order: cython.p_Py_ssize_t = y_group + count
        x_group: cython.p_Py_ssize_t = x_order + count
        kept: cython.p_Py_ssize_t = x_group + count
        kept_count: cython.Py_ssize_t = 0
        for index in range(count):
            order[index] = index
        sort_rows(order, scratch, count, rows, width)

        group_start: cython.Py_ssize_t = 0
        group_end: cython.Py_ssize_t
        size: cython.Py_ssize_t
        y_start: cython.Py_ssize_t
        y_end: cython.Py_ssize_t
        x_start: cython.Py_ssize_t
        x_end: cython.Py_ssize_t
        y_size: cython.Py_ssize_t
        same: cython.bint
        best: cython.Py_ssize_t
        candidate: cython.Py_ssize_t
        while group_start < count:
            # A group: the chars of equal values, in their order.
            group_end = group_start + 1
            while group_end < count:
                same = True
                for k in range(width):
                    if rows[order[group_end] * width + k] != rows[order[group_start] * width + k]:
                        same = False
                        break
                if not same:
                    break
                group_end += 1
            size = group_end - group_start
            for index in range(size):
                members[index] = order[group_start + index]
                local[index] = doctop[members[index]]
            cluster_order(local, size, tol, keyed, y_order, y_group)
            y_start = 0
            while y_start < size:
                y_end = y_start + 1
                while y_end < size and y_group[y_order[y_end]] == y_group[y_order[y_start]]:
                    y_end += 1
                # The y cluster's chars, in their order, clustered by x0; y_order now holds
                # places in members, x_order places in the cluster.
                y_size = y_end - y_start
                for index in range(y_size):
                    local[index] = x0[members[y_order[y_start + index]]]
                cluster_order(local, y_size, tol, keyed, x_order, x_group)
                x_start = 0
                while x_start < y_size:
                    x_end = x_start + 1
                    while x_end < y_size and x_group[x_order[x_end]] == x_group[x_order[x_start]]:
                        x_end += 1
                    best = members[y_order[y_start + x_order[x_start]]]
                    for index in range(x_start + 1, x_end):
                        candidate = members[y_order[y_start + x_order[index]]]
                        if doctop[candidate] < doctop[best] or (
                            doctop[candidate] == doctop[best] and x0[candidate] < x0[best]
                        ):
                            best = candidate
                    kept[kept_count] = best
                    kept_count += 1
                    x_start = x_end
                y_start = y_end
            group_start = group_end

        # chars.index of each kept char: the chars at its (doctop, x0), in their order,
        # compared with it as the Python loop does.
        for index in range(count):
            keyed[index].a = doctop[index]
            keyed[index].b = x0[index]
            keyed[index].c = 0.0
            keyed[index].d = 0.0
            keyed[index].index = index
        sort_keyed(keyed, count)
        run_of: cython.p_Py_ssize_t = members
        position: cython.Py_ssize_t
        for position in range(count):
            if (
                position > 0
                and keyed[position].a == keyed[position - 1].a
                and keyed[position].b == keyed[position - 1].b
            ):
                run_of[keyed[position].index] = run_of[keyed[position - 1].index]
            else:
                run_of[keyed[position].index] = position
        found_at: cython.p_Py_ssize_t = scratch
        for index in range(kept_count):
            char = cython.cast(list, chars)[kept[index]]
            position = run_of[kept[index]]
            while True:
                other = cython.cast(list, chars)[keyed[position].index]
                if other is char or other == char:
                    found_at[index] = keyed[position].index
                    break
                position += 1
        for index in range(kept_count):
            keyed[index].a = cython.cast(cython.double, found_at[index])
            keyed[index].b = 0.0
            keyed[index].c = 0.0
            keyed[index].d = 0.0
            keyed[index].index = index
        sort_keyed(keyed, kept_count)
        for index in range(kept_count):
            result.append(cython.cast(list, chars)[kept[keyed[index].index]])
        return result
    finally:
        free(rows)
        free(work)
        free(keyed)
