# SPDX-License-Identifier: AGPL-3.0-only

import cython
import numpy
from cython.cimports.core_pdf_cythonized._pymath import check_integral
from cython.cimports.core_pdf_cythonized._supersample import SAMPLES
from cython.cimports.cpython.mem import PyMem_Free, PyMem_Malloc
from cython.cimports.libc.math import ceil
from cython.cimports.libc.stdlib import qsort
from cython.cimports.libc.string import memset

Crossing = cython.struct(x=cython.double, direction=cython.int)
# An edge waiting to join the active list, by its high y.
Pending = cython.struct(high=cython.double, index=cython.Py_ssize_t)


@cython.cfunc
@cython.nogil
@cython.exceptval(check=False)
def compare_crossings(
    left: cython.pointer[cython.const[cython.void]],
    right: cython.pointer[cython.const[cython.void]],
) -> cython.int:
    a: cython.double = cython.cast(cython.pointer[cython.const[Crossing]], left).x
    b: cython.double = cython.cast(cython.pointer[cython.const[Crossing]], right).x
    return (a > b) - (a < b)


@cython.cfunc
@cython.nogil
@cython.exceptval(check=False)
def compare_pending(
    left: cython.pointer[cython.const[cython.void]],
    right: cython.pointer[cython.const[cython.void]],
) -> cython.int:
    """Highest first; ties by index, so the order does not depend on qsort."""
    a: cython.pointer[cython.const[Pending]] = cython.cast(
        cython.pointer[cython.const[Pending]], left
    )
    b: cython.pointer[cython.const[Pending]] = cython.cast(
        cython.pointer[cython.const[Pending]], right
    )
    if a.high != b.high:
        return -1 if a.high > b.high else 1
    return (a.index > b.index) - (a.index < b.index)


@cython.cfunc
@cython.exceptval(-1, check=False)
def add_span(
    start_x: cython.double,
    end_x: cython.double,
    crop_x0: cython.double,
    scale: cython.double,
    ix0: cython.Py_ssize_t,
    ix1: cython.Py_ssize_t,
    deltas: cython.p_int,
    bounds: cython.p_Py_ssize_t,
) -> cython.int:
    """Add the span's samples to deltas, and widen bounds, the first and last delta it
    touched, to hold them."""
    span_start: cython.double = (start_x - crop_x0) * scale
    span_end: cython.double = (end_x - crop_x0) * scale
    offset: cython.double
    first: cython.double
    last: cython.double
    sx: cython.Py_ssize_t
    start: cython.Py_ssize_t
    end: cython.Py_ssize_t
    for sx in range(SAMPLES):
        offset = (sx + 0.5) / SAMPLES
        first = ceil(span_start - offset)
        last = ceil(span_end - offset)
        check_integral(first)
        check_integral(last)
        start = (
            ix0
            if first <= ix0
            else (ix1 if first >= ix1 else cython.cast(cython.Py_ssize_t, first))
        )
        end = ix1 if last >= ix1 else (ix0 if last <= ix0 else cython.cast(cython.Py_ssize_t, last))
        if end > start:
            deltas[start - ix0] += 1
            deltas[end - ix0] -= 1
            if start - ix0 < bounds[0]:
                bounds[0] = start - ix0
            if end - ix0 > bounds[1]:
                bounds[1] = end - ix0
    return 0


@cython.cfunc
@cython.exceptval(-1, check=False)
def add_sample_row(
    crossings: cython.pointer[Crossing],
    count: cython.Py_ssize_t,
    evenodd: cython.bint,
    crop_x0: cython.double,
    scale: cython.double,
    ix0: cython.Py_ssize_t,
    ix1: cython.Py_ssize_t,
    deltas: cython.p_int,
    bounds: cython.p_Py_ssize_t,
) -> cython.int:
    first: cython.double
    second: cython.double
    previous: cython.double
    index: cython.Py_ssize_t
    winding: cython.int
    delta: cython.int
    started: cython.bint
    if count == 0:
        return 0
    if count == 2:
        first = crossings[0].x
        second = crossings[1].x
        if second < first:
            first, second = second, first
        if second > first:
            add_span(first, second, crop_x0, scale, ix0, ix1, deltas, bounds)
        return 0
    qsort(crossings, count, cython.sizeof(Crossing), compare_crossings)
    if evenodd:
        index = 0
        while index + 1 < count:
            if crossings[index + 1].x > crossings[index].x:
                add_span(
                    crossings[index].x,
                    crossings[index + 1].x,
                    crop_x0,
                    scale,
                    ix0,
                    ix1,
                    deltas,
                    bounds,
                )
            index += 2
        return 0
    winding = 0
    started = False
    previous = 0.0
    index = 0
    while index < count:
        first = crossings[index].x
        if started and winding != 0 and first > previous:
            add_span(previous, first, crop_x0, scale, ix0, ix1, deltas, bounds)
        # The crossing at index is counted whatever its x: a NaN equals nothing, itself
        # included, and would otherwise never be passed.
        delta = crossings[index].direction
        index += 1
        while index < count and crossings[index].x == first:
            delta += crossings[index].direction
            index += 1
        winding += delta
        previous = first
        started = True
    return 0


def supersampled_coverage_plane(
    edges,
    crop_x0: cython.double,
    crop_y1: cython.double,
    scale: cython.double,
    ix0: cython.Py_ssize_t,
    iy0: cython.Py_ssize_t,
    ix1: cython.Py_ssize_t,
    iy1: cython.Py_ssize_t,
    evenodd: cython.bint,
):
    """Each pixel's count of the 4x4 sample points of it inside the edges' path, over the
    pixel box (ix0, iy0, ix1, iy1), cut to the rows and columns with any, with the first of
    each; None when none has any. A row costs the columns its spans reach, not the box's.

    A sample row's crossings are those of the edges active at it: the edges wait in order
    of their high y, join the active list once the rows fall below it, and leave it once
    the rows fall below their low y, so a row reads only the edges spanning it."""
    view: cython.const[cython.double][:, ::1] = numpy.ascontiguousarray(edges, dtype=numpy.float64)
    if view.shape[0] and view.shape[1] != 4:
        raise ValueError("edges must have four columns")
    total: cython.Py_ssize_t = view.shape[0]
    width: cython.Py_ssize_t = ix1 - ix0
    height: cython.Py_ssize_t = iy1 - iy0
    kept: cython.Py_ssize_t = 0
    i: cython.Py_ssize_t
    for i in range(total):
        if view[i, 1] != view[i, 3]:
            kept += 1
    if kept == 0 or width <= 0 or height <= 0:
        return None

    counts = numpy.zeros((height, width), dtype=numpy.uint8)
    out: cython.uchar[:, ::1] = counts
    segments: cython.p_double = cython.cast(
        cython.p_double, PyMem_Malloc(kept * 6 * cython.sizeof(cython.double))
    )
    crossings: cython.pointer[Crossing] = cython.cast(
        cython.pointer[Crossing], PyMem_Malloc(kept * cython.sizeof(Crossing))
    )
    pending: cython.pointer[Pending] = cython.cast(
        cython.pointer[Pending], PyMem_Malloc(kept * cython.sizeof(Pending))
    )
    active: cython.p_Py_ssize_t = cython.cast(
        cython.p_Py_ssize_t, PyMem_Malloc(kept * cython.sizeof(cython.Py_ssize_t))
    )
    deltas: cython.p_int = cython.cast(
        cython.p_int, PyMem_Malloc((width + 1) * cython.sizeof(cython.int))
    )
    if (
        segments == cython.NULL
        or crossings == cython.NULL
        or pending == cython.NULL
        or active == cython.NULL
        or deltas == cython.NULL
    ):
        PyMem_Free(segments)
        PyMem_Free(crossings)
        PyMem_Free(pending)
        PyMem_Free(active)
        PyMem_Free(deltas)
        raise MemoryError

    kept_index: cython.Py_ssize_t = 0
    row: cython.Py_ssize_t
    sample_row: cython.Py_ssize_t
    column: cython.Py_ssize_t
    crossing_count: cython.Py_ssize_t
    next_pending: cython.Py_ssize_t = 0
    pending_count: cython.Py_ssize_t = 0
    active_count: cython.Py_ssize_t = 0
    still_active: cython.Py_ssize_t
    a: cython.Py_ssize_t
    first_row: cython.Py_ssize_t = -1
    last_row: cython.Py_ssize_t = -1
    page_y: cython.double
    y0: cython.double
    y1: cython.double
    segment: cython.p_double
    running: cython.int
    covered: cython.bint
    spanned: cython.bint
    bounds = cython.declare(cython.Py_ssize_t[2])
    first_column: cython.Py_ssize_t = width
    last_column: cython.Py_ssize_t = -1
    falling: cython.bint = scale > 0.0
    try:
        for i in range(total):
            y0 = view[i, 1]
            y1 = view[i, 3]
            if y0 == y1:
                continue
            segment = segments + kept_index * 6
            segment[0] = view[i, 0]
            segment[1] = y0
            segment[2] = view[i, 2]
            segment[3] = y1
            segment[4] = y1 if y1 < y0 else y0
            segment[5] = y0 if y0 > y1 else y1
            # An edge with a coordinate that is not finite crosses no sample row: x - x is
            # 0 for a finite x and NaN for any other.
            if (
                segment[0] - segment[0] == 0.0
                and segment[1] - segment[1] == 0.0
                and segment[2] - segment[2] == 0.0
                and segment[3] - segment[3] == 0.0
            ):
                pending[pending_count].high = segment[5]
                pending[pending_count].index = kept_index
                pending_count += 1
            kept_index += 1
        qsort(pending, pending_count, cython.sizeof(Pending), compare_pending)
        memset(deltas, 0, (width + 1) * cython.sizeof(cython.int))
        bounds[0] = width + 1
        bounds[1] = -1

        for row in range(height):
            spanned = False
            for sample_row in range(SAMPLES):
                page_y = (
                    crop_y1
                    - (cython.cast(cython.double, iy0 + row) + (sample_row + 0.5) / SAMPLES) / scale
                )
                # The rows fall when the scale is positive: an edge whose high y is above this
                # row joins the active list, and one whose low y is above it has left it for
                # good. Otherwise every edge is active and keeps its place.
                while next_pending < pending_count and (
                    pending[next_pending].high > page_y or not falling
                ):
                    active[active_count] = pending[next_pending].index
                    active_count += 1
                    next_pending += 1
                crossing_count = 0
                still_active = 0
                for a in range(active_count):
                    segment = segments + active[a] * 6
                    if falling and segment[4] > page_y:
                        continue
                    active[still_active] = active[a]
                    still_active += 1
                    if not (segment[4] <= page_y < segment[5]):
                        continue
                    crossings[crossing_count].x = segment[0] + (
                        (page_y - segment[1])
                        / (segment[3] - segment[1])
                        * (segment[2] - segment[0])
                    )
                    crossings[crossing_count].direction = 1 if segment[3] > segment[1] else -1
                    crossing_count += 1
                active_count = still_active
                if crossing_count == 0:
                    continue
                spanned = True
                add_sample_row(
                    crossings, crossing_count, evenodd, crop_x0, scale, ix0, ix1, deltas, bounds
                )
            if not spanned:
                if falling and next_pending >= pending_count and active_count == 0:
                    break
                continue
            # The spans' deltas lie in bounds; the running count is 0 outside them.
            running = 0
            covered = False
            for column in range(bounds[0], bounds[1]):
                running += deltas[column]
                deltas[column] = 0
                out[row, column] = cython.cast(cython.uchar, running)
                if running:
                    covered = True
                    if column < first_column:
                        first_column = column
                    if column > last_column:
                        last_column = column
            if bounds[1] >= bounds[0]:
                deltas[bounds[1]] = 0
            bounds[0] = width + 1
            bounds[1] = -1
            if covered:
                if first_row < 0:
                    first_row = row
                last_row = row
    finally:
        PyMem_Free(segments)
        PyMem_Free(crossings)
        PyMem_Free(pending)
        PyMem_Free(active)
        PyMem_Free(deltas)

    if first_row < 0:
        return None
    return (
        numpy.ascontiguousarray(counts[first_row : last_row + 1, first_column : last_column + 1]),
        first_row,
        first_column,
    )
