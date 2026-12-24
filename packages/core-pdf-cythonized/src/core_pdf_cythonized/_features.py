# SPDX-License-Identifier: AGPL-3.0-only

import cython
from cython.cimports.core_pdf_cythonized._features import GRID_HEIGHT, GRID_WIDTH
from cython.cimports.cpython.mem import PyMem_Free, PyMem_Malloc
from cython.cimports.cpython.ref import Py_INCREF
from cython.cimports.cpython.tuple import PyTuple_New, PyTuple_SET_ITEM
from cython.cimports.libc.math import isfinite, rint

CELL_X_SCALE = cython.declare(cython.double, GRID_WIDTH - 1)
CELL_Y_SCALE = cython.declare(cython.double, GRID_HEIGHT - 1)


def cell_distance_map(cells: tuple):
    """The city-block distance from each cell of the 18 x 24 feature grid to the nearest
    of cells, capped at 42, row-major. Cells outside the grid are ignored."""
    if not cells:
        return ()
    # Pure mode lists C array dimensions innermost first:
    # this is long long[GRID_HEIGHT][GRID_WIDTH].
    distances = cython.declare(cython.longlong[GRID_WIDTH][GRID_HEIGHT])
    limit: cython.longlong = GRID_WIDTH + GRID_HEIGHT
    best: cython.longlong
    x: cython.Py_ssize_t
    y: cython.Py_ssize_t
    for y in range(GRID_HEIGHT):
        for x in range(GRID_WIDTH):
            distances[y][x] = limit
    for cell in cells:
        x = cell[0]
        y = cell[1]
        if 0 <= x < GRID_WIDTH and 0 <= y < GRID_HEIGHT:
            distances[y][x] = 0
    for y in range(GRID_HEIGHT):
        best = distances[y][0]
        for x in range(1, GRID_WIDTH):
            best = best + 1 if best + 1 < distances[y][x] else distances[y][x]
            distances[y][x] = best
        best = distances[y][GRID_WIDTH - 1]
        for x in range(GRID_WIDTH - 2, -1, -1):
            best = best + 1 if best + 1 < distances[y][x] else distances[y][x]
            distances[y][x] = best
    for x in range(GRID_WIDTH):
        best = distances[0][x]
        for y in range(1, GRID_HEIGHT):
            best = best + 1 if best + 1 < distances[y][x] else distances[y][x]
            distances[y][x] = best
        best = distances[GRID_HEIGHT - 1][x]
        for y in range(GRID_HEIGHT - 2, -1, -1):
            best = best + 1 if best + 1 < distances[y][x] else distances[y][x]
            distances[y][x] = best
    result = PyTuple_New(GRID_WIDTH * GRID_HEIGHT)
    value: object
    for y in range(GRID_HEIGHT):
        for x in range(GRID_WIDTH):
            value = distances[y][x]
            Py_INCREF(value)
            PyTuple_SET_ITEM(result, y * GRID_WIDTH + x, value)
    return result


def glyph_feature_cells(contours):
    """The occupied cells of glyph contours scaled onto the 18 x 24 feature grid,
    sorted by column then row, with the unclamped-to-one bbox width and height.

    Returns () when there are no points, or None for a non-finite coordinate,
    which the caller measures in Python.
    """
    # Pure mode lists C array dimensions innermost first:
    # this is bint[GRID_WIDTH][GRID_HEIGHT].
    occupied = cython.declare(cython.bint[GRID_HEIGHT][GRID_WIDTH])
    total: cython.Py_ssize_t = 0
    index: cython.Py_ssize_t = 0
    x: cython.Py_ssize_t
    y: cython.Py_ssize_t
    min_x: cython.double = 0.0
    min_y: cython.double = 0.0
    max_x: cython.double = 0.0
    max_y: cython.double = 0.0
    px: cython.double
    py: cython.double
    width: cython.double
    height: cython.double
    cell_x: cython.double
    cell_y: cython.double
    xs: cython.p_double
    ys: cython.p_double
    for contour in contours:
        total += len(contour)
    if total == 0:
        return ()
    xs = cython.cast(cython.p_double, PyMem_Malloc(total * cython.sizeof(cython.double)))
    ys = cython.cast(cython.p_double, PyMem_Malloc(total * cython.sizeof(cython.double)))
    if xs == cython.NULL or ys == cython.NULL:
        PyMem_Free(xs)
        PyMem_Free(ys)
        raise MemoryError()
    try:
        for contour in contours:
            for point in contour:
                px, py = point
                if not isfinite(px) or not isfinite(py):
                    return None
                xs[index] = px
                ys[index] = py
                index += 1
        min_x = max_x = xs[0]
        min_y = max_y = ys[0]
        for index in range(1, total):
            if xs[index] < min_x:
                min_x = xs[index]
            if xs[index] > max_x:
                max_x = xs[index]
            if ys[index] < min_y:
                min_y = ys[index]
            if ys[index] > max_y:
                max_y = ys[index]
        width = max_x - min_x
        if width < 1.0:
            width = 1.0
        height = max_y - min_y
        if height < 1.0:
            height = 1.0
        for x in range(GRID_WIDTH):
            for y in range(GRID_HEIGHT):
                occupied[x][y] = False
        for index in range(total):
            # Points far enough apart make width or height infinite, and the cell of a
            # point then no number: those are left out, not cast to an index.
            cell_x = rint((xs[index] - min_x) / width * CELL_X_SCALE)
            cell_y = rint((ys[index] - min_y) / height * CELL_Y_SCALE)
            if not (0.0 <= cell_x <= CELL_X_SCALE and 0.0 <= cell_y <= CELL_Y_SCALE):
                continue
            x = cython.cast(cython.Py_ssize_t, cell_x)
            y = cython.cast(cython.Py_ssize_t, cell_y)
            occupied[x][y] = True
    finally:
        PyMem_Free(xs)
        PyMem_Free(ys)
    cells = []
    for x in range(GRID_WIDTH):
        for y in range(GRID_HEIGHT):
            if occupied[x][y]:
                cells.append((x, y))
    return (tuple(cells), width, height)
