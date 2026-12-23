# SPDX-License-Identifier: AGPL-3.0-only

import cython
from cython.cimports import numpy as cnp
from cython.cimports.core_pdf_cythonized._ndarray import (
    empty_float64,
    empty_float64_rows,
    float64_data,
    is_float64_vector,
    vector_length,
)
from cython.cimports.core_pdf_cythonized._outline import HAS_NAN, NEGATIVE_ZERO, POSITIVE_ZERO
from cython.cimports.libc.math import isfinite

cnp.import_array()


def outline_edges(xs: cython.double[::1], ys: cython.double[::1], spans):
    count: cython.Py_ssize_t = min(xs.shape[0], ys.shape[0])
    if not _spans_inside(spans, count):
        raise IndexError("outline span outside the columns")
    return _outline_edges(cython.address(xs[0]), cython.address(ys[0]), spans)


@cython.cfunc
def _outline_edges(
    xs: cython.p_const_double, ys: cython.p_const_double, spans, subtype=None
) -> tuple:
    start: cython.Py_ssize_t
    end: cython.Py_ssize_t
    i: cython.Py_ssize_t
    total: cython.Py_ssize_t = 0
    dropped: cython.bint = False
    closes: cython.bint
    kept: list = []

    for span in spans:
        start = span[0]
        end = span[1]
        if end > start and xs[start] == xs[end - 1] and ys[start] == ys[end - 1]:
            end -= 1
        if end - start >= 2:
            closes = xs[start] != xs[end - 1] or ys[start] != ys[end - 1]
            kept.append((start, end, closes))
            total += (end - start - 1) + (1 if closes else 0)
        else:
            dropped = True

    if not kept:
        return None, kept, dropped

    dims = cython.declare(cnp.npy_intp[2])
    dims[0] = total
    dims[1] = 4
    if subtype is not None and not dropped:
        edges = cnp.PyArray_New(
            subtype, 2, dims, cnp.NPY_FLOAT64, cython.NULL, cython.NULL, 0, 0, None
        )
    else:
        edges = empty_float64_rows(total, 4)
    out: cython.p_double = float64_data(edges)
    for span in kept:
        start = span[0]
        end = span[1]
        closes = span[2]
        for i in range(start, end - 1):
            out[0] = xs[i]
            out[1] = ys[i]
            out[2] = xs[i + 1]
            out[3] = ys[i + 1]
            out += 4
        if closes:
            out[0] = xs[end - 1]
            out[1] = ys[end - 1]
            out[2] = xs[start]
            out[3] = ys[start]
            out += 4
    return edges, kept, dropped


@cython.cfunc
@cython.exceptval(-1, check=False)
def _spans_inside(spans, count: cython.Py_ssize_t) -> cython.bint:
    start: cython.Py_ssize_t
    end: cython.Py_ssize_t
    for span in spans:
        start = span[0]
        end = span[1]
        if start < 0 or end > count:
            return False
    return True


@cython.cfunc
@cython.nogil
@cython.exceptval(check=False)
def column_range(
    values: cython.p_const_double,
    count: cython.Py_ssize_t,
    low: cython.p_double,
    high: cython.p_double,
) -> cython.int:
    i: cython.Py_ssize_t
    value: cython.double
    lo: cython.double = values[0]
    hi: cython.double = values[0]
    flags: cython.int = 0
    for i in range(count):
        value = values[i]
        if value != value:
            flags |= HAS_NAN
        elif value == 0.0:
            flags |= POSITIVE_ZERO if 1.0 / value > 0.0 else NEGATIVE_ZERO
        if value < lo:
            lo = value
        if value > hi:
            hi = value
    low[0] = lo
    high[0] = hi
    return flags


@cython.cfunc
def column_extreme(
    values: cython.p_const_double,
    count: cython.Py_ssize_t,
    column: object,
    maximum: cython.bint,
    bound: cython.double,
    flags: cython.int,
) -> object:
    i: cython.Py_ssize_t
    if flags & HAS_NAN:
        for i in range(count):
            if values[i] != values[i]:
                return values[i]
    if (flags & POSITIVE_ZERO) and (flags & NEGATIVE_ZERO):
        return float(column.max() if maximum else column.min())
    return bound


SIMPLE_EDGES = None


@cython.cfunc
def _simple_edges() -> object:
    """_coverage's SimpleEdges, looked up once."""
    global SIMPLE_EDGES
    if SIMPLE_EDGES is None:
        from core_pdf_cythonized._coverage import SimpleEdges  # noqa: PLC0415

        SIMPLE_EDGES = SimpleEdges
    return SIMPLE_EDGES


WINDINGS_MIX = None


def outline_simple(xs, ys, spans) -> bool:
    """Whether an outline's windings are 0 or one sign of 1 everywhere: its edges, as
    outline_edges gives them with none dropped, and windings_mix finding none mixed."""
    global WINDINGS_MIX
    if not (is_float64_vector(xs) and is_float64_vector(ys)):
        if len(xs) != len(ys):
            raise ValueError("columns differ in length")
        edges, _, dropped = outline_edges(xs, ys, spans)
    else:
        count: cython.Py_ssize_t = vector_length(xs)
        if vector_length(ys) != count:
            raise ValueError("columns differ in length")
        if not _spans_inside(spans, count):
            raise IndexError("outline span outside the columns")
        edges, _, dropped = _outline_edges(float64_data(xs), float64_data(ys), spans)
    if edges is None or dropped:
        return False
    if WINDINGS_MIX is None:
        from core_pdf_cythonized._coverage import windings_mix  # noqa: PLC0415

        WINDINGS_MIX = windings_mix
    return not WINDINGS_MIX(edges)


def glyph_outline_edges(
    xs,
    ys,
    a: cython.double,
    b: cython.double,
    c: cython.double,
    d: cython.double,
    e: cython.double,
    f: cython.double,
    spans,
    simple: cython.bint = False,
):
    """A glyph outline's points under the matrix (a, b, c, d, e, f): its x and y columns,
    each point x * a + y * c + e, x * b + y * d + f, rounded after each operation as numpy's
    (xs * a + ys * c) + e rounds; its edges, the spans it kept and whether it dropped one,
    as outline_edges gives them, made a SimpleEdges array when simple and none was dropped;
    and its bounds, None without edges."""
    return _placed_outline(xs, ys, a, b, c, d, e, f, spans, simple)


@cython.cfunc
def _placed_outline(
    xs,
    ys,
    a: cython.double,
    b: cython.double,
    c: cython.double,
    d: cython.double,
    e: cython.double,
    f: cython.double,
    spans,
    simple: cython.bint,
) -> tuple:
    subtype = _simple_edges() if simple else None
    if not (is_float64_vector(xs) and is_float64_vector(ys)):
        return glyph_outline_edges_view(xs, ys, a, b, c, d, e, f, spans, subtype)
    count: cython.Py_ssize_t = vector_length(xs)
    if vector_length(ys) != count:
        raise ValueError("columns differ in length")
    return _glyph_outline_edges(
        float64_data(xs), float64_data(ys), count, a, b, c, d, e, f, spans, subtype
    )


def extend_glyph_run(
    commands: tuple,
    start: cython.Py_ssize_t,
    glyph_type: type,
    style,
    outline_arrays,
    deferred_outline,
    glyphs: list,
):
    """Add to glyphs, a glyph run's list (seqno, box, path and edge array for each glyph),
    the glyphs from commands[start] on that continue the run: instances of glyph_type of
    this very style that paint, whose outline outline_arrays gives and deferred_outline
    makes a path of, kept whole with finite bounds, and not one contour of four points,
    which may be a rectangle and then is no member of a run. Return the index of the first
    command left, for the caller to lower, and the union of the boxes added, None if none
    was, taken as PlainFillScan.widen takes them one by one.

    The caller has found that such a glyph's item would differ from the run's first only in
    those four values: the style is one whose glyphs are plain fills by their outlines."""
    index: cython.Py_ssize_t = start
    count: cython.Py_ssize_t = len(commands)
    found: cython.bint = False
    a: cython.double
    b: cython.double
    c: cython.double
    d: cython.double
    e: cython.double
    f: cython.double
    x0: cython.double
    y0: cython.double
    x1: cython.double
    y1: cython.double
    low_x: cython.double = 0.0
    low_y: cython.double = 0.0
    high_x: cython.double = 0.0
    high_y: cython.double = 0.0
    kept: list
    while index < count:
        glyph = commands[index]
        if type(glyph) is not glyph_type or glyph.style is not style:
            break
        if glyph.visible is False or not glyph.paint_glyph:
            break
        transform = glyph.glyph_transform
        if transform is None:
            break
        code = glyph.bitmap_code
        if code is None:
            code = glyph.cid
            if code is None:
                code = glyph.char_code
                if code is None:
                    break
        arrays = outline_arrays(code, glyph.gid, glyph.text)
        if arrays is None:
            break
        a, b, c, d, e, f = transform
        column_x, column_y, edges, kept, dropped, bounds = _placed_outline(
            arrays.xs, arrays.ys, a, b, c, d, e, f, arrays.spans, arrays.simple
        )
        if edges is None or dropped or bounds is None:
            break
        x0, y0, x1, y1 = bounds
        if not (isfinite(x0) and isfinite(y0) and isfinite(x1) and isfinite(y1)):
            break
        if len(kept) == 1:
            span = kept[0]
            if span[1] - span[0] == 4:
                break
        path = deferred_outline(column_x, column_y, kept)
        glyphs.append(glyph.seqno)
        glyphs.append(bounds)
        glyphs.append(path)
        glyphs.append(edges)
        if not found:
            found = True
            low_x, low_y, high_x, high_y = x0, y0, x1, y1
        else:
            # The running value stays on ties, as in PlainFillScan.widen.
            if x0 < low_x:
                low_x = x0
            if y0 < low_y:
                low_y = y0
            if x1 > high_x:
                high_x = x1
            if y1 > high_y:
                high_y = y1
        index += 1
    return index, ((low_x, low_y, high_x, high_y) if found else None)


def glyph_outline_edges_view(
    xs: cython.double[::1],
    ys: cython.double[::1],
    a: cython.double,
    b: cython.double,
    c: cython.double,
    d: cython.double,
    e: cython.double,
    f: cython.double,
    spans,
    subtype=None,
):
    count: cython.Py_ssize_t = xs.shape[0]
    if ys.shape[0] != count:
        raise ValueError("columns differ in length")
    return _glyph_outline_edges(
        cython.address(xs[0]), cython.address(ys[0]), count, a, b, c, d, e, f, spans, subtype
    )


@cython.cfunc
def _glyph_outline_edges(
    source_x: cython.p_const_double,
    source_y: cython.p_const_double,
    count: cython.Py_ssize_t,
    a: cython.double,
    b: cython.double,
    c: cython.double,
    d: cython.double,
    e: cython.double,
    f: cython.double,
    spans,
    subtype,
) -> tuple:
    i: cython.Py_ssize_t
    x: cython.double
    y: cython.double
    column_x = empty_float64(count)
    column_y = empty_float64(count)
    xs: cython.p_double = float64_data(column_x)
    ys: cython.p_double = float64_data(column_y)
    for i in range(count):
        x = source_x[i]
        y = source_y[i]
        # Built with -ffp-contract=off: no fused multiply-add, as numpy computes it.
        xs[i] = (x * a + y * c) + e
        ys[i] = (x * b + y * d) + f
    if not _spans_inside(spans, count):
        raise IndexError("outline span outside the columns")
    edges, kept, dropped = _outline_edges(xs, ys, spans, subtype)
    if edges is None:
        return column_x, column_y, None, kept, dropped, None
    low_x = cython.declare(cython.double)
    high_x = cython.declare(cython.double)
    low_y = cython.declare(cython.double)
    high_y = cython.declare(cython.double)
    flags_x: cython.int
    flags_y: cython.int
    with cython.nogil:
        flags_x = column_range(xs, count, cython.address(low_x), cython.address(high_x))
        flags_y = column_range(ys, count, cython.address(low_y), cython.address(high_y))
    bounds = (
        column_extreme(xs, count, column_x, False, low_x, flags_x),
        column_extreme(ys, count, column_y, False, low_y, flags_y),
        column_extreme(xs, count, column_x, True, high_x, flags_x),
        column_extreme(ys, count, column_y, True, high_y, flags_y),
    )
    return column_x, column_y, edges, kept, dropped, bounds


def outline_coordinate_arrays(contours):
    """The x and y columns of every contour with at least two points, and each
    such contour's (start, end) span in them; None when no contour qualifies."""
    total: cython.Py_ssize_t = 0
    index: cython.Py_ssize_t = 0
    start: cython.Py_ssize_t
    xs_data: cython.p_double
    ys_data: cython.p_double
    for contour in contours:
        if len(contour) >= 2:
            total += len(contour)
    if total == 0:
        return None
    xs = empty_float64(total)
    ys = empty_float64(total)
    xs_data = float64_data(xs)
    ys_data = float64_data(ys)
    spans = []
    for contour in contours:
        if len(contour) < 2:
            continue
        start = index
        for point in contour:
            x, y = point
            xs_data[index] = x
            ys_data[index] = y
            index += 1
        spans.append((start, index))
    return xs, ys, tuple(spans)
