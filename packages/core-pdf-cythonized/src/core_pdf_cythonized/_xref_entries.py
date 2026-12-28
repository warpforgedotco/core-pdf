# SPDX-License-Identifier: AGPL-3.0-only

import cython
from cython.cimports.core_pdf_cythonized._xref_entries import new_record
from cython.cimports.cpython.number import PyNumber_Index
from cython.cimports.cpython.object import PyTypeObject
from cython.cimports.cpython.ref import Py_INCREF
from cython.cimports.cpython.tuple import PyTuple_SET_ITEM

__all__ = (
    "pypdf_stream_entries",
    "pypdf_table_entries",
    "xref_stream_entries",
    "xref_table_entries",
)

ROW_SIZE = cython.declare(cython.Py_ssize_t, 20)
LARGEST_GENERATION = cython.declare(cython.longlong, 65535)
# An object number below this still fits in a key, which holds it shifted past a generation.
NUMBER_LIMIT = cython.declare(cython.longlong, 1 << 46)


@cython.cfunc
@cython.inline
def new_entry(
    entry_type: type,
    offset: object,
    generation: object,
    in_use: object,
    object_stream: object,
    index_in_stream: object,
) -> object:
    entry: object = new_record(cython.cast(cython.pointer(PyTypeObject), entry_type), 5)
    Py_INCREF(offset)
    PyTuple_SET_ITEM(entry, 0, offset)
    Py_INCREF(generation)
    PyTuple_SET_ITEM(entry, 1, generation)
    Py_INCREF(in_use)
    PyTuple_SET_ITEM(entry, 2, in_use)
    Py_INCREF(object_stream)
    PyTuple_SET_ITEM(entry, 3, object_stream)
    Py_INCREF(index_in_stream)
    PyTuple_SET_ITEM(entry, 4, index_in_stream)
    return entry


@cython.cfunc
@cython.inline
@cython.nogil
@cython.exceptval(check=False)
def is_regular_row(row: cython.p_const_uchar) -> cython.bint:
    """Whether the 20 bytes have the standard's form: `nnnnnnnnnn ggggg n` and a line end."""
    i: cython.int
    for i in range(16):
        if i == 10:
            if row[i] != 0x20:
                return False
        elif not 0x30 <= row[i] <= 0x39:
            return False
    if row[16] != 0x20 or (row[17] != 0x6E and row[17] != 0x66):
        return False
    if row[18] == 0x20:
        return row[19] == 0x0D or row[19] == 0x0A
    return row[18] == 0x0D and row[19] == 0x0A


@cython.cfunc
@cython.nogil
@cython.exceptval(check=False)
def are_regular_rows(rows: cython.p_const_uchar, count: cython.Py_ssize_t) -> cython.bint:
    i: cython.Py_ssize_t
    for i in range(count):
        if not is_regular_row(rows + i * ROW_SIZE):
            return False
    return True


@cython.cfunc
@cython.inline
@cython.nogil
@cython.exceptval(check=False)
def decimal(digits: cython.p_const_uchar, count: cython.int) -> cython.longlong:
    value: cython.longlong = 0
    i: cython.int
    for i in range(count):
        value = value * 10 + (digits[i] - 0x30)
    return value


@cython.cfunc
@cython.inline
@cython.nogil
@cython.exceptval(check=False)
def big_endian(data: cython.p_const_uchar, width: cython.int) -> cython.ulonglong:
    value: cython.ulonglong = 0
    i: cython.int
    for i in range(width):
        value = (value << 8) | data[i]
    return value


def xref_table_entries(
    data: cython.const[cython.uchar][::1],
    position: cython.Py_ssize_t,
    start: object,
    count: cython.Py_ssize_t,
    entry_type: type,
):
    """The entry_type of each of count rows of a cross-reference table at position, by key.

    None if a row does not have the standard's form or has a generation over 65535, or if an
    object number is too large for a key of 64 bits.
    """
    if position < 0 or count < 1 or count > (data.shape[0] - position) // ROW_SIZE:
        raise ValueError("the rows are not all in the data")
    if not 0 <= start <= NUMBER_LIMIT - count:
        return None
    rows: cython.p_const_uchar = cython.address(data[position])
    row: cython.p_const_uchar
    number: cython.longlong = start
    generation: cython.longlong
    previous: cython.longlong = -1
    generation_object: object = None
    entries: dict = {}
    i: cython.Py_ssize_t
    if not are_regular_rows(rows, count):
        return None
    for i in range(count):
        row = rows + i * ROW_SIZE
        generation = decimal(row + 11, 5)
        if generation != previous:
            if generation > LARGEST_GENERATION:
                return None
            previous = generation
            generation_object = generation
        entries[((number + i) << 16) | generation] = new_entry(
            entry_type, decimal(row, 10), generation_object, row[17] == 0x6E, None, None
        )
    return entries


@cython.cfunc
@cython.exceptval(-1, check=False)
def check_widths(widths: cython.p_int, sizes: list) -> cython.int:
    """The size of a row of the three widths, which are set in widths."""
    i: cython.int
    total: cython.int = 0
    if len(sizes) != 3:
        raise ValueError("a row has three fields")
    for i in range(3):
        widths[i] = sizes[i]
        if not 0 <= widths[i] <= 8:
            raise ValueError("a field's width must be from 0 to 8")
        total += widths[i]
    if total == 0:
        raise ValueError("a row must not be empty")
    return total


@cython.cfunc
@cython.exceptval(-1, check=False)
def check_subsections(subsections: list, rows: cython.Py_ssize_t) -> cython.int:
    """Fail unless the pairs of a first number and a count take no more than rows."""
    i: cython.Py_ssize_t
    count: cython.longlong
    for i in range(0, len(subsections) - 1, 2):
        count = subsections[i + 1]
        if count < 0 or count > rows:
            raise ValueError("the rows are not all in the data")
        if not -NUMBER_LIMIT <= subsections[i] <= NUMBER_LIMIT - count:
            raise ValueError("object number out of range")
        rows -= count
    return 0


def xref_stream_entries(
    data: cython.const[cython.uchar][::1],
    sizes: list,
    subsections: list,
    size: cython.longlong,
    entry_type: type,
):
    """The entry_type of each row of a cross-reference stream, by key.

    subsections holds pairs of a first object number and a count. A number of size or more is
    left out, and so is an entry in the file whose generation is over 65535.
    """
    widths = cython.declare(cython.int[3])
    row_size: cython.int = check_widths(widths, sizes)
    check_subsections(subsections, data.shape[0] // row_size)
    entries: dict = {}
    if data.shape[0] == 0:
        return entries
    row: cython.p_const_uchar = cython.address(data[0])
    i: cython.Py_ssize_t
    number: cython.longlong
    start: cython.longlong
    count: cython.longlong
    kind: cython.ulonglong
    value: cython.ulonglong
    generation: cython.ulonglong
    zero: object = 0
    for i in range(0, len(subsections) - 1, 2):
        start = subsections[i]
        count = subsections[i + 1]
        for number in range(start, start + count):
            kind = big_endian(row, widths[0]) if widths[0] else 1
            value = big_endian(row + widths[0], widths[1])
            generation = big_endian(row + widths[0] + widths[1], widths[2])
            row += row_size
            if number >= size:
                continue
            if kind < 2:
                if generation <= cython.cast(cython.ulonglong, LARGEST_GENERATION):
                    entries[(number << 16) | cython.cast(cython.longlong, generation)] = new_entry(
                        entry_type, value, generation, kind == 1, None, None
                    )
            elif kind == 2:
                entries[number << 16] = new_entry(entry_type, zero, zero, True, value, generation)
            else:
                entries[number << 16] = new_entry(entry_type, zero, zero, False, None, None)
    return entries


def pypdf_table_entries(rows: bytes, start: object, offsets: dict, free: dict):
    """Add the rows of a cross-reference table to pypdf's xref and xref_free_entry.

    False, with nothing added, unless every row has the standard's form. An object already
    in the table keeps its entry: pypdf reads the newest table first. A new generation starts
    both of its dictionaries empty, as pypdf does. The first row's key is
    start itself, the number object pypdf read, and the others are the ints it counts on to.
    """
    data: cython.p_const_uchar = rows
    row: cython.p_const_uchar
    count: cython.Py_ssize_t = len(rows) // ROW_SIZE
    i: cython.Py_ssize_t
    generation: cython.longlong
    previous: cython.longlong = -1
    generation_offsets: dict = offsets
    generation_free: object = None
    last_free: object = None
    is_free: object
    number: object
    if len(rows) != count * ROW_SIZE or not are_regular_rows(data, count):
        return False
    given: object = start
    start = PyNumber_Index(start)
    if not -NUMBER_LIMIT <= start <= NUMBER_LIMIT - count:
        return False
    first: cython.longlong = start
    for i in range(count):
        row = data + i * ROW_SIZE
        generation = decimal(row + 11, 5)
        if generation != previous:
            previous = generation
            if generation not in offsets:
                offsets[generation] = {}
                free[generation] = {}
            generation_offsets = offsets[generation]
            # pypdf notes an entry under its generation and under 65535 too, each only where
            # a table has had that generation: a cross-reference stream adds none.
            generation_free = free.get(generation)
            last_free = free.get(65535)
        number = given if i == 0 else first + i
        if number not in generation_offsets:
            if row[17] == 0x6E:
                generation_offsets[number] = decimal(row, 10)
            is_free = row[17] == 0x66
            if generation_free is not None:
                generation_free[number] = is_free
            if last_free is not None:
                last_free[number] = is_free
    return True


def pypdf_stream_entries(
    data: cython.const[cython.uchar][::1],
    sizes: list,
    subsections: list,
    offsets: dict,
    compressed: dict,
    strict: cython.bint,
):
    """Add the rows of a cross-reference stream to pypdf's xref and xref_objStm.

    An object already in either keeps its entry. With strict, the reading stops at a row of a
    type pypdf does not know, which is returned; otherwise None is.
    """
    widths = cython.declare(cython.int[3])
    row_size: cython.int = check_widths(widths, sizes)
    check_subsections(subsections, data.shape[0] // row_size)
    if data.shape[0] == 0:
        return None
    row: cython.p_const_uchar = cython.address(data[0])
    i: cython.Py_ssize_t
    number: cython.longlong
    start: cython.longlong
    count: cython.longlong
    kind: cython.ulonglong
    first: cython.ulonglong
    second: cython.ulonglong
    generation: cython.ulonglong = 0
    generation_offsets: dict = None
    key: object
    for i in range(0, len(subsections) - 1, 2):
        start = subsections[i]
        count = subsections[i + 1]
        for number in range(start, start + count):
            kind = big_endian(row, widths[0]) if widths[0] else 1
            first = big_endian(row + widths[0], widths[1])
            second = big_endian(row + widths[0] + widths[1], widths[2])
            row += row_size
            key = number
            if kind == 1:
                if generation_offsets is None or second != generation:
                    generation = second
                    generation_offsets = offsets.setdefault(second, {})
                if key not in generation_offsets and key not in compressed:
                    generation_offsets[key] = first
            elif kind == 2:
                if key not in offsets.get(0, ()) and key not in compressed:
                    compressed[key] = (first, second)
            elif kind != 0 and strict:
                return kind
    return None
