# SPDX-License-Identifier: AGPL-3.0-only

"""LZW decoding with the results of pypdf 7.4.2's LzwCodec.decode, for the pypdf facade.

pypdf's decoder, which it converted from PDFsharp's LzwDecode (MIT License, Copyright (c)
2001-2024 empira Software GmbH), differs from ISO 32000-2 7.4.4 on data that is not
well-formed, and core's decoder follows the standard: pypdf always changes the code length
early, takes the end of the data for the end marker, writes nothing for a code that has no
entry just after a clear, and fails only for an unknown code that follows one with no entry.
This gives its output, its failure and how often it met a full table for any data.
"""

import cython
from cython.cimports.cpython.bytes import PyBytes_AS_STRING, PyBytes_FromStringAndSize
from cython.cimports.cpython.mem import PyMem_Free, PyMem_Malloc, PyMem_Realloc

__all__ = ("LZW_FAILED", "LZW_LIMIT", "LZW_READ", "pypdf_lzw_decode")

LZW_READ = 0
LZW_FAILED = 1
LZW_LIMIT = 2

CLEAR = cython.declare(cython.int, 256)
END = cython.declare(cython.int, 257)
TABLE_SIZE = cython.declare(cython.int, 4096)


def pypdf_lzw_decode(data: bytes, limit: cython.longlong) -> tuple:
    """(outcome, decoded, first, second, full) for the data, as pypdf decodes it.

    LZW_READ: decoded is the output. LZW_FAILED: pypdf raises for the code `first` at the
    table index `second`. LZW_LIMIT: the output reached the length `first`, above the limit.
    full is how often an entry found the table full, each of which pypdf warns of.
    """
    source: cython.p_const_uchar = cython.cast(cython.p_const_uchar, PyBytes_AS_STRING(data))
    n: cython.Py_ssize_t = len(data)
    # An entry is the entry before it and one more byte; one below 256 is its own byte, and
    # one from 256 that the table has not reached is empty.
    prefix = cython.declare(cython.int[4096])
    suffix = cython.declare(cython.uchar[4096])
    first = cython.declare(cython.uchar[4096])
    length = cython.declare(cython.int[4096])
    table_index: cython.int = 258
    bits: cython.int = 9
    next_data: cython.ulonglong = 0
    next_bits: cython.int = 0
    pointer: cython.Py_ssize_t = 0
    old_code: cython.int = CLEAR
    code: cython.int
    base: cython.int
    entry: cython.int
    extra: cython.int
    count: cython.int
    position: cython.Py_ssize_t
    size: cython.Py_ssize_t = 0
    # Grown as codes are decoded: a file can say END first, whatever its length.
    capacity: cython.Py_ssize_t = 4096
    grown: cython.p_uchar
    output: cython.p_uchar = cython.cast(cython.p_uchar, PyMem_Malloc(capacity))
    full: cython.longlong = 0
    after_clear: cython.bint
    outcome: cython.int = LZW_READ
    failed_code: cython.longlong = 0
    if output == cython.NULL:
        raise MemoryError
    for code in range(TABLE_SIZE):
        prefix[code] = -1
        suffix[code] = code & 0xFF
        first[code] = code & 0xFF
        length[code] = 1 if code < 256 else 0
    try:
        while True:
            # The next code, or the end marker where the data runs out.
            while next_bits < bits and pointer < n:
                next_data = (next_data << 8) | source[pointer]
                pointer += 1
                next_bits += 8
            if next_bits < bits:
                break
            code = (next_data >> (next_bits - bits)) & ((1 << bits) - 1)
            next_bits -= bits
            next_data &= 0xFFFFF
            if code == END:
                break
            after_clear = code == CLEAR
            if after_clear:
                for base in range(258, table_index):
                    length[base] = 0
                table_index = 258
                bits = 9
                while next_bits < bits and pointer < n:
                    next_data = (next_data << 8) | source[pointer]
                    pointer += 1
                    next_bits += 8
                if next_bits < bits:
                    break
                code = (next_data >> (next_bits - bits)) & ((1 << bits) - 1)
                next_bits -= bits
                next_data &= 0xFFFFF
                if code == END:
                    break
            base = code
            extra = -1
            if not after_clear and code >= table_index:
                # A code the table has not reached: the entry before it and its first byte.
                base = old_code
                if length[base] == 0:
                    outcome = LZW_FAILED
                    failed_code = code
                    break
                extra = first[base]
            count = length[base] + (extra >= 0)
            if size + count > capacity:
                capacity = 2 * capacity + count
                grown = cython.cast(cython.p_uchar, PyMem_Realloc(output, capacity))
                if grown == cython.NULL:
                    raise MemoryError
                output = grown
            position = size + length[base]
            if extra >= 0:
                output[position] = extra
            entry = base
            while position > size:
                position -= 1
                output[position] = suffix[entry]
                entry = prefix[entry]
            size += count
            if not after_clear and (extra >= 0 or old_code != CLEAR):
                # The entry before, and the first byte of what was just written.
                if table_index > TABLE_SIZE - 1:
                    full += 1
                else:
                    prefix[table_index] = old_code if length[old_code] else -1
                    suffix[table_index] = extra if extra >= 0 else first[base]
                    if length[old_code]:
                        first[table_index] = first[old_code]
                    else:
                        first[table_index] = suffix[table_index]
                    length[table_index] = length[old_code] + 1
                    table_index += 1
                    if table_index == 511:
                        bits = 10
                    elif table_index == 1023:
                        bits = 11
                    elif table_index == 2047:
                        bits = 12
            old_code = code
            if size > limit:
                outcome = LZW_LIMIT
                break
        if outcome == LZW_FAILED:
            return outcome, b"", failed_code, table_index, full
        if outcome == LZW_LIMIT:
            return outcome, b"", size, 0, full
        decoded = PyBytes_FromStringAndSize(cython.cast(cython.p_char, output), size)
        return outcome, decoded, 0, 0, full
    finally:
        PyMem_Free(output)
