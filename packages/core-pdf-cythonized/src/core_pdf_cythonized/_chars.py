# SPDX-License-Identifier: AGPL-3.0-only

import types

import cython
from cython.cimports.core_pdf_cythonized._glyphs import (
    Py_T_OBJECT_EX,
    PyMemberDef,
    PyMemberDescrObject,
)
from cython.cimports.core_pdf_cythonized._pymath import py_max, py_min
from cython.cimports.cpython.dict import PyDict_GetItemWithError
from cython.cimports.cpython.object import PyObject
from cython.cimports.cpython.ref import Py_INCREF, Py_XDECREF
from cython.cimports.libc.math import fabs, isfinite, isnan
from cython.cimports.libc.math import round as c_round
from cython.cimports.libc.stdlib import calloc, free, malloc, qsort
from cython.cimports.libc.string import memcpy

DECLINE = cython.declare(object, object())
ANNOTATION = cython.declare(tuple, ("source", "annotation_appearance"))
# The slots of a FloatTable, a power of two.
FLOAT_TABLE_SIZE = cython.declare(cython.Py_ssize_t, 1024)


@cython.final
@cython.cclass
class FloatTable:
    """The float objects a page's chars hold, pdfplumber's char dicts or pdfminer's LTChars,
    so equal values share one.

    A char's numbers repeat: every char of a line has the same top, bottom, doctop, height,
    y0, y1 and size, a glyph's width and advance recur, and a char's x1 is often its
    neighbour's x0. Each value written goes through float_of, which hands back the float
    last made with the same bits in its slot, or makes one and keeps it there. Floats are
    immutable, so sharing one is seen only through identity; a value and its type are as a
    new float would have them, and two values that compare equal but differ in their bits
    (0.0 and -0.0, NaNs with different payloads) never share.
    """

    bits: cython.pointer[cython.ulonglong]
    values: cython.pointer[cython.pointer[PyObject]]

    def __cinit__(self) -> None:
        self.bits = cython.cast(
            cython.pointer[cython.ulonglong],
            calloc(FLOAT_TABLE_SIZE, cython.sizeof(cython.ulonglong)),
        )
        self.values = cython.cast(
            cython.pointer[cython.pointer[PyObject]],
            calloc(FLOAT_TABLE_SIZE, cython.sizeof(cython.pointer[PyObject])),
        )
        if self.bits is cython.NULL or self.values is cython.NULL:
            raise MemoryError

    def __dealloc__(self) -> None:
        index: cython.Py_ssize_t
        if self.values is not cython.NULL:
            for index in range(FLOAT_TABLE_SIZE):
                Py_XDECREF(self.values[index])
            free(self.values)
        free(self.bits)


@cython.cfunc
@cython.inline
def float_of(table: FloatTable, value: cython.double) -> object:
    # value as a float object: the one table holds with the same bits, or a new one it keeps.
    bits: cython.ulonglong = 0
    memcpy(cython.address(bits), cython.address(value), cython.sizeof(cython.double))
    index: cython.Py_ssize_t = cython.cast(
        cython.Py_ssize_t, (bits ^ (bits >> 21) ^ (bits >> 42)) & (FLOAT_TABLE_SIZE - 1)
    )
    held: cython.pointer[PyObject] = table.values[index]
    if held is not cython.NULL and table.bits[index] == bits:
        return cython.cast(object, held)
    made: object = value
    Py_INCREF(made)
    table.values[index] = cython.cast(cython.pointer[PyObject], made)
    table.bits[index] = bits
    Py_XDECREF(held)
    return made


@cython.cfunc
@cython.inline
def exact_float(value: object, out: cython.p_double) -> cython.bint:
    # Only a float: Python's arithmetic on ints keeps ints, which doubles would not.
    if type(value) is float:
        out[0] = cython.cast(cython.double, value)
        return True
    return False


@cython.cfunc
@cython.inline
def exact_operand(value: object, out: cython.p_double) -> cython.bint:
    # A float, or an int a double holds exactly: the page's ctm and box, which only ever
    # meet a glyph's floats, so Python turns them into the same double first.
    if type(value) is int and -(2**53) <= value <= 2**53:
        out[0] = cython.cast(cython.double, value)
        return True
    return exact_float(value, out)


@cython.cfunc
@cython.inline
@cython.exceptval(-1.0, check=True)
def as_double(value: object) -> cython.double:
    # What Python's float arithmetic reads a number as: an int is rounded to a double first.
    return cython.cast(cython.double, value)


@cython.cfunc
@cython.inline
def item(sequence: object, index: cython.Py_ssize_t) -> object:
    # sequence[index] for an index known not to be negative: a tuple's slot read directly,
    # its length checked (the package compiles without bounds checks), anything else by
    # Python's indexing.
    if type(sequence) is tuple and index < len(cython.cast(tuple, sequence)):
        return cython.cast(tuple, sequence)[index]
    return sequence[index]


@cython.cfunc
@cython.inline
def field(record: object, index: cython.Py_ssize_t) -> object:
    # The same for a record that is a tuple subclass (a NamedTuple such as PlumberMark), whose
    # fields live in the tuple's slots.
    if isinstance(record, tuple) and index < len(cython.cast(tuple, record)):
        return cython.cast(tuple, record)[index]
    return record[index]


@cython.cfunc
def cached_by_identity(cache: dict, key: object, compute: object, argument: object) -> object:
    # compute(argument), kept under id(key) beside key so a reused id is not taken for it.
    known = cache.get(id(key))
    if known is None or cython.cast(tuple, known)[0] is not key:
        known = (key, compute(argument))
        cache[id(key)] = known
    return cython.cast(tuple, known)[1]


@cython.cfunc
def char_dict(
    page_number,
    x0,
    x1,
    top,
    bottom,
    doctop,
    width,
    height,
    text,
    y0,
    y1,
    fontname,
    size,
    stroking_color,
    non_stroking_color,
    upright,
    adv,
    seqno,
    matrix,
    ncs,
    mcid,
    tag,
    with_seqno: cython.bint,
) -> dict:
    # One char's dict, its keys in pdfplumber's order; seqno is left out unless with_seqno.
    if with_seqno:
        return {
            "object_type": "char",
            "page_number": page_number,
            "x0": x0,
            "x1": x1,
            "top": top,
            "bottom": bottom,
            "doctop": doctop,
            "width": width,
            "height": height,
            "text": text,
            "y0": y0,
            "y1": y1,
            "fontname": fontname,
            "size": size,
            "stroking_color": stroking_color,
            "non_stroking_color": non_stroking_color,
            "upright": upright,
            "adv": adv,
            "seqno": seqno,
            "matrix": matrix,
            "ncs": ncs,
            "mcid": mcid,
            "tag": tag,
        }
    return {
        "object_type": "char",
        "page_number": page_number,
        "x0": x0,
        "x1": x1,
        "top": top,
        "bottom": bottom,
        "doctop": doctop,
        "width": width,
        "height": height,
        "text": text,
        "y0": y0,
        "y1": y1,
        "fontname": fontname,
        "size": size,
        "stroking_color": stroking_color,
        "non_stroking_color": non_stroking_color,
        "upright": upright,
        "adv": adv,
        "matrix": matrix,
        "ncs": ncs,
        "mcid": mcid,
        "tag": tag,
    }


def plumber_char_dicts(
    glyphs,
    marks,
    skipped: set,
    ligatures: dict,
    embedded_unusable,
    glyph_text,
    normalized_width,
    descent_of,
    font_name,
    ctm: tuple,
    page_number,
    media_x0_value,
    media_top_value,
    page_height_value,
    doctop_value,
    nfc: cython.bint,
    runs: list = None,
    plan_of=None,
    probe_of=None,
    memo: tuple = None,
    least_seqno: list = None,
):
    """core_pdf_compat.pdfplumber's char_objects: each glyph's char dict, as pdfplumber
    writes it from pdfminer.six's LTChar.

    runs are the runs of glyphs the capture kept as placed, without an observation for
    each glyph (see run_char_dicts): each goes before the glyph at its position, so the
    chars stay in content order. plan_of is pdfminer's ligature plan of a glyph and
    probe_of makes the record the callbacks read from a glyph's key; both are needed
    with runs.

    memo is three dicts a document's pages share: a glyph's text by its key, its width by
    its key and projected text, and a placed glyph's text and width by its key. Each is a
    function of the key alone, which holds the glyph's decoder, so a page reuses what an
    earlier page of the document worked out for the same glyph rather than calling back
    again. Without memo, the call keeps its own.

    With least_seqno, a list, the dicts leave out seqno, which pdfplumber's objects drop
    once they are ordered by it, and the least seqno of the chars written is appended to
    the list, unless no char is.

    Calls back for what it caches: whether a decoder's embedded CMap is unusable, a glyph's
    text, width and descent, a decoder's font name and vertical metrics. Numbers are read
    as Python's float arithmetic reads them; every value written is computed with a float.
    """
    pa = cython.declare(cython.double)
    pb = cython.declare(cython.double)
    pc = cython.declare(cython.double)
    pd = cython.declare(cython.double)
    pe = cython.declare(cython.double)
    pf = cython.declare(cython.double)
    media_x0 = cython.declare(cython.double)
    media_top = cython.declare(cython.double)
    page_height = cython.declare(cython.double)
    doctop = cython.declare(cython.double)
    a = cython.declare(cython.double)
    b = cython.declare(cython.double)
    c = cython.declare(cython.double)
    d = cython.declare(cython.double)
    e = cython.declare(cython.double)
    f = cython.declare(cython.double)
    font_size = cython.declare(cython.double)
    rise = cython.declare(cython.double)
    scaling = cython.declare(cython.double)
    descent_unit = cython.declare(cython.double)
    width = cython.declare(cython.double)
    base_x = cython.declare(cython.double)
    base_y = cython.declare(cython.double)
    pa = as_double(item(ctm, 0))
    pb = as_double(item(ctm, 1))
    pc = as_double(item(ctm, 2))
    pd = as_double(item(ctm, 3))
    pe = as_double(item(ctm, 4))
    pf = as_double(item(ctm, 5))
    media_x0 = as_double(media_x0_value)
    media_top = as_double(media_top_value)
    page_height = as_double(page_height_value)
    doctop = as_double(doctop_value)
    # pdfminer.six's render_string_vertical moves down a vertical run by each advance.
    vertical_run: cython.double = 0.0
    is_vertical: cython.bint
    scale: cython.double
    disp_x: cython.double
    disp_y: cython.double
    objects: list = []
    if memo is None:
        memo = ({}, {}, {})
    glyph_texts: dict = memo[0]
    widths: dict = memo[1]
    placed_glyphs: dict = memo[2]
    descents: dict = {}
    font_names: dict = {}
    unusable: dict = {}
    provenances: dict = {}
    glyph_items: tuple = glyphs if type(glyphs) is tuple else tuple(glyphs)
    mark_items: tuple = marks if type(marks) is tuple else tuple(marks)
    mark_count: cython.Py_ssize_t = len(mark_items)
    mark_position: cython.Py_ssize_t = -1
    glyph_index: cython.Py_ssize_t
    count: cython.Py_ssize_t = len(glyph_items)
    mark: object
    matrix_value: object
    origins: object
    own: cython.bint
    run_offset: cython.Py_ssize_t
    run_last: cython.Py_ssize_t
    ma: cython.double
    mb: cython.double
    mc: cython.double
    md: cython.double
    me: cython.double
    mf: cython.double
    left: cython.double
    bottom: cython.double
    right: cython.double
    top: cython.double
    x0: cython.double
    x1: cython.double
    y0: cython.double
    y1: cython.double
    advance: cython.double
    descent: cython.double
    char_x0: cython.double
    char_top: cython.double
    char_x1: cython.double
    char_bottom: cython.double
    run_count: cython.Py_ssize_t = len(runs) if runs is not None else 0
    run_position: cython.Py_ssize_t = 0
    direct: dict = {}
    floats: FloatTable = FloatTable()
    with_seqno: cython.bint = least_seqno is None
    least: object = None
    for glyph_index in range(count + 1):
        while run_position < run_count and (
            glyph_index == count
            or cython.cast(cython.Py_ssize_t, cython.cast(tuple, runs[run_position])[0])
            <= glyph_index
        ):
            first = run_char_dicts(
                cython.cast(tuple, runs[run_position]), objects, direct, floats, placed_glyphs,
                with_seqno, glyph_texts, widths,
                descents, font_names, unusable, embedded_unusable, glyph_text, normalized_width,
                descent_of, font_name, plan_of, probe_of, page_number,
                pa, pb, pc, pd, pe, pf, media_x0, media_top, page_height, doctop, nfc,
            )  # fmt: skip
            run_position += 1
            if not with_seqno and first is not None and (least is None or first < least):
                least = first
        if glyph_index == count:
            break
        glyph = glyph_items[glyph_index]
        # The style fields are properties reading glyph.style; read the style once.
        style = glyph.style
        decoder = style.font_decoder
        if cached_by_identity(unusable, decoder, embedded_unusable, glyph):
            continue
        if id(glyph) in skipped:
            continue
        ligature = ligatures.get(id(glyph))
        key = (
            decoder,
            glyph.char_code,
            glyph.cid,
            glyph.code_bytes,
            glyph.unicode_source,
            glyph.text,
            glyph.alternates,
        )
        if ligature is not None:
            text = item(ligature, 0)
        else:
            text = glyph_texts.get(key)
            if text is None:
                text = glyph_texts[key] = glyph_text(glyph)
        provenance = style.provenance
        known = provenances.get(id(provenance))
        if known is None or cython.cast(tuple, known)[0] is not provenance:
            known = provenances[id(provenance)] = (provenance, ANNOTATION in provenance)
        if cython.cast(tuple, known)[1]:
            continue
        if not mark_count:
            continue
        while (
            mark_position + 1 < mark_count
            and field(mark_items[mark_position + 1], 0) <= glyph_index
        ):
            mark_position += 1
        # Before the first mark's glyph, Python's marks[-1]: the last mark.
        mark = mark_items[mark_position if mark_position >= 0 else mark_count - 1]
        # pdfminer.six's LTChar: a box from two corners of the glyph placed by the char
        # matrix, which is the text matrix times the CTM, without rise.
        matrix_value = field(mark, 6)
        a = as_double(item(matrix_value, 0))
        b = as_double(item(matrix_value, 1))
        c = as_double(item(matrix_value, 2))
        d = as_double(item(matrix_value, 3))
        # A run's mark stands for a mark at each of its glyphs, with that glyph's origin;
        # a glyph outside the run reads the mark of the run's last glyph.
        origins = field(mark, 10)
        if origins is None:
            own = glyph_index == field(mark, 0)
            e = as_double(item(matrix_value, 4))
            f = as_double(item(matrix_value, 5))
        else:
            run_offset = glyph_index - cython.cast(cython.Py_ssize_t, field(mark, 0))
            run_last = len(origins) // 2 - 1
            own = 0 <= run_offset <= run_last
            if not own:
                run_offset = run_last
            e = as_double(item(origins, 2 * run_offset))
            f = as_double(item(origins, 2 * run_offset + 1))
        font_size = as_double(style.font_size)
        rise = as_double(field(mark, 7))
        scaling = as_double(field(mark, 8))
        baseline = item(ligature, 2) if ligature is not None else glyph.baseline
        is_vertical = bool(decoder.is_vertical)
        if is_vertical:
            metric = decoder.vertical_glyph_metric(glyph.cid)
            explicit: cython.bint = glyph.cid in getattr(decoder.metrics, "vertical_metrics", {})
            scale = font_size * 0.001
            advance = as_double(item(metric, 0)) * scale * scaling
            if own:
                vertical_run = 0.0
            else:
                vertical_run += as_double(field(mark, 9))
            e += vertical_run * c
            f += vertical_run * d
            vertical_run += advance
            disp_x = as_double(item(metric, 1)) * scale if explicit else font_size * 0.5
            disp_y = (1000.0 - as_double(item(metric, 2))) * scale
            left = -disp_x
            bottom = disp_y + rise + advance
            right = -disp_x + font_size
            top = disp_y + rise
        else:
            if not own and baseline is not None:
                base_x = as_double(item(baseline, 0))
                base_y = as_double(item(baseline, 1))
                e = base_x - rise * c
                f = base_y - rise * d
            descent_unit = as_double(cached_by_identity(descents, decoder, descent_of, glyph))
            descent = descent_unit * font_size
            projected = None if ligature else text
            width_key = (*key, projected)
            width_value = widths.get(width_key)
            if width_value is None:
                width_value = widths[width_key] = normalized_width(glyph, projected)
            width = as_double(width_value)
            advance = width * font_size * scaling
            left = 0.0
            bottom = descent + rise
            right = advance
            top = descent + rise + font_size
        ma = a * pa + b * pc
        mb = a * pb + b * pd
        mc = c * pa + d * pc
        md = c * pb + d * pd
        me = e * pa + f * pc + pe
        mf = e * pb + f * pd + pf
        # pdfminer.six's apply_matrix_rect: the box around all four placed corners.
        x0 = py_min(
            py_min(py_min(ma * left + mc * bottom + me, ma * left + mc * top + me),
                   ma * right + mc * bottom + me),
            ma * right + mc * top + me,
        )  # fmt: skip
        x1 = py_max(
            py_max(py_max(ma * left + mc * bottom + me, ma * left + mc * top + me),
                   ma * right + mc * bottom + me),
            ma * right + mc * top + me,
        )  # fmt: skip
        y0 = py_min(
            py_min(py_min(mb * left + md * bottom + mf, mb * left + md * top + mf),
                   mb * right + md * bottom + mf),
            mb * right + md * top + mf,
        )  # fmt: skip
        y1 = py_max(
            py_max(py_max(mb * left + md * bottom + mf, mb * left + md * top + mf),
                   mb * right + md * bottom + mf),
            mb * right + md * top + mf,
        )  # fmt: skip
        if nfc and text == ";":
            text = ";"
        char_x0 = x0 + media_x0
        char_top = page_height - y1 + media_top
        char_x1 = x1 + media_x0
        char_bottom = page_height - y0 + media_top
        seqno = glyph.seqno
        if not with_seqno and (least is None or seqno < least):
            least = seqno
        objects.append(
            char_dict(
                page_number,
                float_of(floats, char_x0),
                float_of(floats, char_x1),
                float_of(floats, char_top),
                float_of(floats, char_bottom),
                float_of(floats, doctop + char_top),
                float_of(floats, char_x1 - char_x0),
                float_of(floats, char_bottom - char_top),
                text,
                float_of(floats, y0),
                float_of(floats, y1),
                cached_by_identity(font_names, decoder, font_name, decoder),
                float_of(floats, x1 - x0 if is_vertical else y1 - y0),
                field(mark, 4),
                field(mark, 5),
                ma * md * scaling > 0 and mb * mc <= 0,
                float_of(floats, advance),
                seqno,
                (
                    float_of(floats, ma),
                    float_of(floats, mb),
                    float_of(floats, mc),
                    float_of(floats, md),
                    float_of(floats, me),
                    float_of(floats, mf),
                ),
                field(mark, 3),
                field(mark, 1),
                field(mark, 2),
                with_seqno,
            )
        )
    if least is not None:
        least_seqno.append(least)
    return objects


MEMBER_DESCRIPTOR = cython.declare(object, types.MemberDescriptorType)


@cython.cfunc
def slot_offset(cls: type, name: str) -> cython.Py_ssize_t:
    # Where instances of cls keep the named __slots__ member, or -1 if it is not one.
    descriptor = getattr(cls, name, None)
    if type(descriptor) is not MEMBER_DESCRIPTOR:
        return -1
    member: cython.pointer[PyMemberDef] = cython.cast(
        cython.pointer[PyMemberDescrObject], descriptor
    ).d_member
    return member.offset if member.type == Py_T_OBJECT_EX else -1


@cython.cfunc
@cython.inline
def slot(obj: object, offset: cython.Py_ssize_t, name: str) -> object:
    # obj's member at offset, as getattr(obj, name) reads it.
    value: cython.pointer[PyObject] = cython.cast(
        cython.pointer[cython.pointer[PyObject]],
        cython.cast(cython.p_char, cython.cast(cython.pointer[PyObject], obj)) + offset,
    )[0]
    if value is cython.NULL:
        raise AttributeError(name)
    return cython.cast(object, value)


def direct_run_fits(glyphs: tuple, texts: list, glyph_type: type) -> bool:
    """Whether a run show_glyph_run would capture can be kept as placed instead, for
    run_char_dicts: every glyph is a glyph_type, as capture_horizontal_glyphs requires
    before it captures any, and none has a text it might split, which that kernel asks
    about before it declines the run."""
    count: cython.Py_ssize_t = len(glyphs)
    if len(texts) != count:
        return False
    o_split: cython.Py_ssize_t = slot_offset(glyph_type, "split_unicode")
    if o_split < 0:
        return False
    index: cython.Py_ssize_t
    for index in range(count):
        glyph = glyphs[index]
        if type(glyph) is not glyph_type:
            return False
        text = texts[index]
        if type(text) is not str:
            return False
        if slot(glyph, o_split, "split_unicode") and len(cython.cast(str, text)) != 1:
            return False
    return True


@cython.cfunc
def run_char_dicts(
    record: tuple,
    objects: list,
    direct: dict,
    floats: FloatTable,
    placed_glyphs: dict,
    with_seqno: cython.bint,
    glyph_texts: dict,
    widths: dict,
    descents: dict,
    font_names: dict,
    unusable: dict,
    embedded_unusable,
    glyph_text,
    normalized_width,
    descent_of,
    font_name,
    plan_of,
    probe_of,
    page_number,
    pa: cython.double,
    pb: cython.double,
    pc: cython.double,
    pd: cython.double,
    pe: cython.double,
    pf: cython.double,
    media_x0: cython.double,
    media_top: cython.double,
    page_height: cython.double,
    doctop: cython.double,
    nfc: cython.bint,
):
    """plumber_char_dicts for a run kept as placed: the chars of record's glyphs, appended
    to objects, as that loop writes them for the observations and the mark show_glyph_run
    would have made of the run.

    record is (position, decoder, glyphs, texts, font_size, seqno, mcid, tag, color_space,
    stroke_color, fill_color, linear, origins, rise, scaling): the decoded glyphs and the
    text each is shown with, the run's first sequence number, and the fields of its
    PlumberMark. Every glyph of a run is the mark's own, horizontal, and alone in its
    cluster, so of pdfminer's ligature plans only a /ToUnicode mapping changes its text.
    Returns the seqno of the first char written, or None if it writes none; with_seqno
    says whether the dicts hold their seqno.
    What a decoded glyph gives -- its text and width -- is kept in direct under its id,
    beside the glyph, its decoder and its shown text.
    """
    decoder = record[1]
    glyphs: tuple = record[2]
    texts: list = record[3]
    count: cython.Py_ssize_t = len(glyphs)
    if not count:
        return None
    font_size: cython.double = as_double(record[4])
    seqno = record[5]
    mcid = record[6]
    tag = record[7]
    color_space = record[8]
    stroke_color = record[9]
    fill_color = record[10]
    linear = record[11]
    origins = record[12]
    rise: cython.double = as_double(record[13])
    scaling: cython.double = as_double(record[14])
    a: cython.double = as_double(item(linear, 0))
    b: cython.double = as_double(item(linear, 1))
    c: cython.double = as_double(item(linear, 2))
    d: cython.double = as_double(item(linear, 3))
    e: cython.double
    f: cython.double
    cls: type = type(glyphs[0])
    o_char_code: cython.Py_ssize_t = slot_offset(cls, "char_code")
    o_cid: cython.Py_ssize_t = slot_offset(cls, "cid")
    o_code_bytes: cython.Py_ssize_t = slot_offset(cls, "code_bytes")
    o_unicode_source: cython.Py_ssize_t = slot_offset(cls, "unicode_source")
    o_alternates: cython.Py_ssize_t = slot_offset(cls, "alternates")
    slots: cython.bint = (
        o_char_code >= 0
        and o_cid >= 0
        and o_code_bytes >= 0
        and o_unicode_source >= 0
        and o_alternates >= 0
    )
    probe: object = None
    known = unusable.get(id(decoder))
    if known is None or cython.cast(tuple, known)[0] is not decoder:
        decoded = glyphs[0]
        probe = probe_of(
            (
                decoder,
                decoded.char_code,
                decoded.cid,
                decoded.code_bytes,
                decoded.unicode_source,
                texts[0],
                decoded.alternates,
            )
        )
        known = (decoder, embedded_unusable(probe))
        unusable[id(decoder)] = known
    if cython.cast(tuple, known)[1]:
        return None
    ma: cython.double = a * pa + b * pc
    mb: cython.double = a * pb + b * pd
    mc: cython.double = c * pa + d * pc
    md: cython.double = c * pb + d * pd
    me: cython.double
    mf: cython.double
    # One float object for each of the run's shared values.
    ma_value: object = float_of(floats, ma)
    mb_value: object = float_of(floats, mb)
    mc_value: object = float_of(floats, mc)
    md_value: object = float_of(floats, md)
    upright: object = ma * md * scaling > 0 and mb * mc <= 0
    font_name_value: object = None
    descent: cython.double = 0.0
    width: cython.double
    advance: cython.double
    left: cython.double
    bottom: cython.double = 0.0
    right: cython.double
    top: cython.double = 0.0
    x0: cython.double
    x1: cython.double
    y0: cython.double
    y1: cython.double
    char_x0: cython.double
    char_top: cython.double
    char_x1: cython.double
    char_bottom: cython.double
    hit: cython.bint
    index: cython.Py_ssize_t
    key: tuple = None
    projected: object = None
    placed: object = None
    for index in range(count):
        decoded = glyphs[index]
        shown = texts[index]
        entry = direct.get(id(decoded))
        hit = (
            entry is not None
            and cython.cast(tuple, entry)[0] is decoded
            and cython.cast(tuple, entry)[1] is decoder
            and (cython.cast(tuple, entry)[2] is shown or cython.cast(tuple, entry)[2] == shown)
        )
        if hit:
            text = cython.cast(tuple, entry)[3]
            width_value = cython.cast(tuple, entry)[4]
        else:
            if slots and type(decoded) is cls:
                key = (
                    decoder,
                    slot(decoded, o_char_code, "char_code"),
                    slot(decoded, o_cid, "cid"),
                    slot(decoded, o_code_bytes, "code_bytes"),
                    slot(decoded, o_unicode_source, "unicode_source"),
                    shown,
                    slot(decoded, o_alternates, "alternates"),
                )
            else:
                key = (
                    decoder,
                    decoded.char_code,
                    decoded.cid,
                    decoded.code_bytes,
                    decoded.unicode_source,
                    shown,
                    decoded.alternates,
                )
            placed = placed_glyphs.get(key)
            if placed is not None:
                text = cython.cast(tuple, placed)[0]
                width_value = cython.cast(tuple, placed)[1]
            else:
                probe = probe_of(key)
                # ligature_overrides: a glyph /ToUnicode maps, alone in its cluster, takes
                # the mapped text; no other plan finds a run's glyph the neighbours it needs.
                plan = plan_of(probe)
                if plan is not None and item(plan, 0) == "mapped":
                    text = item(plan, 1)
                    projected = None
                else:
                    text = glyph_texts.get(key)
                    if text is None:
                        text = glyph_texts[key] = glyph_text(probe)
                    projected = text
        if index == 0:
            known = descents.get(id(decoder))
            if known is None or cython.cast(tuple, known)[0] is not decoder:
                if probe is None:
                    probe = probe_of(
                        (
                            decoder,
                            decoded.char_code,
                            decoded.cid,
                            decoded.code_bytes,
                            decoded.unicode_source,
                            shown,
                            decoded.alternates,
                        )
                    )
                known = (decoder, descent_of(probe))
                descents[id(decoder)] = known
            descent = as_double(cython.cast(tuple, known)[1]) * font_size
            bottom = descent + rise
            top = descent + rise + font_size
        if not hit:
            if placed is None:
                width_key = (*key, projected)
                width_value = widths.get(width_key)
                if width_value is None:
                    width_value = widths[width_key] = normalized_width(probe, projected)
                placed_glyphs[key] = (text, width_value)
            direct[id(decoded)] = (decoded, decoder, shown, text, width_value)
        e = as_double(item(origins, 2 * index))
        f = as_double(item(origins, 2 * index + 1))
        width = as_double(width_value)
        advance = width * font_size * scaling
        left = 0.0
        right = advance
        me = e * pa + f * pc + pe
        mf = e * pb + f * pd + pf
        x0 = py_min(
            py_min(py_min(ma * left + mc * bottom + me, ma * left + mc * top + me),
                   ma * right + mc * bottom + me),
            ma * right + mc * top + me,
        )  # fmt: skip
        x1 = py_max(
            py_max(py_max(ma * left + mc * bottom + me, ma * left + mc * top + me),
                   ma * right + mc * bottom + me),
            ma * right + mc * top + me,
        )  # fmt: skip
        y0 = py_min(
            py_min(py_min(mb * left + md * bottom + mf, mb * left + md * top + mf),
                   mb * right + md * bottom + mf),
            mb * right + md * top + mf,
        )  # fmt: skip
        y1 = py_max(
            py_max(py_max(mb * left + md * bottom + mf, mb * left + md * top + mf),
                   mb * right + md * bottom + mf),
            mb * right + md * top + mf,
        )  # fmt: skip
        if nfc and text == ";":
            text = ";"
        char_x0 = x0 + media_x0
        char_top = page_height - y1 + media_top
        char_x1 = x1 + media_x0
        char_bottom = page_height - y0 + media_top
        if index == 0:
            font_name_value = cached_by_identity(font_names, decoder, font_name, decoder)
        objects.append(
            char_dict(
                page_number,
                float_of(floats, char_x0),
                float_of(floats, char_x1),
                float_of(floats, char_top),
                float_of(floats, char_bottom),
                float_of(floats, doctop + char_top),
                float_of(floats, char_x1 - char_x0),
                float_of(floats, char_bottom - char_top),
                text,
                float_of(floats, y0),
                float_of(floats, y1),
                font_name_value,
                float_of(floats, y1 - y0),
                stroke_color,
                fill_color,
                upright,
                float_of(floats, advance),
                seqno + index if with_seqno else None,
                (
                    ma_value,
                    mb_value,
                    mc_value,
                    md_value,
                    float_of(floats, me),
                    float_of(floats, mf),
                ),
                color_space,
                mcid,
                tag,
                with_seqno,
            )
        )
    return seqno


def ligature_overrides(glyphs, plan_of, override_at):
    """core_pdf_compat.pdfminer's pdfminer_ligature_overrides: the override of each glyph
    pdfminer gives another text or box, by the glyph's id, and the ids of the glyphs those
    take in.

    plan_of(glyph) says what a glyph can start, and is asked once for each decoder and
    codes: a page repeats them, and the glyphs keep their decoders alive for the call, so
    a decoder's identity is a safe key. A glyph with no plan has no override. A glyph its
    /ToUnicode maps, which no neighbour shares a cluster with, takes the mapped text with
    its own box and baseline. Any other is left to
    override_at(glyphs, index, plan, overrides, skipped), which reads its neighbours.

    The glyphs' fields are read from their slots where the first glyph's class keeps them
    there, and as attributes otherwise.
    """
    overrides: dict = {}
    skipped: set = set()
    # Per decoder id: per code bytes, the (cid, char code, plan) first seen with them; a
    # glyph with the same bytes and another cid or char code is planned under all three.
    decoders: dict = {}
    by_code: dict = None
    exceptions: dict = {}
    items: tuple = glyphs if type(glyphs) is tuple else tuple(glyphs)
    count: cython.Py_ssize_t = len(items)
    index: cython.Py_ssize_t
    cls: type = type(items[0]) if count else None
    o_style: cython.Py_ssize_t = -1
    o_code_bytes: cython.Py_ssize_t = -1
    o_cid: cython.Py_ssize_t = -1
    o_char_code: cython.Py_ssize_t = -1
    o_cluster_key: cython.Py_ssize_t = -1
    o_advance_bbox: cython.Py_ssize_t = -1
    o_baseline: cython.Py_ssize_t = -1
    o_decoder: cython.Py_ssize_t = -1
    if count:
        o_style = slot_offset(cls, "style")
        o_code_bytes = slot_offset(cls, "code_bytes")
        o_cid = slot_offset(cls, "cid")
        o_char_code = slot_offset(cls, "char_code")
        o_cluster_key = slot_offset(cls, "cluster_key")
        o_advance_bbox = slot_offset(cls, "advance_bbox")
        o_baseline = slot_offset(cls, "baseline")
    slots: cython.bint = (
        o_style >= 0
        and o_code_bytes >= 0
        and o_cid >= 0
        and o_char_code >= 0
        and o_cluster_key >= 0
        and o_advance_bbox >= 0
        and o_baseline >= 0
    )
    direct: cython.bint
    style_cls: type = None
    last_style: object = None
    decoder: object = None
    last_decoder: object = None
    for index in range(count):
        glyph = items[index]
        direct = slots and type(glyph) is cls
        if direct:
            style = slot(glyph, o_style, "style")
            if style is not last_style:
                if type(style) is not style_cls:
                    style_cls = type(style)
                    o_decoder = slot_offset(style_cls, "font_decoder")
                decoder = (
                    slot(style, o_decoder, "font_decoder") if o_decoder >= 0 else style.font_decoder
                )
                last_style = style
            code_bytes = slot(glyph, o_code_bytes, "code_bytes")
            cid = slot(glyph, o_cid, "cid")
            char_code = slot(glyph, o_char_code, "char_code")
        else:
            decoder = glyph.style.font_decoder
            last_style = None
            code_bytes = glyph.code_bytes
            cid = glyph.cid
            char_code = glyph.char_code
        if by_code is None or decoder is not last_decoder:
            # The entry keeps the decoder beside its plans, as cached_by_identity does.
            known = decoders.get(id(decoder))
            if known is None or item(known, 0) is not decoder:
                known = (decoder, {})
                decoders[id(decoder)] = known
            by_code = item(known, 1)
            last_decoder = decoder
        entry = by_code.get(code_bytes)
        if entry is None:
            plan = plan_of(glyph)
            by_code[code_bytes] = (cid, char_code, plan)
        elif item(entry, 0) == cid and item(entry, 1) == char_code:
            plan = item(entry, 2)
        else:
            key = (id(decoder), code_bytes, cid, char_code)
            entry = exceptions.get(key)
            if entry is None:
                plan = plan_of(glyph)
                exceptions[key] = (plan,)
            else:
                plan = item(entry, 0)
        if plan is None:
            continue
        if item(plan, 0) == "mapped":
            cluster_id = slot(glyph, o_cluster_key, "cluster_key") if direct else glyph.cluster_key
            if cluster_id is not None and index + 1 < count:
                following = items[index + 1]
                following_cluster = (
                    slot(following, o_cluster_key, "cluster_key")
                    if slots and type(following) is cls
                    else following.cluster_key
                )
                clustered = following_cluster == cluster_id
            else:
                clustered = False
            if not clustered:
                if direct:
                    overrides[id(glyph)] = (
                        item(plan, 1),
                        slot(glyph, o_advance_bbox, "advance_bbox"),
                        slot(glyph, o_baseline, "baseline"),
                    )
                else:
                    overrides[id(glyph)] = (item(plan, 1), glyph.advance_bbox, glyph.baseline)
                continue
        override_at(items, index, plan, overrides, skipped)
    return overrides, skipped


def place_glyphs(
    array,
    decode_glyphs,
    string_type,
    empty_text: str,
    decoder,
    places: tuple,
    widths: dict,
    decoder_widths: dict,
    width_of,
    show_run,
    show_alone,
    decoded_strings: dict = None,
):
    """core_pdf_compat.pdfminer's append_glyphs: where pdfminer's render_string places the
    glyphs of a horizontal TJ array, and the cursor after them.

    places is (cursor, adjustment_scale, char_space, word_space, font_size, scale,
    a, b, e, f, offset_x, offset_y): a number of the array moves the cursor back by itself
    times adjustment_scale; a glyph sits at the cursor on the line matrix (a, b, e, f)
    plus the offset, and moves the cursor by its width times font_size times scale, and
    by word_space after a width code of 32; char_space goes before every glyph but the
    array's first thing.

    A glyph's width is decoder_widths' entry for its id, (glyph, width), or widths' for
    (decoder, char_code, cid, code_bytes, unicode_source, text, alternates), or
    width_of(that key), which stores it there. Placed glyphs go to
    show_run(glyphs, texts, origins, cursors) together; a glyph whose text splits goes,
    after those before it, to show_alone(glyph, text, e, f, cursor), which returns its
    width or None for a glyph that moves nothing. Every product and sum is the double
    Python's float arithmetic gives, in the same order.

    decoded_strings, when given, keeps what decode_glyphs returns for each string's bytes,
    which depends on the bytes alone for one decoder, so a string a page repeats is
    decoded once.
    """
    cursor: cython.double = as_double(item(places, 0))
    adjustment_scale: cython.double = as_double(item(places, 1))
    char_space: cython.double = as_double(item(places, 2))
    word_space: cython.double = as_double(item(places, 3))
    font_size: cython.double = as_double(item(places, 4))
    scale: cython.double = as_double(item(places, 5))
    la: cython.double = as_double(item(places, 6))
    lb: cython.double = as_double(item(places, 7))
    le: cython.double = as_double(item(places, 8))
    lf: cython.double = as_double(item(places, 9))
    offset_x: cython.double = as_double(item(places, 10))
    offset_y: cython.double = as_double(item(places, 11))
    e: cython.double
    f: cython.double
    needs_spacing: cython.bint = False
    direct: cython.bint = False
    cls: type = None
    o_unicode: cython.Py_ssize_t = -1
    o_split: cython.Py_ssize_t = -1
    o_width_code: cython.Py_ssize_t = -1
    run: list = []
    texts: list = []
    origins: list = []
    cursors: list = []
    for value in array:
        if isinstance(value, (int, float)):
            cursor -= as_double(value) * adjustment_scale
            needs_spacing = True
            continue
        if not isinstance(value, string_type):
            continue
        data = value.data
        if decoded_strings is not None and type(data) is bytes:
            decoded_run = decoded_strings.get(data)
            if decoded_run is None:
                decoded_run = decode_glyphs(data)
                decoded_strings[data] = decoded_run
        else:
            decoded_run = decode_glyphs(data)
        for decoded in decoded_run:
            if type(decoded) is not cls:
                cls = type(decoded)
                o_unicode = slot_offset(cls, "unicode")
                o_split = slot_offset(cls, "split_unicode")
                o_width_code = slot_offset(cls, "width_code")
                direct = o_unicode >= 0 and o_split >= 0 and o_width_code >= 0
            if direct:
                text = slot(decoded, o_unicode, "unicode") or empty_text
                splits = slot(decoded, o_split, "split_unicode")
            else:
                text = decoded.unicode or empty_text
                splits = decoded.split_unicode
            if needs_spacing:
                cursor += char_space
            e = cursor * la + le + offset_x
            f = cursor * lb + lf + offset_y
            if splits and len(text) > 1:
                show_run(run, texts, origins, cursors)
                run = []
                texts = []
                origins = []
                cursors = []
                width = show_alone(decoded, text, e, f, cursor)
                if width is not None:
                    cursor += as_double(width) * font_size * scale
            else:
                run.append(decoded)
                texts.append(text)
                origins.append(e)
                origins.append(f)
                cursors.append(cursor)
                known = decoder_widths.get(id(decoded))
                if (
                    type(known) is tuple
                    and len(cython.cast(tuple, known)) == 2
                    and cython.cast(tuple, known)[0] is decoded
                ):
                    width = cython.cast(tuple, known)[1]
                else:
                    key = (
                        decoder,
                        decoded.char_code,
                        decoded.cid,
                        decoded.code_bytes,
                        decoded.unicode_source,
                        text,
                        decoded.alternates,
                    )
                    width = widths.get(key)
                    if width is None:
                        width = width_of(key)
                    decoder_widths[id(decoded)] = (decoded, width)
                cursor += as_double(width) * font_size * scale
            width_code = slot(decoded, o_width_code, "width_code") if direct else decoded.width_code
            if width_code == 32:
                cursor += word_space
            needs_spacing = True
    show_run(run, texts, origins, cursors)
    return cursor


def run_matrices(matrices: dict, start: cython.Py_ssize_t, cursors: list, line_ctm: tuple):
    """core_pdf_compat.pdfminer's show_run: pdfminer's char matrix of each glyph of a run,
    the line matrix times the ctm translated along x by the glyph's cursor, under the
    glyph's index from start on."""
    a = line_ctm[0]
    b = line_ctm[1]
    c = line_ctm[2]
    d = line_ctm[3]
    ma: cython.double = as_double(a)
    mb: cython.double = as_double(b)
    # Python's 0 * c and 0 * d: a zero, or a nan for an infinite c or d.
    zc: cython.double = 0.0 * as_double(c)
    zd: cython.double = 0.0 * as_double(d)
    me: cython.double = as_double(line_ctm[4])
    mf: cython.double = as_double(line_ctm[5])
    x: cython.double
    index: cython.Py_ssize_t
    for index in range(len(cursors)):
        x = as_double(cursors[index])
        matrices[start + index] = (a, b, c, d, x * ma + zc + me, x * mb + zd + mf)


# A glyph pdfminer_chars leaves to the Python loop, and one that makes no char.
LEFT = cython.declare(object, None)
NO_CHAR = cython.declare(object, object())


def no_char() -> object:
    """The marker pdfminer_chars returns for a glyph that makes no char."""
    return NO_CHAR


@cython.cfunc
def provenance_entry(cache: dict, provenance: object, is_clipped: object) -> object:
    # What a glyph's provenance gives every glyph that shares it: whether a form clips it
    # away, its four-value text matrix as floats (None for any other), its horizontal scale
    # and its text rise -- or None, which leaves its glyphs to the Python loop, where a
    # value that does not convert raises as it always has.
    known = cache.get(id(provenance))
    if known is not None and cython.cast(tuple, known)[0] is provenance:
        return cython.cast(tuple, known)[1]
    entry: object = None
    try:
        values = dict(provenance)
        clipped = bool(is_clipped(values))
        text_matrix = values.get("text_matrix")
        floats = None
        if isinstance(text_matrix, (tuple, list)) and len(text_matrix) == 4:
            floats = tuple(map(float, text_matrix))
        entry = (
            clipped,
            floats,
            float(values.get("horizontal_scale", 100.0)) * 0.01,
            float(values.get("text_rise", 0.0) or 0.0),
        )
    except Exception:  # noqa: BLE001
        entry = None
    cache[id(provenance)] = (provenance, entry)
    return entry


@cython.cfunc
@cython.inline
def member(obj: object, offset: cython.Py_ssize_t, name: str) -> object:
    # getattr(obj, name), read from the slot at offset when the name is one (offset >= 0).
    if offset >= 0:
        return slot(obj, offset, name)
    return getattr(obj, name)


@cython.cfunc
@cython.inline
@cython.exceptval(check=False)
def slot_set(obj: object, offset: cython.Py_ssize_t, value: object) -> cython.void:
    # Write value into the empty slot at offset of an object just allocated.
    Py_INCREF(value)
    cython.cast(
        cython.pointer[cython.pointer[PyObject]],
        cython.cast(cython.p_char, cython.cast(cython.pointer[PyObject], obj)) + offset,
    )[0] = cython.cast(cython.pointer[PyObject], value)


# The slots an LTChar's __init__ writes, in this order: bbox, text, fontname and size, then
# what LTComponent._post_init derives from the box.
CHAR_SLOTS = cython.declare(
    tuple, ("bbox", "text", "fontname", "size", "x0", "y0", "x1", "y1", "width", "height")
)
# The GlyphObservation and GlyphStyle fields pdfminer_chars reads.
OBSERVATION_READS = cython.declare(
    tuple,
    (
        "style", "text", "advance_bbox", "baseline", "char_code", "cid", "code_bytes",
        "unicode_source", "alternates",
    ),
)  # fmt: skip
STYLE_READS = cython.declare(
    tuple, ("font_decoder", "provenance", "font_size", "effective_font_size")
)


@cython.cfunc
def slot_offsets(cls: type, names: tuple, out: cython.p_Py_ssize_t) -> cython.bint:
    # Each name's slot offset into out (-1 for a name that is not an object slot); whether
    # every name is one.
    every: cython.bint = True
    index: cython.Py_ssize_t
    for index in range(len(names)):
        out[index] = slot_offset(cls, names[index])
        if out[index] < 0:
            every = False
    return every


@cython.cfunc
def pdfminer_char(
    char_a: cython.double,
    char_b: cython.double,
    char_c: cython.double,
    char_d: cython.double,
    char_e: cython.double,
    char_f: cython.double,
    width: cython.double,
    descent_unit: cython.double,
    font_size: cython.double,
    horizontal_scale: cython.double,
    rise: cython.double,
    text: object,
    name: object,
    char_type: object,
    char_cls: type,
    char_slots: cython.p_Py_ssize_t,
    floats: FloatTable,
) -> object:
    # The LTChar of a glyph under pdfminer's char matrix (char_a .. char_f), written in its
    # slots when char_cls is given (see pdfminer_chars), else made by char_type. Each float
    # it holds comes from floats, so a value the page's chars repeat is one object.
    descent: cython.double
    advance: cython.double
    low: cython.double
    high: cython.double
    x0: cython.double
    y0: cython.double
    x1: cython.double
    y1: cython.double
    # pdfminer's own arithmetic, from LTChar: its rounding decides which boxes touch.
    descent = descent_unit * font_size
    advance = width * font_size * horizontal_scale
    low = descent + rise
    high = descent + rise + font_size
    x0 = py_min(
        py_min(py_min(char_a * 0.0 + char_c * low + char_e,
                      char_a * advance + char_c * low + char_e),
               char_a * advance + char_c * high + char_e),
        char_a * 0.0 + char_c * high + char_e,
    )  # fmt: skip
    x1 = py_max(
        py_max(py_max(char_a * 0.0 + char_c * low + char_e,
                      char_a * advance + char_c * low + char_e),
               char_a * advance + char_c * high + char_e),
        char_a * 0.0 + char_c * high + char_e,
    )  # fmt: skip
    y0 = py_min(
        py_min(py_min(char_b * 0.0 + char_d * low + char_f,
                      char_b * advance + char_d * low + char_f),
               char_b * advance + char_d * high + char_f),
        char_b * 0.0 + char_d * high + char_f,
    )  # fmt: skip
    y1 = py_max(
        py_max(py_max(char_b * 0.0 + char_d * low + char_f,
                      char_b * advance + char_d * low + char_f),
               char_b * advance + char_d * high + char_f),
        char_b * 0.0 + char_d * high + char_f,
    )  # fmt: skip
    bx0 = cython.declare(object, float_of(floats, x0))
    by0 = cython.declare(object, float_of(floats, y0))
    bx1 = cython.declare(object, float_of(floats, x1))
    by1 = cython.declare(object, float_of(floats, y1))
    height = cython.declare(object, float_of(floats, y1 - y0))
    if char_cls is None:
        return char_type((bx0, by0, bx1, by1), text, name, height)
    # LTChar((x0, y0, x1, y1), text, name, y1 - y0): its size is its height, y1 - y0.
    character = char_cls.__new__(char_cls)
    slot_set(character, char_slots[0], (bx0, by0, bx1, by1))
    slot_set(character, char_slots[1], text)
    slot_set(character, char_slots[2], name)
    slot_set(character, char_slots[3], height)
    slot_set(character, char_slots[4], bx0)
    slot_set(character, char_slots[5], by0)
    slot_set(character, char_slots[6], bx1)
    slot_set(character, char_slots[7], by1)
    slot_set(character, char_slots[8], float_of(floats, x1 - x0))
    slot_set(character, char_slots[9], height)
    return character


@cython.cfunc
def placed_run_length(
    run: object, index: cython.Py_ssize_t, count: cython.Py_ssize_t
) -> cython.Py_ssize_t:
    # How many glyphs a placed run stands for, checking that it starts at index and they fit.
    length: cython.Py_ssize_t = len(run.glyphs)
    if run.start != index or length < 1 or index + length > count:
        raise ValueError("a placed run stands in the glyphs from its start on")
    return length


@cython.cfunc
def placed_run_chars(
    run: object,
    start: cython.Py_ssize_t,
    results: list,
    strict_resources: cython.bint,
    unusable: dict,
    provenances: dict,
    entries: dict,
    glyph_texts: dict,
    plans: dict,
    descents: dict,
    font_names: dict,
    embedded_unusable: object,
    is_clipped: object,
    glyph_text: object,
    projected_widths: object,
    descent_of: object,
    font_name: object,
    probe_of: object,
    plan_of: object,
    char_type: object,
    char_cls: type,
    char_slots: cython.p_Py_ssize_t,
    empty_glyph_text: object,
    floats: FloatTable,
) -> object:
    """pdfminer_chars for the glyphs of a placed run, written to results from start on:
    what it writes for the observations the run stands for. Returns the run's decoder.

    Every glyph would be observed with its decoder, style, shown text, a baseline, a float
    box and a sequence number and cluster of its own, which leaves pdfminer_chars none of
    its observations to the Python loop, given what PdfminerTextState.place_run asks of a
    run: so no check of those is made here. Of pdfminer's ligature overrides only a mapped
    /ToUnicode text reaches such a glyph, with its own box and baseline. Its char matrix is
    run_matrices', from the run's line matrix and the glyph's cursor. A glyph's text, plan
    and widths are kept in entries under the decoded glyph's id, beside the glyph, its
    decoder and its shown text, and computed from the probe of its key, which holds every
    field the callbacks read of an observation.
    """
    style = run.style
    decoder = style.font_decoder
    glyphs: tuple = run.glyphs
    texts: list = run.texts
    cursors: list = run.cursors
    line_ctm: tuple = run.line_ctm
    count: cython.Py_ssize_t = len(glyphs)
    index: cython.Py_ssize_t
    if strict_resources and cached_by_identity(unusable, decoder, embedded_unusable, run):
        for index in range(count):
            results[start + index] = NO_CHAR
        return decoder
    entry = provenance_entry(provenances, style.provenance, is_clipped)
    if entry is None or cython.cast(tuple, entry)[1] is None:
        raise TypeError("a placed run's provenance does not convert")
    if cython.cast(tuple, entry)[0]:
        for index in range(count):
            results[start + index] = NO_CHAR
        return decoder
    horizontal_scale: cython.double = cython.cast(tuple, entry)[2]
    rise: cython.double = cython.cast(tuple, entry)[3]
    font_size: cython.double = as_double(style.font_size)
    is_cid_font: cython.bint = bool(getattr(decoder, "is_cid_font", False))
    # run_matrices' char matrix: the line matrix times the ctm, moved along x by the cursor.
    a = item(line_ctm, 0)
    b = item(line_ctm, 1)
    c = item(line_ctm, 2)
    d = item(line_ctm, 3)
    char_a: cython.double = as_double(a)
    char_b: cython.double = as_double(b)
    char_c: cython.double = as_double(c)
    char_d: cython.double = as_double(d)
    zc: cython.double = 0.0 * char_c
    zd: cython.double = 0.0 * char_d
    me: cython.double = as_double(item(line_ctm, 4))
    mf: cython.double = as_double(item(line_ctm, 5))
    x: cython.double
    descent_unit: cython.double = 0.0
    descent_known: cython.bint = False
    name: object = None
    glyph_entry: list
    for index in range(count):
        shown = texts[index]
        if not shown:
            results[start + index] = NO_CHAR
            continue
        decoded = glyphs[index]
        known = entries.get(id(decoded))
        if (
            known is not None
            and cython.cast(list, known)[0] is decoded
            and cython.cast(list, known)[1] is decoder
            and (cython.cast(list, known)[2] is shown or cython.cast(list, known)[2] == shown)
        ):
            glyph_entry = known
        else:
            key = (
                decoder,
                decoded.char_code,
                decoded.cid,
                decoded.code_bytes,
                decoded.unicode_source,
                shown,
                decoded.alternates,
            )
            probe = probe_of(key)
            plan = plans.get(key, DECLINE)
            if plan is DECLINE:
                plan = plans[key] = plan_of(probe)
            # [decoded, decoder, shown, key, probe, ligature text or None, pdfminer text or
            # None for a ligature, widths or None until needed]
            if plan is not None and item(plan, 0) == "mapped":
                glyph_entry = [decoded, decoder, shown, key, probe, item(plan, 1), None, None]
            else:
                glyph_entry = [decoded, decoder, shown, key, probe, None, None, None]
                text_of_glyph = glyph_texts.get(key, DECLINE)
                if text_of_glyph is DECLINE:
                    text_of_glyph = glyph_texts[key] = glyph_text(probe)
                glyph_entry[6] = text_of_glyph
            entries[id(decoded)] = glyph_entry
        ligature_text = glyph_entry[5]
        text_of_glyph = glyph_entry[6]
        is_ligature: cython.bint = ligature_text is not None
        text = (ligature_text if is_ligature else text_of_glyph) or ""
        if not text and shown != empty_glyph_text:
            results[start + index] = NO_CHAR
            continue
        known_widths = glyph_entry[7]
        if known_widths is None:
            key = glyph_entry[3]
            char_code = item(key, 1)
            cid = item(key, 2)
            width_code = cid if is_cid_font else char_code if char_code is not None else cid
            known_widths = glyph_entry[7] = projected_widths(
                glyph_entry[4], width_code, None if is_ligature else text_of_glyph
            )
        width: cython.double = as_double(item(known_widths, 1))
        if not descent_known:
            descent_unit = as_double(cached_by_identity(descents, decoder, descent_of, run))
            name = cached_by_identity(font_names, decoder, font_name, run)
            descent_known = True
        x = as_double(cursors[index])
        results[start + index] = pdfminer_char(
            char_a,
            char_b,
            char_c,
            char_d,
            x * char_a + zc + me,
            x * char_b + zd + mf,
            width,
            descent_unit,
            font_size,
            horizontal_scale,
            rise,
            text,
            name,
            char_type,
            char_cls,
            char_slots,
            floats,
        )
    return decoder


def pdfminer_chars(
    glyphs,
    glyph_matrices: dict,
    strict_resources: cython.bint,
    skipped: set,
    ligatures: dict,
    embedded_unusable,
    is_clipped,
    glyph_text,
    projected_widths,
    descent_of,
    font_name,
    char_type,
    empty_glyph_text,
    placed_type=None,
    probe_of=None,
    plan_of=None,
) -> list:
    """core_pdf_compat.pdfminer's project_page chars for plain horizontal text.

    One entry per glyph: the LTChar the Python loop makes for it, no_char() for a glyph that
    makes none, or None for a glyph left to the loop -- vertical text, a text matrix other
    than four values, a glyph pdfminer's own char matrix does not place, one right after
    vertical text, one the centring rule for a lone wide flat glyph moves, a provenance
    that does not convert, or a number that is not a float. The arithmetic is the loop's,
    in its order.

    A char_type whose fields (CHAR_SLOTS) are all slots, as LTChar's are, is made without
    its __init__, which only assigns them: the slots are written directly, as __init__ and
    LTComponent._post_init would write them. The glyphs' fields are read from their slots
    in the same way, and a decoder's is_vertical and is_cid_font once while glyphs repeat it.
    Every float a char holds -- its box, x0, y0, x1, y1, width and height (its size) -- is
    given by one FloatTable for the call, so the page's chars share a value with the same
    bits as one object, as plumber_char_dicts' do; only identity tells them apart from
    floats made one by one.

    A glyph that is a placed_type (core_pdf_compat.pdfminer's PlacedRun) stands for a glyph
    of a run kept as placed, and the run's chars are written where it starts, as they
    would be from the observations it stands for: see placed_run_chars. probe_of makes the
    record the callbacks read from a glyph's key, and plan_of is pdfminer's ligature plan of
    one; both are needed with placed runs.
    """
    glyph_items: tuple = glyphs if type(glyphs) is tuple else tuple(glyphs)
    count: cython.Py_ssize_t = len(glyph_items)
    results: list = [LEFT] * count
    glyph_index: cython.Py_ssize_t
    # Per glyph key (decoder and decoded fields): [its pdfminer text, its widths or None
    # until needed]; a ligature's widths, keyed the same, apart.
    glyph_entries: dict = {}
    ligature_widths: dict = {}
    descents: dict = {}
    font_names: dict = {}
    unusable: dict = {}
    provenances: dict = {}
    font_size = cython.declare(cython.double)
    width = cython.declare(cython.double)
    descent_unit = cython.declare(cython.double)
    char_a = cython.declare(cython.double)
    char_b = cython.declare(cython.double)
    char_c = cython.declare(cython.double)
    char_d = cython.declare(cython.double)
    char_e = cython.declare(cython.double)
    char_f = cython.declare(cython.double)
    box_x0 = cython.declare(cython.double)
    box_y0 = cython.declare(cython.double)
    box_x1 = cython.declare(cython.double)
    box_y1 = cython.declare(cython.double)
    char_slots = cython.declare(cython.Py_ssize_t[10])
    glyph_slots = cython.declare(cython.Py_ssize_t[9])
    style_slots = cython.declare(cython.Py_ssize_t[4])
    char_cls: type = None
    direct_chars: cython.bint = False
    if isinstance(char_type, type):
        char_cls = char_type
        # Only a class whose __new__ is object's, which takes no part in making the char.
        direct_chars = char_cls.__new__ is object.__new__ and slot_offsets(
            char_cls, CHAR_SLOTS, char_slots
        )
    glyph_cls: type = None
    style_cls: type = None
    # The decoder whose flags were read last, and the previous glyph's decoder.
    flags_decoder: object = DECLINE
    has_vertical: cython.bint = False
    is_vertical: cython.bint = False
    is_cid_font: cython.bint = False
    previous_decoder: object = None
    # A placed run's glyph entries by the decoded glyph's id, and texts and plans by key.
    run_entries: dict = {}
    run_texts: dict = {}
    run_plans: dict = {}
    # The page's chars' float objects: see FloatTable.
    float_table: FloatTable = FloatTable()
    index: cython.Py_ssize_t
    glyph_index = 0
    while glyph_index < count:
        index = glyph_index
        glyph = glyph_items[index]
        glyph_index += 1
        if placed_type is not None and type(glyph) is placed_type:
            # The run's glyphs stand from its start on: write them all, and go past them.
            glyph_index = index + placed_run_length(glyph, index, count)
            previous_decoder = placed_run_chars(
                glyph,
                index,
                results,
                strict_resources,
                unusable,
                provenances,
                run_entries,
                run_texts,
                run_plans,
                descents,
                font_names,
                embedded_unusable,
                is_clipped,
                glyph_text,
                projected_widths,
                descent_of,
                font_name,
                probe_of,
                plan_of,
                char_type,
                char_cls if direct_chars else None,
                char_slots,
                empty_glyph_text,
                float_table,
            )
            continue
        if type(glyph) is not glyph_cls:
            glyph_cls = type(glyph)
            slot_offsets(glyph_cls, OBSERVATION_READS, glyph_slots)
        # The style fields are properties reading glyph.style; read the style once.
        style = member(glyph, glyph_slots[0], "style")
        if type(style) is not style_cls:
            style_cls = type(style)
            slot_offsets(style_cls, STYLE_READS, style_slots)
        decoder = member(style, style_slots[0], "font_decoder")
        # The previous glyph's decoder, which a check below reads, and this one's for the
        # next glyph.
        prior_decoder = previous_decoder
        previous_decoder = decoder
        if strict_resources and cached_by_identity(unusable, decoder, embedded_unusable, glyph):
            results[index] = NO_CHAR
            continue
        provenance = member(style, style_slots[1], "provenance")
        if not provenance:
            continue
        entry = provenance_entry(provenances, provenance, is_clipped)
        if entry is None:
            continue
        if cython.cast(tuple, entry)[0]:
            results[index] = NO_CHAR
            continue
        if id(glyph) in skipped:
            results[index] = NO_CHAR
            continue
        observed_text = member(glyph, glyph_slots[1], "text")
        if not observed_text:
            results[index] = NO_CHAR
            continue
        ligature = ligatures.get(id(glyph))
        observed_baseline = member(glyph, glyph_slots[3], "baseline")
        box = (
            item(ligature, 1)
            if ligature is not None
            else member(glyph, glyph_slots[2], "advance_bbox")
        )
        if len(box) != 4:
            continue
        baseline = item(ligature, 2) if ligature is not None else observed_baseline
        key = (
            decoder,
            member(glyph, glyph_slots[4], "char_code"),
            member(glyph, glyph_slots[5], "cid"),
            member(glyph, glyph_slots[6], "code_bytes"),
            member(glyph, glyph_slots[7], "unicode_source"),
            observed_text,
            member(glyph, glyph_slots[8], "alternates"),
        )
        text_of_glyph = None
        glyph_entry: list = None
        if ligature is None:
            known_entry = glyph_entries.get(key)
            if known_entry is None:
                glyph_entry = [glyph_text(glyph), None]
                glyph_entries[key] = glyph_entry
            else:
                glyph_entry = known_entry
            text_of_glyph = glyph_entry[0]
        text = (item(ligature, 0) if ligature is not None else text_of_glyph) or ""
        if not text and observed_text != empty_glyph_text:
            results[index] = NO_CHAR
            continue
        if decoder is not flags_decoder:
            flags_decoder = decoder
            has_vertical = hasattr(decoder, "is_vertical")
            is_vertical = has_vertical and bool(decoder.is_vertical)
            is_cid_font = bool(getattr(decoder, "is_cid_font", False))
        if is_vertical or baseline is None:
            continue
        floats = cython.cast(tuple, entry)[1]
        if floats is None:
            continue
        # The previous glyph's decoder.is_vertical: known false when it is this decoder,
        # which has the attribute; otherwise read, raising as the read would.
        if index and not (prior_decoder is decoder and has_vertical) and prior_decoder.is_vertical:
            continue
        if not exact_float(member(style, style_slots[2], "font_size"), cython.address(font_size)):
            continue
        # The centring rule for a lone wide flat glyph keeps a count the loop must update.
        if (
            observed_baseline is not None
            and font_size > 0
            and not member(style, style_slots[3], "effective_font_size")
            and exact_float(item(box, 0), cython.address(box_x0))
            and exact_float(item(box, 1), cython.address(box_y0))
            and exact_float(item(box, 2), cython.address(box_x1))
            and exact_float(item(box, 3), cython.address(box_y1))
            and box_x1 - box_x0 >= font_size * 0.8
            and box_y1 - box_y0 <= font_size * 0.1
        ):
            continue
        if not (
            exact_float(item(box, 0), cython.address(box_x0))
            and exact_float(item(box, 1), cython.address(box_y0))
            and exact_float(item(box, 2), cython.address(box_x1))
            and exact_float(item(box, 3), cython.address(box_y1))
        ):
            continue
        exact_matrix = glyph_matrices.get(index)
        if exact_matrix is None or len(exact_matrix) != 6:
            continue
        if not (
            exact_float(item(exact_matrix, 0), cython.address(char_a))
            and exact_float(item(exact_matrix, 1), cython.address(char_b))
            and exact_float(item(exact_matrix, 2), cython.address(char_c))
            and exact_float(item(exact_matrix, 3), cython.address(char_d))
            and exact_float(item(exact_matrix, 4), cython.address(char_e))
            and exact_float(item(exact_matrix, 5), cython.address(char_f))
        ):
            continue
        if glyph_entry is not None:
            known_widths = glyph_entry[1]
        else:
            known_widths = ligature_widths.get(key)
        if known_widths is None:
            char_code = item(key, 1)
            cid = item(key, 2)
            width_code = cid if is_cid_font else char_code if char_code is not None else cid
            known_widths = projected_widths(glyph, width_code, text_of_glyph)
            if glyph_entry is not None:
                glyph_entry[1] = known_widths
            else:
                ligature_widths[key] = known_widths
        if not exact_float(item(known_widths, 1), cython.address(width)):
            continue
        if not exact_float(
            cached_by_identity(descents, decoder, descent_of, glyph), cython.address(descent_unit)
        ):
            continue
        results[index] = pdfminer_char(
            char_a,
            char_b,
            char_c,
            char_d,
            char_e,
            char_f,
            width,
            descent_unit,
            font_size,
            cython.cast(tuple, entry)[2],
            cython.cast(tuple, entry)[3],
            text,
            cached_by_identity(font_names, decoder, font_name, glyph),
            char_type,
            char_cls if direct_chars else None,
            char_slots,
            float_table,
        )
    return results


# The LTChar fields pdfminer_line_breaks reads.
GROUP_READS = cython.declare(tuple, ("x0", "y0", "x1", "y1", "width", "height"))


@cython.cfunc
@cython.inline
def exact_parameter(value: object, out: cython.p_double) -> cython.bint:
    # A layout parameter as Python's float arithmetic meets it beside a float: a float, or
    # an int a double holds exactly.
    return exact_operand(value, out)


def pdfminer_line_breaks(chars: list, line_overlap, char_margin, detect_vertical):
    """Where core_pdf_compat.pdfminer's _group_objects ends each line of chars.

    The index after each line's last char, in order, the last being len(chars); or None
    when a char's x0, y0, x1, y1, width or height, or line_overlap or char_margin, is not a
    float (or, for the parameters, an int a double holds exactly), which leaves the chars
    to the Python loop. Each comparison is the loop's, on the same doubles: min and max
    take the second value only when it compares smaller or greater, as Python's do.
    """
    count: cython.Py_ssize_t = len(chars)
    breaks: list = []
    if count == 0:
        return breaks
    overlap = cython.declare(cython.double)
    margin = cython.declare(cython.double)
    if not (
        exact_parameter(line_overlap, cython.address(overlap))
        and exact_parameter(char_margin, cython.address(margin))
    ):
        return None
    vertical_lines: cython.bint = bool(detect_vertical)
    offsets = cython.declare(cython.Py_ssize_t[6])
    cls: type = None
    ix0 = cython.declare(cython.double)
    iy0 = cython.declare(cython.double)
    ix1 = cython.declare(cython.double)
    iy1 = cython.declare(cython.double)
    iw = cython.declare(cython.double)
    ih = cython.declare(cython.double)
    px0: cython.double = 0.0
    py0: cython.double = 0.0
    px1: cython.double = 0.0
    py1: cython.double = 0.0
    pw: cython.double = 0.0
    ph: cython.double = 0.0
    voverlaps: cython.bint
    hoverlaps: cython.bint
    horizontal: cython.bint
    vertical: cython.bint
    continues: cython.bint
    current_vertical: cython.bint = False
    # The length of the line being gathered.
    current: cython.Py_ssize_t = 0
    index: cython.Py_ssize_t
    for index in range(count):
        character = chars[index]
        if type(character) is not cls:
            cls = type(character)
            slot_offsets(cls, GROUP_READS, offsets)
        if not (
            exact_float(member(character, offsets[0], "x0"), cython.address(ix0))
            and exact_float(member(character, offsets[1], "y0"), cython.address(iy0))
            and exact_float(member(character, offsets[2], "x1"), cython.address(ix1))
            and exact_float(member(character, offsets[3], "y1"), cython.address(iy1))
            and exact_float(member(character, offsets[4], "width"), cython.address(iw))
            and exact_float(member(character, offsets[5], "height"), cython.address(ih))
        ):
            return None
        if index == 0:
            current = 1
        else:
            # _group_objects' tests, in its order: see the proof of its inlining there.
            voverlaps = iy0 <= py1 and py0 <= iy1
            hoverlaps = ix0 <= px1 and px0 <= ix1
            horizontal = (
                voverlaps
                and py_min(ph, ih) * overlap < py_min(iy1 - py0, py1 - iy0)
                and (0.0 if hoverlaps else py_min(fabs(px0 - ix1), fabs(px1 - ix0)))
                < py_max(pw, iw) * margin
            )
            vertical = (
                vertical_lines
                and hoverlaps
                and py_min(pw, iw) * overlap < py_min(ix1 - px0, px1 - ix0)
                and (0.0 if voverlaps else py_min(fabs(py0 - iy1), fabs(py1 - iy0)))
                < py_max(ph, ih) * margin
            )
            continues = (horizontal and not current_vertical) or (vertical and current_vertical)
            if current > 1 and continues:
                current += 1
            elif current > 1:
                breaks.append(index)
                current = 1
            elif vertical and not horizontal:
                current += 1
                current_vertical = True
            elif horizontal and not vertical:
                current += 1
                current_vertical = False
            else:
                breaks.append(index)
                current = 1
                current_vertical = False
        px0 = ix0
        py0 = iy0
        px1 = ix1
        py1 = iy1
        pw = iw
        ph = ih
    breaks.append(count)
    return breaks


# The LTChar fields pdfminer_line_items reads.
LINE_READS = cython.declare(tuple, ("x0", "y0", "x1", "y1", "width", "height", "bbox"))


def pdfminer_line_items(chars: list, word_margin, detect_vertical, anno):
    """core_pdf_compat.pdfminer's _make_line for a line of chars, but for the line itself:
    whether it is vertical, its items (the chars, with anno(" ") between two chars a word
    margin apart and anno("\\n") at the end) and its box, the union of the chars' boxes as
    bbox_union folds it: each value the float object of the char's box it comes from, as
    bbox_union returns it.

    None when a char's x0, y0, x1, y1, width, height or any value of its bbox is not a
    float, or word_margin is neither a float nor an int a double holds exactly, which
    leaves the line to the Python loop. Each comparison and product is the loop's, on the
    same doubles.
    """
    count: cython.Py_ssize_t = len(chars)
    if count == 0:
        return None
    margin_scale = cython.declare(cython.double)
    if not exact_parameter(word_margin, cython.address(margin_scale)):
        return None
    # The loop tests params.word_margin's truth: a NaN is true, either zero false.
    spaced: cython.bint = margin_scale != 0.0 or margin_scale != margin_scale
    offsets = cython.declare(cython.Py_ssize_t[7])
    cls: type = None
    xs0 = cython.declare(cython.double[2])
    xs1 = cython.declare(cython.double[2])
    index: cython.Py_ssize_t
    for index in range(2):
        character = chars[0 if index == 0 else count - 1]
        if type(character) is not cls:
            cls = type(character)
            slot_offsets(cls, LINE_READS, offsets)
        if not (
            exact_float(member(character, offsets[0], "x0"), cython.address(xs0[index]))
            and exact_float(member(character, offsets[2], "x1"), cython.address(xs1[index]))
        ):
            return None
    # items[0].is_hoverlap(items[-1]).
    vertical: cython.bint = (
        bool(detect_vertical) and count > 1 and xs0[1] <= xs1[0] and xs0[0] <= xs1[1]
    )
    ix0 = cython.declare(cython.double)
    iy0 = cython.declare(cython.double)
    ix1 = cython.declare(cython.double)
    iy1 = cython.declare(cython.double)
    iw = cython.declare(cython.double)
    ih = cython.declare(cython.double)
    left = cython.declare(cython.double)
    bottom = cython.declare(cython.double)
    right = cython.declare(cython.double)
    top = cython.declare(cython.double)
    px1: cython.double = 0.0
    py0: cython.double = 0.0
    margin: cython.double
    separated: cython.bint
    ux0: cython.double = 0.0
    uy0: cython.double = 0.0
    ux1: cython.double = 0.0
    uy1: cython.double = 0.0
    # The float objects the union's values are, each a char's box value.
    union_x0: object = None
    union_y0: object = None
    union_x1: object = None
    union_y1: object = None
    output: list = []
    for index in range(count):
        character = chars[index]
        if type(character) is not cls:
            cls = type(character)
            slot_offsets(cls, LINE_READS, offsets)
        box = member(character, offsets[6], "bbox")
        if not (
            exact_float(member(character, offsets[0], "x0"), cython.address(ix0))
            and exact_float(member(character, offsets[1], "y0"), cython.address(iy0))
            and exact_float(member(character, offsets[2], "x1"), cython.address(ix1))
            and exact_float(member(character, offsets[3], "y1"), cython.address(iy1))
            and exact_float(member(character, offsets[4], "width"), cython.address(iw))
            and exact_float(member(character, offsets[5], "height"), cython.address(ih))
            and type(box) is tuple
            and len(cython.cast(tuple, box)) == 4
            and exact_float(cython.cast(tuple, box)[0], cython.address(left))
            and exact_float(cython.cast(tuple, box)[1], cython.address(bottom))
            and exact_float(cython.cast(tuple, box)[2], cython.address(right))
            and exact_float(cython.cast(tuple, box)[3], cython.address(top))
        ):
            return None
        if index == 0:
            ux0 = left
            uy0 = bottom
            ux1 = right
            uy1 = top
            union_x0 = cython.cast(tuple, box)[0]
            union_y0 = cython.cast(tuple, box)[1]
            union_x1 = cython.cast(tuple, box)[2]
            union_y1 = cython.cast(tuple, box)[3]
        else:
            if spaced:
                margin = margin_scale * py_max(iw, ih)
                if vertical:
                    separated = iy1 + margin < py0
                else:
                    separated = px1 < ix0 - margin
                if separated:
                    output.append(anno(" "))
            # bbox_union's fold.
            if left < ux0:
                ux0 = left
                union_x0 = cython.cast(tuple, box)[0]
            if bottom < uy0:
                uy0 = bottom
                union_y0 = cython.cast(tuple, box)[1]
            if right > ux1:
                ux1 = right
                union_x1 = cython.cast(tuple, box)[2]
            if top > uy1:
                uy1 = top
                union_y1 = cython.cast(tuple, box)[3]
        output.append(character)
        px1 = ix1
        py0 = iy0
    output.append(anno("\n"))
    return vertical, output, (union_x0, union_y0, union_x1, union_y1)


# The text line fields pdfminer_text_boxes reads, after LINE_READS' order.
BOX_LINE_READS = cython.declare(tuple, ("x0", "y0", "x1", "y1", "width", "height", "bbox"))
# Coordinates past this size are left to the Python loop: its grid cells are Python ints.
GRID_LIMIT = cython.declare(cython.double, 2.0**40)
# The most grid cells the kernel lays out for a plane.
MAX_CELLS = cython.declare(cython.Py_ssize_t, 1 << 20)
GRID_SIZE = cython.declare(cython.Py_ssize_t, 50)


@cython.cfunc
@cython.inline
@cython.exceptval(check=False)
def floor_div(value: cython.longlong, divisor: cython.longlong) -> cython.longlong:
    # Python's value // divisor for a positive divisor: the quotient rounded down.
    quotient: cython.longlong = value // divisor
    if value % divisor != 0 and value < 0:
        quotient -= 1
    return quotient


@cython.cfunc
@cython.exceptval(check=False)
def grid_span(
    x0: cython.double,
    y0: cython.double,
    x1: cython.double,
    y1: cython.double,
    plane: cython.p_double,
    out: cython.p_longlong,
) -> cython.bint:
    # _LayoutPlane._range of a box: whether it meets the plane, and the cells it walks,
    # range(out[0], out[1]) of x within range(out[2], out[3]) of y. Python's int() of a
    # finite double truncates, as the cast does; max and min keep the plane's edge unless
    # the box's value is beyond it.
    left: cython.double = plane[0]
    bottom: cython.double = plane[1]
    right: cython.double = plane[2]
    top: cython.double = plane[3]
    if x1 <= left or right <= x0 or y1 <= bottom or top <= y0:
        return False
    x0 = py_max(left, x0)
    y0 = py_max(bottom, y0)
    x1 = py_min(right, x1)
    y1 = py_min(top, y1)
    out[0] = floor_div(cython.cast(cython.longlong, x0), GRID_SIZE)
    out[1] = floor_div(cython.cast(cython.longlong, x1 + GRID_SIZE), GRID_SIZE)
    out[2] = floor_div(cython.cast(cython.longlong, y0), GRID_SIZE)
    out[3] = floor_div(cython.cast(cython.longlong, y1 + GRID_SIZE), GRID_SIZE)
    return True


@cython.cfunc
@cython.exceptval(check=False)
def lines_are_neighbors(
    first: cython.Py_ssize_t,
    second: cython.Py_ssize_t,
    kinds: cython.p_char,
    values: cython.p_double,
    ratio: cython.double,
) -> cython.bint:
    # _lines_are_neighbors on two lines' x0, y0, x1, y1, width and height (values, six a
    # line), each line horizontal (kind 0) or vertical (kind 1), in its order of tests.
    f: cython.p_double = values + 6 * first
    s: cython.p_double = values + 6 * second
    tolerance: cython.double
    if kinds[first] == 0 and kinds[second] == 0:
        tolerance = ratio * f[5]
        return (
            not (s[2] <= f[0] or f[2] <= s[0])
            and not (s[3] <= f[1] - tolerance or f[3] + tolerance <= s[1])
            and fabs(s[5] - f[5]) <= tolerance
            and (
                fabs(s[0] - f[0]) <= tolerance
                or fabs(s[2] - f[2]) <= tolerance
                or fabs((s[0] + s[2] - f[0] - f[2]) / 2) <= tolerance
            )
        )
    if kinds[first] == 1 and kinds[second] == 1:
        tolerance = ratio * f[4]
        return (
            not (s[3] <= f[1] or f[3] <= s[1])
            and not (s[2] <= f[0] - tolerance or f[2] + tolerance <= s[0])
            and fabs(s[4] - f[4]) <= tolerance
            and (
                fabs(s[1] - f[1]) <= tolerance
                or fabs(s[3] - f[3]) <= tolerance
                or fabs((s[1] + s[3] - f[1] - f[3]) / 2) <= tolerance
            )
        )
    return False


@cython.cfunc
@cython.exceptval(check=False)
def span_cells(
    span: cython.p_longlong,
    grid_x0: cython.longlong,
    grid_y0: cython.longlong,
    width_cells: cython.longlong,
    height_cells: cython.longlong,
) -> cython.bint:
    # Whether the cells of span all lie in the plane's grid.
    return (
        span[0] >= grid_x0
        and span[2] >= grid_y0
        and span[1] <= grid_x0 + width_cells
        and span[3] <= grid_y0 + height_cells
    )


@cython.cfunc
def union_value(
    lines: list, line_index: cython.Py_ssize_t, field_index: cython.Py_ssize_t, value: cython.double
) -> object:
    # The value of lines[line_index].bbox[field_index] as bbox_union returns it: the float
    # itself, or a float of the value read.
    known = cython.cast(tuple, lines[line_index].bbox)[field_index]
    if type(known) is float:
        return known
    return value


def pdfminer_text_boxes(
    lines: list, margin, plane_bbox: tuple, horizontal_type: type, vertical_type: type
):
    """core_pdf_compat.pdfminer's _group_lines, but for the boxes themselves: each group of
    lines as (vertical, members, box), in its order, the members sorted and box their
    union as that loop sorts and folds them. The caller makes each box and keeps those
    with a positive width and height.

    The plane is _LayoutPlane's grid of 50-unit cells over plane_bbox, each holding the
    lines it meets in the order they were added, and a line's neighbours are found by
    walking the cells of its query box, y then x, as find does: a line is seen once, at
    its first cell, and yielded if its box overlaps the query. Groups merge as the loop's
    dictionary of groups does, by group rather than by list.

    None when the loop would query a SparseLayoutPlane (or its choice is too close to make
    in doubles: Python's sum is compensated), when a line is neither a horizontal_type
    nor a vertical_type, or when a value is not a float or an int a double holds exactly,
    is not finite, or is beyond GRID_LIMIT, or a box's cells fall outside the plane's
    grid or the grid would be too large: which leaves the lines to the Python loop. Every
    comparison and sum is the loop's, on the same doubles.
    """
    count: cython.Py_ssize_t = len(lines)
    if count == 0:
        return []
    ratio = cython.declare(cython.double)
    if not exact_operand(margin, cython.address(ratio)) or not isfinite(ratio):
        return None
    plane = cython.declare(cython.double[4])
    index: cython.Py_ssize_t
    if type(plane_bbox) is not tuple or len(plane_bbox) != 4:
        return None
    for index in range(4):
        if not exact_operand(plane_bbox[index], cython.address(plane[index])) or not (
            isfinite(plane[index]) and fabs(plane[index]) < GRID_LIMIT
        ):
            return None
    # Per line: x0, y0, x1, y1, width and height; its bbox; horizontal (0) or vertical (1).
    values: cython.p_double = cython.NULL
    boxes: cython.p_double = cython.NULL
    kinds: cython.p_char = cython.NULL
    # Per line: the last query that saw it, its group number (-1 for none) and the last
    # group that took it in as a member. Per group: the last query that merged it.
    seen: cython.p_Py_ssize_t = cython.NULL
    group_of: cython.p_Py_ssize_t = cython.NULL
    taken: cython.p_Py_ssize_t = cython.NULL
    merged: cython.p_Py_ssize_t = cython.NULL
    # Each cell's lines, cell_items[cell_starts[cell]:cell_starts[cell + 1]], in line order.
    cell_starts: cython.p_Py_ssize_t = cython.NULL
    cell_items: cython.p_Py_ssize_t = cython.NULL
    filled: cython.p_Py_ssize_t = cython.NULL
    try:
        values = cython.cast(cython.p_double, malloc(6 * count * cython.sizeof(cython.double)))
        boxes = cython.cast(cython.p_double, malloc(4 * count * cython.sizeof(cython.double)))
        kinds = cython.cast(cython.p_char, malloc(count * cython.sizeof(cython.char)))
        seen = cython.cast(cython.p_Py_ssize_t, malloc(count * cython.sizeof(cython.Py_ssize_t)))
        group_of = cython.cast(
            cython.p_Py_ssize_t, malloc(count * cython.sizeof(cython.Py_ssize_t))
        )
        taken = cython.cast(cython.p_Py_ssize_t, malloc(count * cython.sizeof(cython.Py_ssize_t)))
        merged = cython.cast(cython.p_Py_ssize_t, malloc(count * cython.sizeof(cython.Py_ssize_t)))
        if (
            values is cython.NULL
            or boxes is cython.NULL
            or kinds is cython.NULL
            or seen is cython.NULL
            or group_of is cython.NULL
            or taken is cython.NULL
            or merged is cython.NULL
        ):
            raise MemoryError
        offsets = cython.declare(cython.Py_ssize_t[7])
        cls: type = None
        value: cython.double
        field_index: cython.Py_ssize_t
        # The sum _group_lines chooses its plane by.
        grid_entries: cython.double = 0.0
        for index in range(count):
            line = lines[index]
            if type(line) is not cls:
                cls = type(line)
                slot_offsets(cls, BOX_LINE_READS, offsets)
            if isinstance(line, horizontal_type):
                kinds[index] = 0
            elif isinstance(line, vertical_type):
                kinds[index] = 1
            else:
                return None
            for field_index in range(6):
                if not exact_operand(
                    member(line, offsets[field_index], BOX_LINE_READS[field_index]),
                    cython.address(values[6 * index + field_index]),
                ):
                    return None
                value = values[6 * index + field_index]
                if not (isfinite(value) and fabs(value) < GRID_LIMIT):
                    return None
            box = member(line, offsets[6], "bbox")
            if type(box) is not tuple or len(cython.cast(tuple, box)) != 4:
                return None
            for field_index in range(4):
                if not exact_operand(
                    cython.cast(tuple, box)[field_index],
                    cython.address(boxes[4 * index + field_index]),
                ):
                    return None
                value = boxes[4 * index + field_index]
                if not (isfinite(value) and fabs(value) < GRID_LIMIT):
                    return None
            grid_entries += (values[6 * index + 4] / 50 + 1) * (values[6 * index + 5] / 50 + 1)
            seen[index] = -1
            group_of[index] = -1
            taken[index] = -1
            merged[index] = -1
        # sparse_queries = grid_entries > max(65536, len(lines) ** 2), whose sum Python
        # compensates: a sum too close to tell, or a sparse plane, is the loop's.
        threshold: cython.double = py_max(65536.0, cython.cast(cython.double, count) * count)
        if fabs(grid_entries - threshold) <= 1e-6 * py_max(threshold, fabs(grid_entries)):
            return None
        if grid_entries > threshold:
            return None
        # The plane's grid: the cells _range gives the plane's own box, which every box is
        # clamped to.
        span = cython.declare(cython.longlong[4])
        if not grid_span(plane[0], plane[1], plane[2], plane[3], plane, span):
            return None
        grid_x0: cython.longlong = span[0]
        grid_y0: cython.longlong = span[2]
        width_cells: cython.longlong = span[1] - span[0]
        height_cells: cython.longlong = span[3] - span[2]
        if width_cells <= 0 or height_cells <= 0 or width_cells * height_cells > MAX_CELLS:
            return None
        cells: cython.Py_ssize_t = cython.cast(cython.Py_ssize_t, width_cells * height_cells)
        cell_starts = cython.cast(
            cython.p_Py_ssize_t, malloc((cells + 1) * cython.sizeof(cython.Py_ssize_t))
        )
        filled = cython.cast(cython.p_Py_ssize_t, malloc(cells * cython.sizeof(cython.Py_ssize_t)))
        if cell_starts is cython.NULL or filled is cython.NULL:
            raise MemoryError
        cell: cython.Py_ssize_t
        for cell in range(cells + 1):
            cell_starts[cell] = 0
        gx: cython.longlong
        gy: cython.longlong
        # plane.add of each line in order: count each cell's lines, then place them.
        total: cython.Py_ssize_t = 0
        for index in range(count):
            if grid_span(
                boxes[4 * index],
                boxes[4 * index + 1],
                boxes[4 * index + 2],
                boxes[4 * index + 3],
                plane,
                span,
            ):
                if not span_cells(span, grid_x0, grid_y0, width_cells, height_cells):
                    return None
                for gy in range(span[2], span[3]):
                    for gx in range(span[0], span[1]):
                        cell = cython.cast(
                            cython.Py_ssize_t, (gy - grid_y0) * width_cells + (gx - grid_x0)
                        )
                        cell_starts[cell + 1] += 1
                        total += 1
        for cell in range(cells):
            cell_starts[cell + 1] += cell_starts[cell]
            filled[cell] = cell_starts[cell]
        cell_items = cython.cast(
            cython.p_Py_ssize_t, malloc((total or 1) * cython.sizeof(cython.Py_ssize_t))
        )
        if cell_items is cython.NULL:
            raise MemoryError
        for index in range(count):
            if grid_span(
                boxes[4 * index],
                boxes[4 * index + 1],
                boxes[4 * index + 2],
                boxes[4 * index + 3],
                plane,
                span,
            ):
                for gy in range(span[2], span[3]):
                    for gx in range(span[0], span[1]):
                        cell = cython.cast(
                            cython.Py_ssize_t, (gy - grid_y0) * width_cells + (gx - grid_x0)
                        )
                        cell_items[filled[cell]] = index
                        filled[cell] += 1
        # Each group's members, by group number: line index's query makes group index.
        groups: list = []
        members: list
        group: list
        f: cython.p_double
        qx0: cython.double
        qy0: cython.double
        qx1: cython.double
        qy1: cython.double
        tolerance: cython.double
        position: cython.Py_ssize_t
        candidate: cython.Py_ssize_t
        previous: cython.Py_ssize_t
        member_index: cython.Py_ssize_t
        for index in range(count):
            f = values + 6 * index
            if kinds[index] == 1:
                tolerance = ratio * f[4]
                qx0 = f[0] - tolerance
                qy0 = f[1]
                qx1 = f[2] + tolerance
                qy1 = f[3]
            else:
                tolerance = ratio * f[5]
                qx0 = f[0]
                qy0 = f[1] - tolerance
                qx1 = f[2]
                qy1 = f[3] + tolerance
            if not (isfinite(qx0) and isfinite(qy0) and isfinite(qx1) and isfinite(qy1)):
                return None
            members = [index]
            # plane.find(query), each candidate taken as it is yielded.
            if grid_span(qx0, qy0, qx1, qy1, plane, span):
                if not span_cells(span, grid_x0, grid_y0, width_cells, height_cells):
                    return None
                for gy in range(span[2], span[3]):
                    for gx in range(span[0], span[1]):
                        cell = cython.cast(
                            cython.Py_ssize_t, (gy - grid_y0) * width_cells + (gx - grid_x0)
                        )
                        for position in range(cell_starts[cell], cell_starts[cell + 1]):
                            candidate = cell_items[position]
                            if seen[candidate] == index:
                                continue
                            seen[candidate] = index
                            if (
                                boxes[4 * candidate + 2] <= qx0
                                or qx1 <= boxes[4 * candidate]
                                or boxes[4 * candidate + 3] <= qy0
                                or qy1 <= boxes[4 * candidate + 1]
                            ):
                                continue
                            if not lines_are_neighbors(index, candidate, kinds, values, ratio):
                                continue
                            members.append(candidate)
                            previous = group_of[candidate]
                            group_of[candidate] = -1
                            if previous >= 0 and merged[previous] != index:
                                merged[previous] = index
                                members.extend(cython.cast(list, groups[previous]))
            # list({id(member): member for member in members}.values()): first seen first.
            group = []
            for member_value in members:
                member_index = member_value
                if taken[member_index] == index:
                    continue
                taken[member_index] = index
                group.append(member_value)
            for member_value in group:
                group_of[cython.cast(cython.Py_ssize_t, member_value)] = index
            groups.append(group)
        # The groups in the order of their lines' first appearance, each once; merged now
        # marks a group already taken.
        result: list = []
        sources = cython.declare(cython.Py_ssize_t[4])
        vertical: cython.bint
        ux0: cython.double
        uy0: cython.double
        ux1: cython.double
        uy1: cython.double
        for index in range(count):
            previous = group_of[index]
            if previous < 0 or merged[previous] == -2:
                continue
            merged[previous] = -2
            group = groups[previous]
            vertical = kinds[cython.cast(cython.Py_ssize_t, group[0])] == 1
            # members.sort(key=-x1 or -y1) is stable: a tie keeps the members' order, which
            # the position after the key keeps here. No key is a NaN.
            keyed: list = []
            for position in range(len(group)):
                member_index = group[position]
                keyed.append(
                    (-values[6 * member_index + (2 if vertical else 3)], position, member_index)
                )
            keyed.sort()
            members = []
            for position in range(len(keyed)):
                member_index = cython.cast(tuple, keyed[position])[2]
                members.append(lines[member_index])
                # bbox_union of the sorted members' boxes, and the line each value is from.
                f = boxes + 4 * member_index
                if position == 0:
                    ux0 = f[0]
                    uy0 = f[1]
                    ux1 = f[2]
                    uy1 = f[3]
                    sources[0] = sources[1] = sources[2] = sources[3] = member_index
                    continue
                if f[0] < ux0:
                    ux0 = f[0]
                    sources[0] = member_index
                if f[1] < uy0:
                    uy0 = f[1]
                    sources[1] = member_index
                if f[2] > ux1:
                    ux1 = f[2]
                    sources[2] = member_index
                if f[3] > uy1:
                    uy1 = f[3]
                    sources[3] = member_index
            # bbox_union's float(box[k]) is the box's own float, or an int made a float.
            result.append(
                (
                    vertical,
                    members,
                    (
                        union_value(lines, sources[0], 0, ux0),
                        union_value(lines, sources[1], 1, uy0),
                        union_value(lines, sources[2], 2, ux1),
                        union_value(lines, sources[3], 3, uy1),
                    ),
                )
            )
        return result
    finally:
        free(values)
        free(boxes)
        free(kinds)
        free(seen)
        free(group_of)
        free(taken)
        free(merged)
        free(cell_starts)
        free(cell_items)
        free(filled)


# pdfplumber's text directions, as WordExtractor names them.
DIRECTION_TTB = cython.declare(cython.int, 0)
DIRECTION_BTT = cython.declare(cython.int, 1)
DIRECTION_LTR = cython.declare(cython.int, 2)
DIRECTION_RTL = cython.declare(cython.int, 3)
# What plumber_words returns: the words, the words each with its "chars", (word, chars)
# tuples, or extract_text's text.
WORDS_ONLY = cython.declare(cython.int, 0)
WORDS_WITH_CHARS = cython.declare(cython.int, 1)
WORD_TUPLES = cython.declare(cython.int, 2)
WORDS_TEXT = cython.declare(cython.int, 3)
WORDS_LAYOUT = cython.declare(cython.int, 4)
# The most newlines or spaces a TextMap step may add, and the widest layout, the layout
# kernel takes on; past it, Python's arithmetic on its ints is left to Python.
LAYOUT_LIMIT = cython.declare(cython.double, 16777216.0)
# Past this many entries, ordered sorts go to qsort rather than insertion.
ORDERED_SMALL = cython.declare(cython.Py_ssize_t, 16)

# One char of plumber_words: its numbers, and the objects its dict holds (borrowed: the
# kernel runs no Python code that could change the dicts).
PlumberChar = cython.struct(
    x0=cython.double,
    top=cython.double,
    x1=cython.double,
    bottom=cython.double,
    doctop=cython.double,
    height=cython.double,
    upright=cython.longlong,
    x0_object=cython.pointer[PyObject],
    top_object=cython.pointer[PyObject],
    x1_object=cython.pointer[PyObject],
    bottom_object=cython.pointer[PyObject],
    text=cython.pointer[PyObject],
    upright_object=cython.pointer[PyObject],
)
# An item ordered by group, then a, then b, then index: with no NaN, the order Python's
# stable sort gives items keyed (group, a, b) in index order.
Ordered = cython.struct(
    group=cython.Py_ssize_t, a=cython.double, b=cython.double, index=cython.Py_ssize_t
)


@cython.cfunc
@cython.nogil
@cython.exceptval(check=False)
def _compare_ordered(
    left: cython.pointer[cython.const[cython.void]],
    right: cython.pointer[cython.const[cython.void]],
) -> cython.int:
    p: cython.pointer[cython.const[Ordered]] = cython.cast(
        cython.pointer[cython.const[Ordered]], left
    )
    q: cython.pointer[cython.const[Ordered]] = cython.cast(
        cython.pointer[cython.const[Ordered]], right
    )
    if p.group != q.group:
        return -1 if p.group < q.group else 1
    if p.a != q.a:
        return -1 if p.a < q.a else 1
    if p.b != q.b:
        return -1 if p.b < q.b else 1
    return (p.index > q.index) - (p.index < q.index)


@cython.cfunc
@cython.inline
@cython.exceptval(check=False)
def _ordered_before(p: cython.pointer[Ordered], q: cython.pointer[Ordered]) -> cython.bint:
    if p.group != q.group:
        return p.group < q.group
    if p.a != q.a:
        return p.a < q.a
    if p.b != q.b:
        return p.b < q.b
    return p.index < q.index


@cython.cfunc
@cython.exceptval(check=False)
def sort_ordered(items: cython.pointer[Ordered], count: cython.Py_ssize_t) -> cython.void:
    # A total order, so qsort's result is the one order; insertion for a few items.
    position: cython.Py_ssize_t
    k: cython.Py_ssize_t
    held: Ordered
    if count > ORDERED_SMALL:
        qsort(items, count, cython.sizeof(Ordered), _compare_ordered)
        return
    for position in range(1, count):
        held = items[position]
        k = position
        while k > 0 and _ordered_before(cython.address(held), cython.address(items[k - 1])):
            items[k] = items[k - 1]
            k -= 1
        items[k] = held


@cython.cfunc
@cython.exceptval(check=False)
def cluster_groups(
    items: cython.pointer[Ordered],
    count: cython.Py_ssize_t,
    tolerance: cython.double,
    group_of: cython.p_Py_ssize_t,
) -> cython.void:
    """pdfplumber's make_cluster_dict, for items sorted by (a, index): group_of[index] is
    the number of the cluster of the item's value. cluster_list walks the distinct values
    in order, and a value joins the cluster before it when value <= last + tolerance, last
    being the distinct value before it; a tolerance of 0 makes each value its own cluster.
    Equal values are one value, as in the set it is given: 0.0 and -0.0 too, and either
    gives the same last + tolerance, as a tolerance of 0 adds nothing."""
    position: cython.Py_ssize_t
    group: cython.Py_ssize_t = 0
    value: cython.double
    last: cython.double = 0.0
    for position in range(count):
        value = items[position].a
        if position > 0 and value != last:
            if tolerance == 0.0 or not (value <= last + tolerance):
                group += 1
            last = value
        elif position == 0:
            last = value
        group_of[items[position].index] = group


@cython.cfunc
@cython.inline
def direction_code(value: object) -> cython.int:
    # A direction's number, or -1 for anything but one of the four names.
    if type(value) is not str:
        return -1
    if value == "ttb":
        return DIRECTION_TTB
    if value == "btt":
        return DIRECTION_BTT
    if value == "ltr":
        return DIRECTION_LTR
    if value == "rtl":
        return DIRECTION_RTL
    return -1


@cython.cfunc
@cython.inline
def exact_tolerance(value: object, out: cython.p_double) -> cython.bint:
    # A float, or an int a double holds exactly: Python adds and compares such an int as
    # that double. bool, a subclass, and every other type are left to Python.
    if type(value) is int:
        if -(2**53) <= value <= 2**53:
            out[0] = cython.cast(cython.double, value)
            return True
        return False
    return exact_float(value, out)


@cython.cfunc
@cython.inline
def dict_float(
    record: dict, key: str, out: cython.p_double, held: cython.pointer[cython.pointer[PyObject]]
) -> cython.bint:
    # record[key] when it is a float that is not NaN, and the object itself in held.
    found: cython.pointer[PyObject] = PyDict_GetItemWithError(record, key)
    if found is cython.NULL or type(cython.cast(object, found)) is not float:
        return False
    out[0] = cython.cast(cython.double, cython.cast(object, found))
    if isnan(out[0]):
        return False
    if held is not cython.NULL:
        held[0] = found
    return True


@cython.cfunc
def text_is_space(text: str) -> cython.bint:
    # str.isspace(): not empty, and every character whitespace.
    character: cython.Py_UCS4
    if len(text) == 0:
        return False
    for character in text:
        if not character.isspace():
            return False
    return True


@cython.cfunc
@cython.inline
def line_key(row: cython.pointer[PlumberChar], direction: cython.int) -> cython.double:
    # get_line_cluster_key: top, -bottom, x0 or -x1.
    if direction == DIRECTION_TTB:
        return row.top
    if direction == DIRECTION_BTT:
        return -row.bottom
    if direction == DIRECTION_LTR:
        return row.x0
    return -row.x1


@cython.cfunc
@cython.exceptval(check=False)
def begins_new_word(
    prev: cython.pointer[PlumberChar],
    curr: cython.pointer[PlumberChar],
    direction: cython.int,
    x_tolerance: cython.double,
    y_tolerance: cython.double,
) -> cython.bint:
    # WordExtractor.char_begins_new_word, on the same doubles.
    x: cython.double
    y: cython.double
    ax: cython.double
    bx: cython.double
    cx: cython.double
    ay: cython.double
    cy: cython.double
    if direction == DIRECTION_LTR or direction == DIRECTION_RTL:
        x = x_tolerance
        y = y_tolerance
        ay = prev.top
        cy = curr.top
        if direction == DIRECTION_LTR:
            ax = prev.x0
            bx = prev.x1
            cx = curr.x0
        else:
            ax = -prev.x1
            bx = -prev.x0
            cx = -curr.x1
    else:
        x = y_tolerance
        y = x_tolerance
        ay = prev.x0
        cy = curr.x0
        if direction == DIRECTION_TTB:
            ax = prev.top
            bx = prev.bottom
            cx = curr.top
        else:
            ax = -prev.bottom
            bx = -prev.top
            cx = -curr.bottom
    return cx < ax or cx > bx + x or fabs(cy - ay) > y


@cython.cfunc
@cython.inline
def expanded_text(expansions: dict, text: cython.pointer[PyObject]) -> object:
    # expansions.get(c["text"], c["text"] or ""), for a str text: "" when it is empty.
    found: cython.pointer[PyObject] = PyDict_GetItemWithError(expansions, cython.cast(object, text))
    if found is not cython.NULL:
        return cython.cast(object, found)
    return cython.cast(object, text)


def plumber_words(
    chars: list,
    x_tolerance,
    y_tolerance,
    keep_blank_chars: cython.bint,
    split_at_punctuation: str,
    expansions: dict,
    line_dir,
    char_dir,
    line_dir_rotated,
    char_dir_rotated,
    mode: cython.int,
    line_dir_render=None,
    layout=None,
):
    """pdfplumber's WordExtractor.iter_extract_tuples with no extra_attrs, use_text_flow or
    tolerance ratios: the chars grouped by upright as itertools.groupby groups them, each
    group's chars clustered into lines by make_cluster_dict's rule, each line's chars sorted
    by the char direction's key, and split into words as iter_chars_to_words splits them.

    mode WORDS_ONLY gives the words as merge_chars makes them; WORDS_WITH_CHARS each with
    its chars under "chars" after the other keys, as extract_words(return_chars=True) does;
    WORD_TUPLES the (word, chars) tuples; WORDS_TEXT extract_text's text without layout,
    its words clustered into lines by the line direction's key and line_dir_render's
    tolerance, joined by spaces and the lines by newlines, for the caller to render;
    WORDS_LAYOUT the text of WordMap.to_textmap(presorted=True) of the words, rendered
    top-to-bottom and left-to-right, layout holding (layout, layout_width_chars,
    layout_height_chars, layout_bbox, x_shift, y_shift, x_density, y_density, y_tolerance,
    line_dir, char_dir, expansions) as to_textmap reads them (see words_layout).

    A word's x0, top, x1 and bottom are the chars' own floats, the first of equal values
    as bbox_union keeps it; its doctop, height and width the same arithmetic, through a
    FloatTable. Sorts are stable sorts with no NaN key: (key, index) orders.

    None, to leave the chars to the Python loop, when a char is not a dict, its text not a
    str, its upright not an int or bool, its x0, top, x1, bottom or doctop (and height,
    for a btt char direction) not a float or a NaN, a line or char sort key derived from
    them NaN (a btt key, -(top + height), for infinities of opposite signs), a tolerance
    not a float or an int a double holds exactly, or a direction not one of the four
    names.
    """
    count: cython.Py_ssize_t = len(chars)
    xt = cython.declare(cython.double)
    yt = cython.declare(cython.double)
    if not exact_tolerance(x_tolerance, cython.address(xt)) or not exact_tolerance(
        y_tolerance, cython.address(yt)
    ):
        return None
    upright_line: cython.int = direction_code(line_dir)
    upright_char: cython.int = direction_code(char_dir)
    rotated_line: cython.int = direction_code(line_dir_rotated)
    rotated_char: cython.int = direction_code(char_dir_rotated)
    render_line: cython.int = DIRECTION_TTB
    if upright_line < 0 or upright_char < 0 or rotated_line < 0 or rotated_char < 0:
        return None
    if mode == WORDS_TEXT:
        render_line = direction_code(line_dir_render)
        if render_line < 0:
            return None
    # to_textmap's numbers: x_origin, y_origin, x_shift, y_shift, x_density, y_density and
    # y_tolerance; its flag, widths, directions and expansions.
    textmap = cython.declare(cython.double[7])
    textmap_layout: cython.bint = False
    width_chars: cython.longlong = 0
    height_chars: cython.longlong = 0
    textmap_line: cython.int = DIRECTION_TTB
    textmap_char: cython.int = DIRECTION_LTR
    textmap_expansions: dict = None
    if mode == WORDS_LAYOUT:
        if not read_textmap(
            layout,
            textmap,
            cython.address(textmap_layout),
            cython.address(width_chars),
            cython.address(height_chars),
            cython.address(textmap_line),
            cython.address(textmap_char),
        ):
            return None
        textmap_expansions = layout[11]
    if count == 0:
        return "" if mode == WORDS_TEXT or mode == WORDS_LAYOUT else []
    need_height: cython.bint = upright_char == DIRECTION_BTT or rotated_char == DIRECTION_BTT
    rows: cython.pointer[PlumberChar] = cython.NULL
    items: cython.pointer[Ordered] = cython.NULL
    group_of: cython.p_Py_ssize_t = cython.NULL
    # The chars in their final order, each word as [starts[w], ends[w]) of it, and whether
    # its chars are upright.
    placed: cython.p_Py_ssize_t = cython.NULL
    starts: cython.p_Py_ssize_t = cython.NULL
    ends: cython.p_Py_ssize_t = cython.NULL
    directions: cython.p_int = cython.NULL
    upright: cython.int
    index: cython.Py_ssize_t
    row: cython.pointer[PlumberChar]
    # One block for every array, each a multiple of 8 bytes but the last: one allocation
    # a call, as the table extraction calls this for every cell.
    block: cython.p_char = cython.NULL
    boxes: cython.p_double = cython.NULL
    try:
        block = cython.cast(
            cython.p_char,
            malloc(
                count
                * (
                    cython.sizeof(PlumberChar)
                    + cython.sizeof(Ordered)
                    + 4 * cython.sizeof(cython.double)
                    + 4 * cython.sizeof(cython.Py_ssize_t)
                    + cython.sizeof(cython.int)
                )
            ),
        )
        if block is cython.NULL:
            raise MemoryError
        rows = cython.cast(cython.pointer[PlumberChar], block)
        items = cython.cast(cython.pointer[Ordered], rows + count)
        boxes = cython.cast(cython.p_double, items + count)
        group_of = cython.cast(cython.p_Py_ssize_t, boxes + 4 * count)
        placed = group_of + count
        starts = placed + count
        ends = starts + count
        directions = cython.cast(cython.p_int, ends + count)
        found: cython.pointer[PyObject]
        for index in range(count):
            record = chars[index]
            if type(record) is not dict:
                return None
            row = cython.address(rows[index])
            found = PyDict_GetItemWithError(record, "text")
            if found is cython.NULL or type(cython.cast(object, found)) is not str:
                return None
            row.text = found
            found = PyDict_GetItemWithError(record, "upright")
            if found is cython.NULL:
                return None
            upright_value = cython.cast(object, found)
            if type(upright_value) is bool:
                row.upright = 1 if upright_value else 0
            elif type(upright_value) is int and -(2**62) <= upright_value <= 2**62:
                row.upright = upright_value
            else:
                return None
            row.upright_object = found
            if not (
                dict_float(record, "x0", cython.address(row.x0), cython.address(row.x0_object))
                and dict_float(
                    record, "top", cython.address(row.top), cython.address(row.top_object)
                )
                and dict_float(record, "x1", cython.address(row.x1), cython.address(row.x1_object))
                and dict_float(
                    record, "bottom", cython.address(row.bottom), cython.address(row.bottom_object)
                )
                and dict_float(record, "doctop", cython.address(row.doctop), cython.NULL)
            ):
                return None
            if need_height:
                if not dict_float(record, "height", cython.address(row.height), cython.NULL):
                    return None
            else:
                row.height = 0.0

        word_count: cython.Py_ssize_t = 0
        position: cython.Py_ssize_t = 0
        start: cython.Py_ssize_t = 0
        end: cython.Py_ssize_t
        k: cython.Py_ssize_t
        line_direction: cython.int
        char_direction: cython.int
        tolerance: cython.double
        word_start: cython.Py_ssize_t
        line_group: cython.Py_ssize_t
        text_object: object
        while start < count:
            # groupby's group: the chars after the first with an equal upright.
            end = start + 1
            while end < count and rows[end].upright == rows[start].upright:
                end += 1
            upright = rows[start].upright != 0
            if upright:
                line_direction = upright_line
                char_direction = upright_char
            else:
                line_direction = rotated_line
                char_direction = rotated_char
            tolerance = (
                yt if line_direction == DIRECTION_TTB or line_direction == DIRECTION_BTT else xt
            )
            for k in range(end - start):
                items[k].group = 0
                items[k].a = line_key(cython.address(rows[start + k]), line_direction)
                items[k].b = 0.0
                items[k].index = start + k
                # A key derived from infinite coordinates can be NaN, which the sorts do not
                # order as Python's does: left to Python.
                if isnan(items[k].a):
                    return None
            sort_ordered(items, end - start)
            cluster_groups(items, end - start, tolerance, group_of)
            # Each line's chars in the char direction's order: lines in cluster order, a
            # line's chars by their sort key and then the order they came in.
            for k in range(end - start):
                row = cython.address(rows[start + k])
                items[k].group = group_of[start + k]
                if char_direction == DIRECTION_TTB:
                    items[k].a = row.top
                    items[k].b = row.bottom
                elif char_direction == DIRECTION_BTT:
                    items[k].a = -(row.top + row.height)
                    items[k].b = -row.top
                elif char_direction == DIRECTION_LTR:
                    items[k].a = row.x0
                    items[k].b = row.x0
                else:
                    items[k].a = -row.x1
                    items[k].b = -row.x0
                items[k].index = start + k
                # -(top + height) is NaN for an infinite top and height of opposite signs.
                if isnan(items[k].a) or isnan(items[k].b):
                    return None
            sort_ordered(items, end - start)
            # iter_chars_to_words over each line.
            word_start = -1
            line_group = items[0].group
            for k in range(end - start):
                if items[k].group != line_group:
                    if word_start >= 0:
                        starts[word_count] = word_start
                        ends[word_count] = position
                        directions[word_count] = upright
                        word_count += 1
                    word_start = -1
                    line_group = items[k].group
                index = items[k].index
                row = cython.address(rows[index])
                text_object = cython.cast(object, row.text)
                if not keep_blank_chars and text_is_space(text_object):
                    if word_start >= 0:
                        starts[word_count] = word_start
                        ends[word_count] = position
                        directions[word_count] = upright
                        word_count += 1
                    word_start = -1
                    continue
                placed[position] = index
                if text_object in split_at_punctuation:
                    if word_start >= 0:
                        starts[word_count] = word_start
                        ends[word_count] = position
                        directions[word_count] = upright
                        word_count += 1
                    starts[word_count] = position
                    ends[word_count] = position + 1
                    directions[word_count] = upright
                    word_count += 1
                    word_start = -1
                elif word_start >= 0 and begins_new_word(
                    cython.address(rows[placed[position - 1]]), row, char_direction, xt, yt
                ):
                    starts[word_count] = word_start
                    ends[word_count] = position
                    directions[word_count] = upright
                    word_count += 1
                    word_start = position
                elif word_start < 0:
                    word_start = position
                position += 1
            if word_start >= 0:
                starts[word_count] = word_start
                ends[word_count] = position
                directions[word_count] = upright
                word_count += 1
            start = end

        if mode == WORDS_LAYOUT:
            return words_layout(
                rows,
                placed,
                starts,
                ends,
                word_count,
                items,
                group_of,
                boxes,
                textmap_expansions,
                textmap,
                textmap_layout,
                width_chars,
                height_chars,
                textmap_line,
                textmap_char,
            )
        if mode == WORDS_TEXT:
            return words_text(
                rows,
                placed,
                starts,
                ends,
                word_count,
                items,
                group_of,
                expansions,
                upright_line,
                yt if render_line == DIRECTION_TTB or render_line == DIRECTION_BTT else xt,
            )
        return word_dicts(
            chars,
            rows,
            placed,
            starts,
            ends,
            directions,
            word_count,
            expansions,
            char_dir,
            char_dir_rotated,
            mode,
        )
    finally:
        free(block)


@cython.cfunc
def word_text(
    rows: cython.pointer[PlumberChar],
    placed: cython.p_Py_ssize_t,
    start: cython.Py_ssize_t,
    end: cython.Py_ssize_t,
    expansions: dict,
) -> object:
    # merge_chars' text: the chars' texts, each expanded, joined.
    if end - start == 1:
        return expanded_text(expansions, rows[placed[start]].text)
    parts: list = []
    position: cython.Py_ssize_t
    for position in range(start, end):
        parts.append(expanded_text(expansions, rows[placed[position]].text))
    return "".join(parts)


@cython.cfunc
def word_dicts(
    chars: list,
    rows: cython.pointer[PlumberChar],
    placed: cython.p_Py_ssize_t,
    starts: cython.p_Py_ssize_t,
    ends: cython.p_Py_ssize_t,
    directions: cython.p_int,
    word_count: cython.Py_ssize_t,
    expansions: dict,
    char_dir: object,
    char_dir_rotated: object,
    mode: cython.int,
) -> list:
    # Each word as merge_chars makes it, its direction get_char_dir's name: char_dir for
    # upright chars, char_dir_rotated for the others.
    table: FloatTable = FloatTable()
    result: list = []
    word: cython.Py_ssize_t
    position: cython.Py_ssize_t
    first: cython.pointer[PlumberChar]
    row: cython.pointer[PlumberChar]
    x0: cython.pointer[PlumberChar]
    top: cython.pointer[PlumberChar]
    x1: cython.pointer[PlumberChar]
    bottom: cython.pointer[PlumberChar]
    for word in range(word_count):
        first = cython.address(rows[placed[starts[word]]])
        x0 = first
        top = first
        x1 = first
        bottom = first
        for position in range(starts[word] + 1, ends[word]):
            row = cython.address(rows[placed[position]])
            if row.x0 < x0.x0:
                x0 = row
            if row.top < top.top:
                top = row
            if row.x1 > x1.x1:
                x1 = row
            if row.bottom > bottom.bottom:
                bottom = row
        direction = char_dir if directions[word] else char_dir_rotated
        record = {
            "text": word_text(rows, placed, starts[word], ends[word], expansions),
            "x0": cython.cast(object, x0.x0_object),
            "x1": cython.cast(object, x1.x1_object),
            "top": cython.cast(object, top.top_object),
            "doctop": float_of(table, top.top + (first.doctop - first.top)),
            "bottom": cython.cast(object, bottom.bottom_object),
            "upright": cython.cast(object, first.upright_object),
            "height": float_of(table, bottom.bottom - top.top),
            "width": float_of(table, x1.x1 - x0.x0),
            "direction": direction,
        }
        if mode == WORDS_ONLY:
            result.append(record)
            continue
        members: list = [chars[placed[position]] for position in range(starts[word], ends[word])]
        if mode == WORDS_WITH_CHARS:
            record["chars"] = members
            result.append(record)
        else:
            result.append((record, members))
    return result


@cython.cfunc
def words_text(
    rows: cython.pointer[PlumberChar],
    placed: cython.p_Py_ssize_t,
    starts: cython.p_Py_ssize_t,
    ends: cython.p_Py_ssize_t,
    word_count: cython.Py_ssize_t,
    items: cython.pointer[Ordered],
    group_of: cython.p_Py_ssize_t,
    expansions: dict,
    line_direction: cython.int,
    tolerance: cython.double,
) -> str:
    """extract_text's text: the words clustered by the line direction's key on each word's
    box (cluster_objects, stable in the words' order), joined."""
    word: cython.Py_ssize_t
    position: cython.Py_ssize_t
    row: cython.pointer[PlumberChar]
    first: cython.pointer[PlumberChar]
    x0: cython.double
    top: cython.double
    x1: cython.double
    bottom: cython.double
    if word_count == 0:
        return ""
    for word in range(word_count):
        first = cython.address(rows[placed[starts[word]]])
        x0 = first.x0
        top = first.top
        x1 = first.x1
        bottom = first.bottom
        for position in range(starts[word] + 1, ends[word]):
            row = cython.address(rows[placed[position]])
            if row.x0 < x0:
                x0 = row.x0
            if row.top < top:
                top = row.top
            if row.x1 > x1:
                x1 = row.x1
            if row.bottom > bottom:
                bottom = row.bottom
        items[word].group = 0
        if line_direction == DIRECTION_TTB:
            items[word].a = top
        elif line_direction == DIRECTION_BTT:
            items[word].a = -bottom
        elif line_direction == DIRECTION_LTR:
            items[word].a = x0
        else:
            items[word].a = -x1
        items[word].b = 0.0
        items[word].index = word
    sort_ordered(items, word_count)
    cluster_groups(items, word_count, tolerance, group_of)
    for word in range(word_count):
        items[word].group = group_of[word]
        items[word].a = 0.0
        items[word].b = 0.0
        items[word].index = word
    sort_ordered(items, word_count)
    parts: list = []
    k: cython.Py_ssize_t
    for k in range(word_count):
        word = items[k].index
        if k > 0:
            parts.append("\n" if items[k].group != items[k - 1].group else " ")
        for position in range(starts[word], ends[word]):
            parts.append(expanded_text(expansions, rows[placed[position]].text))
    return "".join(parts)


@cython.cfunc
@cython.inline
def dict_any_float(record: dict, key: str, out: cython.p_double) -> cython.bint:
    # record[key] when it is a float, NaN and infinities included.
    found: cython.pointer[PyObject] = PyDict_GetItemWithError(record, key)
    if found is cython.NULL or type(cython.cast(object, found)) is not float:
        return False
    out[0] = cython.cast(cython.double, cython.cast(object, found))
    return True


@cython.cfunc
def exact_box(box: object, out: cython.p_double) -> cython.bint:
    # A tuple of four floats or ints a double holds exactly, as numpy compares them with an
    # array of doubles.
    index: cython.Py_ssize_t
    if type(box) is not tuple or len(cython.cast(tuple, box)) != 4:
        return False
    for index in range(4):
        if not exact_operand(cython.cast(tuple, box)[index], cython.address(out[index])):
            return False
    return True


def plumber_cell_chars(chars: list, rows: list):
    """pdfplumber's Table.extract's chars of each cell, as the facade selects them: a
    char's midpoints are (x0 + x1) / 2 and (top + bottom) / 2, and it is in a box when
    x0 <= h < x1 and top <= v < bottom. Each row's chars are those of all the chars in its
    box, and each cell's those of its row's in the cell's box, in the chars' order.

    rows holds (row box, cells) for each row, a cell a box or None; the result holds, for
    each row, a list for each cell of its chars, or None for a None cell. NaN midpoints
    fail every comparison, as numpy's do.

    None, for the numpy selection, when a char is not a dict whose x0, x1, top and bottom
    are floats, or a box is not a tuple of four floats or ints a double holds exactly.
    """
    count: cython.Py_ssize_t = len(chars)
    middles: cython.p_double = cython.NULL
    members: cython.p_Py_ssize_t = cython.NULL
    box = cython.declare(cython.double[4])
    cell_box = cython.declare(cython.double[4])
    index: cython.Py_ssize_t
    member: cython.Py_ssize_t
    member_count: cython.Py_ssize_t
    x0 = cython.declare(cython.double)
    x1 = cython.declare(cython.double)
    top = cython.declare(cython.double)
    bottom = cython.declare(cython.double)
    h: cython.double
    v: cython.double
    for row in rows:
        if type(row) is not tuple or len(cython.cast(tuple, row)) != 2:
            return None
        if not exact_box(cython.cast(tuple, row)[0], box):
            return None
        cells = cython.cast(tuple, row)[1]
        if type(cells) is not list:
            return None
        for cell in cython.cast(list, cells):
            if cell is not None and not exact_box(cell, cell_box):
                return None
    try:
        middles = cython.cast(
            cython.p_double,
            malloc(
                (count + 1) * (2 * cython.sizeof(cython.double) + cython.sizeof(cython.Py_ssize_t))
            ),
        )
        if middles is cython.NULL:
            raise MemoryError
        members = cython.cast(cython.p_Py_ssize_t, middles + 2 * count)
        for index in range(count):
            record = chars[index]
            if type(record) is not dict:
                return None
            if not (
                dict_any_float(record, "x0", cython.address(x0))
                and dict_any_float(record, "x1", cython.address(x1))
                and dict_any_float(record, "top", cython.address(top))
                and dict_any_float(record, "bottom", cython.address(bottom))
            ):
                return None
            middles[2 * index] = (x0 + x1) / 2.0
            middles[2 * index + 1] = (top + bottom) / 2.0
        result: list = []
        for row in rows:
            exact_box(cython.cast(tuple, row)[0], box)
            member_count = 0
            for index in range(count):
                h = middles[2 * index]
                v = middles[2 * index + 1]
                if h >= box[0] and h < box[2] and v >= box[1] and v < box[3]:
                    members[member_count] = index
                    member_count += 1
            found: list = []
            for cell in cython.cast(list, cython.cast(tuple, row)[1]):
                if cell is None:
                    found.append(None)
                    continue
                exact_box(cell, cell_box)
                selected: list = []
                for member in range(member_count):
                    index = members[member]
                    h = middles[2 * index]
                    v = middles[2 * index + 1]
                    if (
                        h >= cell_box[0]
                        and h < cell_box[2]
                        and v >= cell_box[1]
                        and v < cell_box[3]
                    ):
                        selected.append(chars[index])
                found.append(selected)
            result.append(found)
        return result
    finally:
        free(middles)


@cython.cfunc
def read_textmap(
    layout: object,
    numbers: cython.p_double,
    flag: cython.p_bint,
    width_chars: cython.p_longlong,
    height_chars: cython.p_longlong,
    line_direction: cython.p_int,
    char_direction: cython.p_int,
) -> cython.bint:
    """plumber_words' layout tuple, or False for anything words_layout does not take."""
    if type(layout) is not tuple or len(cython.cast(tuple, layout)) != 12:
        return False
    values: tuple = cython.cast(tuple, layout)
    if type(values[0]) is not bool:
        return False
    flag[0] = values[0] is True
    width = values[1]
    height = values[2]
    if type(width) is not int or type(height) is not int:
        return False
    if not (-LAYOUT_LIMIT <= width <= LAYOUT_LIMIT and -LAYOUT_LIMIT <= height <= LAYOUT_LIMIT):
        return False
    width_chars[0] = width
    height_chars[0] = height
    box = cython.declare(cython.double[4])
    if not exact_box(values[3], box):
        return False
    line_direction[0] = direction_code(values[9])
    char_direction[0] = direction_code(values[10])
    if line_direction[0] < 0 or char_direction[0] < 0:
        return False
    # BBOX_ORIGIN_KEYS: the box's top, bottom, x0 or x1 for a direction.
    origin_of = cython.declare(cython.int[4])
    origin_of[DIRECTION_TTB] = 1
    origin_of[DIRECTION_BTT] = 3
    origin_of[DIRECTION_LTR] = 0
    origin_of[DIRECTION_RTL] = 2
    numbers[0] = box[origin_of[char_direction[0]]]
    numbers[1] = box[origin_of[line_direction[0]]]
    if not (
        exact_operand(values[4], cython.address(numbers[2]))
        and exact_operand(values[5], cython.address(numbers[3]))
        and exact_operand(values[6], cython.address(numbers[4]))
        and exact_operand(values[7], cython.address(numbers[5]))
        and exact_tolerance(values[8], cython.address(numbers[6]))
    ):
        return False
    # Python divides by the densities only in layout, and raises for a zero.
    if flag[0] and (numbers[4] == 0.0 or numbers[5] == 0.0):
        return False
    return type(values[11]) is dict


@cython.cfunc
@cython.inline
@cython.exceptval(check=False)
def python_round(value: cython.double) -> cython.double:
    # round(value) for a float: to the nearest integer, halves to the even one, as CPython
    # rounds it.
    rounded: cython.double = c_round(value)
    if fabs(value - rounded) == 0.5:
        rounded = 2.0 * c_round(value / 2.0)
    return rounded


@cython.cfunc
@cython.inline
@cython.exceptval(check=False)
def position_key(box: cython.p_double, direction: cython.int) -> cython.double:
    # POSITION_KEYS: a word's top, bottom, x0 or x1; box is x0, top, x1, bottom.
    if direction == DIRECTION_TTB:
        return box[1]
    if direction == DIRECTION_BTT:
        return box[3]
    if direction == DIRECTION_LTR:
        return box[0]
    return box[2]


@cython.cfunc
def words_layout(
    rows: cython.pointer[PlumberChar],
    placed: cython.p_Py_ssize_t,
    starts: cython.p_Py_ssize_t,
    ends: cython.p_Py_ssize_t,
    word_count: cython.Py_ssize_t,
    items: cython.pointer[Ordered],
    group_of: cython.p_Py_ssize_t,
    boxes: cython.p_double,
    letters_of: dict,
    numbers: cython.p_double,
    layout: cython.bint,
    width_chars: cython.longlong,
    height_chars: cython.longlong,
    line_direction: cython.int,
    char_direction: cython.int,
) -> object:
    """WordMap.to_textmap(presorted=True)'s text of the words: the words clustered by the
    line direction's key and y_tolerance, preserve_order's runs of one cluster each a
    line; newlines before a line, and spaces before a word, as many as round() of its
    distance from the layout origin in densities (in layout) less what is already there,
    at least one between lines and between words; each char's letters, expanded by
    letters_of; in layout, each line padded to width_chars and the text to height_chars
    lines, blank lines width_chars spaces, and the last newline the layout adds dropped.

    The text's last character stands for the last tuple's letter, and a flag for whether
    the last tuple is a layout newline. None when a distance or a count is past
    LAYOUT_LIMIT or not a number, when an expansion is not a str, and when the text is
    empty at the end of a layout, where to_textmap raises IndexError.
    """
    word: cython.Py_ssize_t
    position: cython.Py_ssize_t
    row: cython.pointer[PlumberChar]
    first: cython.pointer[PlumberChar]
    box: cython.p_double
    if word_count == 0:
        return ""
    for word in range(word_count):
        first = cython.address(rows[placed[starts[word]]])
        box = boxes + 4 * word
        box[0] = first.x0
        box[1] = first.top
        box[2] = first.x1
        box[3] = first.bottom
        for position in range(starts[word] + 1, ends[word]):
            row = cython.address(rows[placed[position]])
            if row.x0 < box[0]:
                box[0] = row.x0
            if row.top < box[1]:
                box[1] = row.top
            if row.x1 > box[2]:
                box[2] = row.x1
            if row.bottom > box[3]:
                box[3] = row.bottom
        items[word].group = 0
        if line_direction == DIRECTION_TTB:
            items[word].a = box[1]
        elif line_direction == DIRECTION_BTT:
            items[word].a = -box[3]
        elif line_direction == DIRECTION_LTR:
            items[word].a = box[0]
        else:
            items[word].a = -box[2]
        items[word].b = 0.0
        items[word].index = word
    sort_ordered(items, word_count)
    cluster_groups(items, word_count, numbers[6], group_of)

    line_adjust: cython.double = (
        -1.0 if line_direction == DIRECTION_BTT or line_direction == DIRECTION_RTL else 1.0
    )
    char_adjust: cython.double = (
        -1.0 if char_direction == DIRECTION_BTT or char_direction == DIRECTION_RTL else 1.0
    )
    blank: str = " " * width_chars if layout and width_chars > 0 else ""
    parts: list = []
    total: cython.Py_ssize_t = 0
    # Whether the last tuple's letter is a newline, and whether it is a layout newline.
    last_newline: cython.bint = False
    layout_newline: cython.bint = False
    newlines: cython.longlong = 0
    line_index: cython.Py_ssize_t = 0
    start: cython.Py_ssize_t = 0
    end: cython.Py_ssize_t
    distance: cython.double
    rounded: cython.longlong
    prepend: cython.longlong
    line_length: cython.longlong
    step: cython.longlong
    _added: cython.longlong
    length: cython.Py_ssize_t
    letters: str
    while start < word_count:
        end = start + 1
        while end < word_count and group_of[end] == group_of[start]:
            end += 1
        rounded = 0
        if layout:
            distance = (
                (position_key(boxes + 4 * start, line_direction) - (numbers[1] + numbers[3]))
                * line_adjust
                / numbers[5]
            )
            if not fabs(distance) <= LAYOUT_LIMIT:
                return None
            rounded = cython.cast(cython.longlong, python_round(distance))
        prepend = rounded - newlines
        if line_index > 0 and prepend < 1:
            prepend = 1
        for _added in range(prepend):
            if (total == 0 or last_newline) and len(blank):
                parts.append(blank)
                total += len(blank)
                last_newline = False
                layout_newline = False
            parts.append("\n")
            total += 1
            last_newline = True
            layout_newline = True
        if prepend > 0:
            newlines += prepend
        line_length = 0
        for word in range(start, end):
            rounded = 0
            if layout:
                distance = (
                    (position_key(boxes + 4 * word, char_direction) - (numbers[0] + numbers[2]))
                    * char_adjust
                    / numbers[4]
                )
                if not fabs(distance) <= LAYOUT_LIMIT:
                    return None
                rounded = cython.cast(cython.longlong, python_round(distance))
            prepend = rounded - line_length
            if line_length > 0 and prepend < 1:
                prepend = 1
            if prepend > 0:
                parts.append(" " * prepend)
                total += prepend
                line_length += prepend
                last_newline = False
                layout_newline = False
            for position in range(starts[word], ends[word]):
                found = expanded_text(letters_of, rows[placed[position]].text)
                if type(found) is not str:
                    return None
                letters = found
                length = len(letters)
                if length:
                    parts.append(letters)
                    total += length
                    line_length += length
                    last_newline = letters[length - 1] == "\n"
                    layout_newline = False
        if layout and width_chars - line_length > 0:
            parts.append(" " * (width_chars - line_length))
            total += width_chars - line_length
            last_newline = False
            layout_newline = False
        line_index += 1
        start = end
    if layout:
        for step in range(height_chars - (newlines + 1)):
            if step > 0 and len(blank):
                parts.append(blank)
                total += len(blank)
            parts.append("\n")
            total += 1
            last_newline = True
            layout_newline = True
        if total == 0:
            return None
        if layout_newline:
            parts.pop()
    return "".join(parts)


@cython.cfunc
@cython.inline
def exact_value(value: object, out: cython.p_double) -> cython.bint:
    # A float that is not NaN, or an int a double holds exactly: cluster_list's sorts,
    # equalities and value <= last + tolerance on them are the doubles'.
    if type(value) is float:
        out[0] = cython.cast(cython.double, value)
        return not isnan(out[0])
    if type(value) is int and -(2**53) <= value <= 2**53:
        out[0] = cython.cast(cython.double, value)
        return True
    return False


def plumber_clusters(xs: list, values: list, tolerance, preserve_order: cython.bint):
    """pdfplumber's cluster_objects of xs, values[i] being the key of xs[i]: the clusters of
    make_cluster_dict's rule (see cluster_groups), each a list of its items in their order,
    in cluster order; with preserve_order, the runs of items of one cluster in xs's order.

    None, for the Python loop, when a value is not a float other than NaN or an int a
    double holds exactly, or the tolerance is not a float or such an int.
    """
    count: cython.Py_ssize_t = len(xs)
    tol = cython.declare(cython.double)
    if len(values) != count or not exact_tolerance(tolerance, cython.address(tol)):
        return None
    if count == 0:
        return []
    items: cython.pointer[Ordered] = cython.NULL
    group_of: cython.p_Py_ssize_t = cython.NULL
    index: cython.Py_ssize_t
    value = cython.declare(cython.double)
    try:
        items = cython.cast(
            cython.pointer[Ordered],
            malloc(count * (cython.sizeof(Ordered) + cython.sizeof(cython.Py_ssize_t))),
        )
        if items is cython.NULL:
            raise MemoryError
        group_of = cython.cast(cython.p_Py_ssize_t, items + count)
        for index in range(count):
            if not exact_value(values[index], cython.address(value)):
                return None
            items[index].group = 0
            items[index].a = value
            items[index].b = 0.0
            items[index].index = index
        sort_ordered(items, count)
        cluster_groups(items, count, tol, group_of)
        result: list = []
        current: list
        if preserve_order:
            current = [xs[0]]
            for index in range(1, count):
                if group_of[index] != group_of[index - 1]:
                    result.append(current)
                    current = []
                current.append(xs[index])
            result.append(current)
            return result
        for index in range(count):
            items[index].group = group_of[index]
            items[index].a = 0.0
            items[index].index = index
        sort_ordered(items, count)
        current = [xs[items[0].index]]
        for index in range(1, count):
            if items[index].group != items[index - 1].group:
                result.append(current)
                current = []
            current.append(xs[items[index].index])
        result.append(current)
        return result
    finally:
        free(items)
