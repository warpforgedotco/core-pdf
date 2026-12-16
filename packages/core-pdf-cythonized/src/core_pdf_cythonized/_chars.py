# SPDX-License-Identifier: AGPL-3.0-only

import types

import cython
from cython.cimports.core_pdf_cythonized._glyphs import (
    Py_T_OBJECT_EX,
    PyMemberDef,
    PyMemberDescrObject,
)
from cython.cimports.core_pdf_cythonized._pymath import py_max, py_min
from cython.cimports.cpython.object import PyObject
from cython.cimports.cpython.ref import Py_INCREF
from cython.cimports.libc.math import fabs

DECLINE = cython.declare(object, object())
ANNOTATION = cython.declare(tuple, ("source", "annotation_appearance"))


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
):
    """core_pdf_compat.pdfplumber's char_objects: each glyph's char dict, as pdfplumber
    writes it from pdfminer.six's LTChar.

    runs are the runs of glyphs the capture kept as placed, without an observation for
    each glyph (see run_char_dicts): each goes before the glyph at its position, so the
    chars stay in content order. plan_of is pdfminer's ligature plan of a glyph and
    probe_of makes the record the callbacks read from a glyph's key; both are needed
    with runs.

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
    glyph_texts: dict = {}
    widths: dict = {}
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
    for glyph_index in range(count + 1):
        while run_position < run_count and (
            glyph_index == count
            or cython.cast(cython.Py_ssize_t, cython.cast(tuple, runs[run_position])[0])
            <= glyph_index
        ):
            run_char_dicts(
                cython.cast(tuple, runs[run_position]), objects, direct, glyph_texts, widths,
                descents, font_names, unusable, embedded_unusable, glyph_text, normalized_width,
                descent_of, font_name, plan_of, probe_of, page_number,
                pa, pb, pc, pd, pe, pf, media_x0, media_top, page_height, doctop, nfc,
            )  # fmt: skip
            run_position += 1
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
        objects.append(
            {
                "object_type": "char",
                "page_number": page_number,
                "x0": char_x0,
                "x1": char_x1,
                "top": char_top,
                "bottom": char_bottom,
                "doctop": doctop + char_top,
                "width": char_x1 - char_x0,
                "height": char_bottom - char_top,
                "text": text,
                "y0": y0,
                "y1": y1,
                "fontname": cached_by_identity(font_names, decoder, font_name, decoder),
                "size": x1 - x0 if is_vertical else y1 - y0,
                "stroking_color": field(mark, 4),
                "non_stroking_color": field(mark, 5),
                "upright": ma * md * scaling > 0 and mb * mc <= 0,
                "adv": advance,
                "seqno": glyph.seqno,
                "matrix": (ma, mb, mc, md, me, mf),
                "ncs": field(mark, 3),
                "mcid": field(mark, 1),
                "tag": field(mark, 2),
            }
        )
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
    ma_value: object = ma
    mb_value: object = mb
    mc_value: object = mc
    md_value: object = md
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
            probe = probe_of(key)
            # ligature_overrides: a glyph /ToUnicode maps, alone in its cluster, takes the
            # mapped text; no other plan finds a run's glyph the neighbours it needs.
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
            width_key = (*key, projected)
            width_value = widths.get(width_key)
            if width_value is None:
                width_value = widths[width_key] = normalized_width(probe, projected)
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
            {
                "object_type": "char",
                "page_number": page_number,
                "x0": char_x0,
                "x1": char_x1,
                "top": char_top,
                "bottom": char_bottom,
                "doctop": doctop + char_top,
                "width": char_x1 - char_x0,
                "height": char_bottom - char_top,
                "text": text,
                "y0": y0,
                "y1": y1,
                "fontname": font_name_value,
                "size": y1 - y0,
                "stroking_color": stroke_color,
                "non_stroking_color": fill_color,
                "upright": upright,
                "adv": advance,
                "seqno": seqno + index,
                "matrix": (ma_value, mb_value, mc_value, md_value, me, mf),
                "ncs": color_space,
                "mcid": mcid,
                "tag": tag,
            }
        )
    return None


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
        for decoded in decode_glyphs(value.data):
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
) -> object:
    # The LTChar of a glyph under pdfminer's char matrix (char_a .. char_f), written in its
    # slots when char_cls is given (see pdfminer_chars), else made by char_type.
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
    if char_cls is None:
        return char_type((x0, y0, x1, y1), text, name, y1 - y0)
    # LTChar((x0, y0, x1, y1), text, name, y1 - y0): its size is its height, y1 - y0.
    bx0 = cython.declare(object, x0)
    by0 = cython.declare(object, y0)
    bx1 = cython.declare(object, x1)
    by1 = cython.declare(object, y1)
    height = cython.declare(object, y1 - y0)
    character = char_cls.__new__(char_cls)
    slot_set(character, char_slots[0], (bx0, by0, bx1, by1))
    slot_set(character, char_slots[1], text)
    slot_set(character, char_slots[2], name)
    slot_set(character, char_slots[3], height)
    slot_set(character, char_slots[4], bx0)
    slot_set(character, char_slots[5], by0)
    slot_set(character, char_slots[6], bx1)
    slot_set(character, char_slots[7], by1)
    slot_set(character, char_slots[8], x1 - x0)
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
    bbox_union folds it.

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
            if bottom < uy0:
                uy0 = bottom
            if right > ux1:
                ux1 = right
            if top > uy1:
                uy1 = top
        output.append(character)
        px1 = ix1
        py0 = iy0
    output.append(anno("\n"))
    return vertical, output, (ux0, uy0, ux1, uy1)
