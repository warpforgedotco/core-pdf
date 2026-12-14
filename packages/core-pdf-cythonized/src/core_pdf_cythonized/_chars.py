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

from core_pdf_cythonized._glyphs import untrack_tuple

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
):
    """core_pdf_compat.pdfplumber's char_objects: each glyph's char dict, as pdfplumber
    writes it from pdfminer.six's LTChar.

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
    for glyph_index in range(count):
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
        e = as_double(item(matrix_value, 4))
        f = as_double(item(matrix_value, 5))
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
            if glyph_index == field(mark, 0):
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
            if glyph_index != field(mark, 0) and baseline is not None:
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


def run_marks(
    marks: list,
    mark_type: type,
    start: cython.Py_ssize_t,
    linear: tuple,
    placed: list,
    before: tuple,
    after: tuple,
):
    """core_pdf_compat.pdfplumber's marks of a run's glyphs: for each origin (e, f) of
    placed, a mark_type of the glyph's index from start on, before's fields, the char
    matrix linear + (e, f) and after's fields, appended untracked as untrack_tuple
    leaves it."""
    a = linear[0]
    b = linear[1]
    c = linear[2]
    d = linear[3]
    new_mark = tuple.__new__
    index: cython.Py_ssize_t
    for index in range(len(placed) // 2):
        matrix = (a, b, c, d, placed[2 * index], placed[2 * index + 1])
        marks.append(untrack_tuple(new_mark(mark_type, (start + index, *before, matrix, *after))))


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
) -> list:
    """core_pdf_compat.pdfminer's project_page chars for plain horizontal text.

    One entry per glyph: the LTChar the Python loop makes for it, no_char() for a glyph that
    makes none, or None for a glyph left to the loop -- vertical text, a text matrix other
    than four values, a glyph pdfminer's own char matrix does not place, one right after
    vertical text, one the centring rule for a lone wide flat glyph moves, a provenance
    that does not convert, or a number that is not a float. The arithmetic is the loop's,
    in its order.
    """
    glyph_items: tuple = glyphs if type(glyphs) is tuple else tuple(glyphs)
    count: cython.Py_ssize_t = len(glyph_items)
    results: list = [LEFT] * count
    glyph_index: cython.Py_ssize_t
    glyph_texts: dict = {}
    widths: dict = {}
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
    horizontal_scale: cython.double
    rise: cython.double
    descent: cython.double
    advance: cython.double
    low: cython.double
    high: cython.double
    x0: cython.double
    y0: cython.double
    x1: cython.double
    y1: cython.double
    for glyph_index in range(count):
        glyph = glyph_items[glyph_index]
        # The style fields are properties reading glyph.style; read the style once.
        style = glyph.style
        decoder = style.font_decoder
        if strict_resources and cached_by_identity(unusable, decoder, embedded_unusable, glyph):
            results[glyph_index] = NO_CHAR
            continue
        provenance = style.provenance
        if not provenance:
            continue
        entry = provenance_entry(provenances, provenance, is_clipped)
        if entry is None:
            continue
        if cython.cast(tuple, entry)[0]:
            results[glyph_index] = NO_CHAR
            continue
        if id(glyph) in skipped:
            results[glyph_index] = NO_CHAR
            continue
        if not glyph.text:
            results[glyph_index] = NO_CHAR
            continue
        ligature = ligatures.get(id(glyph))
        box = item(ligature, 1) if ligature is not None else glyph.advance_bbox
        if len(box) != 4:
            continue
        baseline = item(ligature, 2) if ligature is not None else glyph.baseline
        key = (
            decoder,
            glyph.char_code,
            glyph.cid,
            glyph.code_bytes,
            glyph.unicode_source,
            glyph.text,
            glyph.alternates,
        )
        text_of_glyph = None
        if ligature is None:
            text_of_glyph = glyph_texts.get(key)
            if text_of_glyph is None:
                text_of_glyph = glyph_texts[key] = glyph_text(glyph)
        text = (item(ligature, 0) if ligature is not None else text_of_glyph) or ""
        if not text and glyph.text != empty_glyph_text:
            results[glyph_index] = NO_CHAR
            continue
        if getattr(decoder, "is_vertical", False) or baseline is None:
            continue
        floats = cython.cast(tuple, entry)[1]
        if floats is None:
            continue
        if glyph_index and glyph_items[glyph_index - 1].style.font_decoder.is_vertical:
            continue
        if not exact_float(style.font_size, cython.address(font_size)):
            continue
        # The centring rule for a lone wide flat glyph keeps a count the loop must update.
        if (
            glyph.baseline is not None
            and font_size > 0
            and not style.effective_font_size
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
        exact_matrix = glyph_matrices.get(glyph_index)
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
        width_code = (
            glyph.cid
            if getattr(decoder, "is_cid_font", False)
            else glyph.char_code
            if glyph.char_code is not None
            else glyph.cid
        )
        widths_key = (*key, text_of_glyph is None)
        known_widths = widths.get(widths_key)
        if known_widths is None:
            known_widths = widths[widths_key] = projected_widths(glyph, width_code, text_of_glyph)
        if not exact_float(item(known_widths, 1), cython.address(width)):
            continue
        if not exact_float(
            cached_by_identity(descents, decoder, descent_of, glyph), cython.address(descent_unit)
        ):
            continue
        horizontal_scale = cython.cast(tuple, entry)[2]
        rise = cython.cast(tuple, entry)[3]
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
        results[glyph_index] = char_type(
            (x0, y0, x1, y1),
            text,
            cached_by_identity(font_names, decoder, font_name, glyph),
            y1 - y0,
        )
    return results
