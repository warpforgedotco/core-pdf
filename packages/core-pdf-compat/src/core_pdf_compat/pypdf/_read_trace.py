# Follows pypdf._page, pypdf._cmap, pypdf.filters and pypdf.generic._font of pypdf 7.4.2,
# Copyright (c) 2006, Mathieu Fenniak, under its BSD-style license.
"""The objects pypdf's text extraction reads, read in pypdf's order.

core-pdf extracts the text from its own objects, so nothing would ask the reader for the
fonts, their parts or the content streams, and its cache of read objects would lack what
pypdf's holds after an extraction. These functions make the reads pypdf makes, each where
pypdf makes it and none besides: they follow pypdf's code and leave out what it computes.
What pypdf logs on the way is logged by the extraction itself, not here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from core_pdf_compat.pypdf.generic import (
    ArrayObject,
    DictionaryObject,
    EncodedStreamObject,
    IndirectObject,
    StreamObject,
    is_null_or_none,
)
lazy from core_pdf_compat.pypdf._text import LegacyTextExtractor, reference_reads_cff_encodings
lazy from core_pdf_compat.pypdf.errors import LimitReachedError, PdfReadError

SIMPLE_FONTS = frozenset({"Type1", "MMType1", "TrueType", "Type3"})
DESCRIPTOR_KEYS = (
    "/FontName",
    "/FontFamily",
    "/FontWeight",
    "/Ascent",
    "/Descent",
    "/CapHeight",
    "/XHeight",
    "/ItalicAngle",
    "/Flags",
    "/FontBBox",
)
FONT_FILE_KEYS = ("/FontFile", "/FontFile2", "/FontFile3")
MAX_SIMPLE_FONT_CHARACTER_CODE = 255
MAX_WIDTH_ENTRY_COUNT = 100_000
MAX_CID_WIDTH_ENTRY_COUNT = 65_536
NONE_LEFT_OUT: frozenset[str] = frozenset()


def read_resources(holder: Any) -> Any:
    """pypdf's _get_page_resources, for a page or a form."""
    resources = holder.get_inherited("/Resources", DictionaryObject())
    if is_null_or_none(resources):
        return DictionaryObject()
    resources = resources.get_object()
    return resources if isinstance(resources, DictionaryObject) else DictionaryObject()


def read_font_resources(resources: Any) -> Any:
    """pypdf's _get_font_resources."""
    fonts = resources.get("/Font")
    if is_null_or_none(fonts):
        return DictionaryObject()
    fonts = fonts.get_object()
    return fonts if isinstance(fonts, DictionaryObject) else DictionaryObject()


class Reads:
    """What was read for a page or a form: its resources as pypdf's objects, where its
    XObjects are looked up, and the names of the fonts pypdf fails to read and leaves out."""

    __slots__ = ("left_out", "resources")

    def __init__(self, resources: Any, read: dict[int, Any]) -> None:
        self.resources = resources
        self.left_out = read_fonts(read_font_resources(resources), read)


def read_fonts(fonts: Any, read: dict[int, Any]) -> frozenset[str]:
    """pypdf's _create_fonts, and the resource names of the fonts it leaves out.

    `read` holds the fonts read before, by identity: a font read again reads nothing new,
    as long as the reader's cache keeps what it read. A font pypdf fails to read is not kept
    there, so it is read again for the next page, as pypdf reads it.
    """
    left_out: list[str] = []
    for name in fonts:
        font = fonts[name]
        if not isinstance(font, DictionaryObject) or read.get(id(font)) is font:
            continue
        try:
            read_font(font)
        except AttributeError, TypeError:
            left_out.append(name[1:])
            continue
        read[id(font)] = font
    return frozenset(left_out) if left_out else NONE_LEFT_OUT


def read_font(font: Any) -> None:
    """Font.from_font_resource."""
    subtype = font.get("/Subtype", "Unknown")
    subtype = subtype.removeprefix("/") if isinstance(subtype, str) else "Unknown"
    read_encoding(font)
    if "/ToUnicode" in font:
        mapping = font["/ToUnicode"]
        if isinstance(mapping, StreamObject):
            read_data(font["/ToUnicode"])
    if subtype not in SIMPLE_FONTS:
        read_composite_font(font)
        return
    if subtype == "Type3" and "/ToUnicode" not in font:
        known = LegacyTextExtractor.legacy_glyph_name
        glyphs = font.get("/CharProcs") or []
        if not all(known(str(glyph).removeprefix("/"), unknown="") for glyph in glyphs):
            return
    scaled = subtype == "Type3"
    if scaled:
        font.get("/FontMatrix", ArrayObject()).get_object()
    if "/Widths" in font:
        read_simple_widths(font, scaled=scaled)
    if "/FontDescriptor" in font:
        descriptor = font.get("/FontDescriptor", DictionaryObject()).get_object()
        descriptor.get("/MissingWidth")
        read_descriptor(descriptor)
    elif "/FontBBox" in font:
        font["/FontBBox"]


def read_composite_font(font: Any) -> None:
    descendants = font.get("/DescendantFonts", ArrayObject()).get_object()
    if not isinstance(descendants, ArrayObject) or not descendants:
        return
    descendant = descendants[0].get_object()
    if not isinstance(descendant, DictionaryObject):
        return
    read_cid_widths(descendant)
    descendant.get("/DW")
    read_descriptor(descendant.get("/FontDescriptor", DictionaryObject()).get_object())


def read_encoding(font: Any) -> None:
    """pypdf's _parse_encoding."""
    # Not font.get, which gives a reference as it is and reads nothing.
    encoding = font["/Encoding"] if "/Encoding" in font else None  # noqa: SIM401
    absent = is_null_or_none(encoding)
    baseless = isinstance(encoding, DictionaryObject) and "/BaseEncoding" not in encoding
    if (absent or baseless) and font.get("/Subtype", "") == "/Type1":
        read_embedded_encoding(font)
    if absent or (baseless and "/Differences" not in cast(DictionaryObject, encoding)):
        if "/BaseFont" in font:
            font["/BaseFont"]
        return
    if isinstance(encoding, DictionaryObject):
        if "/BaseEncoding" in encoding:
            encoding["/BaseEncoding"]
        if "/Differences" in encoding:
            differences = encoding["/Differences"]
            if isinstance(differences, ArrayObject):
                for entry in differences:
                    entry.get_object()


def read_embedded_encoding(font: Any) -> None:
    """pypdf's _parse_encoding_from_embedded_font."""
    if "/FontDescriptor" not in font:
        return
    descriptor = font["/FontDescriptor"]
    if not isinstance(descriptor, DictionaryObject):
        return
    for key in ("/FontFile", "/FontFile3"):
        if key in descriptor:
            program = descriptor[key]
            if isinstance(program, StreamObject):
                break
    else:
        return
    if key == "/FontFile3" and not reference_reads_cff_encodings():
        return
    read_data(program)


def read_simple_widths(font: Any, *, scaled: bool) -> None:
    """Font._collect_tt_t1_character_widths."""
    widths = font["/Widths"].get_object()
    if not isinstance(widths, ArrayObject):
        return
    check_entry_count(len(widths), MAX_SIMPLE_FONT_CHARACTER_CODE + 1)
    first = font.get("/FirstChar", 0)
    if not isinstance(first, (int, float)) or int(first) < 0:
        return
    for code, width in enumerate(widths, start=int(first)):
        if code > MAX_SIMPLE_FONT_CHARACTER_CODE:
            break
        if scaled:
            float(width)
        else:
            int(width)


def read_cid_widths(descendant: Any) -> None:
    """Font._collect_cid_character_widths."""
    skip = 0
    count = 0
    widths = descendant.get("/W", ArrayObject()).get_object()
    length = len(widths)
    for index, entry in enumerate(widths):
        if skip:
            skip -= 1
            continue
        entry = entry.get_object()
        if not isinstance(entry, (int, float)):
            continue
        following = widths[index + 1].get_object() if index + 1 < length else None
        if isinstance(following, Sequence):
            start, stop = int(entry), int(entry) + len(following)
            check_cid_range(start, stop)
            count += stop - start
            check_entry_count(count)
            for width in following:
                width.get_object()
            skip = 1
        elif (
            isinstance(following, (int, float))
            and index + 2 < length
            and isinstance(widths[index + 2].get_object(), (int, float))
        ):
            start, stop = int(entry), int(following)
            widths[index + 2].get_object()
            check_cid_range(start, stop + 1)
            count += stop - start + 1
            check_entry_count(count)
            skip = 2


def check_cid_range(start: int, end: int) -> None:
    if end < start:
        raise LimitReachedError(f"Invalid CID width range: {start}..{end}.")
    count = end - start
    if count > MAX_CID_WIDTH_ENTRY_COUNT:
        raise LimitReachedError(
            f"CID width range too large: {count} > {MAX_CID_WIDTH_ENTRY_COUNT}."
        )


def check_entry_count(count: int, limit: int = MAX_WIDTH_ENTRY_COUNT) -> None:
    if count > limit:
        raise LimitReachedError(f"Too many character widths: {count} > {limit}.")


def read_descriptor(descriptor: Any) -> None:
    """Font._parse_font_descriptor."""
    for key in DESCRIPTOR_KEYS:
        if key in descriptor:
            descriptor[key]
    found = False
    for key in FONT_FILE_KEYS:
        if key in descriptor:
            if found:
                raise PdfReadError(f"More than one /FontFile found in {descriptor}")
            try:
                descriptor[key].get_object()
            except PdfReadError:
                continue
            found = True


def read_data(stream: Any) -> None:
    """What get_data reads of a stream it has not decoded yet: decode_stream_data's /Filter
    and decoding parameters."""
    if not isinstance(stream, EncodedStreamObject) or stream.decoded_self is not None:
        return
    filters = stream.get("/Filter", ())
    if isinstance(filters, IndirectObject):
        filters = filters.get_object()
    if not isinstance(filters, ArrayObject):
        filters = (filters,)
    parameters = stream.get("/DecodeParms", (DictionaryObject(),) * len(filters))
    if not isinstance(parameters, (list, tuple)):
        parameters = (parameters,)
    if not stream._data:
        return
    for _, item in zip(filters, parameters, strict=False):
        item.get_object()


def read_contents(contents: Any) -> None:
    """ContentStream's reading of a page's /Contents, already resolved."""
    if isinstance(contents, ArrayObject):
        for item in contents:
            resolved = item.get_object()
            if isinstance(resolved, StreamObject):
                read_data(resolved)
    else:
        read_data(contents)
