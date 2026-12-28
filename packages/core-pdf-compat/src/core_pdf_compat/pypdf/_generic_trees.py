# Ported from pypdf, whose notices follow. ViewerPreferences is Copyright (c) 2023, Pubpub-ZZ.
#
# Copyright (c) 2006, Mathieu Fenniak
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met:
#
# * Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
# * The name of the author may not be used to endorse or promote products
# derived from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

"""pypdf's structural ``generic`` types, built on the object types in ``generic``.

``generic`` imports this module on its last line, so everything here sees a complete
``generic``. A type with its own written form writes it as pypdf does, in ``write_to_stream``,
and gives it to ``generic.to_core`` through ``core_form``, for core-pdf to read.
"""

from __future__ import annotations

import binascii
import bisect
import codecs
import logging
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime
from functools import cached_property
from typing import Any, cast

from core_pdf.impl.spec.s_07_syntax_primitives.text_string import PDFDOC_ENCODING_TABLE
from core_pdf_compat.pypdf._configuration import get_configuration
from core_pdf_compat.pypdf._deprecation import deprecate_no_replacement
from core_pdf_compat.pypdf.constants import (
    CheckboxRadioButtonAttributes,
    FieldDictionaryAttributes,
    OutlineFontFlag,
    TypFitArguments,
)
from core_pdf_compat.pypdf.constants import TypArguments as TA  # noqa: N817
from core_pdf_compat.pypdf.generic import (
    WHITESPACES,
    ArrayObject,
    BooleanObject,
    ByteStringObject,
    DecodedStreamObject,
    DictionaryObject,
    EncodedStreamObject,
    FloatObject,
    IndirectObject,
    NameObject,
    NullObject,
    NumberObject,
    StreamObject,
    TextStringObject,
    create_string_object,
    is_null_or_none,
    logger_warning,
)
lazy from core_pdf_compat.pypdf.errors import (
    STREAM_TRUNCATED_PREMATURELY,
    LimitReachedError,
    PdfReadError,
    PdfStreamError,
    PyPdfError,
)

logger = logging.getLogger(__name__)

# Bytes pypdf treats as undefined in PDFDocEncoding, which core-pdf's table passes through.
PDFDOC_UNDEFINED = frozenset({0x00, 0x16, 0x7F, 0x9F, 0xAD})
PDFDOC_REVERSE = {
    character: code
    for code, character in enumerate(PDFDOC_ENCODING_TABLE)
    if code not in PDFDOC_UNDEFINED
}
PDFDOC_DECODE_MAP = "".join(
    "\ufffe" if code in PDFDOC_UNDEFINED else character
    for code, character in enumerate(PDFDOC_ENCODING_TABLE)
)
PDFDOC_ENCODE_MAP = codecs.charmap_build(PDFDOC_DECODE_MAP)
WHITESPACES_AS_BYTES = b"".join(WHITESPACES)
_HEX_DIGITS_AND_WHITESPACES = b"0123456789abcdefABCDEF" + WHITESPACES_AS_BYTES
_HEX_STRING_CHUNK_SIZE = 256
__ESCAPE_DICT__ = {
    b"n": ord(b"\n"),
    b"r": ord(b"\r"),
    b"t": ord(b"\t"),
    b"b": ord(b"\b"),
    b"f": ord(b"\f"),
    b"(": ord(b"("),
    b")": ord(b")"),
    b"/": ord(b"/"),
    b"\\": ord(b"\\"),
    b" ": ord(b" "),
    b"%": ord(b"%"),
    b"<": ord(b"<"),
    b">": ord(b">"),
    b"[": ord(b"["),
    b"]": ord(b"]"),
    b"#": ord(b"#"),
    b"_": ord(b"_"),
    b"&": ord(b"&"),
    b"$": ord(b"$"),
}
__BACKSLASH_CODE__ = 92


def encode_pdfdocencoding(unicode_string: str) -> bytes:
    try:
        return codecs.charmap_encode(unicode_string, "strict", PDFDOC_ENCODE_MAP)[0]
    except UnicodeEncodeError:
        raise UnicodeEncodeError(
            "pdfdocencoding", unicode_string, -1, -1, "does not exist in translation table"
        ) from None


def decode_pdfdocencoding(byte_array: bytes) -> str:
    try:
        return codecs.charmap_decode(byte_array, "strict", PDFDOC_DECODE_MAP)[0]
    except UnicodeDecodeError as exc:
        raise UnicodeDecodeError(
            "pdfdocencoding",
            bytes(byte_array),
            exc.start,
            exc.start + 1,
            "does not exist in translation table",
        ) from None


def hex_to_rgb(value: str) -> tuple[float, float, float]:
    digits = value.lstrip("#")
    return (
        int(digits[0:2], 16) / 255.0,
        int(digits[2:4], 16) / 255.0,
        int(digits[4:6], 16) / 255.0,
    )


def read_hex_string_from_stream(
    stream: Any, forced_encoding: str | list[str] | dict[int, str] | None = None
) -> TextStringObject | ByteStringObject:
    stream.read(1)
    chunk = stream.read(_HEX_STRING_CHUNK_SIZE)
    if chunk.startswith(b">"):
        stream.seek(1 - len(chunk), 1)
        return create_string_object(b"", forced_encoding)
    parts = []
    while True:
        if not chunk:
            raise PdfStreamError(STREAM_TRUNCATED_PREMATURELY)
        end = len(chunk) - len(chunk.lstrip(_HEX_DIGITS_AND_WHITESPACES))
        parts.append(chunk[:end])
        if end < len(chunk):
            break
        chunk = stream.read(_HEX_STRING_CHUNK_SIZE)
    stream.seek(end + 1 - len(chunk), 1)
    tok = chunk[end : end + 1]
    if tok != b">":
        raise PdfStreamError(f"Invalid hexadecimal character {tok!r} in hex string")
    hex_data = b"".join(parts).translate(None, WHITESPACES_AS_BYTES)
    if len(hex_data) % 2 == 1:
        hex_data += b"0"
    return create_string_object(binascii.unhexlify(hex_data), forced_encoding)


def read_string_from_stream(
    stream: Any, forced_encoding: str | list[str] | dict[int, str] | None = None
) -> TextStringObject | ByteStringObject:
    tok = stream.read(1)
    parens = 1
    txt = []
    while True:
        tok = stream.read(1)
        if not tok:
            raise PdfStreamError(STREAM_TRUNCATED_PREMATURELY)
        if tok == b"(":
            parens += 1
        elif tok == b")":
            parens -= 1
            if parens == 0:
                break
        elif tok == b"\\":
            tok = stream.read(1)
            try:
                txt.append(__ESCAPE_DICT__[tok])
                continue
            except KeyError:
                if b"0" <= tok <= b"7":
                    # "The number ddd may consist of one, two, or three
                    # octal digits; high-order overflow shall be ignored.
                    # Three octal digits shall be used, with leading zeros
                    # as needed, if the next character of the string is also
                    # a digit." (PDF reference 7.3.4.2, p 16)
                    sav = stream.tell() - 1
                    for _ in range(2):
                        ntok = stream.read(1)
                        if b"0" <= ntok <= b"7":
                            tok += ntok
                        else:
                            stream.seek(-1, 1)  # ntok has to be analyzed
                            break
                    i = int(tok, base=8)
                    if i > 255:
                        txt.append(__BACKSLASH_CODE__)
                        stream.seek(sav)
                    else:
                        txt.append(i)
                    continue
                if tok in b"\n\r":
                    # This case is hit when a backslash followed by a line
                    # break occurs. If it's a multi-char EOL, consume the
                    # second character:
                    tok = stream.read(1)
                    if tok not in b"\n\r":
                        stream.seek(-1, 1)
                    # Then don't add anything to the actual string, since this
                    # line break was escaped:
                    continue
                logger_warning(
                    "Unexpected escaped string: %(token)s",
                    source=__name__,
                    token=tok.decode("utf-8", "ignore"),
                )
                txt.append(__BACKSLASH_CODE__)
        txt.append(ord(tok))
    return create_string_object(bytes(txt), forced_encoding)


class Fit:
    """How a destination shows its page (ISO 32000-2 12.3.2.2)."""

    def __init__(self, fit_type: str, fit_args: Iterable[Any] = ()) -> None:
        self.fit_type = NameObject(fit_type)
        self.fit_args: list[Any] = [
            NullObject() if is_null_or_none(arg) else FloatObject(arg) for arg in fit_args
        ]

    @classmethod
    def xyz(
        cls, left: float | None = None, top: float | None = None, zoom: float | None = None
    ) -> Fit:
        return cls("/XYZ", (left, top, zoom))

    @classmethod
    def fit(cls) -> Fit:
        return cls("/Fit")

    @classmethod
    def fit_horizontally(cls, top: float | None = None) -> Fit:
        return cls("/FitH", (top,))

    @classmethod
    def fit_vertically(cls, left: float | None = None) -> Fit:
        return cls("/FitV", (left,))

    @classmethod
    def fit_rectangle(
        cls,
        left: float | None = None,
        bottom: float | None = None,
        right: float | None = None,
        top: float | None = None,
    ) -> Fit:
        return cls("/FitR", (left, bottom, right, top))

    @classmethod
    def fit_box(cls) -> Fit:
        return cls("/FitB")

    @classmethod
    def fit_box_horizontally(cls, top: float | None = None) -> Fit:
        return cls("/FitBH", (top,))

    @classmethod
    def fit_box_vertically(cls, left: float | None = None) -> Fit:
        return cls("/FitBV", (left,))

    def __str__(self) -> str:
        if not self.fit_args:
            return f"Fit({self.fit_type})"
        return f"Fit({self.fit_type}, {self.fit_args})"


PAGE_FIT = Fit.fit()


def _raw(node: Any, key: str, default: Any = None) -> Any:
    """A dictionary entry as stored, so a reference stays a reference."""
    return dict.get(node, key, default)


class TreeObject(DictionaryObject):
    def __init__(self, dct: DictionaryObject | None = None) -> None:
        DictionaryObject.__init__(self)
        if dct:
            self.update(dct)

    def has_children(self) -> bool:
        return "/First" in self

    def __iter__(self) -> Any:
        return self.children()

    def children(self) -> Iterable[Any]:
        if not self.has_children():
            return
        child_ref = self[NameObject("/First")]
        last = self[NameObject("/Last")]
        child = child_ref.get_object()
        visited: set[int] = set()
        while True:
            child_id = id(child)
            if child_id in visited:
                logger_warning(
                    "Detected cycle in outline structure for %(child)s",
                    source=__name__,
                    child=child,
                )
                return
            visited.add(child_id)
            yield child
            if child == last:
                return
            child_ref = child.get(NameObject("/Next"))
            if is_null_or_none(child_ref):
                return
            child = child_ref.get_object()

    def add_child(self, child: Any, pdf: Any) -> None:
        self.insert_child(child, None, pdf)

    def inc_parent_counter_default(
        self, parent: IndirectObject | TreeObject | None, n: int
    ) -> None:
        if is_null_or_none(parent):
            return
        assert parent is not None, "mypy"
        parent = cast("TreeObject", parent.get_object())
        if "/Count" in parent:
            parent[NameObject("/Count")] = NumberObject(
                max(0, cast(int, parent[NameObject("/Count")]) + n)
            )
            self.inc_parent_counter_default(parent.get("/Parent", None), n)

    def inc_parent_counter_outline(
        self, parent: IndirectObject | TreeObject | None, n: int
    ) -> None:
        if is_null_or_none(parent):
            return
        assert parent is not None, "mypy"
        parent = cast("TreeObject", parent.get_object())
        opn = parent.get("/%is_open%", True) == True  # noqa: E712 - as pypdf compares it
        c = cast(int, parent.get("/Count", 0))
        if c < 0:
            c = abs(c)
        parent[NameObject("/Count")] = NumberObject((c + n) * (1 if opn else -1))
        if not opn:
            return
        self.inc_parent_counter_outline(parent.get("/Parent", None), n)

    def insert_child(
        self,
        child: Any,
        before: IndirectObject | None,
        pdf: Any,  # noqa: ARG002
        inc_parent_counter: Callable[..., Any] | None = None,
    ) -> IndirectObject:
        if inc_parent_counter is None:
            inc_parent_counter = self.inc_parent_counter_default
        child_obj = child.get_object()
        assert child.indirect_reference is not None, "mypy"
        child_reference: IndirectObject = child.indirect_reference
        if "/First" not in self:
            self[NameObject("/First")] = child_reference
            self[NameObject("/Count")] = NumberObject(0)
            self[NameObject("/Last")] = child_reference
            child_obj[NameObject("/Parent")] = self.indirect_reference
            inc_parent_counter(self, child_obj.get("/Count", 1))
            if "/Next" in child_obj:
                del child_obj["/Next"]
            if "/Prev" in child_obj:
                del child_obj["/Prev"]
            return child_reference
        child_obj[NameObject("/Parent")] = self.indirect_reference
        if before is not None:
            previous: DictionaryObject | None = None
            node = cast("DictionaryObject", self["/First"])
            visited: set[int] = set()
            while True:
                if id(node) in visited:
                    raise LimitReachedError("Detected cycle in tree structure.")
                visited.add(id(node))
                if node.indirect_reference == before:
                    self._link_child_before(
                        child_obj=child_obj,
                        child_reference=child_reference,
                        previous=previous,
                        node=node,
                    )
                    inc_parent_counter(self, child_obj.get("/Count", 1))
                    return child_reference
                if "/Next" not in node:
                    break
                previous = node
                node = cast("DictionaryObject", node["/Next"])
        last = cast("DictionaryObject", self["/Last"])
        visited = set()
        while "/Next" in last:
            if id(last) in visited:
                raise LimitReachedError("Detected cycle in tree structure.")
            visited.add(id(last))
            last = cast("DictionaryObject", last["/Next"])
        last[NameObject("/Next")] = child_reference
        child_obj[NameObject("/Prev")] = last.indirect_reference
        child_obj.pop("/Next", None)
        self[NameObject("/Last")] = child_reference
        inc_parent_counter(self, child_obj.get("/Count", 1))
        return child_reference

    def _link_child_before(
        self,
        *,
        child_obj: DictionaryObject,
        child_reference: IndirectObject,
        previous: DictionaryObject | None,
        node: DictionaryObject,
    ) -> None:
        if previous is None:
            self[NameObject("/First")] = child_reference
            child_obj.pop("/Prev", None)
        else:
            previous[NameObject("/Next")] = child_reference
            child_obj[NameObject("/Prev")] = previous.indirect_reference
        child_obj[NameObject("/Next")] = node.indirect_reference
        node[NameObject("/Prev")] = child_reference

    def _remove_node_from_tree(
        self, *, previous: Any, previous_reference: Any, current: Any, last: Any
    ) -> None:
        next_reference = current.get("/Next", None)
        if previous is None:
            if next_reference:
                next_object = next_reference.get_object()
                del next_object["/Prev"]
                self[NameObject("/First")] = next_reference
                self[NameObject("/Count")] = NumberObject(self[NameObject("/Count")] - 1)
            else:
                self[NameObject("/Count")] = NumberObject(0)
                del self["/First"]
                if NameObject("/Last") in self:
                    del self[NameObject("/Last")]
        else:
            if next_reference:
                next_object = next_reference.get_object()
                next_object[NameObject("/Prev")] = previous_reference
                previous[NameObject("/Next")] = next_reference
            else:
                assert current == last
                del previous["/Next"]
                self[NameObject("/Last")] = previous_reference
            self[NameObject("/Count")] = NumberObject(self["/Count"] - 1)

    def remove_child(self, child: Any) -> None:
        child_object = child.get_object()
        if "/Parent" not in child_object:
            raise ValueError("Removed child does not appear to be a tree item")
        if child_object["/Parent"] != self:
            raise ValueError("Removed child is not a member of this tree")
        found = False
        previous_reference = None
        previous = None
        current_reference: Any = self["/First"]
        current: dict[str, Any] | None = current_reference.get_object()
        last_reference = self["/Last"]
        last = last_reference.get_object()
        visited: set[int] = set()
        while current is not None:
            if current == child_object:
                TreeObject._remove_node_from_tree(
                    self,
                    previous=previous,
                    previous_reference=previous_reference,
                    current=current,
                    last=last,
                )
                found = True
                break
            current_id = id(current)
            if current_id in visited:
                raise LimitReachedError("Detected cyclic /Next hierarchy.")
            visited.add(current_id)
            previous_reference = current_reference
            previous = current
            if "/Next" not in current:
                break
            current_reference = current["/Next"]
            current = current_reference.get_object()
        if not found:
            raise ValueError("Removal couldn't find item in tree")
        _reset_node_tree_relationship(child_object)

    def remove_from_tree(self) -> None:
        if "/Parent" not in self:
            raise ValueError("Removed child does not appear to be a tree item")
        cast("TreeObject", self["/Parent"]).remove_child(self)

    def empty_tree(self) -> None:
        for child in self:
            child_obj = child.get_object()
            _reset_node_tree_relationship(child_obj)
        if NameObject("/Count") in self:
            del self[NameObject("/Count")]
        if NameObject("/First") in self:
            del self[NameObject("/First")]
        if NameObject("/Last") in self:
            del self[NameObject("/Last")]


def _reset_node_tree_relationship(child_obj: Any) -> None:
    del child_obj[NameObject("/Parent")]
    if NameObject("/Next") in child_obj:
        del child_obj[NameObject("/Next")]
    if NameObject("/Prev") in child_obj:
        del child_obj[NameObject("/Prev")]


class Field(TreeObject):
    """A form field dictionary, as ``get_fields`` returns it."""

    def __init__(self, data: DictionaryObject) -> None:
        DictionaryObject.__init__(self)
        self.indirect_reference = data.indirect_reference
        attributes = (
            FieldDictionaryAttributes.attributes() + CheckboxRadioButtonAttributes.attributes()
        )
        for attribute in attributes:
            if attribute in data:
                self[NameObject(attribute)] = data[attribute]
        value = self.get_resolved("/V")
        if isinstance(value, EncodedStreamObject):
            self[NameObject("/V")] = TextStringObject(value.get_data().decode())

    @property
    def field_type(self) -> NameObject | None:
        return self.get_resolved(FieldDictionaryAttributes.FT)

    @property
    def parent(self) -> DictionaryObject | None:
        return self.get_resolved(FieldDictionaryAttributes.Parent)

    @property
    def kids(self) -> ArrayObject | None:
        return self.get_resolved(FieldDictionaryAttributes.Kids)

    @property
    def name(self) -> str | None:
        return self.get_resolved(FieldDictionaryAttributes.T)

    @property
    def alternate_name(self) -> str | None:
        return self.get_resolved(FieldDictionaryAttributes.TU)

    @property
    def mapping_name(self) -> str | None:
        return self.get_resolved(FieldDictionaryAttributes.TM)

    @property
    def flags(self) -> int | None:
        return self.get_resolved(FieldDictionaryAttributes.Ff)

    @property
    def value(self) -> Any:
        return self.get_resolved(FieldDictionaryAttributes.V)

    @property
    def default_value(self) -> Any:
        return self.get_resolved(FieldDictionaryAttributes.DV)

    @property
    def additional_actions(self) -> DictionaryObject | None:
        return self.get_resolved(FieldDictionaryAttributes.AA)


class Destination(TreeObject):
    """A view of a page. Its written form is a GoTo action (ISO 32000-2 12.3.2)."""

    # The dictionary this was read from, when it came from a file.
    node: DictionaryObject | None = None

    def remove_from_tree(self) -> None:
        """Remove the outline item this was built from: outline items are detached copies."""
        if self.node is None:
            super().remove_from_tree()
        elif "/Parent" not in self.node:
            raise ValueError("Removed child does not appear to be a tree item")
        else:
            TreeObject.remove_child(cast("TreeObject", self.node["/Parent"]), self.node)

    def __init__(self, title: str | bytes, page: Any, fit: Fit) -> None:
        self._filtered_children: list[Any] = []
        if isinstance(page, DictionaryObject):
            page = self._get_page_reference(title, page)
        DictionaryObject.__init__(self)
        self[NameObject("/Title")] = TextStringObject(title)
        self[NameObject("/Page")] = page
        self[NameObject("/Type")] = fit.fit_type
        for key, value in self._fit_entries(fit.fit_type, fit.fit_args).items():
            self[NameObject(key)] = value

    @staticmethod
    def _get_page_reference(title: str | bytes, page: DictionaryObject) -> Any:
        """A destination names a page by reference or, in a remote go-to action, by number
        (ISO 32000-2 12.3.2.2), never by a dictionary: its reference, or null without one."""
        reference = getattr(page, "indirect_reference", None)
        if reference is not None:
            return reference
        logger.warning(
            "The page of destination %r is not an indirect object; the destination points to null",
            title,
        )
        return NullObject()

    @staticmethod
    def _fit_entries(kind: str, args: list[Any]) -> dict[str, Any]:
        if kind == TypFitArguments.XYZ:
            left, top, zoom = (*args, *(NumberObject(0) for _ in range(3)))[:3]
            return {TA.LEFT: left, TA.TOP: top, "/Zoom": zoom}
        if not args or kind in {TypFitArguments.FIT, TypFitArguments.FIT_B}:
            return {}
        keys = _FIT_KEYS.get(kind)
        if keys is None:
            raise PdfReadError(f"Unknown Destination Type: {kind!r}")
        if len(args) != len(keys):
            return dict.fromkeys(keys, NullObject())
        return dict(zip(keys, args, strict=True))

    @property
    def dest_array(self) -> ArrayObject:
        output = ArrayObject([self.raw_get("/Page"), self["/Type"]])
        output.extend(
            self[key] for key in ("/Left", "/Bottom", "/Right", "/Top", "/Zoom") if key in self
        )
        return output

    def core_form(self) -> DictionaryObject:
        return DictionaryObject(
            {NameObject("/D"): self.dest_array, NameObject("/S"): NameObject("/GoTo")}
        )

    def write_to_stream(self, stream: Any) -> None:
        stream.write(b"<<\n")
        key = NameObject("/D")
        key.write_to_stream(stream)
        stream.write(b" ")
        value = self.dest_array
        value.write_to_stream(stream)

        key = NameObject("/S")
        key.write_to_stream(stream)
        stream.write(b" ")
        value_s = NameObject("/GoTo")
        value_s.write_to_stream(stream)

        stream.write(b"\n")
        stream.write(b">>")

    @property
    def title(self) -> str | None:
        return self.get_resolved("/Title")

    @property
    def page(self) -> Any:
        return _raw(self, "/Page")

    @property
    def typ(self) -> str | None:
        return self.get_resolved("/Type")

    @property
    def zoom(self) -> Any:
        return self.get_resolved("/Zoom")

    @property
    def left(self) -> Any:
        return self.get_resolved("/Left")

    @property
    def right(self) -> Any:
        return self.get_resolved("/Right")

    @property
    def top(self) -> Any:
        return self.get_resolved("/Top")

    @property
    def bottom(self) -> Any:
        return self.get_resolved("/Bottom")

    @property
    def color(self) -> ArrayObject:
        default = ArrayObject([FloatObject(0), FloatObject(0), FloatObject(0)])
        return self.get_resolved("/C", default)

    @property
    def font_format(self) -> OutlineFontFlag:
        return OutlineFontFlag(self.get_resolved("/F", 0))

    @property
    def outline_count(self) -> int | None:
        return self.get_resolved("/Count")


_FIT_KEYS: dict[str, tuple[str, ...]] = {
    TypFitArguments.FIT_R: (TA.LEFT, TA.BOTTOM, TA.RIGHT, TA.TOP),
    TypFitArguments.FIT_H: (TA.TOP,),
    TypFitArguments.FIT_BH: (TA.TOP,),
    TypFitArguments.FIT_V: (TA.LEFT,),
    TypFitArguments.FIT_BV: (TA.LEFT,),
}


class OutlineItem(Destination):
    """An entry of the document outline. Its written form is an outline item dictionary."""

    def core_form(self) -> DictionaryObject:
        form = DictionaryObject()
        for key in ("/Title", "/Parent", "/First", "/Last", "/Next", "/Prev"):
            if key in self:
                form[NameObject(key)] = self.raw_get(key)
        form[NameObject("/Dest")] = self.dest_array
        return form

    def write_to_stream(self, stream: Any) -> None:
        stream.write(b"<<\n")
        for key in [
            NameObject(x)
            for x in ["/Title", "/Parent", "/First", "/Last", "/Next", "/Prev"]
            if x in self
        ]:
            key.write_to_stream(stream)
            stream.write(b" ")
            value = self.raw_get(key)
            value.write_to_stream(stream)
            stream.write(b"\n")
        key = NameObject("/Dest")
        key.write_to_stream(stream)
        stream.write(b" ")
        value = self.dest_array
        value.write_to_stream(stream)
        stream.write(b"\n")
        stream.write(b">>")


def _flag(key: str, default: BooleanObject | None) -> property:
    def setter(self: DictionaryObject, value: bool) -> None:
        self[NameObject(key)] = BooleanObject(value is True)

    return property(lambda self: self.get_resolved(key, default), setter)


def _name(key: str, allowed: tuple[str, ...] = (), default: NameObject | None = None) -> property:
    def setter(self: DictionaryObject, value: str) -> None:
        name = NameObject(value)
        if allowed and name not in allowed:
            raise ValueError(f"{name} is an unacceptable value")
        self[NameObject(key)] = NameObject(name)

    return property(lambda self: self.get_resolved(key, default), setter)


def _array(key: str, *, empty_default: bool = False) -> property:
    def getter(self: DictionaryObject) -> ArrayObject | None:
        return self.get_resolved(key, ArrayObject() if empty_default else None)

    def setter(self: DictionaryObject, value: ArrayObject | None) -> None:
        if value is None:
            self.pop(key, None)
        elif not isinstance(value, ArrayObject):
            raise TypeError("ArrayObject is expected")
        elif key == "/PrintPageRange" and len(value) % 2:
            # The array holds first/last page pairs, so an odd length leaves a
            # range without its end.
            raise ValueError(f"/PrintPageRange holds page pairs, got {len(value)} entries: {value}")
        else:
            self[NameObject(key)] = value

    return property(getter, setter)


def _number(key: str) -> property:
    def setter(self: DictionaryObject, value: int) -> None:
        if value < 0:
            raise ValueError(f"{value} is an unacceptable value for {key}")
        self[NameObject(key)] = NumberObject(value)

    return property(lambda self: self.get_resolved(key), setter)


NOT_SET = BooleanObject(False)

# The page boundaries a viewer preference may name, per Table 147 in the 2.0 reference.
BOX_NAMES = ("/MediaBox", "/CropBox", "/BleedBox", "/TrimBox", "/ArtBox")


class ViewerPreferences(DictionaryObject):
    """The catalog's /ViewerPreferences dictionary (ISO 32000-2 12.2)."""

    def __init__(self, obj: DictionaryObject | None = None) -> None:
        super().__init__()
        if not is_null_or_none(obj):
            source = cast(DictionaryObject, obj)
            self.update(source.items())
            # As in pypdf: a direct dictionary gives no indirect_reference to copy.
            if hasattr(source, "indirect_reference"):
                self.indirect_reference = source.indirect_reference

    @property
    def PRINT_SCALING(self) -> NameObject:  # noqa: N802
        deprecate_no_replacement("ViewerPreferences.PRINT_SCALING", "8.0.0")
        return NameObject("/PrintScaling")

    hide_toolbar = _flag("/HideToolbar", NOT_SET)
    hide_menubar = _flag("/HideMenubar", NOT_SET)
    hide_windowui = _flag("/HideWindowUI", NOT_SET)
    fit_window = _flag("/FitWindow", NOT_SET)
    center_window = _flag("/CenterWindow", NOT_SET)
    display_doctitle = _flag("/DisplayDocTitle", NOT_SET)
    non_fullscreen_pagemode = _name(
        "/NonFullScreenPageMode",
        ("/UseNone", "/UseOutlines", "/UseThumbs", "/UseOC"),
        NameObject("/UseNone"),
    )
    direction = _name("/Direction", ("/L2R", "/R2L"), NameObject("/L2R"))
    view_area = _name("/ViewArea", BOX_NAMES)
    view_clip = _name("/ViewClip", BOX_NAMES)
    print_area = _name("/PrintArea", BOX_NAMES)
    print_clip = _name("/PrintClip", BOX_NAMES)
    print_scaling = _name("/PrintScaling", ("/None", "/AppDefault"))
    duplex = _name("/Duplex", ("/Simplex", "/DuplexFlipShortEdge", "/DuplexFlipLongEdge"))
    pick_tray_by_pdfsize = _flag("/PickTrayByPDFSize", None)
    print_pagerange = _array("/PrintPageRange")
    num_copies = _number("/NumCopies")
    enforce = _array("/Enforce", empty_default=True)


def _parse_pdf_date(text: str | None) -> datetime | None:
    """pypdf._utils.parse_iso8824_date, which is private to pypdf."""
    if not text:
        return None
    value = f"D:{text}" if text[0].isdigit() else text
    if value.endswith(("Z", "z")):
        value += "0000"
    value = value.replace("z", "+").replace("Z", "+").replace("'", "")
    sign = max(value.find("+"), value.find("-"))
    if sign > 0 and sign != len(value) - 5:
        value += "00"
    for layout in (
        "D:%Y",
        "D:%Y%m",
        "D:%Y%m%d",
        "D:%Y%m%d%H",
        "D:%Y%m%d%H%M",
        "D:%Y%m%d%H%M%S",
        "D:%Y%m%d%H%M%S%z",
    ):
        try:
            parsed = datetime.strptime(value, layout)  # noqa: DTZ007
        except ValueError:
            continue
        return parsed.replace(tzinfo=UTC) if value.endswith("+0000") else parsed
    raise ValueError(f"Can not convert date: {text}")


def _format_pdf_date(moment: datetime) -> str:
    """pypdf._utils.format_iso8824_date, which is private to pypdf."""
    text = moment.strftime("D:%Y%m%d%H%M%S")
    offset = moment.utcoffset()
    if offset is None:
        return text
    seconds = int(offset.total_seconds())
    hours, remainder = divmod(abs(seconds), 3600)
    return f"{text}{'+' if seconds >= 0 else '-'}{hours:02d}'{remainder // 60:02d}'"


def _none_if_null(value: Any) -> Any:
    return None if is_null_or_none(value) else value


def iter_name_tree(
    tree: DictionaryObject, on_revisit: Callable[[], None] | None = None
) -> Iterator[tuple[Any, int]]:
    """pypdf's _iter_name_tree: the nodes of a name tree in key order, each object once.

    Each node comes with its depth, the number of /Kids entries followed from ``tree`` to
    reach it. A node reached again, as in a cycle, is skipped; a dictionary is also reported
    to ``on_revisit``. The nodes are not checked: one can be any object, and a /Kids entry
    that is not an array is ignored, so that callers can report both. A /Kids array shared
    by several nodes is walked once, and a leaf whose /Names array came with another leaf
    is skipped, so the work is linear in the number of distinct nodes and arrays.
    """
    # Depth first, a node before its kids: one iterator per level, from the root down.
    levels: list[Iterator[Any]] = [iter((tree,))]
    exhausted = object()
    visited: set[int] = set()
    while levels:
        entry: Any = next(levels[-1], exhausted)
        if entry is exhausted:
            levels.pop()
            continue
        depth = len(levels) - 1
        node = entry.get_object()
        if id(node) in visited:
            if on_revisit is not None and isinstance(node, DictionaryObject):
                on_revisit()
            continue
        visited.add(id(node))
        if not isinstance(node, DictionaryObject):
            yield node, depth
            continue
        names = node.get("/Names", NullObject()).get_object()
        if not isinstance(names, ArrayObject):
            yield node, depth
        elif id(names) not in visited:
            visited.add(id(names))
            yield node, depth
        kids = node.get("/Kids", NullObject()).get_object()
        if isinstance(kids, ArrayObject) and id(kids) not in visited:
            visited.add(id(kids))
            levels.append(iter(kids))


def flatten_name_tree(tree: DictionaryObject, *, maximum_entries: int | None = None) -> ArrayObject:
    """pypdf's _flatten_name_tree: turn a name tree into one node holding all its names.

    A node holds either /Kids or /Names (ISO 32000-2, 7.9.6), so a name added next to /Kids
    would be ignored by readers. A /Names array shared by several nodes is copied once.
    With ``maximum_entries``, a pair past that many raises LimitReachedError.
    """
    names = ArrayObject()
    remaining = maximum_entries
    for node, _ in iter_name_tree(tree):
        if not isinstance(node, DictionaryObject):
            continue
        node_names = node.get("/Names", NullObject()).get_object()
        if not isinstance(node_names, ArrayObject):
            continue
        if remaining is not None:
            remaining -= len(node_names) // 2
            if remaining < 0:
                raise LimitReachedError("Maximum name tree entry limit reached.")
        names.extend(node_names)
    tree.pop(NameObject("/Kids"), None)
    tree.pop(NameObject("/Limits"), None)
    tree[NameObject("/Names")] = names
    return names


class EmbeddedFile:
    """A file embedded in the document (ISO 32000-2 7.11)."""

    def __init__(
        self, name: str, pdf_object: DictionaryObject, parent: ArrayObject | None = None
    ) -> None:
        self._name = name
        self.pdf_object = pdf_object
        self._parent = parent

    @property
    def name(self) -> str:
        return self._name

    @classmethod
    def _create_new(cls, writer: Any, name: str, content: str | bytes) -> EmbeddedFile:
        data = content.encode("latin-1") if isinstance(content, str) else content
        file_entry = DecodedStreamObject()
        file_entry.set_data(data)
        file_entry[NameObject("/Type")] = NameObject("/EmbeddedFile")
        ef_entry = DictionaryObject({NameObject("/F"): writer._add_object(file_entry)})
        filespec = DictionaryObject()
        reference = writer._add_object(filespec)
        name_object = cast(TextStringObject, create_string_object(name))
        filespec[NameObject("/Type")] = NameObject("/Filespec")
        filespec[NameObject("/F")] = name_object
        filespec[NameObject("/EF")] = ef_entry
        names = cls._get_names_array(writer)
        index = cls._get_insertion_index(names, name_object)
        names.insert(index, reference)
        names.insert(index, name_object)
        return cls(name=name, pdf_object=filespec, parent=names)

    @classmethod
    def _get_names_array(cls, writer: Any) -> ArrayObject:
        root = writer.root_object
        if "/Names" not in root:
            root[NameObject("/Names")] = writer._add_object(DictionaryObject())
        names_dict = root["/Names"]
        if "/EmbeddedFiles" not in names_dict:
            names = ArrayObject()
            flat = DictionaryObject({NameObject("/Names"): names})
            names_dict[NameObject("/EmbeddedFiles")] = writer._add_object(flat)
            return names
        maximum = get_configuration().embedded_files_maximum_count
        tree = names_dict["/EmbeddedFiles"]
        if "/Names" in tree:
            names = tree["/Names"]
            if len(names) // 2 > maximum:
                raise LimitReachedError("Maximum embedded file entry limit reached.")
            return names
        if "/Kids" not in tree:
            raise PdfReadError("Got neither Names nor Kids in embedded files tree.")
        # A flat list keeps insertion simple. The file objects stay where they are.
        return flatten_name_tree(tree, maximum_entries=maximum)

    @classmethod
    def _get_insertion_index(cls, names_array: ArrayObject, name: str) -> int:
        keys = [names_array[i].encode("utf-8") for i in range(0, len(names_array), 2)]
        return bisect.bisect_right(keys, name.encode("utf-8")) * 2

    @property
    def alternative_name(self) -> str | None:
        # ISO 32000-2 table 43: /UF wins over /F when both are present.
        for key in ("/UF", "/F"):
            if key in self.pdf_object:
                value = self.pdf_object[key].get_object()
                if not is_null_or_none(value):
                    return value
        return None

    @alternative_name.setter
    def alternative_name(self, value: TextStringObject | None) -> None:
        if value is None:
            for key in ("/UF", "/F"):
                if key in self.pdf_object:
                    self.pdf_object[NameObject(key)] = NullObject()
        else:
            self.pdf_object[NameObject("/UF")] = value
            self.pdf_object[NameObject("/F")] = value

    @property
    def description(self) -> str | None:
        return _none_if_null(self.pdf_object.get_resolved("/Desc"))

    @description.setter
    def description(self, value: TextStringObject | None) -> None:
        self.pdf_object[NameObject("/Desc")] = NullObject() if value is None else value

    @property
    def associated_file_relationship(self) -> str:
        return self.pdf_object.get_resolved("/AFRelationship", NameObject("/Unspecified"))

    @associated_file_relationship.setter
    def associated_file_relationship(self, value: NameObject) -> None:
        self.pdf_object[NameObject("/AFRelationship")] = value

    @property
    def _embedded_file(self) -> StreamObject:
        if "/EF" not in self.pdf_object:
            raise PdfReadError(f"/EF entry not found: {self.pdf_object}")
        entries = self.pdf_object["/EF"]
        for key in ("/UF", "/F"):
            if key in entries:
                return entries[key].get_object()
        raise PdfReadError(f"No /(U)F key found in file dictionary: {entries}")

    @property
    def _params(self) -> DictionaryObject:
        return self._embedded_file.get_resolved("/Params", DictionaryObject()).get_object()

    @cached_property
    def _ensure_params(self) -> DictionaryObject:
        embedded_file = self._embedded_file
        if "/Params" not in embedded_file:
            embedded_file[NameObject("/Params")] = DictionaryObject()
        return embedded_file["/Params"]

    @property
    def subtype(self) -> str | None:
        return _none_if_null(self._embedded_file.get_resolved("/Subtype"))

    @subtype.setter
    def subtype(self, value: NameObject | None) -> None:
        self._embedded_file[NameObject("/Subtype")] = NullObject() if value is None else value

    @property
    def content(self) -> bytes:
        return self._get_content()

    @content.setter
    def content(self, value: str | bytes) -> None:
        data = value.encode("latin-1") if isinstance(value, str) else value
        self._embedded_file.set_data(data)

    def _get_content(self, traversal_state: Any = None) -> bytes:
        """The file's content, taken from the budget of ``traversal_state`` if one is given."""
        content = self._embedded_file.get_data()
        if traversal_state is not None:
            traversal_state.entry_count -= len(content)
            if traversal_state.entry_count < 0:
                raise LimitReachedError("Maximum aggregate attachment content size exceeded.")
        return content

    @property
    def _names(self) -> Iterator[str]:
        yield self.name
        if self.alternative_name is not None and self.alternative_name != self.name:
            yield self.alternative_name

    @property
    def size(self) -> int | None:
        return _none_if_null(self._params.get_resolved("/Size"))

    @size.setter
    def size(self, value: NumberObject | None) -> None:
        self._ensure_params[NameObject("/Size")] = NullObject() if value is None else value

    def _set_date(self, key: str, value: datetime | None) -> None:
        text = NullObject() if value is None else TextStringObject(_format_pdf_date(value))
        self._ensure_params[NameObject(key)] = text

    @property
    def creation_date(self) -> datetime | None:
        return _parse_pdf_date(self._params.get_resolved("/CreationDate"))

    @creation_date.setter
    def creation_date(self, value: datetime | None) -> None:
        self._set_date("/CreationDate", value)

    @property
    def modification_date(self) -> datetime | None:
        return _parse_pdf_date(self._params.get_resolved("/ModDate"))

    @modification_date.setter
    def modification_date(self, value: datetime | None) -> None:
        self._set_date("/ModDate", value)

    @property
    def checksum(self) -> bytes | None:
        return _none_if_null(self._params.get_resolved("/CheckSum"))

    @checksum.setter
    def checksum(self, value: ByteStringObject | None) -> None:
        self._ensure_params[NameObject("/CheckSum")] = NullObject() if value is None else value

    def delete(self) -> None:
        if not self._parent:
            raise PyPdfError("Parent required to delete file from document.")
        reference = getattr(self.pdf_object, "indirect_reference", None)
        if self.pdf_object in self._parent:
            index = self._parent.index(self.pdf_object)
        elif reference is not None and reference in self._parent:
            index = self._parent.index(reference)
        else:
            raise PyPdfError("File not found in parent object.")
        del self._parent[index - 1 : index + 1]  # The name, then its reference.
        self.pdf_object = DictionaryObject()

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name!r}>"

    @staticmethod
    def _report_malformed(message: str, strict: bool) -> None:
        """Raise an exception in strict mode, warn otherwise."""
        if strict:
            raise PdfReadError(message)
        logger.warning(message)

    @classmethod
    def _load_from_names(
        cls, names: ArrayObject, strict: bool = False, *, counted: list[int], limit: int
    ) -> Iterator[EmbeddedFile]:
        # A name tree leaf is [name_1, reference_1, name_2, reference_2, ...]. ``counted``
        # holds the files found so far, across the leaves.
        for index, entry in enumerate(names):
            if not isinstance(entry, str):
                file_dictionary = entry.get_object()
                if isinstance(file_dictionary, NullObject):
                    # A null value is equivalent to an omitted entry.
                    continue
                if not isinstance(file_dictionary, DictionaryObject):
                    cls._report_malformed(
                        f"Embedded file specification is not a dictionary: {file_dictionary}",
                        strict=strict,
                    )
                    continue
                counted[0] += 1
                if counted[0] > limit:
                    raise LimitReachedError("Maximum embedded file entry limit exceeded.")
                name = names[index - 1].get_object()
                yield cls(name=name, pdf_object=file_dictionary, parent=names)

    @classmethod
    def _load(cls, catalog: DictionaryObject, strict: bool = False) -> Iterator[EmbeddedFile]:
        # pypdf skips (or in strict mode raises on) malformed name tree parts, and treats a
        # null entry as an omitted one.
        if "/Names" not in catalog:
            return
        names = catalog["/Names"]
        if isinstance(names, NullObject):
            return
        if not isinstance(names, DictionaryObject):
            cls._report_malformed(f"Names tree is not a dictionary: {names}", strict=strict)
            return
        if "/EmbeddedFiles" not in names:
            return
        container = names["/EmbeddedFiles"]
        if isinstance(container, NullObject):
            return
        if not isinstance(container, DictionaryObject):
            cls._report_malformed(
                f"Embedded files entry is not a dictionary: {container}", strict=strict
            )
            return
        counted = [0]
        limit = get_configuration().embedded_files_maximum_count
        for node, _ in iter_name_tree(container):
            if not isinstance(node, DictionaryObject):
                cls._report_malformed(
                    f"Embedded files kid is not a dictionary: {node}", strict=strict
                )
                continue
            kids = node.get("/Kids", NullObject()).get_object()
            if not isinstance(kids, (ArrayObject, NullObject)):
                cls._report_malformed(
                    f"Embedded files /Kids is not an array: {kids}", strict=strict
                )
            node_names = node.get("/Names", NullObject()).get_object()
            if isinstance(node_names, NullObject):
                continue
            if not isinstance(node_names, ArrayObject):
                cls._report_malformed(
                    f"Embedded files name list is not an array: {node_names}", strict=strict
                )
                continue
            yield from cls._load_from_names(node_names, strict=strict, counted=counted, limit=limit)


class NamedReferenceLink:
    """A link to a named destination, kept until its page can be resolved."""

    def __init__(self, reference: TextStringObject, source_pdf: Any) -> None:
        self._reference = reference
        self._source_pdf = source_pdf

    def find_referenced_page(self) -> Any:
        destination = self._source_pdf.named_destinations.get(str(self._reference))
        if not destination:
            return None
        page = destination.page
        # pypdf 7.3.0: a page number or null is none of the pages merged into a writer.
        return page if isinstance(page, IndirectObject) else None

    def patch_reference(
        self, target_pdf: Any, new_page: Any, *, known_names: set[str] | None = None
    ) -> None:
        # Callers patching many links pass the target's names, kept up to date here.
        name = str(self._reference)
        if known_names is None:
            known_names = set(target_pdf.named_destinations)
        if name not in known_names:
            target_pdf.add_named_destination(name, new_page.page_number)
            known_names.add(name)


class DirectReferenceLink:
    """A link to a destination array, kept until its page can be resolved."""

    def __init__(self, reference: ArrayObject) -> None:
        self._reference = reference

    def find_referenced_page(self) -> Any:
        return self._reference[0] if self._reference else None

    def patch_reference(self, target_pdf: Any, new_page: Any) -> None:
        del target_pdf
        self._reference[0] = new_page


ReferenceLink = NamedReferenceLink | DirectReferenceLink


def _create_link(reference: Any, source_pdf: Any) -> ReferenceLink | None:
    if isinstance(reference, TextStringObject):
        return NamedReferenceLink(reference, source_pdf)
    return DirectReferenceLink(reference) if isinstance(reference, ArrayObject) else None


def _build_link(annotation: Any, page: Any) -> ReferenceLink | None:
    link = annotation.get_object()
    if not isinstance(link, DictionaryObject) or link.get("/Subtype") != "/Link":
        return None
    if "/A" in link:
        action = link["/A"]
        if action.get("/S") != "/GoTo" or "/D" not in action:
            return None
        return _create_link(action["/D"], page.pdf)
    return _create_link(link["/Dest"], page.pdf) if "/Dest" in link else None


def _page_links(annotations: ArrayObject, page: Any) -> list[ReferenceLink]:
    links = (_build_link(annotation, page) for annotation in annotations)
    return [link for link in links if link is not None]


def extract_links(new_page: Any, old_page: Any) -> list[tuple[ReferenceLink, ReferenceLink]]:
    """Pair the links of two copies of a page. Other annotations are left out of the pairing."""
    new_annotations = new_page.get("/Annots", ArrayObject()).get_object()
    old_annotations = old_page.get("/Annots", ArrayObject()).get_object()
    new_annotations = ArrayObject() if is_null_or_none(new_annotations) else new_annotations
    old_annotations = ArrayObject() if is_null_or_none(old_annotations) else old_annotations
    if not isinstance(new_annotations, ArrayObject) or not isinstance(old_annotations, ArrayObject):
        malformed = new_annotations if isinstance(old_annotations, ArrayObject) else old_annotations
        page_index = old_page.page_number
        logger.warning(
            "Ignoring the links on %s: its /Annots is a %s, not an array.",
            "a page" if page_index is None else f"the page with index {page_index}",
            type(malformed).__name__,
        )
        return []
    new_links = _page_links(new_annotations, new_page)
    old_links = _page_links(old_annotations, old_page)
    if len(new_links) != len(old_links):
        logger.warning("Annotation sizes differ: %d vs. %d", len(old_links), len(new_links))
    return list(zip(new_links, old_links, strict=False))


__all__ = (
    "PAGE_FIT",
    "Destination",
    "DirectReferenceLink",
    "EmbeddedFile",
    "Field",
    "Fit",
    "NamedReferenceLink",
    "ReferenceLink",
    "extract_links",
    "OutlineFontFlag",
    "OutlineItem",
    "TreeObject",
    "ViewerPreferences",
    "decode_pdfdocencoding",
    "encode_pdfdocencoding",
    "hex_to_rgb",
    "read_hex_string_from_stream",
    "read_string_from_stream",
)
