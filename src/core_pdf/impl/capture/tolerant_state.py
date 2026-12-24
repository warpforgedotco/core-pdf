# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import typing
from collections.abc import Callable, Mapping
from copy import replace
from typing import TYPE_CHECKING

from core_pdf.impl.base.caches import BoundedDict, IdentityCache
from core_pdf.impl.base.diagnostics import report_error
from core_pdf.impl.base.geometry import clamp01
from core_pdf.impl.base.types import MISSING, MissingObject
from core_pdf.impl.base.values import recover_pdf_name
from core_pdf.impl.capture.records import CapturedSoftMask
from core_pdf.impl.capture.recovery import CaptureRecovery
from core_pdf.impl.fonts.helpers import recover_strip_subset_tag
from core_pdf.impl.graphics.color_spec import parse_color_space
from core_pdf.impl.spec.exceptions import PdfError, PdfParseError
from core_pdf.impl.spec.s_07_content.interpreter import ContentInterpreter
from core_pdf.impl.spec.s_07_content.model import ContentSink
from core_pdf.impl.spec.s_07_content.operations import ContentOperands, OperationHandler
from core_pdf.impl.spec.s_07_content.streams import ContentStreamFrame
from core_pdf.impl.spec.s_07_filters.errors import FilterError
from core_pdf.impl.spec.s_07_syntax.lexer import PdfLexer
from core_pdf.impl.spec.s_07_syntax.stream import PdfStream
from core_pdf.impl.spec.s_07_syntax.types import PdfDict, PdfValueResolver
from core_pdf.impl.spec.s_07_syntax_primitives.coercion import is_pdf_number
from core_pdf.impl.spec.s_08_graphics.color_rendering import BlackPointCompensation
from core_pdf.impl.spec.s_08_graphics.color_spec import ColorSpace
from core_pdf.impl.spec.s_08_graphics.default_spaces import DEFAULT_SPACE_KEYS, DefaultSpaces
from core_pdf.impl.spec.s_08_graphics.matrix import IDENTITY_MATRIX, Matrix
from core_pdf.impl.spec.s_09_fonts.service import FontProvider, FontService
from core_pdf.impl.spec.standards import SemanticContext
from core_pdf.impl.spec.types import PdfName, PdfReference, PdfString
lazy from core_pdf.impl.graphics.functions import compile_pdf_function
lazy from core_pdf.impl.spec.s_11_transparency.soft_masks import (
    SoftMask,
    parse_soft_mask,
    resolve_soft_mask_color_space,
)

if TYPE_CHECKING:
    from core_pdf.impl.capture.recording_support import CachedImageSource

FontCompanions = dict[str, tuple[tuple[int, int], ...]]
FontCompanionsCache = IdentityCache[FontCompanions]


def repaired_soft_mask(value: object, resolver: PdfValueResolver) -> PdfDict | None:
    """A soft-mask dictionary the strict reading (ISO 32000-2 11.6.5.1) declines, read as
    MuPDF reads it, or None for one this changes nothing of. A G that is a form but no
    transparency group is taken as one. A Luminosity mask whose group names no CS, or one a
    mask cannot composite in, composites in DeviceGray over black, whatever its BC says: BC
    is a colour of the space that is missing. A BC of another number of components than the
    group's space has gives the components it has, the others being 0, and a BC that is no
    array of numbers is left out, for the space's black."""
    value = resolver.resolve(value)
    if not isinstance(value, dict):
        return None
    group = resolver.resolve(value.get("G"))
    if not isinstance(group, PdfStream):
        return None
    attributes = resolver.resolve(group.dictionary.get("Group"))
    repaired_attributes = dict(attributes) if isinstance(attributes, dict) else {}
    changed = False
    if resolver.resolve_name(repaired_attributes.get("S")) != "Transparency":
        repaired_attributes["S"] = PdfName.of("Transparency")
        changed = True
    repaired = dict(value)
    if resolver.resolve_name(value.get("S")) == "Luminosity":
        backdrop = resolver.resolve(value.get("BC"))
        try:
            space = resolve_soft_mask_color_space(repaired_attributes.get("CS"), resolver)
        except TypeError, ValueError, PdfError, FilterError:
            repaired_attributes["CS"] = PdfName.of("DeviceGray")
            repaired.pop("BC", None)
            changed = True
        else:
            count = len(space.component_ranges)
            components = (
                [resolver.resolve(component) for component in backdrop]
                if isinstance(backdrop, (list, tuple))
                else None
            )
            if backdrop is not None and (
                components is None or not all(is_pdf_number(item) for item in components)
            ):
                del repaired["BC"]
                changed = True
            elif components is not None and len(components) != count:
                repaired["BC"] = components[:count] + [0.0] * (count - len(components))
                changed = True
    if not changed:
        return None
    repaired["G"] = group.replace(dictionary={**group.dictionary, "Group": repaired_attributes})
    return repaired


def font_companions(
    fonts: dict[str, object], resolve: typing.Callable[[object], object], cache: FontCompanionsCache
) -> FontCompanions:
    entry = cache.get(fonts)
    if entry is not None:
        return entry
    grouped: dict[str, list[tuple[int, int]]] = {}
    for reference in fonts.values():
        if type(reference) is not PdfReference:
            continue
        sibling = resolve(reference)
        if not isinstance(sibling, dict):
            continue
        name = recover_strip_subset_tag(recover_pdf_name(sibling.get("BaseFont")) or "")
        if name:
            grouped.setdefault(name, []).append(
                (reference.object_number, reference.generation_number)
            )
    return cache.put(fonts, {name: tuple(sorted(refs)) for name, refs in grouped.items()})


def font_signature(
    font_ref: PdfReference,
    font_obj: object,
    resources: object,
    resolve: typing.Callable[[object], object],
    companions_cache: FontCompanionsCache,
) -> object | None:
    if not isinstance(resources, dict) or not isinstance(font_obj, dict):
        return None
    fonts = resolve(resources.get("Font"))
    if not isinstance(fonts, dict):
        return None
    if any(type(value) is not PdfReference for value in fonts.values()):
        return None
    base_name = recover_strip_subset_tag(recover_pdf_name(font_obj.get("BaseFont")) or "")
    companions: tuple[tuple[int, int], ...] = ()
    if base_name:
        companions = font_companions(fonts, resolve, companions_cache).get(base_name, ())
    return (font_ref.object_number, font_ref.generation_number, companions)


COLOR_CACHE_LIMIT = 4096

SOFT_MASK_CACHE_LIMIT = COLOR_CACHE_LIMIT


class CaptureCaches:
    __slots__ = (
        "parsed_soft_masks",
        "capture_soft_masks",
        "capture_mask_resources",
        "capture_active_mask_groups",
        "capture_active_cells",
        "capture_image_sources",
        "capture_font_decoders",
        "capture_font_companions",
        "capture_colors",
        "capture_shadings",
        "ancestor_spaces",
        "ancestor_remaps",
        "group_entries",
        "ancestor_defaults",
    )

    parsed_soft_masks: IdentityCache[SoftMask | None]
    capture_soft_masks: IdentityCache[CapturedSoftMask | None]
    capture_mask_resources: IdentityCache[PdfDict]
    capture_active_mask_groups: set[int]
    # The streams of the tiling patterns whose cells are being captured, each by a state
    # of its own, which the content it runs cannot be found in.
    capture_active_cells: set[int]
    capture_image_sources: IdentityCache[CachedImageSource]
    capture_font_decoders: dict[object, list[tuple[object, object, FontService]]]
    capture_font_companions: FontCompanionsCache
    capture_colors: BoundedDict[
        tuple[int, tuple[float, ...], str | None, BlackPointCompensation, bool, bytes | None],
        tuple[object, tuple[float, ...]],
    ]
    capture_shadings: IdentityCache[dict]
    # The ancestor spaces (default_spaces.ancestor_spaces) inside a group, by the ids of
    # those around it and of its colour space; each colour space as those of a set of
    # ancestor spaces remap it, by the ids of both; and the interpreter's group_entries and
    # ancestor_defaults, shared with the states that capture tiling cells and soft masks:
    # one object for each, held with the keys it is found by, so that what is cached by
    # its id stays cached.
    ancestor_spaces: BoundedDict[tuple[int, int], tuple[object, object, DefaultSpaces | None]]
    ancestor_remaps: BoundedDict[tuple[int, int], tuple[object, object, ColorSpace]]
    group_entries: BoundedDict[
        tuple[int, int], tuple[object, object, tuple[ColorSpace, object] | None]
    ]
    ancestor_defaults: BoundedDict[tuple[int, int], tuple[object, object, DefaultSpaces | None]]

    def __init__(self) -> None:
        self.parsed_soft_masks = IdentityCache(SOFT_MASK_CACHE_LIMIT)
        self.capture_soft_masks = IdentityCache(SOFT_MASK_CACHE_LIMIT)
        self.capture_mask_resources = IdentityCache()
        self.capture_active_mask_groups = set()
        self.capture_active_cells = set()
        self.capture_image_sources = IdentityCache()
        self.capture_font_decoders = {}
        self.capture_font_companions = IdentityCache()
        self.capture_colors = BoundedDict(COLOR_CACHE_LIMIT)
        self.capture_shadings = IdentityCache()
        self.ancestor_spaces = BoundedDict(COLOR_CACHE_LIMIT)
        self.ancestor_remaps = BoundedDict(COLOR_CACHE_LIMIT)
        self.group_entries = BoundedDict(COLOR_CACHE_LIMIT)
        self.ancestor_defaults = BoundedDict(COLOR_CACHE_LIMIT)


class RecoveringTextState(ContentInterpreter):
    content_recovery: CaptureRecovery
    normalized_colors: BoundedDict[tuple[ColorSpace, tuple[object, ...]], tuple[float, ...]]
    caches: CaptureCaches

    def __init__(
        self,
        resolver: PdfValueResolver,
        sink: ContentSink,
        font_provider: FontProvider,
        lexer_factory: Callable[[bytes | memoryview], PdfLexer] = PdfLexer,
        *,
        semantic_context: SemanticContext | None = None,
        caches: CaptureCaches | None = None,
    ) -> None:
        self.caches = CaptureCaches() if caches is None else caches
        self.normalized_colors = BoundedDict(COLOR_CACHE_LIMIT)
        super().__init__(
            resolver, sink, font_provider, lexer_factory, semantic_context=semantic_context
        )
        self.group_entries = self.caches.group_entries
        self.ancestor_defaults = self.caches.ancestor_defaults

    def resolve_soft_mask(self, value: object) -> SoftMask | None:
        cache = self.caches.parsed_soft_masks
        resources = self.resources
        ctm = self.graphics.ctm
        key = (id(value), id(resources), ctm)
        cached = cache.get_key(value, key, MISSING)
        if not isinstance(cached, MissingObject):
            return cached
        try:
            mask = parse_soft_mask(
                value, self.resolver, ctm=ctm, compile_function=compile_pdf_function
            )
        except (TypeError, ValueError, PdfParseError) as error:
            repaired = repaired_soft_mask(value, self.resolver)
            if repaired is None:
                raise
            mask = parse_soft_mask(
                repaired, self.resolver, ctm=ctm, compile_function=compile_pdf_function
            )
            report_error("extended-graphics-state", error)
        if mask is not None:
            mask = self.remapped_soft_mask(mask)
        return cache.put_key(value, key, mask, (resources,))

    def remapped_soft_mask(self, mask: SoftMask) -> SoftMask:
        """A Luminosity mask whose group's CS names a device space, in the default space of
        the group XObject's resources, as any transparency group's CS (11.6.6)."""
        space = mask.color_space
        if space is None or space.kind not in DEFAULT_SPACE_KEYS:
            return mask
        own = self.resolve_resources(mask.group.dictionary.get("Resources"))
        defaults = self.default_spaces_of(self.resources if own is None else own)
        remapped = defaults.spaces.get(space.kind) if defaults is not None else None
        return mask if remapped is None else replace(mask, color_space=remapped)

    def operation_table(self) -> Mapping[str, OperationHandler]:
        overrides = self.operator_overrides
        if not overrides:
            return self.default_handlers
        return {**self.default_handlers, **overrides}

    def execute_operation(
        self, name: str, operands: ContentOperands, depth: int
    ) -> ContentStreamFrame | None:
        handler = self.operation_table().get(name)
        return handler(operands, depth) if handler is not None else None

    def decoder_for(self, font_reference: object, font: object, resources: PdfDict) -> FontService:
        if isinstance(font_reference, PdfReference):
            font_key: object = (font_reference.object_number, font_reference.generation_number)
        else:
            font_key = id(font)
        owned = self.caches.capture_font_decoders.setdefault(font_key, [])
        for owner_resources, owner_font, decoder in owned:
            if owner_resources is resources and owner_font is font:
                return decoder

        document_decoders: dict[object, FontService] | None = getattr(
            getattr(self, "document", None), "font_decoders", None
        )
        signature = None
        if document_decoders is not None and isinstance(font_reference, PdfReference):
            signature = font_signature(
                font_reference,
                font,
                resources,
                self.resolver.resolve,
                self.caches.capture_font_companions,
            )
        if signature is not None and document_decoders is not None:
            shared = document_decoders.get(signature)
            if shared is not None:
                owned.append((resources, font, shared))
                return shared

        decoder = super().decoder_for(font_reference, font, resources)
        owned.append((resources, font, decoder))
        if signature is not None and document_decoders is not None:
            document_decoders[signature] = decoder
        return decoder

    def resolve_form_resources(self, value: object) -> PdfDict:
        return self.resolve_resources(value) or self.resources

    def tj_array_extra_bytes(self, item: object) -> bytes:
        return item.encode("latin-1") if type(item) is str else b""

    def op_Tj(self, operands: ContentOperands, depth: int) -> None:
        if not operands:
            return
        decoder = self.get_decoder()
        operand = operands[-1]
        if type(operand) is PdfString:
            self.append_text(operand.data, decoder=decoder)
        elif type(operand) is bytes:
            self.append_text(operand, decoder=decoder)
        else:
            text = operand if type(operand) is str else self.resolver.resolve_str(operand)
            if text is None:
                return
            data = text.encode("latin-1", "replace")
            self.append_decoded_text(text, data, decoder.decode_glyphs(data), decoder)

    def parse_color_space_value(self, value: object) -> ColorSpace:
        return parse_color_space(value)

    def parse_named_color_space(self, value: object, name: str) -> ColorSpace:
        try:
            return parse_color_space(value)
        except (ValueError, TypeError) as error:
            base = value[0] if isinstance(value, (list, tuple)) and value else value
            return self.reject(error, "color-space", ColorSpace(recover_pdf_name(base) or name, ()))

    def color_component_values(self, components: typing.Sequence[object]) -> tuple[float, ...]:
        return tuple(self.as_float(value) for value in components)

    def recover_color_components(
        self, components: typing.Sequence[object]
    ) -> tuple[float, ...] | None:
        values: list[float] = []
        for component in components:
            try:
                values.append(clamp01(self.as_float(component)))
            except ValueError as error:
                return self.reject(error, "color-components", None)
        if not values:
            return None
        return tuple(values)

    def normalize_color_components(
        self, spec: ColorSpace, components: typing.Sequence[object]
    ) -> tuple[float, ...] | None:
        cache_key = (spec, tuple(components))
        try:
            cached = self.normalized_colors.get(cache_key)
            cacheable = True
        except TypeError:
            cached = None
            cacheable = False
        if cached is not None:
            return cached
        normalized = super().normalize_color_components(spec, components)
        if cacheable and normalized is not None:
            self.normalized_colors.put(cache_key, normalized)
        return normalized

    def reject[T](self, error: Exception, context: str, fallback: T) -> T:
        report_error(context, error)
        return fallback

    def matrix_fallback(self, value: object, context: str) -> Matrix | None:
        """The matrix to use for a Matrix entry that is not six numbers: the first six of
        a longer form matrix if they are numbers, and otherwise the entry's default, the
        identity, so that the form or pattern is drawn rather than dropped."""
        if context == "form" and isinstance(value, (list, tuple)) and len(value) > 6:
            try:
                return Matrix.from_operand(value[:6])
            except ValueError:
                return IDENTITY_MATRIX
        if context in ("form", "pattern"):
            return IDENTITY_MATRIX
        return None
