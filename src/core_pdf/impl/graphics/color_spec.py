# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from contextlib import suppress
from math import isfinite
from types import MappingProxyType

from core_pdf.impl.base.diagnostics import MALFORMED, report
from core_pdf.impl.base.values import lenient_float, lenient_int, recover_pdf_name
from core_pdf.impl.spec.exceptions import PdfParseError, PdfUnsupportedError
from core_pdf.impl.spec.s_07_filters.errors import FilterError
from core_pdf.impl.spec.s_07_syntax.stream import PdfStream
from core_pdf.impl.spec.s_07_syntax_primitives.coercion import coerce_to_bytes
from core_pdf.impl.spec.s_08_graphics import color_spec
from core_pdf.impl.spec.s_08_graphics.color import color_space_paints
from core_pdf.impl.spec.s_08_graphics.color_spec import (
    ColorParams,
    ColorSpace,
    DeviceNAttributes,
    DeviceNProcess,
    parse_device_n_attributes,
)
lazy from core_pdf.impl.graphics.icc_profiles import IccProfileError, parse_icc_transform

GRAY_RGB_KINDS = frozenset({"DeviceGray", "DeviceRGB"})
DEVICE_KINDS = frozenset({*GRAY_RGB_KINDS, "DeviceCMYK"})
NAMED_KINDS = frozenset({*DEVICE_KINDS, "Pattern"})
CIE_KINDS = frozenset({"Lab", "CalGray", "CalRGB"})
TINT_KINDS = frozenset({"Separation", "DeviceN"})
# The highest index an Indexed colour space has (ISO 32000-2 8.6.6.3).
MAX_HIVAL = 255


def cs_param_floats(params: ColorParams, key: str, count: int, default: list[float]) -> list[float]:
    raw = params.get(key, default)
    if isinstance(raw, (list, tuple)) and len(raw) >= count:
        result: list[float] = []
        for value in raw[:count]:
            parsed = lenient_float(value, None)
            if parsed is None or not isfinite(parsed):
                raise ValueError("invalid color space parameters")
            result.append(parsed)
        return result
    return default


def describe_color_space(value: object) -> str | None:
    prefixes: list[str] = []
    seen: set[int] = set()
    current = value
    while True:
        name = recover_pdf_name(current)
        if name is not None:
            return ":".join((*prefixes, name))
        if not isinstance(current, (list, tuple)) or not current:
            return ":".join(prefixes) if prefixes else None
        marker = id(current)
        if marker in seen:
            return ":".join(prefixes) if prefixes else None
        seen.add(marker)
        kind = recover_pdf_name(current[0])
        if kind == "Indexed":
            prefixes.append("Indexed")
            if len(current) <= 1:
                return ":".join(prefixes)
            current = current[1]
            continue
        if kind == "ICCBased":
            prefixes.append("ICCBased")
            if len(current) <= 1:
                return ":".join(prefixes)
            profile = current[1]
            if isinstance(profile, PdfStream):
                profile_dictionary = profile.dictionary
            elif isinstance(profile, dict):
                profile_dictionary = profile
            else:
                return ":".join(prefixes)
            alternate = profile_dictionary.get("Alternate")
            if alternate is None:
                return ":".join(prefixes)
            current = alternate
            continue
        if kind is None:
            return ":".join(prefixes) if prefixes else None
        return ":".join((*prefixes, kind))


def raw_color_space_paints(value: object) -> bool:
    seen: set[int] = set()
    while isinstance(value, (list, tuple)) and value:
        marker = id(value)
        if marker in seen:
            return True
        seen.add(marker)
        kind = recover_pdf_name(value[0])
        names: tuple[str, ...]
        match value:
            case [_, base, _, _] if kind == "Indexed":
                value = base
                continue
            case [_, base] if kind == "Pattern":
                value = base
                continue
            case [_, raw_name, _, _] if kind == "Separation":
                name = recover_pdf_name(raw_name)
                if name is None:
                    return True
                names = (name,)
            case [_, raw_names, _, _] | [_, raw_names, _, _, _] if kind == "DeviceN":
                if not isinstance(raw_names, (list, tuple)) or not raw_names:
                    return True
                decoded: list[str] = []
                for entry in raw_names:
                    entry_name = recover_pdf_name(entry)
                    if entry_name is None:
                        return True
                    decoded.append(entry_name)
                names = tuple(decoded)
            case _:
                return True
        return color_space_paints(ColorSpace(kind, (), colorants=names))
    return True


def nchannel_attributes(space: ColorSpace) -> DeviceNAttributes | None:
    attributes = space.devicen_attributes
    if space.kind != "DeviceN" or attributes is None or attributes.subtype != "NChannel":
        return None
    return attributes


def nchannel_process(space: ColorSpace) -> DeviceNProcess | None:
    attributes = nchannel_attributes(space)
    if attributes is None:
        return None
    process = attributes.process
    if process is None:
        return None
    mapped = {index for index in process.component_indices if index is not None}
    return process if mapped == set(range(len(space.colorants))) else None


def parse_color_space(value: object, active: set[int] | None = None) -> ColorSpace:
    if active is None:
        active = set()
    marker = id(value) if isinstance(value, (list, tuple)) else None
    if marker is not None:
        if marker in active:
            return ColorSpace("Unknown", ())
        active.add(marker)
    try:
        direct = recover_pdf_name(value)
        if direct in NAMED_KINDS:
            return color_spec.parse_color_space(direct)
        if isinstance(value, (list, tuple)) and value:
            kind = recover_pdf_name(value[0])
            if len(value) == 1 and kind in NAMED_KINDS:
                return color_spec.parse_color_space(kind)
            if kind == "Indexed" and len(value) >= 4:
                hival = lenient_int(value[2], None)
                if type(value[2]) is bool or hival is None or hival < 0:
                    raise ValueError("invalid hival")
                try:
                    raw_lookup = value[3]
                    if isinstance(raw_lookup, PdfStream):
                        lookup = raw_lookup.data
                    elif isinstance(raw_lookup, str):
                        lookup = raw_lookup.encode("latin-1")
                    else:
                        lookup = coerce_to_bytes(raw_lookup)
                except TypeError:
                    lookup = None
                base = parse_color_space(value[1], active)
                if hival > MAX_HIVAL:
                    # An index is a byte at most (8.6.6.3): the entries past it are never used.
                    report(MALFORMED, "color-space", "an Indexed colour space's hival is over 255")
                    hival = MAX_HIVAL
                size = (hival + 1) * len(base.component_ranges)
                if lookup is not None and len(lookup) < size:
                    # The entries that are there are used, and the others are zeros, as MuPDF
                    # reads a table shorter than hival says.
                    report(
                        MALFORMED,
                        "color-space",
                        "an Indexed colour space's lookup has fewer entries than its hival says",
                    )
                    lookup = bytes(lookup) + bytes(size - len(lookup))
                return ColorSpace(
                    "Indexed", ((0.0, float(hival)),), base=base, hival=hival, lookup=lookup
                )
            if kind == "ICCBased" and len(value) >= 2 and isinstance(value[1], (dict, PdfStream)):
                stream = value[1]
                source = stream.dictionary if isinstance(stream, PdfStream) else stream
                raw_count = source.get("N", 3)
                count = lenient_int(raw_count, None)
                if count is None or count <= 0:
                    raise ValueError("invalid ICCBased color space")
                profile = stream.data if isinstance(stream, PdfStream) else None
                alternate = (
                    parse_color_space(source["Alternate"], active)
                    if source.get("Alternate") is not None
                    else None
                )
                if profile is not None and alternate is None:
                    with suppress(IccProfileError):
                        alternate = parse_color_space(
                            parse_icc_transform(profile).alternate_color_space, active
                        )
                if alternate is None:
                    alternate = parse_color_space(
                        {1: "DeviceGray", 3: "DeviceRGB", 4: "DeviceCMYK"}.get(count), active
                    )
                ranges = (
                    recovery_ranges(source.get("Range"), count, (0.0, 1.0) * count)
                    if count in {1, 3, 4}
                    else ()
                )
                params = MappingProxyType(
                    {
                        str(key): item
                        for key, item in source.items()
                        if key not in {"N", "Range", "Alternate"}
                    }
                )
                return ColorSpace(
                    "ICCBased", ranges, params, alternate=alternate, icc_profile=profile
                )
            if kind in CIE_KINDS and len(value) >= 2 and isinstance(value[1], dict):
                source = dict(value[1])
                calibrated_params: dict[str, object] = {}
                for key, raw in source.items():
                    if key == "Range":
                        continue
                    if isinstance(raw, (list, tuple)):
                        calibrated_params[str(key)] = tuple(raw)
                    else:
                        calibrated_params[str(key)] = raw
                ranges = (
                    ((0.0, 100.0), *recovery_ranges(source.get("Range"), 2, (-100.0, 100.0) * 2))
                    if kind == "Lab"
                    else ((0.0, 1.0),) * (1 if kind == "CalGray" else 3)
                )
                return ColorSpace(kind, ranges, MappingProxyType(calibrated_params))
            if kind == "Pattern" and len(value) == 2:
                pattern_base = parse_color_space(value[1], active)
                return ColorSpace(kind, pattern_base.component_ranges, base=pattern_base)
            if kind in TINT_KINDS and len(value) >= 4:
                raw_names = value[1] if kind == "DeviceN" else [value[1]]
                if not isinstance(raw_names, (list, tuple)):
                    raise ValueError("invalid DeviceN color space")
                names = tuple(recover_pdf_name(item) or "" for item in raw_names)
                attributes = None
                devicen_params: dict[str, object] = {}
                if kind == "DeviceN" and len(value) >= 5:
                    raw_attributes = value[4]
                    devicen_params["Attributes"] = (
                        MappingProxyType(dict(raw_attributes))
                        if isinstance(raw_attributes, dict)
                        else raw_attributes
                    )
                    with suppress(
                        TypeError, ValueError, FilterError, PdfParseError, PdfUnsupportedError
                    ):
                        attributes = parse_device_n_attributes(raw_attributes, names)
                return ColorSpace(
                    kind,
                    ((0.0, 1.0),) * len(names),
                    MappingProxyType(devicen_params),
                    alternate=parse_color_space(value[2], active),
                    colorants=names,
                    tint_fn=value[3],
                    devicen_attributes=attributes,
                )
        try:
            return color_spec.parse_color_space(value)
        except TypeError, ValueError:
            name = recover_pdf_name(value)
            if name is None and isinstance(value, (list, tuple)) and value:
                name = recover_pdf_name(value[0])
            if name is not None:
                return ColorSpace(name, ())
            return ColorSpace("Unknown", ())
    finally:
        if marker is not None:
            active.remove(marker)


def recovery_ranges(
    raw: object, count: int, default: tuple[float, ...]
) -> tuple[tuple[float, float], ...]:
    values = cs_param_floats(
        {"Range": default if raw is None else raw}, "Range", count * 2, list(default)
    )
    ranges = tuple(zip(values[::2], values[1::2], strict=True))
    if any(low > high for low, high in ranges):
        raise ValueError("invalid color component Range")
    return ranges
