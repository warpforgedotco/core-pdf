# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from functools import cache
lazy from importlib import resources

lazy import imagecodecs
lazy import numpy

from core_pdf.impl.base.caches import BoundedDict
from core_pdf.impl.graphics.icc_profiles import (
    INTENT_CODES,
    ByteSamples,
    IccProfileError,
    IccSampleError,
    IccTransform,
    cms_options,
    parse_icc_transform,
    srgb_profile,
)
from core_pdf.impl.spec.citations import cites
from core_pdf.impl.spec.s_08_graphics.color_rendering import DEFAULT_COLOR_RENDERING, ColorRendering
lazy from core_pdf_cythonized._distinct_rows import distinct_srgb_rows, gather_uint8_rows

INTERNAL_DEFAULT_CMYK_PROFILE = "SWOP2006_Coated5v2.icc"


@cache
def default_cmyk_transform() -> IccTransform | None:
    try:
        profile = (
            resources.files("core_pdf.impl.data.icc")
            .joinpath(INTERNAL_DEFAULT_CMYK_PROFILE)
            .read_bytes()
        )
    except OSError, ModuleNotFoundError:
        return None
    try:
        transform = parse_icc_transform(profile)
    except IccProfileError:
        return None
    if transform.color_space != "CMYK" or transform.input_channels != 4:
        return None
    return transform


def cmyk_profile_transform(profile: bytes | None) -> IccTransform | None:
    """The transform of a CMYK ICC profile, or with None (or a profile that is not one) the
    built-in DeviceCMYK profile's."""
    if profile is not None:
        try:
            transform = parse_icc_transform(profile)
        except IccProfileError:
            transform = None
        if transform is not None and transform.color_space == "CMYK":
            return transform
    return default_cmyk_transform()


def cmyk_bytes_to_srgb(
    samples: ByteSamples,
    profile: bytes | None = None,
    *,
    rendering: ColorRendering = DEFAULT_COLOR_RENDERING,
) -> ByteSamples:
    """(n, 4) CMYK bytes as (n, 3) sRGB bytes, through profile or the built-in DeviceCMYK
    profile; the same bytes cmyk_byte_tuple_to_srgb gives a DeviceCMYK colour."""
    if profile is None:
        return cmyk_components_to_srgb(samples.astype(numpy.float64) / 255.0, rendering=rendering)
    transform = cmyk_profile_transform(profile)
    if transform is not None:
        try:
            words = numpy.rint(samples.astype(numpy.float64) / 255.0 * 65535).astype(numpy.uint16)
            return transform.apply_uint16(words, rendering=rendering)
        except IccProfileError, IccSampleError:
            pass
    return cmyk_components_to_srgb(samples.astype(numpy.float64) / 255.0, rendering=rendering)


# Colours srgb_colors_to_cmyk has converted, per (destination profile, intent, flags): each
# conversion builds a littlecms transform, which for a printing profile with black point
# compensation costs milliseconds, far more than converting the colours, so a page that
# converts its colours one at a time would pay it once per colour. A call takes the colours
# converted before from here and converts the rest in one transform. A profile is keyed by
# its SHA-256 (IccTransform.digest), so the memo keeps no profile alive once a document
# closes. Each table holds packed 0xRRGGBB keys and packed 0xCCMMYYKK values, at most
# SRGB_CMYK_MEMO_LIMIT of them, and is dropped whole when full, as BoundedDict does; the
# profiles' tables are bounded by SRGB_CMYK_MEMO_PROFILES the same way. Entries are only ever
# added whole, so concurrent renders at worst convert a colour twice. An image of at most
# SRGB_CMYK_MEMO_BATCH distinct colours (an icon, a rule, a flat tint) uses it too, as a page
# of them repeats their few colours; one of more converts without it.
SRGB_CMYK_MEMO_BATCH = 4096
SRGB_CMYK_MEMO_LIMIT = 16384
SRGB_CMYK_MEMO_PROFILES = 8
SRGB_CMYK_MEMO: BoundedDict[tuple[bytes | None, int, int], BoundedDict[int, int]] = BoundedDict(
    SRGB_CMYK_MEMO_PROFILES
)


def srgb_cmyk_memo_key(
    destination: bytes | None, intent: int, flags: int
) -> tuple[bytes | None, int, int]:
    """What decides the CMYK an sRGB colour converts to: the SHA-256 of the destination CMYK
    profile (None: no profile could be read, the classic conversion), the intent and the
    littlecms flags, which hold black point compensation. The source profile is always
    sRGB's."""
    return destination, intent, flags


def srgb_bytes_to_cmyk(
    samples: ByteSamples,
    profile: bytes | None = None,
    *,
    rendering: ColorRendering = DEFAULT_COLOR_RENDERING,
) -> ByteSamples:
    """(n, 3) sRGB bytes as (n, 4) CMYK bytes: through profile, or the built-in DeviceCMYK
    profile, the inverse of cmyk_bytes_to_srgb, each distinct colour once; without a profile,
    the classic conversion of ISO 32000-2 10.4.2.4 with black generation and undercolour
    removal the identity."""
    rows = numpy.ascontiguousarray(samples, dtype=numpy.uint8).reshape(-1, 3)
    if len(rows) == 0:
        return numpy.empty((0, 4), dtype=numpy.uint8)
    distinct, inverse = distinct_srgb(rows)
    return gather_uint8_rows(convert_distinct_srgb(distinct, profile, rendering), inverse)


def srgb_colors_to_cmyk(
    samples: ByteSamples,
    profile: bytes | None = None,
    *,
    rendering: ColorRendering = DEFAULT_COLOR_RENDERING,
) -> ByteSamples:
    """srgb_bytes_to_cmyk of a few colours painted one by one, or of an image's samples,
    the same bytes, the ones converted before taken from SRGB_CMYK_MEMO; more than
    SRGB_CMYK_MEMO_BATCH distinct colours convert without it."""
    rows = numpy.ascontiguousarray(samples, dtype=numpy.uint8).reshape(-1, 3)
    if len(rows) == 0:
        return numpy.empty((0, 4), dtype=numpy.uint8)
    distinct, inverse = distinct_srgb(rows)
    if len(distinct) > SRGB_CMYK_MEMO_BATCH:
        return gather_uint8_rows(convert_distinct_srgb(distinct, profile, rendering), inverse)
    transform = cmyk_profile_transform(profile)
    intent, flags = cms_options(rendering)
    key = srgb_cmyk_memo_key(None if transform is None else transform.digest, intent, flags)
    memo = SRGB_CMYK_MEMO.get(key)
    if memo is None:
        memo = SRGB_CMYK_MEMO.put(key, BoundedDict(SRGB_CMYK_MEMO_LIMIT))
    packed_colors = distinct.tolist()
    found = [memo.get(color) for color in packed_colors]
    missing = [index for index, value in enumerate(found) if value is None]
    if missing:
        converted = convert_distinct_srgb(distinct[missing], profile, rendering)
        words = converted.view(">u4").reshape(-1).tolist()
        for index, word in zip(missing, words, strict=True):
            found[index] = memo.put(packed_colors[index], word)
    table = numpy.array(found, dtype=">u4").view(numpy.uint8).reshape(-1, 4)
    return gather_uint8_rows(table, inverse)


# The fewest rows whose colours distinct_srgb finds in the kernel, which marks them in a set
# of all 2**24: that costs about 0.25 ms whatever the rows, sorting them about 30 ns a row.
DISTINCT_KERNEL_ROWS = 1 << 14


def distinct_srgb(rows: ByteSamples) -> tuple[numpy.ndarray, numpy.ndarray]:
    """The distinct colours of (n, 3) sRGB bytes, packed as 0xRRGGBB and sorted, and each
    row's index among them, as uint32 for gather_uint8_rows."""
    if len(rows) >= DISTINCT_KERNEL_ROWS:
        return distinct_srgb_rows(numpy.ascontiguousarray(rows))
    packed = (
        rows[:, 0].astype(numpy.uint32) << 16
        | rows[:, 1].astype(numpy.uint32) << 8
        | rows[:, 2].astype(numpy.uint32)
    )
    distinct, inverse = numpy.unique(packed, return_inverse=True)
    return distinct, inverse.reshape(-1).astype(numpy.uint32)


def convert_distinct_srgb(
    distinct: numpy.ndarray, profile: bytes | None, rendering: ColorRendering
) -> ByteSamples:
    """Packed 0xRRGGBB colours as (n, 4) CMYK bytes, in one transform."""
    colors = numpy.column_stack(
        ((distinct >> 16) & 255, (distinct >> 8) & 255, distinct & 255)
    ).astype(numpy.uint8)
    transform = cmyk_profile_transform(profile)
    converted = None
    if transform is not None:
        intent, flags = cms_options(rendering)
        try:
            converted = numpy.asarray(
                imagecodecs.cms_transform(
                    colors.reshape(-1, 1, 3),
                    srgb_profile(),
                    transform.profile,
                    colorspace="rgb",
                    outcolorspace="cmyk",
                    outdtype=numpy.uint8,
                    intent=intent,
                    flags=flags,
                ),
                dtype=numpy.uint8,
            ).reshape(-1, 4)
        except imagecodecs.CmsError:
            converted = None
    if converted is None:
        cmy = 255 - colors.astype(numpy.int16)
        black = cmy.min(axis=1, keepdims=True)
        converted = numpy.column_stack((cmy - black, black)).astype(numpy.uint8)
    return numpy.ascontiguousarray(converted)


def blending_cmyk_profile(profile: bytes | None) -> bytes | None:
    """The ICC profile whose CMYK a CMYK blending space holds: profile, the space's own, or
    for DeviceCMYK (None) the built-in DeviceCMYK profile; None if neither can be read."""
    transform = cmyk_profile_transform(profile)
    return None if transform is None else transform.profile


@cites(
    "ISO 32000-2",
    "11.7.2",
    introduced="1.4",
    rule="a colour not in its group's colour space converts to it",
)
def convert_cmyk_words(
    words: numpy.ndarray,
    source: bytes | None,
    target: bytes | None,
    *,
    rendering: ColorRendering = DEFAULT_COLOR_RENDERING,
) -> numpy.ndarray:
    """(n, 4) uint16 CMYK of the ICC profile source as the CMYK of target, the profile of a
    CMYK blending space (None: the built-in DeviceCMYK profile), through the PCS. The words
    are returned as they are when source is target, or either cannot be read as a CMYK
    profile."""
    if source is None:
        return words
    destination = blending_cmyk_profile(target)
    if destination is None or source is destination or source == destination:
        return words
    try:
        if parse_icc_transform(source).color_space != "CMYK":
            return words
    except IccProfileError:
        return words
    intent, flags = cms_options(rendering)
    try:
        converted = imagecodecs.cms_transform(
            numpy.ascontiguousarray(words, dtype=numpy.uint16).reshape(-1, 1, 4),
            source,
            destination,
            colorspace="cmyk",
            outcolorspace="cmyk",
            outdtype=numpy.uint16,
            intent=intent,
            flags=flags,
        )
    except imagecodecs.CmsError:
        return words
    return numpy.asarray(converted, dtype=numpy.uint16).reshape(-1, 4)


def convert_cmyk_bytes(
    samples: ByteSamples,
    source: bytes | None,
    target: bytes | None,
    *,
    rendering: ColorRendering = DEFAULT_COLOR_RENDERING,
) -> ByteSamples:
    """convert_cmyk_words of (n, 4) CMYK bytes, each distinct colour once."""
    rows = numpy.ascontiguousarray(samples, dtype=numpy.uint8).reshape(-1, 4)
    if source is None or not len(rows):
        return rows
    distinct, inverse = numpy.unique(rows.view(numpy.uint32).reshape(-1), return_inverse=True)
    words = distinct.view(numpy.uint8).reshape(-1, 4).astype(numpy.uint16) * 257
    converted = convert_cmyk_words(words, source, target, rendering=rendering)
    if converted is words:
        return rows
    found = numpy.rint(converted.astype(numpy.float64) / 257.0).astype(numpy.uint8)
    return found[inverse.reshape(-1)]


@cites(
    "ISO 32000-2",
    "11.5.3",
    introduced="1.4",
    rule="a CMYK profile's luminosity is its Y, rescaled from its black to its white",
)
def cmyk_bytes_luminance(samples: ByteSamples, profile: bytes | None) -> numpy.ndarray:
    """The luminosity of each (n, 4) CMYK byte row of the ICC profile: its CIE 1931 Y through
    the profile's colorimetric transform to the PCS, rescaled so that the space's white,
    0 0 0 0, is 1 and its black, 0 0 0 1 -- the black a mask's default backdrop is -- is 0,
    as 11.5.3's black backdrop leaves no luminosity outside the group's shape (its Note 2),
    though a printing profile's black reflects a few percent; anything darker is 0. Each
    distinct colour is converted once."""
    rows = numpy.ascontiguousarray(samples, dtype=numpy.uint8).reshape(-1, 4)
    transform = cmyk_profile_transform(profile)
    if transform is None:
        raise IccProfileError("no CMYK profile")
    distinct, inverse = numpy.unique(rows.view(numpy.uint32).reshape(-1), return_inverse=True)
    references = numpy.array([[0, 0, 0, 0], [0, 0, 0, 255]], dtype=numpy.uint8)
    colors = numpy.concatenate((references, distinct.view(numpy.uint8).reshape(-1, 4)))
    try:
        xyz = imagecodecs.cms_transform(
            numpy.ascontiguousarray(colors.reshape(-1, 1, 4)),
            transform.profile,
            xyz_profile(),
            colorspace="cmyk",
            outcolorspace="xyz",
            outdtype=numpy.float64,
            intent=INTENT_CODES["RelativeColorimetric"],
            flags=0x0100,
        )
    except imagecodecs.CmsError as error:
        raise IccProfileError("ICC profile cannot be converted to XYZ") from error
    luminance = numpy.asarray(xyz, dtype=numpy.float64).reshape(-1, 3)[:, 1]
    white, black = float(luminance[0]), float(luminance[1])
    if not white > black:
        raise IccProfileError("ICC profile's white is not lighter than its black")
    scaled = numpy.clip((luminance[2:] - black) / (white - black), 0.0, 1.0)
    return scaled[inverse.reshape(-1)]


@cache
def xyz_profile() -> bytes:
    return bytes(imagecodecs.cms_profile("xyz"))


def cmyk_components_to_srgb(
    values: numpy.ndarray, *, rendering: ColorRendering = DEFAULT_COLOR_RENDERING
) -> ByteSamples:
    values = numpy.clip(values, 0, 1)
    transform = default_cmyk_transform()
    if transform is not None:
        try:
            words = numpy.rint(values * 65535).astype(numpy.uint16)
            return transform.apply_uint16(words, rendering=rendering)
        except IccProfileError, IccSampleError:
            pass
    return numpy.rint(255 * (1 - values[:, :3]) * (1 - values[:, 3:])).astype(numpy.uint8)


def cmyk_floats_to_srgb(
    cyan: float,
    magenta: float,
    yellow: float,
    black: float,
    *,
    rendering: ColorRendering = DEFAULT_COLOR_RENDERING,
) -> tuple[int, int, int]:
    return cmyk_byte_tuple_to_srgb(
        component_byte(cyan),
        component_byte(magenta),
        component_byte(yellow),
        component_byte(black),
        rendering,
    )


# DeviceCMYK colours cmyk_byte_tuple_to_srgb has converted, per rendering (which has few
# values: four intents by three black point compensations): as with SRGB_CMYK_MEMO, one
# conversion builds a littlecms transform, so one colour costs nearly what thousands do.
# A table maps packed 0xCCMMYYKK colours to sRGB bytes, at most CMYK_SRGB_MEMO_LIMIT of them,
# and is dropped whole when full, as BoundedDict does.
CMYK_SRGB_MEMO_LIMIT = 16384
# The colours convert_cmyk_colors takes at a time: a quarter of a table, so that a batch, and
# the few after it, stay there until they are painted.
CMYK_SRGB_MEMO_BATCH = 4096
CMYK_SRGB_MEMO: dict[ColorRendering, BoundedDict[int, tuple[int, int, int]]] = {}


def cmyk_srgb_memo(rendering: ColorRendering) -> BoundedDict[int, tuple[int, int, int]]:
    memo = CMYK_SRGB_MEMO.get(rendering)
    if memo is None:
        memo = CMYK_SRGB_MEMO.setdefault(rendering, BoundedDict(CMYK_SRGB_MEMO_LIMIT))
    return memo


def pack_cmyk(cyan: int, magenta: int, yellow: int, black: int) -> int:
    return cyan << 24 | magenta << 16 | yellow << 8 | black


def cmyk_byte_tuple_to_srgb(
    cyan: int,
    magenta: int,
    yellow: int,
    black: int,
    rendering: ColorRendering = DEFAULT_COLOR_RENDERING,
) -> tuple[int, int, int]:
    packed = pack_cmyk(cyan, magenta, yellow, black)
    memo = cmyk_srgb_memo(rendering)
    found = memo.get(packed)
    if found is None:
        found = memo.put(packed, convert_packed_cmyk([packed], rendering)[0])
    return found


def convert_packed_cmyk(colors: list[int], rendering: ColorRendering) -> list[tuple[int, int, int]]:
    """Packed 0xCCMMYYKK DeviceCMYK colours as sRGB bytes, in one transform."""
    samples = numpy.array(colors, dtype=">u4").view(numpy.uint8).reshape(-1, 4)
    converted = cmyk_components_to_srgb(samples.astype(numpy.float64) / 255, rendering=rendering)
    return [(red, green, blue) for red, green, blue in converted.tolist()]


def convert_cmyk_colors(colors: list[int]) -> None:
    """Convert distinct packed 0xCCMMYYKK colours, at most CMYK_SRGB_MEMO_BATCH of them, in
    one transform, for cmyk_byte_tuple_to_srgb to find by the default rendering."""
    memo = cmyk_srgb_memo(DEFAULT_COLOR_RENDERING)
    missing = [color for color in colors if color not in memo]
    if not missing:
        return
    if len(memo) + len(missing) > memo.limit:
        # Emptying the table drops the batch's colours it held too: find them again.
        memo.clear()
        missing = colors
    memo.update(zip(missing, convert_packed_cmyk(missing, DEFAULT_COLOR_RENDERING), strict=True))


def component_byte(value: float) -> int:
    return max(0, min(255, int(round(value * 255.0))))
