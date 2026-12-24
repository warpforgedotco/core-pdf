# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import cache, lru_cache
from math import copysign
from typing import Any

lazy import imagecodecs
lazy import numpy

from core_pdf.impl.base.caches import BoundedDict, IdentityCache
from core_pdf.impl.base.values import lenient_float, lenient_int
from core_pdf.impl.graphics.color_spec import (
    CIE_KINDS,
    GRAY_RGB_KINDS,
    ColorSpace,
    DeviceNProcess,
    cs_param_floats,
    nchannel_attributes,
    nchannel_process,
    parse_color_space,
)
from core_pdf.impl.graphics.device_profiles import cmyk_components_to_srgb
from core_pdf.impl.graphics.functions import compile_pdf_function
from core_pdf.impl.graphics.icc_profiles import (
    IccProfileError,
    IccSampleError,
    cms_options,
    parse_icc_transform,
    srgb_profile,
)
from core_pdf.impl.spec.exceptions import PdfParseError, PdfUnsupportedError
from core_pdf.impl.spec.s_07_filters.errors import FilterError
from core_pdf.impl.spec.s_07_syntax.stream import PdfStream
from core_pdf.impl.spec.s_07_syntax_primitives.coercion import is_pdf_number
from core_pdf.impl.spec.s_08_graphics.color_kernels import (
    color_key_alpha,
    decode_sample_values,
    unpack_image_samples,
)
from core_pdf.impl.spec.s_08_graphics.color_math import (
    compensate_black_point_xyz,
    lab_components_to_xyz,
    xyz_to_lab_components,
)
from core_pdf.impl.spec.s_08_graphics.color_rendering import (
    DEFAULT_COLOR_RENDERING,
    ColorRendering,
    use_black_point_compensation,
)
from core_pdf.impl.spec.s_08_graphics.pdf_function import batch_evaluator, with_batch
from core_pdf.impl.spec.s_11_transparency.images import unblend_matte_components
from core_pdf.impl.spec.types import PdfName
lazy from core_pdf_cythonized._distinct_rows import (
    code_presence,
    distinct_uint16_rows,
    gather_uint8_rows,
)


class ImageHeader:
    __slots__ = (
        "width",
        "height",
        "declared_bits",
        "bits",
        "color_space",
        "decode",
        "mask",
        "filter",
        "parsed_space",
        "space_error",
    )

    def __init__(self, dictionary: dict[Any, Any]) -> None:
        self.width = lenient_int(dictionary.get("Width"), 0)
        self.height = lenient_int(dictionary.get("Height"), 0)
        declared_bits = lenient_int(dictionary.get("BitsPerComponent", 8), None)
        self.declared_bits = declared_bits
        self.bits = 8 if declared_bits is None else declared_bits
        self.color_space = dictionary.get("ColorSpace")
        self.decode = dictionary.get("Decode")
        self.mask = dictionary.get("Mask")
        self.filter = dictionary.get("Filter")
        self.parsed_space: ColorSpace | None = None
        self.space_error: Exception | None = None

    def checked_bits(self) -> int:
        bits = self.declared_bits
        if bits is None or bits <= 0:
            raise ValueError("invalid image bits-per-component")
        return bits

    def space(self) -> ColorSpace:
        parsed = self.parsed_space
        if parsed is not None:
            return parsed
        if self.space_error is not None:
            raise self.space_error
        try:
            parsed = self.parsed_space = parse_color_space(self.color_space)
        except Exception as error:
            self.space_error = error
            raise
        return parsed

    @property
    def has_color_key_mask(self) -> bool:
        return isinstance(self.mask, (list, tuple))


def quantize(values: numpy.ndarray[Any, Any], maximum: int = 255) -> numpy.ndarray:
    return numpy.rint(numpy.clip(values, 0, 1) * maximum).astype(
        numpy.uint8 if maximum == 255 else numpy.uint16
    )


def distinct_component_rows(
    values: numpy.ndarray[Any, Any],
) -> tuple[numpy.ndarray[Any, Any], numpy.ndarray[Any, Any]]:
    if values.shape[1] == 1:
        distinct, inverse = numpy.unique(values[:, 0], return_inverse=True)
        return distinct.reshape(-1, 1), inverse
    return numpy.unique(values, axis=0, return_inverse=True)


type TintFunction = Callable[..., tuple[float, ...]]


TINT_FUNCTION_CACHE_LIMIT = 64


TINT_FUNCTION_CACHE: BoundedDict[object, TintFunction] = BoundedDict(TINT_FUNCTION_CACHE_LIMIT)


TINT_FUNCTION_OBJECTS_LIMIT = 256


TINT_FUNCTION_OBJECTS: IdentityCache[TintFunction] = IdentityCache(TINT_FUNCTION_OBJECTS_LIMIT)


TINT_OUTPUT_CACHE_LIMIT = 4096


def plain_function_value(value: object) -> bool:
    kind = type(value)
    if kind is int or kind is float or kind is PdfName:
        return True
    return (kind is list or kind is tuple) and all(
        is_pdf_number(item)
        for item in value  # type: ignore[attr-defined]  # ty: ignore[not-iterable]
    )


def tint_function_key(tint_fn: object) -> object | None:
    if type(tint_fn) is not PdfStream:
        return None
    items: list[tuple[str, str]] = []
    for key, value in tint_fn.dictionary.items():
        if not plain_function_value(value):
            return None
        items.append((repr(key), repr(value)))
    try:
        data = tint_fn.data
    except Exception:  # noqa: BLE001
        return None
    return tuple(sorted(items)), bytes(data)


def tint_function(tint_fn: object) -> TintFunction:
    seen = TINT_FUNCTION_OBJECTS.get(tint_fn)
    if seen is not None:
        return seen
    return TINT_FUNCTION_OBJECTS.put(tint_fn, compiled_tint_function(tint_fn))


def compiled_tint_function(tint_fn: object) -> TintFunction:
    key = tint_function_key(tint_fn)
    if key is not None:
        cached = TINT_FUNCTION_CACHE.get(key)
        if cached is not None:
            return cached
    compiled = compile_pdf_function(tint_fn)
    outputs: BoundedDict[tuple[float, ...], tuple[float, ...]] = BoundedDict(
        TINT_OUTPUT_CACHE_LIMIT
    )

    def remembered(*inputs: float) -> tuple[float, ...]:
        if 0.0 in inputs and any(copysign(1.0, value) < 0.0 for value in inputs):
            return compiled(*inputs)
        output = outputs.get(inputs)
        if output is None:
            output = outputs.put(inputs, compiled(*inputs))
        return output

    batch = batch_evaluator(compiled)
    if batch is not None:
        with_batch(remembered, batch)
    if key is not None:
        TINT_FUNCTION_CACHE.put(key, remembered)
    return remembered


class ConversionContext:
    __slots__ = ("alpha", "depth", "matte", "rendering")

    def __init__(
        self,
        depth: int,
        matte: tuple[float, ...] | None,
        alpha: numpy.ndarray[Any, Any] | None,
        rendering: ColorRendering,
    ) -> None:
        self.depth = depth
        self.matte = matte
        self.alpha = alpha
        self.rendering = rendering

    def nested(self, values: numpy.ndarray, space: ColorSpace) -> numpy.ndarray:
        return convert_components(values, space, self.depth + 1, rendering=self.rendering)

    def nested_with_matte(self, values: numpy.ndarray, space: ColorSpace) -> numpy.ndarray:
        return convert_components(
            values,
            space,
            self.depth + 1,
            matte=self.matte,
            alpha=self.alpha,
            rendering=self.rendering,
        )


def process_components(values: numpy.ndarray, process: DeviceNProcess) -> numpy.ndarray:
    mapped = numpy.zeros((len(values), len(process.component_indices)), dtype=numpy.float64)
    for destination, source in enumerate(process.component_indices):
        if source is not None:
            mapped[:, destination] = values[:, source]
    return mapped


def convert_device_components(
    values: numpy.ndarray, space: ColorSpace, context: ConversionContext
) -> numpy.ndarray | None:
    return quantize(values)


def convert_cmyk_components(
    values: numpy.ndarray, space: ColorSpace, context: ConversionContext
) -> numpy.ndarray | None:
    return cmyk_components_to_srgb(values, rendering=context.rendering)


def convert_icc_components(
    values: numpy.ndarray, space: ColorSpace, context: ConversionContext
) -> numpy.ndarray | None:
    try:
        transform = parse_icc_transform(space.icc_profile) if space.icc_profile else None
        if transform is not None and transform.input_channels == values.shape[1]:
            return transform.apply_uint16(quantize(values, 65535), rendering=context.rendering)
    except IccProfileError, IccSampleError:
        pass
    if space.alternate is not None:
        return context.nested(values, space.alternate)
    return None


def convert_indexed_components(
    values: numpy.ndarray, space: ColorSpace, context: ConversionContext
) -> numpy.ndarray | None:
    if space.base is None or space.lookup is None:
        return None
    count = len(space.base.component_ranges)
    entries = numpy.frombuffer(space.lookup, dtype=numpy.uint8)
    if len(entries) < (space.hival + 1) * count:
        raise ValueError("invalid Indexed color lookup")
    table = entries[: (space.hival + 1) * count].reshape(-1, count)
    indices = numpy.floor(values[:, 0] + 0.5).astype(numpy.intp)
    base = decode_sample_values(table[indices], space.base.component_ranges, 255)
    return context.nested_with_matte(base, space.base)


def convert_tint_components(
    values: numpy.ndarray, space: ColorSpace, context: ConversionContext
) -> numpy.ndarray | None:
    try:
        if space.alternate is None:
            raise ValueError("missing tint alternate")
        function = tint_function(space.tint_fn)
        distinct, inverse = distinct_component_rows(values)
        batch = batch_evaluator(function)
        tinted = None
        if batch is not None:
            # The tints through the transform at once, as one at a time finds them: a
            # Separation's one tint each, a DeviceN's row of them. Where the batch fails,
            # one at a time finds the colours, or the error, itself.
            columns = distinct[:, 0] if distinct.shape[1] == 1 else distinct
            try:
                tinted = batch(numpy.ascontiguousarray(columns, dtype=numpy.float64))
            except TypeError, ValueError, ArithmeticError, IndexError:
                tinted = None
        if tinted is None:
            tinted = numpy.asarray(
                [function(*(float(component) for component in row)) for row in distinct],
                dtype=numpy.float64,
            )
        if tinted.shape != (len(distinct), len(space.alternate.component_ranges)):
            raise ValueError("invalid tint transform output count")
        if not numpy.isfinite(tinted).all():
            raise ValueError("nonfinite tint transform output")
        return context.nested(tinted, space.alternate)[inverse]
    except TypeError, ValueError, ArithmeticError:
        gray = quantize(1 - numpy.max(values, axis=1, keepdims=True))
        return numpy.repeat(gray, 3, axis=1)


def convert_devicen_components(
    values: numpy.ndarray, space: ColorSpace, context: ConversionContext
) -> numpy.ndarray | None:
    mixed = mix_nchannel(values, space, context.nested)
    if mixed is not None:
        return mixed
    return convert_tint_components(values, space, context)


def convert_cie_components(
    values: numpy.ndarray, space: ColorSpace, context: ConversionContext
) -> numpy.ndarray | None:
    kind = space.kind
    white = cs_param_floats(space.params, "WhitePoint", 3, list(D50_WHITE))
    if kind == "Lab":
        xyz = lab_components_to_xyz(values.astype(numpy.float32), (white[0], white[1], white[2]))
    elif kind == "CalGray":
        exponent = lenient_float(space.params.get("Gamma", 1), None)
        if exponent is None or exponent <= 0:
            raise ValueError("invalid CalGray Gamma")
        xyz = (values**exponent * numpy.asarray(white)).astype(numpy.float32)
    else:
        gamma = cs_param_floats(space.params, "Gamma", 3, [1, 1, 1])
        matrix = cs_param_floats(space.params, "Matrix", 9, [1, 0, 0, 0, 1, 0, 0, 0, 1])
        xyz = ((values ** numpy.asarray(gamma)) @ numpy.asarray(matrix).reshape(3, 3)).astype(
            numpy.float32
        )
    black = cs_param_floats(space.params, "BlackPoint", 3, [0, 0, 0])
    source = (white[0], white[1], white[2])
    if (
        kind != "Lab"
        and source != D50_WHITE
        and min(source) > 0
        and context.rendering.intent != "AbsoluteColorimetric"
    ):
        # A calibrated space's colours are seen under its own white, and the output's under
        # D50. A Lab colour is already relative to its white, so its white alone moves
        # (calibrated_xyz_to_srgb); a CalRGB or CalGray colour is a tristimulus value, and
        # moving it takes an adaptation of the cone responses, or its primaries change hue.
        adaptation = white_adaptation_to_d50(source)
        xyz = (xyz.astype(numpy.float64) @ adaptation.T).astype(numpy.float32)
        adapted = numpy.asarray(black, dtype=numpy.float64) @ adaptation.T
        black = [float(component) for component in adapted]
        source = D50_WHITE
    return calibrated_xyz_to_srgb(xyz, source, (black[0], black[1], black[2]), context.rendering)


type ColorConverter = Callable[[numpy.ndarray, ColorSpace, ConversionContext], numpy.ndarray | None]


COLOR_CONVERTERS: dict[str, ColorConverter] = {
    **dict.fromkeys(GRAY_RGB_KINDS, convert_device_components),
    "DeviceCMYK": convert_cmyk_components,
    "ICCBased": convert_icc_components,
    "Indexed": convert_indexed_components,
    "Separation": convert_tint_components,
    "DeviceN": convert_devicen_components,
    **dict.fromkeys(CIE_KINDS, convert_cie_components),
}


def convert_components(
    values: numpy.ndarray[Any, Any],
    space: ColorSpace,
    depth: int = 0,
    *,
    matte: tuple[float, ...] | None = None,
    alpha: numpy.ndarray[Any, Any] | None = None,
    rendering: ColorRendering = DEFAULT_COLOR_RENDERING,
) -> numpy.ndarray:
    if depth > 8 or not space.component_ranges:
        raise ValueError("invalid image color space")
    if values.ndim != 2 or values.shape[1] != len(space.component_ranges):
        raise ValueError("invalid color component count")
    if space.kind == "Indexed" and not numpy.isfinite(values).all():
        raise ValueError("invalid Indexed color component")
    if matte is not None and space.kind != "Indexed":
        if alpha is None:
            raise ValueError("missing image matte opacity")
        values = unblend_matte_components(values, alpha, matte)
    low, high = numpy.asarray(space.component_ranges, dtype=numpy.float64).T
    values = numpy.clip(values, low, high)
    process = nchannel_process(space)
    if process is not None:
        return convert_components(
            process_components(values, process), process.color_space, depth + 1, rendering=rendering
        )
    converter = COLOR_CONVERTERS.get(space.kind)
    converted = (
        converter(values, space, ConversionContext(depth, matte, alpha, rendering))
        if converter is not None
        else None
    )
    if converted is None:
        raise ValueError("unsupported image color space")
    return converted


def convert_distinct_codes(
    codes: numpy.ndarray[Any, Any],
    space: ColorSpace,
    pairs: tuple[tuple[float, float], ...],
    maximum: int,
    rendering: ColorRendering,
) -> numpy.ndarray:
    codes = numpy.ascontiguousarray(codes, dtype=numpy.uint16)
    present, largest = code_presence(codes)
    size = max(maximum, largest) + 1
    used = numpy.flatnonzero(present[:size])
    values = decode_sample_values(used.reshape(-1, 1), pairs, maximum)
    converted = convert_components(values, space, rendering=rendering)
    table = numpy.zeros((size, *converted.shape[1:]), dtype=converted.dtype)
    table[used] = converted
    if table.dtype != numpy.uint8 or table.ndim != 2:
        return numpy.take(table, codes, axis=0)
    return gather_uint8_rows(table, codes)


DISTINCT_SAMPLES_MINIMUM = 1 << 16


def convert_distinct_samples(
    integers: numpy.ndarray[Any, Any],
    space: ColorSpace,
    pairs: tuple[tuple[float, float], ...],
    maximum: int,
    rendering: ColorRendering,
) -> numpy.ndarray | None:
    found = distinct_uint16_rows(numpy.ascontiguousarray(integers), len(integers) // 4)
    if found is None:
        return None
    distinct, inverse = found
    values = decode_sample_values(distinct, pairs, maximum)
    converted = convert_components(values, space, rendering=rendering)
    if converted.dtype != numpy.uint8 or converted.ndim != 2:
        return numpy.take(converted, inverse, axis=0)
    return gather_uint8_rows(numpy.ascontiguousarray(converted), inverse)


def convert_integer_samples(
    samples: numpy.ndarray,
    dictionary: dict[Any, Any],
    *,
    bits_per_component: int = 16,
    matte: tuple[float, ...] | None = None,
    alpha: numpy.ndarray[Any, Any] | None = None,
    rendering: ColorRendering = DEFAULT_COLOR_RENDERING,
    space: ColorSpace | None = None,
) -> numpy.ndarray:
    if space is None:
        space = parse_color_space(dictionary.get("ColorSpace"))
    count = len(space.component_ranges)
    if count <= 0:
        raise ValueError("invalid image color space")
    maximum = (1 << bits_per_component) - 1
    integers = numpy.asarray(samples, dtype=numpy.uint16).reshape(-1, count)
    decode = dictionary.get("Decode")
    if decode is None:
        pairs = ((0.0, float(maximum)),) if space.kind == "Indexed" else space.component_ranges
    else:
        numbers = numpy.asarray(decode, dtype=numpy.float64)
        if numbers.shape != (count * 2,) or not numpy.isfinite(numbers).all():
            raise ValueError("invalid image Decode array")
        pairs = tuple((float(low), float(high)) for low, high in numbers.reshape(-1, 2))
    output = None
    if matte is None and count == 1 and len(integers) > maximum + 1:
        output = convert_distinct_codes(integers[:, 0], space, pairs, maximum, rendering)
    elif matte is None and 1 < count <= 4 and len(integers) > DISTINCT_SAMPLES_MINIMUM:
        output = convert_distinct_samples(integers, space, pairs, maximum, rendering)
    if output is None:
        values = decode_sample_values(integers, pairs, maximum)
        output = convert_components(values, space, matte=matte, alpha=alpha, rendering=rendering)
    mask = dictionary.get("Mask")
    if isinstance(mask, (list, tuple)) and dictionary.get("SMask") is None:
        output = numpy.column_stack((output, color_key_alpha(integers, tuple(mask), maximum)))
    return output


def convert_integer_image(
    data: bytes | memoryview,
    dictionary: dict[Any, Any],
    *,
    bits_per_component: int = 16,
    matte: tuple[float, ...] | None = None,
    alpha: numpy.ndarray[Any, Any] | None = None,
    rendering: ColorRendering = DEFAULT_COLOR_RENDERING,
    space: ColorSpace | None = None,
) -> numpy.ndarray:
    if space is None:
        space = parse_color_space(dictionary.get("ColorSpace"))
    samples = unpack_image_samples(
        data,
        bits_per_component,
        int(dictionary["Width"]),
        int(dictionary["Height"]),
        len(space.component_ranges),
    )
    return convert_integer_samples(
        samples,
        dictionary,
        bits_per_component=bits_per_component,
        matte=matte,
        alpha=alpha,
        rendering=rendering,
        space=space,
    )


type ColorSamples = numpy.ndarray[Any, numpy.dtype[numpy.float32]]


SRGB_MATRIX = (
    (3.2404542, -1.5371385, -0.4985314),
    (-0.9692660, 1.8760108, 0.0415560),
    (0.0556434, -0.2040259, 1.0572252),
)


# The white of the space d50_xyz_to_srgb converts from, and of a CIE-based space that
# names none.
D50_WHITE = (0.9642, 1.0, 0.8249)

D50_TO_D65_MATRIX = (
    (0.955473, -0.023098, 0.063259),
    (-0.028369, 1.009995, 0.021300),
    (0.012314, -0.020507, 1.330365),
)


# The cone response matrix of the linear Bradford adaptation, which ICC profiles use to bring
# a white other than D50 to the profile connection space (ICC.1:2010, annex E).
BRADFORD_MATRIX = ((0.8951, 0.2664, -0.1614), (-0.7502, 1.7135, 0.0367), (0.0389, -0.0685, 1.0296))


@lru_cache(maxsize=64)
def white_adaptation_to_d50(white: tuple[float, float, float]) -> numpy.ndarray[Any, Any]:
    """The matrix taking XYZ seen under white to XYZ seen under D50: each cone response by
    the ratio of the two whites' responses. It takes white itself to D50, and so every grey
    of the space to a grey."""
    cones = numpy.asarray(BRADFORD_MATRIX, dtype=numpy.float64)
    source = cones @ numpy.asarray(white, dtype=numpy.float64)
    destination = cones @ numpy.asarray(D50_WHITE, dtype=numpy.float64)
    if not numpy.isfinite(source).all() or numpy.any(source <= 0):
        # A white no cone responds to has no adaptation: each of X, Y and Z by its ratio.
        return numpy.diag(numpy.asarray(D50_WHITE, dtype=numpy.float64) / numpy.asarray(white))
    return numpy.linalg.inv(cones) @ numpy.diag(destination / source) @ cones


@cache
def d50_xyz_to_srgb_matrix() -> ColorSamples:
    """XYZ under D50 to linear sRGB: the D50-to-D65 adaptation, then the sRGB matrix, each
    in float32."""
    srgb = numpy.asarray(SRGB_MATRIX, dtype=numpy.float32)
    adaptation = numpy.asarray(D50_TO_D65_MATRIX, dtype=numpy.float32)
    return (srgb @ adaptation).astype(numpy.float32)


def linear_to_srgb(values: ColorSamples) -> ColorSamples:
    clipped = numpy.clip(values, 0.0, None)
    return numpy.where(
        clipped <= 0.0031308, 12.92 * clipped, 1.055 * numpy.power(clipped, 1.0 / 2.4) - 0.055
    ).astype(numpy.float32, copy=False)


def d50_xyz_to_srgb(values: ColorSamples) -> ColorSamples:
    return linear_to_srgb(values @ d50_xyz_to_srgb_matrix().T)


@lru_cache(maxsize=64)
def lab_profile(white: tuple[float, float, float]) -> bytes:
    total = sum(white)
    return bytes(
        imagecodecs.cms_profile("lab4", whitepoint=(white[0] / total, white[1] / total, white[1]))
    )


def calibrated_xyz_to_srgb(
    xyz: numpy.ndarray[Any, Any],
    white: tuple[float, float, float],
    black: tuple[float, float, float],
    rendering: ColorRendering,
) -> numpy.ndarray[Any, Any]:
    if rendering == DEFAULT_COLOR_RENDERING:
        values = xyz.astype(numpy.float32)
        if white != D50_WHITE and min(white) > 0:
            # RelativeColorimetric, the default intent, takes the space's diffuse white to
            # the output's (8.6.5.8): each of X, Y and Z by the ratio of the two whites, as
            # the other intents below do through a Lab profile of the space's white.
            ratio = numpy.asarray(D50_WHITE, dtype=numpy.float64) / numpy.asarray(white)
            values = (values * ratio).astype(numpy.float32)
        return quantize(d50_xyz_to_srgb(values))
    values = xyz
    if use_black_point_compensation(rendering, default=True) and any(black):
        values = compensate_black_point_xyz(values, white, black, (0.0, 0.0, 0.0))
    lab = xyz_to_lab_components(values, white)
    intent, flags = cms_options(rendering)
    try:
        converted = imagecodecs.cms_transform(
            numpy.ascontiguousarray(lab).reshape(-1, 1, 3),
            lab_profile(white),
            srgb_profile(),
            colorspace="lab",
            outcolorspace="rgb",
            outdtype=numpy.uint8,
            intent=intent,
            flags=flags,
        )
    except imagecodecs.CmsError as exc:
        raise IccProfileError("invalid calibrated output profile") from exc
    return numpy.asarray(converted, dtype=numpy.uint8).reshape(-1, 3)


def mix_nchannel(
    values: numpy.ndarray,
    space: ColorSpace,
    convert: Callable[[numpy.ndarray, ColorSpace], numpy.ndarray],
) -> numpy.ndarray | None:
    attributes = nchannel_attributes(space)
    if attributes is None:
        return None
    raw_attributes = space.params.get("Attributes")
    if isinstance(raw_attributes, Mapping) and raw_attributes.get("MixingHints"):
        return None
    process = attributes.process
    process_indices = (
        {index for index in process.component_indices if index is not None}
        if process is not None
        else set()
    )
    spots = tuple(
        (index, attributes.colorants[name])
        for index, name in enumerate(space.colorants)
        if index not in process_indices
    )
    if not spots:
        return None
    try:
        zero = numpy.zeros((1, 1), dtype=numpy.float64)
        for _, spot in spots:
            if not numpy.all(rgb_appearance(convert(zero, spot)) == 1):
                return None
        mixed = numpy.ones((len(values), 3), dtype=numpy.float64)
        if process is not None:
            mixed = rgb_appearance(
                convert(process_components(values, process), process.color_space)
            )
        for source, spot in spots:
            mixed *= rgb_appearance(convert(values[:, source : source + 1], spot))
        return quantize(mixed)
    except TypeError, ValueError, ArithmeticError, FilterError, PdfParseError, PdfUnsupportedError:
        return None


def rgb_appearance(converted: numpy.ndarray) -> numpy.ndarray:
    if converted.ndim != 2 or converted.shape[1] not in {1, 3}:
        raise ValueError("invalid NChannel component appearance")
    rgb = converted.astype(numpy.float64) / 255
    return numpy.repeat(rgb, 3, axis=1) if rgb.shape[1] == 1 else rgb
