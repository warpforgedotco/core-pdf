# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from itertools import batched
from typing import Any

lazy import numpy

from core_pdf.impl.base.arrays import readonly
from core_pdf.impl.base.diagnostics import MALFORMED, report, report_error, reported
from core_pdf.impl.base.values import recover_pdf_name
from core_pdf.impl.graphics.color import convert_cmyk, convert_image_data
from core_pdf.impl.graphics.color_spec import ColorSpace, parse_color_space, raw_color_space_paints
from core_pdf.impl.graphics.decode_compat import normalize_stream_decode_spec
from core_pdf.impl.graphics.filter_registry import FilterDecoder, NativeImageCodec
from core_pdf.impl.graphics.image_samples import (
    ImageHeader,
    convert_integer_image,
    convert_integer_samples,
)
from core_pdf.impl.graphics.overprint import process_indices
from core_pdf.impl.graphics.stream_decoding import (
    TOLERANT_FILTER_BY_NAME,
    check_image_samples,
    decode_one_filter,
    decode_stream_data,
)
from core_pdf.impl.spec.citations import cites
from core_pdf.impl.spec.s_07_filters.decode_spec import StreamDecodeSpec
from core_pdf.impl.spec.s_07_filters.errors import FilterError
from core_pdf.impl.spec.s_07_syntax.stream import PdfStream
from core_pdf.impl.spec.s_08_graphics.color_kernels import (
    decode_sample_values,
    unpack_image_samples,
    unpack_subbyte_image_samples,
)
from core_pdf.impl.spec.s_08_graphics.color_rendering import DEFAULT_COLOR_RENDERING, ColorRendering
from core_pdf.impl.spec.s_08_graphics.image_spec import (
    ImageSource,
    SoftMask,
    image_color_rendering,
    image_decode_array_applies,
    image_smask_in_data,
)
from core_pdf.impl.spec.standards import SemanticContext
lazy from core_pdf.impl.graphics.device_profiles import cmyk_bytes_to_srgb, convert_cmyk_bytes
lazy from core_pdf_cythonized._sample_blit import interleave_soft_mask


def image_has_color_key_mask(dictionary: dict[Any, Any]) -> bool:
    return isinstance(dictionary.get("Mask"), (list, tuple))


def image_encodes_opacity(dictionary: dict[Any, Any]) -> bool:
    try:
        return image_smask_in_data(dictionary) != 0
    except ValueError:
        return False


def image_color_key_mask_is_shape(dictionary: dict[Any, Any]) -> bool:
    return image_has_color_key_mask(dictionary) and not image_encodes_opacity(dictionary)


def image_overrides_graphics_soft_mask(source: ImageSource) -> bool:
    return (
        source.soft_mask is not None
        or isinstance(source.dictionary.get("Mask"), PdfStream)
        or image_has_color_key_mask(source.dictionary)
        or image_encodes_opacity(source.dictionary)
    )


def decode_array_applies(dictionary: dict[Any, Any], context: SemanticContext | None) -> bool:
    known = context if context and context.version and context.version.recognized else None
    return image_decode_array_applies(dictionary, context=known)


def image_color_space_paints(dictionary: dict[Any, Any]) -> bool:
    if dictionary.get("ImageMask") is True:
        return True
    return raw_color_space_paints(dictionary.get("ColorSpace"))


def samples_equal(left: object, right: object) -> bool:
    if isinstance(left, numpy.ndarray) or isinstance(right, numpy.ndarray):
        return (
            isinstance(left, numpy.ndarray)
            and isinstance(right, numpy.ndarray)
            and left.dtype == right.dtype
            and left.shape == right.shape
            and bool(numpy.array_equal(left, right))
        )
    return bool(left == right)


@dataclass(frozen=True, slots=True)
class DecodedRaster:
    data: bytes | memoryview | numpy.ndarray[Any, Any]
    width: int
    height: int
    channels: int

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if other.__class__ is not self.__class__:
            return NotImplemented
        return (
            self.width == other.width
            and self.height == other.height
            and self.channels == other.channels
            and samples_equal(self.data, other.data)
        )

    def __hash__(self) -> int:
        return hash((self.width, self.height, self.channels))


@dataclass(frozen=True, slots=True)
class ImageRaster:
    array: numpy.ndarray[Any, Any]
    color_model: str

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if other.__class__ is not self.__class__:
            return NotImplemented
        return self.color_model == other.color_model and samples_equal(self.array, other.array)

    def __hash__(self) -> int:
        return hash((self.array.shape, self.array.dtype.str, self.color_model))

    def __post_init__(self) -> None:
        array = numpy.asarray(self.array, dtype=numpy.uint8)
        if array.ndim == 2:
            array = array[:, :, None]
        if array.ndim != 3 or array.shape[2] not in {1, 2, 3, 4}:
            raise ValueError("image raster must have one, two, three, or four channels")
        if self.color_model not in {"gray", "rgb"}:
            raise ValueError("unsupported image raster color model")
        expected_channels = 1 if self.color_model == "gray" else 3
        if array.shape[2] not in {expected_channels, expected_channels + 1}:
            raise ValueError("image raster channel layout does not match its color model")
        object.__setattr__(self, "array", readonly(numpy.ascontiguousarray(array)))

    @property
    def width(self) -> int:
        return int(self.array.shape[1])

    @property
    def height(self) -> int:
        return int(self.array.shape[0])

    @property
    def channels(self) -> int:
        return int(self.array.shape[2])

    @property
    def has_alpha(self) -> bool:
        return self.channels in {2, 4}

    @property
    def stride(self) -> int:
        return int(self.array.strides[0])


@dataclass(frozen=True, slots=True)
class PreparedImage:
    raster: ImageRaster
    soft_mask: ImageRaster | None = None
    is_stencil: bool = False

    def __post_init__(self) -> None:
        soft_mask = self.soft_mask
        if soft_mask is not None and (soft_mask.color_model != "gray" or soft_mask.has_alpha):
            raise ValueError("prepared image soft mask must be grayscale without alpha")


def decode_mask(source: ImageSource) -> DecodedRaster | None:
    header = ImageHeader(source.dictionary)
    width = header.width
    height = header.height
    if width <= 0 or height <= 0:
        return None
    try:
        decoded = decode_stream_data(source.raw, source.dictionary)
    except FilterError as error:
        report_error("image", error)
        return None
    try:
        whole = whole_image_data(decoded, ((width + 7) // 8) * height, "mask")
    except FilterError as error:
        report_error("image", error)
        return None
    if whole is None:
        return None
    bits = unpack_subbyte_image_samples(whole, 1, width, height, 1).reshape(height, width)
    alpha = (1 - bits) * 255
    decode = header.decode
    if isinstance(decode, (list, tuple)) and len(decode) >= 2:
        try:
            if float(decode[0]) > float(decode[1]):
                alpha = 255 - alpha
        except TypeError, ValueError:
            pass
    array = numpy.zeros((height, width, 2), dtype=numpy.uint8)
    array[:, :, 1] = alpha
    return DecodedRaster(array, width, height, 2)


def whole_image_data(
    decoded: bytes | memoryview, needed: int, name: str
) -> bytes | memoryview | None:
    """decoded, the data of an image of needed bytes, with the samples it ends before as
    zeros, which is how other readers draw an image cut short, and a diagnostic. None when
    there is no data at all; FilterLimitError when the image is larger than is decoded."""
    if len(decoded) >= needed:
        return decoded
    if not decoded:
        return None
    check_image_samples(needed, name)
    report(MALFORMED, "image", "an image's data ends before its last sample")
    return bytes(decoded) + bytes(needed - len(decoded))


def decode_soft_mask(source: ImageSource, soft_mask: SoftMask) -> ImageRaster | None:
    mask_dictionary = dict(soft_mask.dictionary)
    mask_dictionary.setdefault("ColorSpace", "DeviceGray")
    mask_dictionary.setdefault("BitsPerComponent", 8)
    prepared = prepare_image(
        ImageSource(soft_mask.raw, mask_dictionary, semantic_context=source.semantic_context)
    )
    if prepared is None:
        return None
    mask = prepared.raster
    if mask.color_model == "gray" and not mask.has_alpha:
        return mask
    return ImageRaster(mask.array[:, :, :1], "gray")


@cites(
    "ISO 32000-2",
    "8.9.6.3",
    introduced="1.3",
    rule="an image's Mask stream is an image mask whose painted samples are the image's own",
)
def decode_explicit_mask(source: ImageSource, mask: PdfStream) -> ImageRaster | None:
    """The opacity an image's Mask stream gives it, at the mask's own size, which need not
    be the image's: 255 where the mask paints, by its own Decode, and the image shows, and 0
    where it masks the image out. None, and a diagnostic, when the mask cannot be read."""
    before = reported()
    try:
        if mask.dictionary.get("ImageMask") is not True:
            # Not the image mask it has to be: read as the image it is, whose light samples
            # show the image, as MuPDF reads it.
            report(MALFORMED, "image", "an image's Mask stream is not an image mask")
            return decode_soft_mask(source, SoftMask(mask.raw_data, mask.dictionary))
        decoded = decode_mask(
            ImageSource(mask.raw_data, mask.dictionary, semantic_context=source.semantic_context)
        )
    except (TypeError, ValueError, OverflowError) as error:
        report_error("image", error)
        return None
    if decoded is None or not isinstance(decoded.data, numpy.ndarray):
        report_error("image", ValueError("an image's Mask stream could not be read"), before)
        return None
    return ImageRaster(decoded.data[:, :, 1], "gray")


def decode_matte(
    source: ImageSource, soft_mask: SoftMask, source_header: ImageHeader
) -> tuple[tuple[float, ...], numpy.ndarray[Any, Any]]:
    dictionary = soft_mask.dictionary
    header = ImageHeader(dictionary)
    width = header.width
    height = header.height
    if (width, height) != (source_header.width, source_header.height):
        raise ValueError("image matte requires matching soft mask dimensions")
    decoded = decode_image_samples(soft_mask.raw, dictionary, size=(width, height), header=header)
    decode = dictionary.get("Decode", (0, 1))
    if isinstance(decoded, DecodedImage):
        if decoded.channels != 1:
            raise ValueError("invalid image soft mask channels")
        integers = decoded.array.reshape(-1)
        maximum = 65535 if integers.dtype == numpy.uint16 else 255
        if decoded.source == "jpx" and not decode_array_applies(
            dictionary, source.semantic_context
        ):
            decode = (0, 1)
    elif decoded is not None:
        bits = header.bits
        integers = unpack_image_samples(decoded, bits, width, height, 1)
        maximum = (1 << bits) - 1
    else:
        raise ValueError("invalid image soft mask samples")
    if len(decode) != 2:
        raise ValueError("invalid image soft mask Decode")
    pairs = ((float(decode[0]), float(decode[1])),)
    alpha = numpy.clip(decode_sample_values(integers, pairs, maximum).reshape(-1), 0, 1)
    matte = tuple(float(value) for value in dictionary["Matte"])
    return matte, alpha


def apply_soft_mask(raster: ImageRaster, mask: ImageRaster) -> ImageRaster:
    mask_array = mask.array[:, :, 0]
    y = numpy.minimum(mask.height - 1, (numpy.arange(raster.height) * mask.height) // raster.height)
    x = numpy.minimum(mask.width - 1, (numpy.arange(raster.width) * mask.width) // raster.width)
    channels = raster.channels - int(raster.has_alpha)
    array = interleave_soft_mask(
        raster.array,
        channels,
        mask_array,
        numpy.ascontiguousarray(y, dtype=numpy.intp),
        numpy.ascontiguousarray(x, dtype=numpy.intp),
    )
    return ImageRaster(array, raster.color_model)


def canonical_image_array(
    samples: DecodedImage,
    dictionary: dict[Any, Any],
    *,
    matte: tuple[float, ...] | None = None,
    alpha: numpy.ndarray[Any, Any] | None = None,
    semantic_context: SemanticContext | None = None,
    rendering: ColorRendering = DEFAULT_COLOR_RENDERING,
    header: ImageHeader | None = None,
) -> tuple[numpy.ndarray[Any, Any], int] | None:
    explicit_jpx_decode = (
        samples.source == "jpx"
        and dictionary.get("Decode") is not None
        and decode_array_applies(dictionary, semantic_context)
    )
    encoded_alpha = None
    sample_array = samples.array
    high_depth_dictionary = dict(dictionary)
    space: ColorSpace | None = None
    if samples.source == "jpx":
        try:
            selector = image_smask_in_data(dictionary)
        except ValueError:
            selector = 0
        active_alpha = selector in {1, 2}
        ordinary_channels = samples.channels - int(active_alpha)
        inferred_space = {1: "DeviceGray", 3: "DeviceRGB", 4: "DeviceCMYK"}.get(ordinary_channels)
        high_depth_dictionary.setdefault("ColorSpace", inferred_space)
        try:
            space = parse_color_space(high_depth_dictionary.get("ColorSpace"))
        except ValueError:
            return None
        count = len(space.component_ranges)
        if samples.channels == count + 1:
            words = samples.array.reshape(-1, samples.channels)
            sample_array = words[:, :count]
            if active_alpha:
                maximum = 65535 if samples.array.dtype == numpy.uint16 else 255
                encoded_alpha = words[:, count].astype(numpy.float64) / maximum
                high_depth_dictionary.pop("Mask", None)
                if selector == 2:
                    matte_space = space.base if space.kind == "Indexed" else space
                    if matte_space is None:
                        return None
                    matte = (0.0,) * len(matte_space.component_ranges)
                    alpha = encoded_alpha
        elif samples.channels != count or active_alpha:
            return None
    if (
        samples.array.dtype == numpy.uint16
        or explicit_jpx_decode
        or sample_array is not samples.array
        or rendering != DEFAULT_COLOR_RENDERING
        or image_has_color_key_mask(high_depth_dictionary)
        or matte is not None
    ):
        if samples.source == "jpx" and not explicit_jpx_decode:
            high_depth_dictionary.pop("Decode", None)
        high_depth_dictionary.setdefault(
            "ColorSpace", "DeviceGray" if samples.channels == 1 else "DeviceRGB"
        )
        try:
            converted_words = convert_integer_samples(
                sample_array,
                high_depth_dictionary,
                bits_per_component=16 if samples.array.dtype == numpy.uint16 else 8,
                matte=matte,
                alpha=alpha,
                rendering=rendering,
                space=space,
            )
        except TypeError, ValueError:
            return None
        if converted_words.shape[0] != samples.width * samples.height:
            return None
        if encoded_alpha is not None:
            converted_words = numpy.column_stack(
                (converted_words, numpy.rint(encoded_alpha * 255).astype(numpy.uint8))
            )
        return converted_words.reshape(-1), int(converted_words.shape[1])
    array = numpy.asarray(samples.array, dtype=numpy.uint8)
    if array.ndim == 2:
        channels = 1
    elif array.ndim == 3:
        channels = int(array.shape[-1])
    else:
        return None
    if channels == 4:
        converted = convert_image_data(array.reshape(-1), dictionary, header=header)
        expected_rgb = int(array.shape[0]) * int(array.shape[1]) * 3
        if converted is not None and len(converted) == expected_rgb:
            array = numpy.asarray(converted, dtype=numpy.uint8).reshape(
                int(array.shape[0]), int(array.shape[1]), 3
            )
        else:
            array = array[..., :3]
        channels = 3
    if channels not in {1, 3}:
        return None
    array = numpy.ascontiguousarray(array)
    return array.reshape(-1), channels


class FilterChainOutput:
    __slots__ = ("raw", "spec", "output")

    def __init__(self, raw: bytes | memoryview, spec: StreamDecodeSpec) -> None:
        self.raw = raw
        self.spec = spec
        self.output: bytes | None = None

    def decoded(self) -> bytes:
        output = self.output
        if output is None:
            output = self.output = decode_stream_data(self.raw, self.spec)
        return output


def decode_image_samples(
    raw: bytes | memoryview,
    dictionary: dict[Any, Any],
    *,
    size: tuple[int, int] | None = None,
    header: ImageHeader | None = None,
) -> bytes | memoryview | DecodedImage | None:
    if header is None:
        header = ImageHeader(dictionary)
    if size is None:
        width = header.width
        height = header.height
    else:
        width, height = size
    if width <= 0 or height <= 0:
        return None
    chain = FilterChainOutput(raw, normalize_stream_decode_spec(dictionary))
    native = decode_stream_image_data(raw, dictionary, chain)
    if native is not None and native.width == width and native.height == height:
        return native
    bits_per_component = header.bits
    expected_gray = width * height
    expected_rgb = expected_gray * 3
    expected_source = 0
    with suppress(ValueError):
        expected_source = expected_gray * len(header.space().component_ranges)
    if bits_per_component == 16:
        try:
            return whole_image_data(chain.decoded(), expected_source * 2, "16-bit")
        except Exception as error:
            report_error("image", error)
            return None
    if header.filter is None and (
        len(raw) in {expected_gray, expected_rgb}
        or (bits_per_component == 8 and len(raw) == expected_source)
    ):
        return raw
    try:
        decoded = chain.decoded()
    except Exception as error:
        report_error("image", error)
        return None
    if len(decoded) in {expected_gray, expected_rgb, expected_source}:
        return decoded
    if bits_per_component == 8 and 0 < expected_source < len(decoded):
        # Data past the last sample is not part of the image, as for the smaller depths
        # below: a trailing end-of-line counted in Length is no reason not to draw it.
        return decoded[:expected_source]
    if bits_per_component in {1, 2, 4}:
        row_bytes = ((expected_source // height or width) * bits_per_component + 7) // 8
        if len(decoded) >= row_bytes * height:
            return decoded
    if bits_per_component in {1, 2, 4, 8} and expected_source:
        # Data that ends early: the rows and samples that are there are drawn.
        row_bytes = (expected_source // height * bits_per_component + 7) // 8
        try:
            return whole_image_data(decoded, row_bytes * height, f"{bits_per_component}-bit")
        except FilterError as error:
            report_error("image", error)
    return None


def decode_pdf_image(
    raw: bytes | memoryview,
    dictionary: dict[Any, Any],
    *,
    matte: tuple[float, ...] | None = None,
    alpha: numpy.ndarray[Any, Any] | None = None,
    semantic_context: SemanticContext | None = None,
    rendering: ColorRendering = DEFAULT_COLOR_RENDERING,
    header: ImageHeader | None = None,
) -> DecodedRaster | None:
    if not image_color_space_paints(dictionary):
        return None
    with suppress(ValueError):
        rendering = image_color_rendering(dictionary, rendering)
    if header is None:
        header = ImageHeader(dictionary)
    width = header.width
    height = header.height
    if width <= 0 or height <= 0:
        return None
    samples = decode_image_samples(raw, dictionary, size=(width, height), header=header)
    if samples is None:
        return None
    if isinstance(samples, DecodedImage):
        canonical = canonical_image_array(
            samples,
            dictionary,
            matte=matte,
            alpha=alpha,
            semantic_context=semantic_context,
            rendering=rendering,
            header=header,
        )
        if canonical is None:
            return None
        array, channels = canonical
        return DecodedRaster(array, width, height, channels)
    bits_per_component = header.bits
    if bits_per_component == 16 or header.has_color_key_mask or matte is not None:
        try:
            converted_words = convert_integer_image(
                samples,
                dictionary,
                bits_per_component=bits_per_component,
                matte=matte,
                alpha=alpha,
                rendering=rendering,
                space=header.space(),
            )
        except TypeError, ValueError:
            return None
        return DecodedRaster(converted_words.reshape(-1), width, height, converted_words.shape[1])
    try:
        converted = convert_image_data(samples, dictionary, rendering=rendering, header=header)
    except ValueError:
        pixels = width * height
        if len(samples) in {pixels, pixels * 3}:
            converted = samples
        elif len(samples) == pixels * 4:
            converted = convert_cmyk(samples)
        else:
            return None
    if converted is None:
        return None
    if isinstance(converted, bytearray):
        converted = bytes(converted)
    pixels = width * height
    channels = len(converted) // pixels
    if channels not in {1, 2, 3, 4} or len(converted) != pixels * channels:
        return None
    return DecodedRaster(converted, width, height, channels)


def prepare_image(source: ImageSource) -> PreparedImage | None:
    if not image_color_space_paints(source.dictionary):
        return None
    is_stencil = source.dictionary.get("ImageMask") is True
    dictionary = source.dictionary
    try:
        rendering = image_color_rendering(dictionary, source.color_rendering)
    except ValueError:
        rendering = source.color_rendering
    matte = None
    alpha = None
    soft_mask_source = source.soft_mask
    if soft_mask_source is not None:
        dictionary = dict(dictionary)
        dictionary.pop("Mask", None)
    header = ImageHeader(dictionary)
    if soft_mask_source is not None and soft_mask_source.dictionary.get("Matte") is not None:
        # The image's samples were blended with the Matte, at whatever depth they are
        # stored, and are drawn with it undone (ISO 32000-2 11.6.5.3). A Matte that
        # cannot be undone, as with a mask of another size, is left in the samples.
        try:
            matte, alpha = decode_matte(source, soft_mask_source, header)
        except (TypeError, ValueError) as error:
            report_error("image", error)
            matte = alpha = None
    decoded = (
        decode_mask(source)
        if is_stencil
        else decode_pdf_image(
            source.raw,
            dictionary,
            matte=matte,
            alpha=alpha,
            semantic_context=source.semantic_context,
            rendering=rendering,
            header=header,
        )
    )
    if decoded is None and matte is not None:
        # A Matte of another number of components than the image's colours, most often.
        decoded = decode_pdf_image(
            source.raw,
            dictionary,
            semantic_context=source.semantic_context,
            rendering=rendering,
            header=header,
        )
        if decoded is not None:
            report_error("image", ValueError("an image's Matte could not be undone"))
    if decoded is None:
        return None
    array: numpy.ndarray[Any, Any]
    if isinstance(decoded.data, numpy.ndarray):
        decoded_array = numpy.asarray(decoded.data)
        array = decoded_array.reshape(decoded.height, decoded.width, decoded.channels)
    else:
        flat_array = numpy.frombuffer(decoded.data, dtype=numpy.uint8)
        array = flat_array.reshape(decoded.height, decoded.width, decoded.channels)
    color_model = "gray" if decoded.channels in {1, 2} else "rgb"
    raster = ImageRaster(array, color_model)
    if is_stencil:
        return PreparedImage(raster, is_stencil=True)
    if soft_mask_source is None:
        explicit = dictionary.get("Mask")
        stencil = decode_explicit_mask(source, explicit) if type(explicit) is PdfStream else None
        if stencil is None:
            return PreparedImage(raster)
        # Drawn as a soft mask of two values is: at its own size, over the same square.
        return PreparedImage(apply_soft_mask(raster, stencil), soft_mask=stencil)
    soft_mask = decode_soft_mask(source, soft_mask_source)
    if soft_mask is None:
        return PreparedImage(raster)
    return PreparedImage(apply_soft_mask(raster, soft_mask), soft_mask=soft_mask)


# The most pixels of an image whose conversion prepare_cmyk_images shares with others:
# littlecms takes about as long to build a transform as to convert this many.
SMALL_IMAGE_PIXELS = 4096


def small_cmyk_image(source: ImageSource) -> bool:
    """Whether prepare_cmyk_images may prepare source: an 8-bit DeviceCMYK image of at most
    SMALL_IMAGE_PIXELS pixels that nothing but its samples decides the colours of."""
    dictionary = source.dictionary
    width, height = dictionary.get("Width"), dictionary.get("Height")
    return (
        type(width) is int
        and type(height) is int
        and 0 < width * height <= SMALL_IMAGE_PIXELS
        and width > 0
        and dictionary.get("BitsPerComponent") == 8
        and source.soft_mask is None
        and dictionary.get("Mask") is None
        and dictionary.get("ImageMask") is not True
        and recover_pdf_name(dictionary.get("ColorSpace")) == "DeviceCMYK"
        and image_decode_is_identity(dictionary)
    )


def prepare_cmyk_images(sources: Sequence[ImageSource]) -> list[tuple[ImageSource, PreparedImage]]:
    """prepare_image of each of sources, all of them small_cmyk_image, their samples converted
    to sRGB in one transform for each rendering; those whose samples cannot be had as CMYK
    bytes are left out, for prepare_image to prepare or fail at."""
    decoded: dict[ColorRendering, list[tuple[ImageSource, numpy.ndarray[Any, Any]]]] = {}
    for source in sources:
        dictionary = source.dictionary
        height, width = dictionary["Height"], dictionary["Width"]
        try:
            samples = decode_image_samples(source.raw, dictionary, size=(width, height))
            rendering = image_color_rendering(dictionary, source.color_rendering)
        except Exception:  # noqa: BLE001 - prepare_image finds what it makes of the image
            continue
        if isinstance(samples, DecodedImage):
            # canonical_image_array converts these otherwise: a JPEG 2000 image, whose
            # channels may hold its opacity, 16-bit samples, and any other rendering.
            if (
                samples.source == "jpx"
                or samples.array.dtype != numpy.uint8
                or rendering != DEFAULT_COLOR_RENDERING
            ):
                continue
            native = samples.array
        elif samples is None:
            continue
        else:
            native = numpy.frombuffer(samples, dtype=numpy.uint8)
        if native.size == width * height * 4:
            decoded.setdefault(rendering, []).append((source, native.reshape(height, width, 4)))
    prepared: list[tuple[ImageSource, PreparedImage]] = []
    for rendering, images in decoded.items():
        joined = numpy.concatenate([native.reshape(-1) for _, native in images])
        distinct, inverse = numpy.unique(joined.view(numpy.uint32), return_inverse=True)
        rows = distinct.view(numpy.uint8).reshape(-1, 4)
        colors = cmyk_bytes_to_srgb(rows, rendering=rendering)[inverse]
        start = 0
        for source, native in images:
            height, width = native.shape[:2]
            end = start + width * height
            raster = ImageRaster(colors[start:end].reshape(height, width, 3), "rgb")
            prepared.append((source, PreparedImage(raster)))
            start = end
    return prepared


def decode_cmyk_samples(
    source: ImageSource, profile: bytes | None = None
) -> numpy.ndarray[Any, Any] | None:
    """An 8-bit CMYK image's samples, (height, width, 4), as the CMYK of a CMYK blending
    space whose profile is profile (None: the built-in DeviceCMYK one) takes them in, not
    converted to sRGB: a DeviceCMYK image's as they are, and an ICCBased CMYK image's
    converted from its profile to the space's unless the two are the same (ISO 32000-2
    11.7.2). None for any other image, and for one whose samples a Decode array, a colour
    key mask or a matte would change."""
    dictionary = source.dictionary
    if dictionary.get("ImageMask") is True or dictionary.get("Mask") is not None:
        return None
    if source.soft_mask is not None and source.soft_mask.dictionary.get("Matte") is not None:
        return None
    header = ImageHeader(dictionary)
    try:
        space = header.space()
    except ValueError:
        return None
    if space.kind not in {"DeviceCMYK", "ICCBased"} or len(space.component_ranges) != 4:
        return None
    if header.bits != 8 or not image_decode_is_identity(dictionary):
        return None
    width, height = header.width, header.height
    if width <= 0 or height <= 0:
        return None
    samples = decode_image_samples(source.raw, dictionary, size=(width, height), header=header)
    if isinstance(samples, DecodedImage):
        if samples.array.dtype != numpy.uint8 or samples.array.size != width * height * 4:
            return None
        native = samples.array.reshape(height, width, 4)
    elif samples is None or len(samples) != width * height * 4:
        return None
    else:
        native = numpy.frombuffer(samples, dtype=numpy.uint8).reshape(height, width, 4)
    if space.kind != "ICCBased" or space.icc_profile is None:
        return native
    try:
        rendering = image_color_rendering(dictionary, source.color_rendering)
    except ValueError:
        rendering = source.color_rendering
    return convert_cmyk_bytes(native, space.icc_profile, profile, rendering=rendering).reshape(
        height, width, 4
    )


def decode_process_samples(source: ImageSource) -> numpy.ndarray[Any, Any] | None:
    """The CMYK bytes, (height, width, 4), an image in a Separation or DeviceN space naming
    process colorants alone (or an Indexed space over one) paints directly: each sample's
    tints after its Decode array, before the tint transform, in the components its colorants
    name, and 0 in the others (ISO 32000-2 8.6.6.4, 8.9.5.2). None for any other image, and
    for one whose samples a matte would change."""
    dictionary = source.dictionary
    if dictionary.get("ImageMask") is True:
        return None
    if source.soft_mask is not None and source.soft_mask.dictionary.get("Matte") is not None:
        return None
    header = ImageHeader(dictionary)
    try:
        space = header.space()
    except ValueError:
        return None
    base = space.base if space.kind == "Indexed" else space
    indices = process_indices(base)
    if base is None or indices is None:
        return None
    width, height, bits = header.width, header.height, header.bits
    count = len(space.component_ranges)
    if width <= 0 or height <= 0 or bits not in {1, 2, 4, 8, 16}:
        return None
    samples = decode_image_samples(source.raw, dictionary, size=(width, height), header=header)
    if isinstance(samples, DecodedImage):
        if samples.array.dtype != numpy.uint8 or samples.array.size != width * height * count:
            return None
        integers = samples.array.reshape(-1, count)
        bits = 8
    elif samples is None:
        return None
    else:
        try:
            integers = unpack_image_samples(samples, bits, width, height, count).reshape(-1, count)
        except ValueError:
            return None
        if len(integers) < width * height:
            return None
        integers = integers[: width * height]
    maximum = (1 << bits) - 1
    decode = dictionary.get("Decode")
    try:
        if decode is not None and image_decode_array_applies(
            dictionary, context=source.semantic_context
        ):
            numbers = [float(value) for value in decode]
            if len(numbers) != count * 2:
                return None
            pairs = tuple(batched(numbers, 2, strict=True))
        elif space.kind == "Indexed":
            pairs = ((0.0, float(maximum)),)
        else:
            pairs = space.component_ranges
        values = decode_sample_values(integers, pairs, maximum)
    except TypeError, ValueError:
        return None
    if space.kind == "Indexed":
        lookup = space.lookup
        components = len(base.component_ranges)
        # The lenient parser (graphics.color_spec) keeps a lookup of any length: one too short
        # for hival + 1 entries is left to the ordinary path, and one too long is cut there.
        entries_size = (space.hival + 1) * components
        if lookup is None or components == 0 or len(lookup) < entries_size:
            return None
        table = numpy.frombuffer(lookup[:entries_size], dtype=numpy.uint8).reshape(-1, components)
        # An index is rounded and clamped to 0 to hival (8.6.6.3).
        entries = numpy.clip(numpy.rint(values[:, 0]), 0, space.hival).astype(numpy.intp)
        lows = numpy.array([low for low, _ in base.component_ranges])
        highs = numpy.array([high for _, high in base.component_ranges])
        values = lows + table[entries].astype(numpy.float64) / 255.0 * (highs - lows)
    tints = numpy.rint(numpy.clip(values, 0.0, 1.0) * 255.0).astype(numpy.uint8)
    cmyk = numpy.zeros((width * height, 4), dtype=numpy.uint8)
    for component, index in enumerate(indices):
        if index is not None:
            cmyk[:, index] = tints[:, component]
    return cmyk.reshape(height, width, 4)


def decode_image(source: ImageSource) -> ImageRaster | None:
    prepared = prepare_image(source)
    return prepared.raster if prepared is not None else None


@dataclass(frozen=True, slots=True)
class DecodedImage:
    array: numpy.ndarray[Any, Any]
    source: str

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if other.__class__ is not self.__class__:
            return NotImplemented
        return self.source == other.source and samples_equal(self.array, other.array)

    def __hash__(self) -> int:
        return hash((self.array.shape, self.array.dtype.str, self.source))

    def __post_init__(self) -> None:
        if self.array.ndim not in {2, 3}:
            raise ValueError("decoded image must have two or three dimensions")
        if self.array.dtype not in (numpy.uint8, numpy.uint16):
            raise ValueError("decoded image samples must be uint8 or uint16")
        if not self.array.flags.c_contiguous:
            raise ValueError("decoded image must be C-contiguous")

    @property
    def height(self) -> int:
        return int(self.array.shape[0])

    @property
    def width(self) -> int:
        return int(self.array.shape[1])

    @property
    def channels(self) -> int:
        return 1 if self.array.ndim == 2 else int(self.array.shape[2])


@dataclass(frozen=True, slots=True)
class NativeImagePlan:
    decoder: FilterDecoder
    native: NativeImageCodec
    params: object
    output_shape: tuple[int, ...] | None


def prepare_native_image(
    dictionary: object, stream_spec: StreamDecodeSpec | None = None
) -> NativeImagePlan | None:
    if stream_spec is None:
        stream_spec = normalize_stream_decode_spec(dictionary)
    if len(stream_spec.steps) != 1:
        return None
    step = stream_spec.steps[0]
    tolerant = TOLERANT_FILTER_BY_NAME.get(step.name)
    native = tolerant.native if tolerant is not None else None
    if tolerant is None or native is None:
        return None
    if native.requires_identity_decode and not image_decode_is_identity(dictionary):
        return None
    spec = native.spec
    image_dictionary = dictionary if isinstance(dictionary, dict) else {}
    color_space = image_dictionary.get("ColorSpace")
    if isinstance(color_space, (list, tuple, dict)):
        return None
    color_name = recover_pdf_name(color_space) if color_space is not None else None
    bits = image_dictionary.get("BitsPerComponent")
    if color_name not in spec.color_names or (spec.bits is not None and bits not in spec.bits):
        return None
    width = image_dictionary.get("Width")
    height = image_dictionary.get("Height")
    components = spec.channels.get(color_name)
    shape = None
    if (
        type(width) is int
        and type(height) is int
        and width > 0
        and height > 0
        and components is not None
    ):
        shape = (height, width) if components == 1 else (height, width, components)
    return NativeImagePlan(tolerant.decoder, native, step.params, shape)


def decode_stream_image_data(
    data: bytes | memoryview, dictionary: object, chain: FilterChainOutput
) -> DecodedImage | None:
    stream_spec = chain.spec
    steps = stream_spec.steps
    last = TOLERANT_FILTER_BY_NAME.get(steps[-1].name) if steps else None
    last_native = last.native if last is not None else None
    if last is not None and last_native is not None and last_native.after_filters:
        try:
            compressed = bytes(data)
            for step in steps[:-1]:
                compressed = decode_one_filter(
                    compressed,
                    step.name,
                    step.params,
                    dictionary=dictionary,
                    parent_dictionary=None,
                )
            array = last_native.decode(compressed, steps[-1].params, None, chain.decoded)
            if array is None:
                return None
            color_space = dictionary.get("ColorSpace") if isinstance(dictionary, dict) else None
            if array.dtype == numpy.uint16 or not isinstance(color_space, (list, tuple, dict)):
                return DecodedImage(array, last.decoder)
            chain.output = array.tobytes()
        except Exception:
            return None
    plan = prepare_native_image(dictionary, stream_spec)
    if plan is None:
        return None
    try:
        array = plan.native.decode(data, plan.params, plan.output_shape, chain.decoded)
        return DecodedImage(array, plan.decoder) if array is not None else None
    except Exception:
        return None


def image_decode_is_identity(dictionary: object) -> bool:

    decode = dictionary.get("Decode") if isinstance(dictionary, dict) else None
    if decode is None:
        return True
    if not isinstance(decode, (list, tuple)) or len(decode) == 0 or len(decode) % 2:
        return False
    for lower, upper in batched(decode, 2, strict=True):
        if not isinstance(lower, (int, float)) or not isinstance(upper, (int, float)):
            return False
        if float(lower) != 0.0 or float(upper) != 1.0:
            return False
    return True


__all__ = (
    "DecodedRaster",
    "ImageRaster",
    "ImageSource",
    "PreparedImage",
    "SoftMask",
    "decode_cmyk_samples",
    "decode_image",
    "decode_pdf_image",
    "prepare_cmyk_images",
    "prepare_image",
    "small_cmyk_image",
)
