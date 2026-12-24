# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import binascii
import os
import struct
import zlib
from collections.abc import Callable
from typing import Any, NoReturn

lazy import imagecodecs
lazy import numpy

from core_pdf.impl.base.diagnostics import MALFORMED, UNREADABLE, report
from core_pdf.impl.graphics.decode_compat import (
    FilterParams,
    filter_params,
    normalize_stream_decode_spec,
)
from core_pdf.impl.graphics.filter_registry import (
    CCITT_IMAGE,
    FILTER_DESCRIPTOR_BY_NAME,
    FILTER_DESCRIPTORS,
    JPEG_IMAGE,
    JPX_IMAGE,
    PREDICTOR_FILTERS,
    RAW_SAMPLE_IMAGE,
    FilterDecoder,
    NativeImageCodec,
    TolerantFilter,
)
from core_pdf.impl.jbig2.codec import (
    GENERIC_TEMPLATE_0_DEFAULT_AT,
    JBIG2_IMMEDIATE_GENERIC_REGION,
    JBIG2_IMMEDIATE_LOSSLESS_GENERIC_REGION,
    JBIG2_IMMEDIATE_TEXT_REGION,
    JBIG2_PAGE_INFO,
    JBIG2GenericRegionHeader,
    JBIG2PageDecoder,
    JBIG2Region,
    compose_packed_bitmap_region,
)
from core_pdf.impl.spec.citations import cites
from core_pdf.impl.spec.limits import current_limits
from core_pdf.impl.spec.s_07_filters import codecs, decode_spec, jbig2, predictors
from core_pdf.impl.spec.s_07_filters.decode_spec import StreamDecodeSpec
from core_pdf.impl.spec.s_07_filters.errors import (
    FilterLimitError,
    FilterParseError,
    FilterUnsupportedError,
    PredictorError,
)
from core_pdf.impl.spec.s_07_filters.predictors import (
    SUPPORTED_PREDICTOR_BITS,
    png_predict,
    tiff_predict,
    tiff_predict_bits_with,
    tiff_predict_words_with,
)
from core_pdf.impl.spec.s_07_syntax_primitives.coercion import is_pdf_null
from core_pdf.impl.spec.s_07_syntax_primitives.content_operators import PDF_CONTENT_OPERATOR_BYTES
from core_pdf.impl.spec.s_07_syntax_primitives.scanning import (
    full_source_bytes,
    skip_comment,
    skip_hex_string,
    skip_literal_string,
)
from core_pdf.impl.spec.s_07_syntax_primitives.tokens import (
    DELIMITERS,
    SEPARATOR_TABLE,
    WHITESPACE,
    WS_TABLE,
)
lazy from core_pdf.impl.jbig2.bitmap import compose_packed_bitmap_data
lazy from core_pdf_cythonized._jbig2 import decode_arithmetic_generic_template0


def thread_count(env_name: str) -> int:
    configured = os.environ.get(env_name)
    if configured:
        try:
            return min(4, max(1, int(configured)))
        except ValueError:
            pass
    return max(1, min(4, os.cpu_count() or 1))


def raise_codec_error(
    data: bytes | memoryview,
    exc: BaseException,
    *,
    check: Callable[[bytes | memoryview], object],
    name: str,
) -> NoReturn:
    if not data:
        raise FilterParseError(f"invalid {name} stream") from exc
    try:
        valid = bool(check(data))
    except Exception:
        valid = False
    if not valid:
        raise FilterParseError(f"invalid {name} stream") from exc
    raise FilterUnsupportedError(f"unsupported {name} stream") from exc


def normalize_imagecodecs_array(
    decoded: object, *, name: str, allow_float: bool = False, preserve_uint16: bool = False
) -> numpy.ndarray:
    array = numpy.asarray(decoded)
    if array.ndim not in {2, 3}:
        raise FilterUnsupportedError(f"{name} decoder returned an unsupported shape")
    if array.dtype.kind not in ({"u", "i", "f"} if allow_float else {"u", "i"}):
        raise FilterUnsupportedError(f"{name} decoder returned an unsupported dtype")
    if array.ndim == 3 and array.shape[2] <= 0:
        raise FilterUnsupportedError(f"{name} decoder returned zero channels")
    if preserve_uint16 and array.dtype == numpy.uint16:
        return numpy.ascontiguousarray(array)
    if array.dtype != numpy.uint8:
        if array.dtype.kind == "f":
            array = numpy.clip(numpy.rint(array), 0, 255).astype(numpy.uint8, copy=False)
        else:
            item_bits = max(8, array.dtype.itemsize * 8)
            shift = max(0, item_bits - 8)
            clipped = numpy.clip(array, 0, None)
            array = (
                clipped.astype(numpy.uint64, copy=False) >> shift if shift else clipped
            ).astype(numpy.uint8, copy=False)
    return numpy.ascontiguousarray(array)


JPEG_FRAME_MARKERS = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
JPEG_BARE_MARKERS = frozenset(range(0xD0, 0xDA)) | {0x01}
JPEG_START_OF_SCAN = 0xDA
JP2_CODESTREAM_BOX = b"jp2c"
JP2_HEADER_BOX = b"jp2h"
JP2_PALETTE_BOX = b"pclr"
JPX_CODESTREAM_START = b"\xff\x4f\xff\x51"


def check_image_samples(samples: int, name: str) -> None:
    """Refuse an image of more samples than the document's max_image_samples, before it is
    decoded: its size is a number in its header, and a decoder allocates that whatever the
    data holds."""
    if samples > current_limits().max_image_samples:
        raise FilterLimitError(f"{name} image is too large to decode")


@cites(
    "ISO 10918-1", "B.2.2", rule="a frame header gives the lines, samples per line and components"
)
def jpeg_frame_samples(data: bytes | memoryview) -> int | None:
    """Lines x samples per line x components of a JPEG's first frame header, or None when
    no frame header comes before the first scan."""
    size = len(data)
    position = 2
    while position + 4 <= size:
        if data[position] != 0xFF:
            position += 1
            continue
        marker = data[position + 1]
        if marker == 0xFF:
            position += 1
            continue
        if marker in JPEG_BARE_MARKERS or marker == 0x00:
            position += 2
            continue
        if marker == JPEG_START_OF_SCAN:
            return None
        if marker in JPEG_FRAME_MARKERS:
            if position + 10 > size:
                return None
            height = (data[position + 5] << 8) | data[position + 6]
            width = (data[position + 7] << 8) | data[position + 8]
            return height * width * data[position + 9]
        position += 2 + ((data[position + 2] << 8) | data[position + 3])
    return None


def jp2_box(data: bytes | memoryview, position: int, end: int) -> tuple[bytes, int, int] | None:
    """The type, payload start and end of the JP2 box at position (ISO 15444-1 I.4): a
    length and a type, with a longer length after them when the first is 1."""
    if position + 8 > end:
        return None
    length = int.from_bytes(data[position : position + 4], "big")
    header = 8
    if length == 1:
        if position + 16 > end:
            return None
        length = int.from_bytes(data[position + 8 : position + 16], "big")
        header = 16
    elif length == 0:
        length = end - position
    if length < header:
        return None
    return bytes(data[position + 4 : position + 8]), position + header, position + length


@cites("ISO 15444-1", "A.5.1", rule="the SIZ marker segment gives the image area and components")
def jpx_image_samples(data: bytes | memoryview) -> int | None:
    """Width x height x channels of a JPEG 2000 image, whether the data is a codestream or
    a JP2 file holding one, or None when no codestream is found. The channels are the
    codestream's components, or the columns of the file's palette when it has more."""
    size = len(data)
    position = 0
    channels = 0
    if bytes(data[:4]) != JPX_CODESTREAM_START:
        while True:
            box = jp2_box(data, position, size)
            if box is None:
                return None
            kind, start, end = box
            if kind == JP2_CODESTREAM_BOX:
                position = start
                break
            if kind == JP2_HEADER_BOX:
                inner = start
                while (child := jp2_box(data, inner, min(end, size))) is not None:
                    child_kind, child_start, inner = child
                    if child_kind == JP2_PALETTE_BOX and child_start + 3 <= size:
                        channels = data[child_start + 2]
            position = end
        if bytes(data[position : position + 4]) != JPX_CODESTREAM_START:
            return None
    if position + 42 > size:
        return None
    x_size, y_size, x_origin, y_origin = struct.unpack_from(">IIII", data, position + 8)
    channels = max(channels, (data[position + 40] << 8) | data[position + 41])
    return max(x_size - x_origin, 0) * max(y_size - y_origin, 0) * channels


@cites("ISO 10918-1", rule="DCTDecode: JPEG images, decoded with imagecodecs")
def decode_jpeg_image(
    data: bytes | memoryview, *, out: numpy.ndarray | None = None
) -> numpy.ndarray:
    check_image_samples(jpeg_frame_samples(data) or 0, "JPEG")
    try:
        decoded = imagecodecs.jpeg_decode(data, out=out)
    except Exception as exc:  # pragma: no cover
        raise_codec_error(data, exc, check=imagecodecs.jpeg_check, name="JPEG")
    return normalize_imagecodecs_array(decoded, name="JPEG")


@cites("ISO 15444-1", rule="JPXDecode: JPEG 2000 images, decoded with imagecodecs")
def decode_jpx_image(
    data: bytes | memoryview, *, out: numpy.ndarray | None = None, preserve_precision: bool = False
) -> numpy.ndarray:
    check_image_samples(jpx_image_samples(data) or 0, "JPX")
    try:
        decoded = imagecodecs.jpeg2k_decode(data, out=out, numthreads=jpx_thread_count())
    except Exception as exc:  # pragma: no cover
        raise_codec_error(data, exc, check=imagecodecs.jpeg2k_check, name="JPX")
    return normalize_imagecodecs_array(
        decoded, name="JPX", allow_float=True, preserve_uint16=preserve_precision
    )


def jpx_thread_count() -> int:
    return thread_count("CORE_PDF_JPX_THREADS")


# Group 4's end-of-block code: two end-of-line codes, 000000000001 each (ITU-T T.6 2.4.1).
CCITT_END_OF_BLOCK = bytes.fromhex("001001")


@cites("ITU-T T.4", rule="CCITTFaxDecode with K >= 0: Group 3 (1D and 2D) coding")
@cites("ITU-T T.6", rule="CCITTFaxDecode with K < 0: Group 4 coding")
def decode_ccitt_fax_array(
    data: bytes | memoryview,
    *,
    width: int,
    height: int,
    group4: bool,
    t4options: int = 0,
    aligned_rows: bool = False,
    out: numpy.ndarray | None = None,
) -> numpy.ndarray[tuple[int, int], numpy.dtype[numpy.uint8]]:
    """The rows the data codes, 1 for black. aligned_rows is for Group 3 one-dimensional
    data whose rows each start on a byte boundary with no end-of-line code between them."""
    decoder_check = imagecodecs.ccittfax4_check if group4 else imagecodecs.ccittfax3_check
    # The size is what the parameters say, whatever the data holds.
    check_image_samples(width * max(height, 1), "CCITT")
    if group4 and height <= 0:
        # With no Rows the data runs to its end-of-block code or to its end (ISO 32000-2
        # Table 11), and imagecodecs looks for the code to find the height: where the data
        # stops without one it never returns. One put after the data ends the search
        # there, and is not reached by data that has its own.
        data = bytes(data) + CCITT_END_OF_BLOCK
    try:
        if group4:
            decoded = imagecodecs.ccittfax4_decode(data, height=height, width=width, out=out)
        elif aligned_rows:
            # TIFF's "CCITT RLE" compression is this coding, and finds the height from the
            # data when given none.
            decoded = imagecodecs.ccittrle_decode(data, height=max(height, 0), width=width, out=out)
        else:
            decoded = imagecodecs.ccittfax3_decode(
                data, height=height, width=width, t4options=t4options, out=out
            )
    except Exception as exc:  # pragma: no cover
        raise_codec_error(data, exc, check=decoder_check, name="CCITT")
    array = numpy.asarray(decoded)
    if array.ndim != 2 or array.shape[1] != width or array.dtype != numpy.uint8:
        raise FilterUnsupportedError("CCITT decoder returned an unsupported image")
    return array


PNG_COLOR_TYPES = {1: 0, 3: 2, 4: 6}


PNG_MAX_DIMENSION = 1_000_000


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def png_chunk(tag: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + tag
        + payload
        + struct.pack(">I", zlib.crc32(tag + payload))
    )


def png_predict_codec(
    data: bytes | memoryview, *, columns: int, colors: int, bits_per_component: int
) -> bytes | None:
    try:
        color_type = PNG_COLOR_TYPES.get(colors)
        if color_type is None:
            return None
        if bits_per_component not in (8, 16) and (
            color_type != 0 or (columns * bits_per_component) % 8
        ):
            return None
        if not 1 <= columns <= PNG_MAX_DIMENSION:
            return None
        row_length = max(1, (colors * columns * bits_per_component + 7) // 8)
        rows = len(data) // (row_length + 1)
        if not 1 <= rows <= PNG_MAX_DIMENSION:
            return None
        body = memoryview(data)[: rows * (row_length + 1)]
        header = struct.pack(">IIBBBBB", columns, rows, bits_per_component, color_type, 0, 0, 0)
        png = b"".join(
            (
                PNG_SIGNATURE,
                png_chunk(b"IHDR", header),
                png_chunk(b"IDAT", zlib.compress(body, 0)),
                png_chunk(b"IEND", b""),
            )
        )
        decoded = numpy.asarray(imagecodecs.png_decode(png))
        if bits_per_component == 16:
            return decoded.astype(">u2", copy=False).tobytes()
        if bits_per_component == 8:
            return decoded.tobytes()
        bits = bits_per_component
        samples = decoded.reshape(rows, columns) // (255 // ((1 << bits) - 1))
        per_byte = 8 // bits
        grouped = samples.reshape(rows, -1, per_byte)
        packed = numpy.zeros(grouped.shape[:2], dtype=numpy.uint8)
        for sample_index in range(per_byte):
            packed |= grouped[:, :, sample_index] << (bits * (per_byte - 1 - sample_index))
        return packed.tobytes()
    except Exception:
        return None


def delta_decode_rows(samples: numpy.ndarray[Any, Any]) -> numpy.ndarray[Any, Any]:
    return numpy.asarray(imagecodecs.delta_decode(samples, axis=1))


def unpack_bit_samples_codec(
    rows: numpy.ndarray[Any, Any], sample_count: int, bits: int
) -> numpy.ndarray[Any, Any]:
    return numpy.asarray(
        imagecodecs.packints_decode(rows.reshape(-1), numpy.uint8, bits, runlen=sample_count)
    )


def pack_bit_samples_codec(flat: numpy.ndarray[Any, Any], bits: int) -> bytes:
    return numpy.asarray(imagecodecs.packints_encode(numpy.ascontiguousarray(flat), bits)).tobytes()


def tiff_predict_codec(
    data: bytes | memoryview, *, columns: int, colors: int, bits_per_component: int
) -> bytes | None:
    try:
        if bits_per_component == 8:
            return tiff_predict_words_with(
                data, columns, colors, numpy.dtype("u1"), delta_decode_rows
            )
        if bits_per_component == 16:
            return tiff_predict_words_with(
                data, columns, colors, numpy.dtype(">u2"), delta_decode_rows
            )
        if bits_per_component in {1, 2, 4}:
            return tiff_predict_bits_with(
                data,
                columns,
                colors,
                bits_per_component,
                unpack_bit_samples_codec,
                delta_decode_rows,
                pack_bit_samples_codec,
            )
    except Exception:
        return None
    return None


def coerce_decoder_bytes(result: object) -> bytes:
    if type(result) is bytearray:
        return bytes(result)
    if type(result) is not bytes:
        raise ValueError("invalid stream decoder result type")
    return result


def decode_one_filter(
    data: bytes,
    filter_name: str,
    parms: object,
    *,
    dictionary: object,
    parent_dictionary: object | None,
    allow_content_stream_passthrough: bool = False,
) -> bytes:
    if filter_name in {"None", "Identity"}:
        return data
    descriptor = FILTER_DESCRIPTOR_BY_NAME.get(filter_name)
    tolerant = TOLERANT_FILTER_BY_NAME.get(filter_name)
    if tolerant is None:
        raise FilterUnsupportedError(f"stream filter {filter_name} is not implemented yet")
    try:
        decoder_context = (
            (parent_dictionary if parent_dictionary is not None else dictionary)
            if descriptor is not None and descriptor.wants_image_dictionary
            else parms
        )
        passed_through = False
        passthrough = tolerant.passthrough
        if passthrough is not None:
            inflated, passed_through = passthrough(data)
            result = coerce_decoder_bytes(inflated)
        else:
            result = coerce_decoder_bytes(tolerant.decode(data, decoder_context))
        if filter_name in PREDICTOR_FILTERS and not (
            passed_through and allow_content_stream_passthrough
        ):
            result = coerce_decoder_bytes(apply_predictor(result, parms))
        return result
    except ValueError as exc:
        raise FilterParseError("invalid stream data") from exc


def decode_stream_data(
    data: bytes | memoryview,
    dictionary: object | StreamDecodeSpec | None,
    *,
    parent_dictionary: object | None = None,
) -> bytes:
    if type(data) is memoryview:
        source_bytes = full_source_bytes(data)
        data = source_bytes if source_bytes is not None else data.tobytes()
    if dictionary is None:
        return data
    spec = (
        dictionary
        if isinstance(dictionary, StreamDecodeSpec)
        else normalize_stream_decode_spec(dictionary)
    )
    result = data
    for step in spec.steps:
        result = decode_one_filter(
            result,
            step.name,
            step.params,
            dictionary=dictionary,
            parent_dictionary=parent_dictionary,
            allow_content_stream_passthrough=len(spec.steps) == 1,
        )
    return result


class RecoveryJBIG2PageDecoder(JBIG2PageDecoder):
    supported_segment_types = frozenset(
        {
            JBIG2_PAGE_INFO,
            JBIG2_IMMEDIATE_TEXT_REGION,
            JBIG2_IMMEDIATE_GENERIC_REGION,
            JBIG2_IMMEDIATE_LOSSLESS_GENERIC_REGION,
        }
    )

    def decode_text_region(self, region: JBIG2Region) -> None:
        image = self.image
        if image is None:
            return
        if len(region.raw) < 20:
            raise FilterParseError("truncated JBIG2 text region")
        bitmap = region.raw[20:]
        row_bytes = max(1, (region.width + 7) // 8)
        compose_packed_bitmap_data(
            bitmap,
            min(region.height, len(bitmap) // row_bytes),
            region.width,
            region.x,
            region.y,
            image.width,
            image.height,
            image.stride,
            image.data,
            0,
        )

    def decode_generic_region(self, header: JBIG2GenericRegionHeader) -> None:
        region = header.region
        if region.width <= 0 or region.height <= 0:
            return
        if header.mmr:
            if self.image is not None:
                compose_packed_bitmap_region(
                    region, region.raw[header.bitmap_start :], self.image, self.page_info
                )
            return
        if (
            header.template != 0
            or header.prediction
            or header.adaptive_pixels != GENERIC_TEMPLATE_0_DEFAULT_AT
        ):
            raise FilterUnsupportedError("unsupported JBIG2 generic bitmap template")
        bitmap = decode_arithmetic_generic_template0(
            region.raw[header.bitmap_start :], region.width, region.height
        )
        if self.image is not None:
            compose_packed_bitmap_region(region, bitmap, self.image, self.page_info)


def decode_jpeg(data: bytes, parms: object) -> bytes:
    return decode_jpeg_image(data).tobytes()


def decode_jpx(data: bytes, parms: object) -> bytes:
    return decode_jpx_image(data).tobytes()


def decode_ccitt_fax_image(
    data: bytes | memoryview, parms: FilterParams, *, out: numpy.ndarray[Any, Any] | None = None
) -> numpy.ndarray[Any, Any]:
    # EncodedByteAlign puts zero bits before each row so that it starts on a byte boundary
    # (ISO 32000-2 Table 11). With end-of-line codes those are the fill bits of T.4, which
    # the decoder reads. Without them only one-dimensional rows are read; no code but an
    # end-of-line starts with a zero byte, so the data's first byte says which it is.
    aligned_rows = parms.encoded_byte_align and parms.k == 0 and bytes(data[:1]) != b"\x00"
    if parms.encoded_byte_align and parms.k != 0:
        report(
            UNREADABLE,
            "image",
            "CCITT rows that start on byte boundaries are decoded only when K is 0; "
            "rows after the first may be wrong",
        )
    array = decode_ccitt_fax_array(
        data,
        width=parms.columns if parms.has_columns else 1728,
        height=parms.rows,
        group4=parms.k < 0,
        t4options=(1 if parms.k > 0 else 0) | (4 if parms.encoded_byte_align else 0),
        aligned_rows=aligned_rows,
        out=out,
    )
    if not parms.black_is_1:
        numpy.bitwise_xor(array, 1, out=array)
    numpy.multiply(array, 255, out=array)
    return array


def decode_ccitt_fax(data: bytes, parms: object) -> bytes:
    params = filter_params(parms)
    return numpy.packbits(
        decode_ccitt_fax_image(data, params) != 0, axis=1, bitorder="big"
    ).tobytes()


def decode_crypt(data: bytes, parms: object) -> bytes:
    if is_pdf_null(parms):
        return data
    if not isinstance(parms, dict):
        raise FilterParseError("invalid Crypt filter params")
    return data


@cites("ITU-T T.88", rule="JBIG2Decode: embedded-stream segments composed into one page")
def decode_jbig2(data: bytes, parms: object) -> bytes:
    params = filter_params(parms)
    return jbig2.decode_jbig2(data, params, decoder_type=RecoveryJBIG2PageDecoder)


def png_predict_tolerant(
    data: bytes | memoryview,
    *,
    columns: int,
    colors: int,
    bits_per_component: int,
    damaged_rows_before_error: int = 0,
) -> bytes:
    if bits_per_component not in SUPPORTED_PREDICTOR_BITS:
        raise PredictorError(f"invalid PNG predictor bits {bits_per_component}")
    decoded = png_predict_codec(
        data, columns=columns, colors=colors, bits_per_component=bits_per_component
    )
    if decoded is not None:
        return decoded
    stride = max(1, (colors * columns * bits_per_component + 7) // 8) + 1
    stop = len(data) // stride * stride
    if damaged_rows_before_error:
        for start in range(0, stop, stride):
            if data[start] > 4:
                stop = start
                break
    return png_predict(
        data[:stop], columns=columns, colors=colors, bits_per_component=bits_per_component
    )


def png_predictor_tolerant(data: bytes | memoryview, params: decode_spec.FilterParams) -> bytes:
    return png_predict_tolerant(
        data,
        columns=params.columns,
        colors=params.colors,
        bits_per_component=params.bits_per_component,
        damaged_rows_before_error=params.damaged_rows_before_error,
    )


def tiff_predictor_tolerant(data: bytes | memoryview, params: decode_spec.FilterParams) -> bytes:
    columns = params.columns
    colors = params.colors
    bits_per_component = params.bits_per_component
    decoded = tiff_predict_codec(
        data, columns=columns, colors=colors, bits_per_component=bits_per_component
    )
    if decoded is not None:
        return decoded
    return tiff_predict(data, columns=columns, colors=colors, bits_per_component=bits_per_component)


def apply_predictor(data: bytes | memoryview, parms: object) -> bytes:
    params = filter_params(parms)
    predictor = params.predictor
    if predictor != 1 and params.bits_per_component in SUPPORTED_PREDICTOR_BITS:
        # Bytes after the last whole row are no row. MuPDF, poppler and qpdf decode the
        # rows and go on, where the strict predictor refuses the stream.
        stride = (params.columns * params.colors * params.bits_per_component + 7) // 8
        stride += predictor >= 10
        whole = len(data) // stride * stride
        if whole != len(data) and not params.damaged_rows_before_error:
            report(MALFORMED, "stream", "predictor data does not end at the end of a row")
            data = memoryview(data)[:whole]
    return predictors.apply_predictor(
        data, params, png=png_predictor_tolerant, tiff=tiff_predictor_tolerant
    )


ASCII_HEX_DIGITS = b"0123456789ABCDEFabcdef"


ASCII_HEX_INVALID_BYTES = bytes(byte for byte in range(256) if byte not in ASCII_HEX_DIGITS)


MIN_TRUNCATED_RAW_FLATE_BYTES = 8


def apply_ascii_hex(data: bytes, parms: object) -> bytes:
    terminator = data.find(b">")
    if terminator >= 0:
        data = data[:terminator]
    filtered = data.translate(None, ASCII_HEX_INVALID_BYTES)
    if len(filtered) & 1:
        filtered += b"0"
    return binascii.unhexlify(filtered)


def apply_run_length(data: bytes, parms: object) -> bytes:
    try:
        return codecs.apply_run_length(data, parms)
    except codecs.IncompleteRunLengthError as exc:
        return exc.decoded


def apply_ascii85(data: bytes | memoryview, parms: object) -> bytes:
    clean = bytes(data).lstrip(WHITESPACE)
    if clean.startswith(b"<~"):
        clean = clean[2:]
    # No digit is a tilde, so the first one starts the end marker, whether or not its
    # ">" follows: a marker cut short, or none at all, still ends the data.
    end = clean.find(b"~")
    if end >= 0:
        if not clean[end + 1 :].lstrip(WHITESPACE).startswith(b">"):
            report(MALFORMED, "stream", "ASCII85 data ends with half an end marker")
        clean = clean[:end]
    return codecs.apply_ascii85(clean + b"~>", parms)


def apply_lzw(data: bytes | memoryview, parms: object) -> bytes:
    params = filter_params(parms)
    if params.early_change == 1 and imagecodecs.LZW.available:
        try:
            return bounded_lzw(data)
        except FilterUnsupportedError:
            raise
        except Exception:  # noqa: BLE001
            # imagecodecs refuses streams other readers read: one that does not start with a
            # clear code, or sends none when its table is full. The decoder here reads them,
            # and gives what a damaged stream holds before its damage.
            report(MALFORMED, "stream", "an LZW stream breaks a rule of its coding")
    try:
        return codecs.apply_lzw(data, params, max_output_length=current_limits().max_decoded_bytes)
    except codecs.LzwOutputLimitError as exc:
        raise FilterLimitError("LZWDecode stream decodes to too much data") from exc
    except codecs.IncompleteLzwError as exc:
        return exc.decoded


def bounded_lzw(data: bytes | memoryview) -> bytes:
    """imagecodecs' LZW decoding, refusing data that decodes to more than
    the document's max_decoded_bytes rather than allocating it."""
    limit = current_limits().max_decoded_bytes
    if len(data) * codecs.LZW_MAX_EXPANSION <= limit:
        return bytes(imagecodecs.lzw_decode(data))
    # imagecodecs sizes its output by decoding all of the data first, and given a size
    # stops there, so the size is raised until the output is shorter than it.
    size = len(data) * 16
    while True:
        size = min(size, limit + 1)
        decoded = imagecodecs.lzw_decode(data, out=size)
        if len(decoded) < size:
            return bytes(decoded)
        if size > limit:
            raise FilterLimitError("LZWDecode stream decodes to too much data")
        size *= 16


def apply_flate(data: bytes, parms: object) -> bytes:
    return inflate(data)[0]


def inflate(data: bytes) -> tuple[bytes, bool]:
    if not data:
        return b"", False
    candidates: tuple[int, ...]
    if len(data) >= 2:
        cmf = data[0]
        flg = data[1]
        if cmf & 0x0F == 8 and ((cmf << 8) | flg) % 31 == 0:
            candidates = (zlib.MAX_WBITS, zlib.MAX_WBITS | 32, -15)
        elif cmf == 0x1F and flg == 0x8B:
            candidates = (zlib.MAX_WBITS | 32, zlib.MAX_WBITS, -15)
        else:
            candidates = (-15, zlib.MAX_WBITS | 32, zlib.MAX_WBITS)
    else:
        candidates = (-15, zlib.MAX_WBITS | 32, zlib.MAX_WBITS)

    tried_default = candidates[0] == zlib.MAX_WBITS
    if tried_default:
        try:
            return codecs.bounded_inflate(data), False
        except zlib.error:
            pass
        try:
            return bytes(imagecodecs.zlib_decode(data)), False
        except Exception:
            pass

    for wbits in candidates:
        if not (tried_default and wbits == zlib.MAX_WBITS):
            try:
                return codecs.bounded_inflate(data, wbits), False
            except zlib.error:
                pass
        recovered = recover_flate(data, wbits)
        if recovered is not None:
            return recovered, False

    if looks_like_pdf_content_stream(data):
        return bytes(data), True
    if tried_default and (readable := inflated_prefix(data)):
        return readable, False
    raise FilterParseError("invalid FlateDecode stream")


def inflated_prefix(data: bytes) -> bytes:
    """What a zlib stream gives before the damage that stops it, or nothing."""
    decoder = zlib.decompressobj()
    parts = []
    # zlib gives nothing from the call that meets the damage, so each call before it is kept
    # and that one repeated from a copy, in smaller steps.
    position = 0
    step = 1 << 16
    while position < len(data):
        before = decoder.copy()
        try:
            parts.append(decoder.decompress(data[position : position + step]))
        except zlib.error:
            if step == 1:
                break
            decoder = before
            step >>= 4
            continue
        position += step
    return b"".join(parts)


def recover_flate(data: bytes, wbits: int = zlib.MAX_WBITS) -> bytes | None:
    try:
        decoder = zlib.decompressobj(wbits)
        decoded = decoder.decompress(data, current_limits().max_decoded_bytes)
        if decoder.unconsumed_tail:
            raise FilterLimitError("FlateDecode stream decodes to too much data")
        decoded += decoder.flush()
        minimum = MIN_TRUNCATED_RAW_FLATE_BYTES if wbits < 0 else 2
        if not decoder.eof and len(data) < minimum:
            return None
        return decoded
    except zlib.error:
        if wbits > 0 and len(data) > 6:
            cmf = data[0]
            flg = data[1]
            if cmf & 0x0F == 8 and ((cmf << 8) | flg) % 31 == 0:
                try:
                    return codecs.bounded_inflate(data[2:-4], -15)
                except zlib.error:
                    return None
        return None


def looks_like_pdf_content_stream(data: bytes | memoryview) -> bool:
    data_len = len(data)
    scan_limit = min(data_len, 1024)
    source_bytes = full_source_bytes(data)
    raw = source_bytes[:scan_limit] if source_bytes is not None else bytes(data[:scan_limit])
    end = len(raw)
    pos = 0
    token_count = 0
    container_depth = 0
    while pos < end and token_count < 64:
        byte = raw[pos]
        if WS_TABLE[byte]:
            pos += 1
            continue
        if byte == 37:
            pos = skip_comment(raw, pos, end)
            continue
        if byte == 40:
            pos = skip_literal_string(raw, pos, end)
            continue
        if byte == 60:
            if pos + 1 < end and raw[pos + 1] == 60:
                container_depth += 1
                pos += 2
            else:
                pos = skip_hex_string(raw, pos, end)
            continue
        if byte == 62 and pos + 1 < end and raw[pos + 1] == 62:
            container_depth = max(0, container_depth - 1)
            pos += 2
            continue
        if byte == 91:
            container_depth += 1
            pos += 1
            continue
        if byte == 93:
            container_depth = max(0, container_depth - 1)
            pos += 1
            continue
        if byte == 47:
            pos += 1
            while pos < end:
                byte = raw[pos]
                if SEPARATOR_TABLE[byte]:
                    break
                pos += 1
            continue
        if byte in DELIMITERS:
            pos += 1
            continue
        start = pos
        while pos < end:
            byte = raw[pos]
            if SEPARATOR_TABLE[byte]:
                break
            pos += 1
        token_count += 1
        if container_depth == 0 and raw[start:pos] in PDF_CONTENT_OPERATOR_BYTES:
            return True
    return False


def decode_native_jpx(
    data: bytes | memoryview,
    params: object,
    output_shape: tuple[int, ...] | None,
    decoded: Callable[[], bytes],
) -> numpy.ndarray[Any, Any] | None:
    return decode_jpx_image(data, preserve_precision=True)


def decode_native_jpeg(
    data: bytes | memoryview,
    params: object,
    output_shape: tuple[int, ...] | None,
    decoded: Callable[[], bytes],
) -> numpy.ndarray[Any, Any] | None:
    output = numpy.empty(output_shape, dtype=numpy.uint8) if output_shape else None
    return decode_jpeg_image(data, out=output)


def decode_native_ccitt(
    data: bytes | memoryview,
    params: object,
    output_shape: tuple[int, ...] | None,
    decoded: Callable[[], bytes],
) -> numpy.ndarray[Any, Any] | None:
    ccitt_params = filter_params(params)
    check_image_samples(ccitt_params.columns * max(ccitt_params.rows, 1), "CCITT")
    output = (
        numpy.empty((ccitt_params.rows, ccitt_params.columns), dtype=numpy.uint8)
        if ccitt_params.rows > 0 and ccitt_params.columns > 0
        else None
    )
    return decode_ccitt_fax_image(data, ccitt_params, out=output)


def decode_native_samples(
    data: bytes | memoryview,
    params: object,
    output_shape: tuple[int, ...] | None,
    decoded: Callable[[], bytes],
) -> numpy.ndarray[Any, Any] | None:
    if output_shape is None:
        return None
    samples = decoded()
    expected_size = int(numpy.prod(output_shape, dtype=numpy.int64))
    if len(samples) != expected_size:
        return None
    return numpy.frombuffer(samples, dtype=numpy.uint8).reshape(output_shape)


NATIVE_SAMPLES = NativeImageCodec(RAW_SAMPLE_IMAGE, decode_native_samples)


TOLERANT_FILTERS: dict[FilterDecoder, TolerantFilter] = {
    tolerant.decoder: tolerant
    for tolerant in (
        TolerantFilter("flate", apply_flate, passthrough=inflate, native=NATIVE_SAMPLES),
        TolerantFilter("ascii_hex", apply_ascii_hex),
        TolerantFilter("ascii85", apply_ascii85),
        TolerantFilter("run_length", apply_run_length),
        TolerantFilter("lzw", apply_lzw, native=NATIVE_SAMPLES),
        TolerantFilter(
            "jpeg", decode_jpeg, native=NativeImageCodec(JPEG_IMAGE, decode_native_jpeg)
        ),
        TolerantFilter(
            "ccitt", decode_ccitt_fax, native=NativeImageCodec(CCITT_IMAGE, decode_native_ccitt)
        ),
        TolerantFilter("crypt", decode_crypt),
        TolerantFilter(
            "jpx",
            decode_jpx,
            native=NativeImageCodec(
                JPX_IMAGE, decode_native_jpx, requires_identity_decode=False, after_filters=True
            ),
        ),
        TolerantFilter("jbig2", decode_jbig2),
    )
}


TOLERANT_FILTER_BY_NAME: dict[str, TolerantFilter] = {
    descriptor.name: TOLERANT_FILTERS[descriptor.decoder]
    for descriptor in FILTER_DESCRIPTORS
    if descriptor.decoder is not None
}
