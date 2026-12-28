# The decoders' error, limit and logging behaviour is ported from pypdf 7.4.2, Copyright (c)
# 2006, Mathieu Fenniak and 2006-2008, Martin Thoma, under its BSD-style license.
# core_pdf.impl.spec does the LZW and predictor decoding where the two agree.
"""Stream filters with pypdf's signatures and limits."""

from __future__ import annotations

import binascii
import importlib
import logging
import math
import os
import shutil
import struct
import zlib
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Any, cast
lazy import subprocess
lazy from base64 import a85decode
lazy from tempfile import TemporaryDirectory

from core_pdf.impl.graphics.stream_decoding import png_predict_codec
from core_pdf.impl.spec.s_07_filters.codecs import apply_ascii_hex, encode_flate
from core_pdf.impl.spec.s_07_filters.errors import PredictorError, UnsupportedPngFilterError
from core_pdf.impl.spec.s_07_filters.predictors import png_predict, tiff_predict
from core_pdf_compat.pypdf._configuration import get_configuration
from core_pdf_compat.pypdf._deprecation import deprecation
from core_pdf_compat.pypdf.constants import (
    FilterTypeAbbreviations,
    FilterTypes,
    ImageAttributes,
    StreamAttributes,
)
from core_pdf_compat.pypdf.generic import (
    ArrayObject,
    BooleanObject,
    DictionaryObject,
    IndirectObject,
    PdfObject,
    StreamObject,
    is_null_or_none,
    logger_warning,
)
lazy from core_pdf_compat.pypdf.errors import (
    DependencyError,
    LimitReachedError,
    PdfReadError,
    PdfStreamError,
)
lazy from core_pdf_cythonized._pypdf_lzw import LZW_FAILED, LZW_LIMIT, pypdf_lzw_decode

logger = logging.getLogger(__name__)

# Deprecated in pypdf 7.0.0 for Configuration; a changed value still overrides it, with a
# warning, when a reader opens (see _configuration.apply_legacy_configuration).
MAX_DECLARED_STREAM_LENGTH = 75_000_000
MAX_ARRAY_BASED_STREAM_OUTPUT_LENGTH = 75_000_000
JBIG2_MAX_OUTPUT_LENGTH = 75_000_000
LZW_MAX_OUTPUT_LENGTH = 75_000_000
RUN_LENGTH_MAX_OUTPUT_LENGTH = 75_000_000
ZLIB_MAX_OUTPUT_LENGTH = 75_000_000
ZLIB_MAX_RECOVERY_INPUT_LENGTH = 5_000_000
FLATE_MAX_COLUMNS = 250_000
FLATE_MAX_ROW_LENGTH = 4_000_000
FLATE_MAX_BUFFER_SIZE = 75_000_000
MAX_TAIL_CUT_OFF_BYTES = 8
ASCII_WHITESPACE = b"\x00\t\n\f\r "


def _resolved(value: Any) -> Any:
    return value.get_object() if isinstance(value, IndirectObject) else value


def _decompress_with_limit(data: bytes) -> bytes:
    decompressor = zlib.decompressobj()
    result = decompressor.decompress(
        data, max_length=get_configuration().zlib_maximum_output_length
    )
    if decompressor.unconsumed_tail:
        raise LimitReachedError(
            f"Limit reached while decompressing. "
            f"{len(decompressor.unconsumed_tail)} bytes remaining."
        )
    return result


def _decompress_bytewise(data: bytes, cause: zlib.error) -> bytes:
    # Keeps whatever a damaged stream yields, in a larger window.
    decompressor = zlib.decompressobj(zlib.MAX_WBITS | 32)
    output = bytearray()
    configuration = get_configuration()
    remaining = configuration.zlib_maximum_output_length
    known_errors: set[str] = set()
    for index in range(len(data)):
        if index >= configuration.zlib_maximum_recovery_input_length:
            raise LimitReachedError(
                f"Recovery limit reached while decompressing. {len(data) - index} bytes remaining."
            ) from cause
        try:
            decompressed = decompressor.decompress(data[index : index + 1], max_length=remaining)
        except zlib.error as error:
            if str(error) not in known_errors:
                logger.warning(str(error))
                known_errors.add(str(error))
            continue
        output += decompressed
        remaining -= len(decompressed)
        if remaining <= 0:
            raise LimitReachedError(
                f"Limit reached while decompressing. {len(data) - index} bytes remaining."
            )
    return bytes(output)


def decompress(data: bytes) -> bytes:
    """Inflate ``data``, trying a cut tail and then a byte-wise pass on a damaged stream."""
    try:
        return _decompress_with_limit(data)
    except zlib.error as cause:
        # Early Distiller and Pitstop versions add a few bad bytes after the stream.
        for cut in range(1, min(MAX_TAIL_CUT_OFF_BYTES + 1, len(data))):
            try:
                return _decompress_with_limit(data[:-cut])
            except zlib.error:
                pass
        return _decompress_bytewise(data, cause)


def _predictor_parameters(parameters: Any) -> tuple[int, int, int]:
    def get(key: str, default: int) -> int:
        value = _resolved(parameters.get(key, default))
        if not isinstance(value, int) or value < 1:
            raise PdfReadError(f"Expected positive number for {key}, got {value}!")
        return value

    columns = get("/Columns", 1)
    if columns > (limit := get_configuration().flate_maximum_columns):
        raise LimitReachedError(f"Number of columns {columns} exceeds defined limit of {limit}.")
    colors = get("/Colors", 1)
    if colors > 16:
        raise LimitReachedError(
            f"Color value {colors} exceeds limit of 16. "
            f"Please open an issue if this limits valid use cases."
        )
    bits = get("/BitsPerComponent", 8)
    if bits > 16:
        raise PdfReadError(f"More than 16 bits per component are not allowed: {bits}")
    return columns, colors, bits


_CORE_PREDICTOR_BITS = frozenset({1, 2, 4, 8, 16})


def _pypdf_tiff_prediction(data: bytes, row_length: int, bpp: int) -> bytes:
    """pypdf's TIFF predictor, bytewise over the whole data."""
    decoded = bytearray(data)
    for i in range(len(decoded)):
        if i % row_length >= bpp:
            decoded[i] = (decoded[i] + decoded[i - bpp]) % 256
    return bytes(decoded)


def _pypdf_png_prediction(data: bytes, row_length: int, bpp: int) -> bytes:
    """pypdf's FlateDecode._decode_png_prediction, for the bytes per pixel core does not use.
    The data is already padded to whole rows.
    """
    output = bytearray()
    previous = bytearray(row_length)
    for start in range(0, len(data), row_length):
        row = bytearray(data[start : start + row_length])
        filter_byte = row[0]
        if filter_byte == 1:
            for i in range(bpp + 1, row_length):
                row[i] = (row[i] + row[i - bpp]) % 256
        elif filter_byte == 2:
            for i in range(1, row_length):
                row[i] = (row[i] + previous[i]) % 256
        elif filter_byte == 3:
            for i in range(1, bpp + 1):
                row[i] = (row[i] + previous[i] // 2) % 256
            for i in range(bpp + 1, row_length):
                row[i] = (row[i] + (row[i - bpp] + previous[i]) // 2) % 256
        elif filter_byte == 4:
            for i in range(1, bpp + 1):
                row[i] = (row[i] + previous[i]) % 256
            for i in range(bpp + 1, row_length):
                left, up, up_left = row[i - bpp], previous[i], previous[i - bpp]
                distance_left = abs(up - up_left)
                distance_up = abs(left - up_left)
                distance_up_left = abs(left + up - 2 * up_left)
                if distance_left <= distance_up and distance_left <= distance_up_left:
                    paeth = left
                elif distance_up <= distance_up_left:
                    paeth = up
                else:
                    paeth = up_left
                row[i] = (row[i] + paeth) % 256
        elif filter_byte != 0:
            raise PdfReadError(f"Unsupported PNG filter {filter_byte!r}")
        previous = row
        output += row[1:]
    return bytes(output)


def _undo_predictor(data: bytes, parameters: Any) -> bytes:
    predictor = _resolved(parameters.get("/Predictor", 1))
    if predictor == 1:
        return data
    columns, colors, bits = _predictor_parameters(parameters)
    row_length = math.ceil(columns * colors * bits / 8) + 1
    if row_length > (limit := get_configuration().flate_maximum_row_length):
        raise LimitReachedError(f"Row length of {row_length} exceeds defined limit of {limit}.")
    # pypdf works in whole bytes, with (row_length - 1) // columns bytes per pixel, so below
    # 8 bits per pixel it adds a byte to itself, and a 16-bit sample bytewise. Core's
    # predictors decode those cases as the specification does, so pypdf's arithmetic is
    # ported for them, and core runs where the two give the same bytes.
    pypdf_bpp = (row_length - 1) // columns
    try:
        if predictor == 2:
            if bits == 8 and len(data) % (row_length - 1) == 0:
                return tiff_predict(data, columns=columns, colors=colors, bits_per_component=bits)
            return _pypdf_tiff_prediction(data, row_length - 1, pypdf_bpp)
        if not 10 <= predictor <= 15:
            raise PdfReadError(f"Unsupported flatedecode predictor {predictor!r}")
        if remainder := len(data) % row_length:
            logger.warning("Image data is not rectangular. Adding padding.")
            data += bytes(row_length - remainder)
        if bits not in _CORE_PREDICTOR_BITS or pypdf_bpp != max(1, (colors * bits + 7) // 8):
            return _pypdf_png_prediction(data, row_length, pypdf_bpp)
        decoded = png_predict_codec(data, columns=columns, colors=colors, bits_per_component=bits)
        if decoded is not None:
            return decoded
        # A layout or a damaged row the codec does not take.
        return png_predict(data, columns=columns, colors=colors, bits_per_component=bits)
    except UnsupportedPngFilterError as error:
        raise PdfReadError(str(error).replace("predictor filter", "filter")) from error
    except PredictorError as error:
        raise PdfReadError(str(error)) from error


class FlateDecode:
    @staticmethod
    def decode(data: bytes, decode_parms: Any = None, **kwargs: Any) -> bytes:  # noqa: ARG004
        decoded = decompress(data)
        parameters = _resolved(decode_parms)
        if not isinstance(parameters, dict):
            if not is_null_or_none(parameters):
                logger.warning(
                    "Detected invalid /DecodeParms, results might be incorrect: %s (type %s)",
                    decode_parms,
                    type(decode_parms).__name__,
                )
            return decoded
        return _undo_predictor(decoded, parameters)

    @staticmethod
    def encode(data: bytes, level: int = -1) -> bytes:
        return encode_flate(data, level)


class ASCIIHexDecode:
    @staticmethod
    def decode(data: str | bytes, decode_parms: Any = None, **kwargs: Any) -> bytes:  # noqa: ARG004
        encoded = data.encode() if isinstance(data, str) else data
        if b">" not in encoded:
            logger.warning("missing EOD in ASCIIHexDecode, check if output is OK")
            encoded += b">"
        try:
            return apply_ascii_hex(encoded, None)
        except binascii.Error as error:
            raise PdfStreamError(
                f"Invalid hexadecimal character in ASCIIHexDecode stream: {error}"
            ) from error


class RunLengthDecode:
    @staticmethod
    def decode(data: bytes, decode_parms: Any = None, **kwargs: Any) -> bytes:  # noqa: ARG004
        output = bytearray()
        index = 0
        limit = get_configuration().run_length_maximum_output_length
        while True:
            if index >= len(data):
                logger.warning("missing EOD in RunLengthDecode, check if output is OK")
                break
            length = data[index]
            index += 1
            if length == 128:
                if index == len(data) - 1 and data[index:] == b"\n":
                    logger.warning("Found trailing newline in stream data, check if output is OK")
                elif index < len(data):
                    # Stopping here keeps the image readable, though it is likely damaged.
                    logger.warning("Early EOD in RunLengthDecode, check if output is OK")
                break
            if length < 128:
                output += data[index : index + length + 1]
                index += length + 1
            elif index >= len(data):
                logger.warning("Missing EOD in RunLengthDecode, check if output is OK")
                break
            else:
                output += data[index : index + 1] * (257 - length)
                index += 1
            if len(output) > limit:
                raise LimitReachedError("Limit reached while decompressing.")
        return bytes(output)


class LZWDecode:
    @staticmethod
    def decode(data: bytes, decode_parms: Any = None, **kwargs: Any) -> bytes:  # noqa: ARG004
        parameters = _resolved(decode_parms)
        parameters = parameters if isinstance(parameters, dict) else {}
        limit = get_configuration().lzw_maximum_output_length
        # pypdf's own decoder, which reads no /EarlyChange and has its own reading of data
        # that is not well-formed.
        outcome, decoded, first, second, full = pypdf_lzw_decode(bytes(data), limit)
        for _ in range(full):
            logger.warning("Ignoring too large LZW table index.")
        if outcome == LZW_FAILED:
            raise PdfStreamError(
                f"LZW code {first} out of range with empty base at table index {second}."
            )
        if outcome == LZW_LIMIT:
            raise LimitReachedError(f"Limit reached while decompressing: {first} > {limit}")
        return _undo_predictor(decoded, parameters)


def _ascii85_input(data: bytes) -> bytes:
    """The encoded data as pypdf passes it to ``a85decode``."""
    encoded = data.strip(ASCII_WHITESPACE)
    if len(encoded) > 2 and encoded.endswith(b">"):
        encoded = encoded[:-1].rstrip(ASCII_WHITESPACE) + b">"
    return encoded


def warn_missing_ascii85_end(data: bytes) -> None:
    """Log pypdf's warning for Ascii85 data without its ``~>`` end marker."""
    if not _ascii85_input(data).endswith(b"~>"):
        logger.warning("Ignoring missing Ascii85 end marker.")


class ASCII85Decode:
    # The input decoded at a time, a multiple of a group's five characters.
    _CHUNK_SIZE = 65_535

    @staticmethod
    def decode(data: str | bytes, decode_parms: Any = None, **kwargs: Any) -> bytes:  # noqa: ARG004
        encoded = _ascii85_input(data.encode() if isinstance(data, str) else data)
        limit = get_configuration().ascii85_maximum_output_length
        # pypdf 7.4.1: each z is four zero bytes, counted before anything is decoded.
        if encoded.count(b"z") * 4 > limit:
            raise LimitReachedError("Limit reached while decompressing.")
        try:
            return ASCII85Decode._decode_chunked(encoded, adobe=True, limit=limit)
        except ValueError as error:
            if error.args[0] != "Ascii85 encoded byte sequences must end with b'~>'":
                raise PdfStreamError(f"Invalid Ascii85 encoded data: {error}") from error
        logger.warning("Ignoring missing Ascii85 end marker.")
        try:
            return ASCII85Decode._decode_chunked(encoded, adobe=False, limit=limit)
        except ValueError as error:
            raise PdfStreamError(f"Invalid Ascii85 encoded data: {error}") from error

    @staticmethod
    def _decode_chunked(data: bytes, *, adobe: bool, limit: int) -> bytes:
        """Decode a chunk of whole groups at a time, so that data past the limit is refused
        before all of it is decoded (pypdf 7.4.1)."""
        if adobe:
            if not data.endswith(b"~>"):
                raise ValueError("Ascii85 encoded byte sequences must end with b'~>'")
            data = data[2:-2] if data.startswith(b"<~") else data[:-2]
        data = data.translate(None, ASCII_WHITESPACE)
        output = bytearray()
        offset = 0
        pending = b""
        while offset < len(data) or pending:
            chunk = pending + data[offset : offset + ASCII85Decode._CHUNK_SIZE]
            offset = min(offset + ASCII85Decode._CHUNK_SIZE, len(data))
            pending = b""
            if offset < len(data):
                # Cut the chunk after its last whole group: a z is a group of its own, and
                # only the data's end may hold a group of fewer than five characters.
                whole = chunk
                for _ in range((len(chunk) - chunk.count(b"z")) % 5):
                    whole = whole.rstrip(b"z")[:-1]
                if not whole:
                    pending = chunk
                    continue
                pending = chunk[len(whole) :]
                chunk = whole
            output += a85decode(chunk, adobe=False)
            if len(output) > limit:
                raise LimitReachedError("Limit reached while decompressing.")
        return bytes(output)


class DCTDecode:
    @staticmethod
    def decode(data: bytes, decode_parms: Any = None, **kwargs: Any) -> bytes:  # noqa: ARG004
        return data


class JPXDecode:
    @staticmethod
    def decode(data: bytes, decode_parms: Any = None, **kwargs: Any) -> bytes:  # noqa: ARG004
        return data


class BrotliDecode:
    @staticmethod
    @lru_cache(maxsize=1)
    def _check_brotli_available() -> None:
        if find_spec("brotli") is not None:
            return
        raise DependencyError(
            "brotli is required for BrotliDecode. Install it with: pip install pypdf[brotli]"
        )

    @staticmethod
    def decode(data: bytes, decode_parms: Any = None, **kwargs: Any) -> bytes:  # noqa: ARG004
        BrotliDecode._check_brotli_available()
        brotli: Any = importlib.import_module("brotli")
        decompressor = brotli.Decompressor()
        output = bytearray()
        remaining = get_configuration().brotli_maximum_output_length
        chunk_size = 65_535
        for offset in range(0, len(data), chunk_size):
            chunk = data[offset : offset + chunk_size]
            try:
                part = decompressor.process(chunk, output_buffer_limit=remaining)
            except brotli.error as error:
                raise LimitReachedError("Limit reached while decompressing.") from error
            output.extend(part)
            remaining -= len(part)
            if remaining < 0:
                raise LimitReachedError("Limit reached while decompressing.")
        return bytes(output)

    @staticmethod
    def encode(data: bytes, **kwargs: Any) -> bytes:  # noqa: ARG004
        BrotliDecode._check_brotli_available()
        brotli: Any = importlib.import_module("brotli")
        return bytes(brotli.compress(data))


@dataclass(frozen=True, slots=True)
class CCITTParameters:
    K: int = 0
    columns: int = 1728
    rows: int = 0
    EndOfLine: bool | None = False
    EncodedByteAlign: bool | None = False
    EndOfBlock: bool | None = True
    BlackIs1: bool = False
    DamagedRowsBeforeError: int | None = 0

    @property
    def group(self) -> int:
        return 4 if self.K < 0 else 3


class CCITTFaxDecode:
    # The largest value the TIFF header's unsigned 32-bit fields hold.
    _MAXIMUM_UNSIGNED_LONG = 0xFFFFFFFF

    @staticmethod
    def _get_parameters(parameters: Any, rows: Any) -> CCITTParameters:
        def get_integer(value: Any, key: str) -> int:
            if isinstance(value, PdfObject):
                value = value.get_object()
            if not isinstance(value, int):
                raise PdfReadError(
                    f"Expected integer for {key}, got {type(value).__name__}: {value!r}!"
                )
            return value

        def get_boolean(value: Any, key: str) -> bool:
            if not isinstance(value, BooleanObject):
                raise PdfReadError(
                    f"Expected boolean for {key}, got {type(value).__name__}: {value!r}!"
                )
            return value.value

        found: dict[str, Any] = {"rows": 0 if is_null_or_none(rows) else get_integer(rows, "/Rows")}
        if parameters:
            resolved = parameters.get_object()
            for item in resolved if isinstance(resolved, list) else [resolved]:
                entry = item.get_object() if isinstance(item, PdfObject) else item
                if is_null_or_none(entry):
                    continue
                if not isinstance(entry, dict):
                    logger.warning("Ignoring invalid DecodeParms entry: %s", entry)
                    continue
                if "/K" in entry:
                    found["K"] = get_integer(entry["/K"], "/K")
                if "/Columns" in entry:
                    found["columns"] = get_integer(entry["/Columns"], "/Columns")
                if "/BlackIs1" in entry:
                    found["BlackIs1"] = get_boolean(entry["/BlackIs1"], "/BlackIs1")
        result = CCITTParameters(**found)
        for key, value in (("/Columns", result.columns), ("/Rows", result.rows)):
            if value < 0 or value > CCITTFaxDecode._MAXIMUM_UNSIGNED_LONG:
                raise PdfReadError(f"Expected valid 32 bit unsigned value for {key}, got {value}!")
        return result

    @staticmethod
    def decode(data: bytes, decode_parms: Any = None, height: int = 0, **kwargs: Any) -> bytes:  # noqa: ARG004
        params = CCITTFaxDecode._get_parameters(decode_parms, height)
        layout = "<2sHLH" + "HHLL" * 8 + "H"
        header = struct.pack(
            layout,
            b"II",  # Little endian
            42,  # TIFF version
            8,  # Offset of the first image file directory
            8,  # Number of tags
            *(256, 4, 1, params.columns),  # ImageWidth
            *(257, 4, 1, params.rows),  # ImageLength
            *(258, 3, 1, 1),  # BitsPerSample
            *(259, 3, 1, params.group),  # Compression
            *(262, 3, 1, int(params.BlackIs1)),  # PhotometricInterpretation
            *(273, 4, 1, struct.calcsize(layout)),  # StripOffsets
            *(278, 4, 1, params.rows),  # RowsPerStrip
            *(279, 4, 1, len(data)),  # StripByteCounts
            0,  # Last directory
        )
        return header + data


JBIG2DEC_BINARY = shutil.which("jbig2dec")  # Deprecated in pypdf: use Configuration.


class JBIG2Decode:
    """jbig2dec, as in pypdf: its PNG output, logging and DependencyError are the public API."""

    @staticmethod
    def decode(data: bytes, decode_parms: Any = None, **kwargs: Any) -> bytes:  # noqa: ARG004
        configuration = get_configuration()
        if configuration.jbig2dec_binary is None:
            raise DependencyError("jbig2dec binary is not available.")
        with TemporaryDirectory() as directory:
            paths: list[Path] = []
            global_segments = _resolved(decode_parms.get("/JBIG2Globals")) if decode_parms else None
            if isinstance(global_segments, StreamObject):
                paths.append(Path(directory, "globals.jbig2"))
                paths[-1].write_bytes(global_segments.get_data())
            paths.append(Path(directory, "image.jbig2"))
            paths[-1].write_bytes(data)
            result = subprocess.run(  # noqa: S603
                [
                    configuration.jbig2dec_binary,
                    "--embedded",
                    "--format",
                    "png",
                    "--output",
                    "-",
                    "-M",
                    str(configuration.jbig2_maximum_output_length),
                    *paths,
                ],
                capture_output=True,
                env={**os.environ, "LC_ALL": "C"},
                check=False,
            )
        for option in (b"--embedded", b"-M"):
            if b"unrecognized option '" + option + b"'" in result.stderr:
                raise DependencyError("jbig2dec>=0.19 is required.")
        messages = result.stderr.decode("utf-8")
        if b"FATAL ERROR failed to allocate image data buffer" in result.stderr:
            raise LimitReachedError(f"Memory limit reached while reading JBIG2 data:\n{messages}")
        for line in messages.splitlines():
            logger.warning(line)
        if result.returncode != 0:
            raise PdfStreamError(f"Unable to decode JBIG2 data. Exit code: {result.returncode}")
        return result.stdout

    @staticmethod
    def _is_binary_compatible() -> bool:
        binary = get_configuration().jbig2dec_binary
        if not binary:
            return False
        version = subprocess.run(  # noqa: S603
            [binary, "--version"], capture_output=True, text=True, check=False
        ).stdout.split(" ", maxsplit=1)[1]
        return tuple(int(part) for part in version.split(".")[:2]) >= (0, 19)


def _deprecate_inline_image_filters(filter_name: str, old_name: str, new_name: str) -> None:
    if filter_name != old_name:
        return
    deprecation(
        f"The filter name {old_name} is deprecated and has been removed in pypdf 7.0.0. "
        f"Use {new_name} instead."
    )


def decode_stream_data(stream: StreamObject) -> bytes:
    configuration = get_configuration()
    filters = stream.get(StreamAttributes.FILTER, ())
    if isinstance(filters, IndirectObject):
        filters = cast(ArrayObject, filters.get_object())
    if not isinstance(filters, ArrayObject):
        filters = (filters,)
    if (filter_count := len(filters)) > configuration.stream_filters_maximum_length:
        raise LimitReachedError(
            f"Maximum filter count {configuration.stream_filters_maximum_length} exceeded: "
            f"{filter_count}"
        )
    decode_parms = stream.get(StreamAttributes.DECODE_PARMS, (DictionaryObject(),) * len(filters))
    if not isinstance(decode_parms, (list, tuple)):
        decode_parms = (decode_parms,)
    data: bytes = stream._data
    if not data:
        return data
    accumulated_decoding_work = 0
    decoding_work_maximum_length = configuration.stream_decoding_work_maximum_length

    def _check_decoding_work(amount: int) -> None:
        nonlocal accumulated_decoding_work
        accumulated_decoding_work += amount
        if accumulated_decoding_work > decoding_work_maximum_length:
            raise LimitReachedError(
                "Stream decoding exceeded the maximum accumulated "
                f"decoding work of {decoding_work_maximum_length} bytes."
            )

    for filter_name, params in zip(filters, decode_parms, strict=False):
        _check_decoding_work(amount=len(data))
        params = params.get_object()
        if is_null_or_none(params):
            params = DictionaryObject()
        elif not isinstance(params, (dict, list)):
            logger_warning("Ignoring invalid DecodeParms: %(value)s", source=__name__, value=params)
            params = DictionaryObject()
        if filter_name in (FilterTypes.ASCII_HEX_DECODE, FilterTypeAbbreviations.AHx):
            _deprecate_inline_image_filters(
                filter_name=filter_name,
                old_name=FilterTypeAbbreviations.AHx,
                new_name=FilterTypes.ASCII_HEX_DECODE,
            )
            data = ASCIIHexDecode.decode(data)
        elif filter_name in (FilterTypes.ASCII_85_DECODE, FilterTypeAbbreviations.A85):
            _deprecate_inline_image_filters(
                filter_name=filter_name,
                old_name=FilterTypeAbbreviations.A85,
                new_name=FilterTypes.ASCII_85_DECODE,
            )
            data = ASCII85Decode.decode(data)
        elif filter_name in (FilterTypes.LZW_DECODE, FilterTypeAbbreviations.LZW):
            _deprecate_inline_image_filters(
                filter_name=filter_name,
                old_name=FilterTypeAbbreviations.LZW,
                new_name=FilterTypes.LZW_DECODE,
            )
            data = LZWDecode.decode(data, params)
        elif filter_name in (FilterTypes.FLATE_DECODE, FilterTypeAbbreviations.FL):
            _deprecate_inline_image_filters(
                filter_name=filter_name,
                old_name=FilterTypeAbbreviations.FL,
                new_name=FilterTypes.FLATE_DECODE,
            )
            data = FlateDecode.decode(data, params)
        elif filter_name in (FilterTypes.RUN_LENGTH_DECODE, FilterTypeAbbreviations.RL):
            _deprecate_inline_image_filters(
                filter_name=filter_name,
                old_name=FilterTypeAbbreviations.RL,
                new_name=FilterTypes.RUN_LENGTH_DECODE,
            )
            data = RunLengthDecode.decode(data)
        elif filter_name in (FilterTypes.CCITT_FAX_DECODE, FilterTypeAbbreviations.CCF):
            _deprecate_inline_image_filters(
                filter_name=filter_name,
                old_name=FilterTypeAbbreviations.CCF,
                new_name=FilterTypes.CCITT_FAX_DECODE,
            )
            height = stream.get(ImageAttributes.HEIGHT, 0)
            data = CCITTFaxDecode.decode(data, params, height)
        elif filter_name in (FilterTypes.DCT_DECODE, FilterTypeAbbreviations.DCT):
            _deprecate_inline_image_filters(
                filter_name=filter_name,
                old_name=FilterTypeAbbreviations.DCT,
                new_name=FilterTypes.DCT_DECODE,
            )
            data = DCTDecode.decode(data)
        elif filter_name == FilterTypes.JPX_DECODE:
            data = JPXDecode.decode(data)
        elif filter_name == FilterTypes.BROTLI_DECODE:
            data = BrotliDecode.decode(data)
        elif filter_name == FilterTypes.JBIG2_DECODE:
            data = JBIG2Decode.decode(data, params)
        elif filter_name == "/Crypt":
            if "/Name" in params or "/Type" in params:
                raise NotImplementedError("/Crypt filter with /Name or /Type not supported yet")
        else:
            raise NotImplementedError(f"Unsupported filter {filter_name}")
        _check_decoding_work(amount=len(data))
    return data


__all__ = (
    "ASCII85Decode",
    "ASCIIHexDecode",
    "BrotliDecode",
    "CCITTFaxDecode",
    "CCITTParameters",
    "DCTDecode",
    "FlateDecode",
    "JBIG2Decode",
    "JPXDecode",
    "LZWDecode",
    "RunLengthDecode",
    "decode_stream_data",
    "decompress",
)
