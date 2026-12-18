# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, lru_cache
from typing import Any
lazy import hashlib

lazy import imagecodecs
lazy import numpy

from core_pdf.impl.base.caches import BoundedDict
from core_pdf.impl.spec.citations import cites
from core_pdf.impl.spec.s_08_graphics.color_rendering import (
    DEFAULT_COLOR_RENDERING,
    ColorRendering,
    use_black_point_compensation,
)
lazy from core_pdf_cythonized._distinct_rows import distinct_uint16_rows, gather_uint8_rows

type ByteSamples = numpy.ndarray[Any, numpy.dtype[numpy.uint8]]


class IccProfileError(ValueError):
    pass


class IccSampleError(ValueError):
    pass


INTENT_CODES = {
    "Perceptual": 0,
    "RelativeColorimetric": 1,
    "Saturation": 2,
    "AbsoluteColorimetric": 3,
}


def cms_options(rendering: ColorRendering) -> tuple[int, int]:
    flags = 0x0100 | (0x2000 if use_black_point_compensation(rendering, default=True) else 0)
    return INTENT_CODES[rendering.intent], flags


INTERNAL_COLOR_SPACE_NAMES = {"gray": "GRAY", "rgb": "RGB", "cmyk": "CMYK", "xyz": "XYZ"}
INTERNAL_PCS_NAMES = {"xyz", "lab"}
INTERNAL_ALTERNATE_COLOR_SPACES = {"GRAY": "DeviceGray", "RGB": "DeviceRGB", "CMYK": "DeviceCMYK"}


@cache
def srgb_profile() -> bytes:
    return bytes(imagecodecs.cms_profile("srgb"))


@dataclass(frozen=True, eq=False, slots=True)
class IccTransform:
    profile: bytes
    color_space: str
    input_channels: int
    # The profile's SHA-256, which keys what is cached from it without keeping it alive.
    digest: bytes

    @property
    def alternate_color_space(self) -> str:
        return INTERNAL_ALTERNATE_COLOR_SPACES.get(self.color_space, "DeviceRGB")

    def apply_uint16(
        self,
        samples: numpy.ndarray[Any, Any],
        *,
        rendering: ColorRendering = DEFAULT_COLOR_RENDERING,
    ) -> ByteSamples:
        if samples.dtype != numpy.dtype(numpy.uint16):
            raise IccSampleError("samples must have uint16 dtype")
        if samples.ndim != 2 or samples.shape[1] != self.input_channels:
            raise IccSampleError(f"samples must have shape (count, {self.input_channels})")
        return transform(self, samples, rendering)


MEMO_ROWS = 4096
MEMO_LIMIT = 1 << 16
MEMO_TRANSFORMS = 32

type RowMemo = dict[bytes, bytes]
row_memos: BoundedDict[tuple[bytes, str, int, int], RowMemo] = BoundedDict(MEMO_TRANSFORMS)


def transform(
    transform: IccTransform,
    samples: numpy.ndarray[Any, Any],
    rendering: ColorRendering = DEFAULT_COLOR_RENDERING,
) -> ByteSamples:
    rows, channels = samples.shape
    if rows == 0:
        return numpy.empty((0, 3), dtype=numpy.uint8)
    intent, flags = cms_options(rendering)
    contiguous = numpy.ascontiguousarray(samples)
    if rows <= MEMO_ROWS and contiguous.dtype == numpy.uint16:
        return memoized_cms_transform(
            transform.profile, transform.color_space, intent, flags, contiguous
        )
    if rows > DISTINCT_ROWS_MINIMUM and channels <= 4:
        found = distinct_uint16_rows(contiguous, rows // 4)
        if found is not None:
            distinct, inverse = found
            distinct_colors = cms_transform(
                transform.profile, transform.color_space, intent, flags, distinct
            )
            return gather_uint8_rows(numpy.ascontiguousarray(distinct_colors), inverse)
    return cms_transform(transform.profile, transform.color_space, intent, flags, contiguous)


DISTINCT_ROWS_MINIMUM = 1 << 16


def memoized_cms_transform(
    profile: bytes, color_space: str, intent: int, flags: int, samples: numpy.ndarray[Any, Any]
) -> ByteSamples:
    key = (profile, color_space, intent, flags)
    memo = row_memos.get(key)
    if memo is None:
        memo = row_memos.put(key, {})
    rows, channels = samples.shape
    width = channels * 2
    raw = samples.tobytes()
    keys = [raw[start : start + width] for start in range(0, rows * width, width)]
    # Held here once found, as another thread may empty the memo at any time.
    found = [memo.get(row) for row in keys]
    missing = [index for index, color in enumerate(found) if color is None]
    if missing:
        converted = cms_transform(profile, color_space, intent, flags, samples[missing]).tobytes()
        for position, index in enumerate(missing):
            found[index] = memo[keys[index]] = converted[3 * position : 3 * position + 3]
    result = numpy.frombuffer(bytearray().join(filter(None, found)), dtype=numpy.uint8)
    if len(memo) > MEMO_LIMIT:
        memo.clear()
    return result.reshape(rows, 3)


def cms_transform(
    profile: bytes, color_space: str, intent: int, flags: int, samples: numpy.ndarray[Any, Any]
) -> ByteSamples:
    """Convert samples to sRGB on the calling thread. Splitting a large transform across four
    threads was slower: 216-312 ms against 116-171 ms for 300,000 CMYK samples."""
    return cms_transform_block(profile, color_space, intent, flags, samples)


@cites("ICC.1", rule="convert samples through an ICC profile to sRGB")
def cms_transform_block(
    profile: bytes, color_space: str, intent: int, flags: int, samples: numpy.ndarray[Any, Any]
) -> ByteSamples:
    rows, channels = samples.shape
    try:
        converted = imagecodecs.cms_transform(
            numpy.ascontiguousarray(samples).reshape(rows, 1, channels),
            profile,
            srgb_profile(),
            colorspace=color_space.lower(),
            outcolorspace="rgb",
            outdtype=numpy.uint8,
            intent=intent,
            flags=flags,
        )
    except imagecodecs.CmsError as error:
        raise IccProfileError("ICC profile cannot be converted to sRGB") from error
    return numpy.asarray(converted, dtype=numpy.uint8).reshape(rows, 3)


# The data colour space an ICCBased space's number of components implies.
CHANNEL_COLOR_SPACES = {1: "GRAY", 3: "RGB", 4: "CMYK"}


def readable_icc_profile(profile: bytes | None, channels: int) -> bool:
    """Whether profile is an ICC profile core can read, of channels input channels and the
    gray, RGB or CMYK data colour space they imply: an ICCBased space whose profile is not
    converts through its Alternate instead."""
    if profile is None:
        return False
    try:
        transform = parse_icc_transform(profile)
    except IccProfileError:
        return False
    return (
        transform.input_channels == channels
        and transform.color_space == CHANNEL_COLOR_SPACES.get(channels)
    )


def parse_icc_transform(profile: bytes) -> IccTransform:
    return parse_icc_transform_cached(bytes(profile))


@cites("ICC.1", rule="read an ICC profile's data colour space, channels and PCS")
@lru_cache(maxsize=32)
def parse_icc_transform_cached(profile: bytes) -> IccTransform:
    try:
        info = imagecodecs.cms_info(profile)
    except imagecodecs.CmsError as error:
        raise IccProfileError("unsupported or malformed ICC profile") from error
    color_space = INTERNAL_COLOR_SPACE_NAMES.get(str(info.get("colorspace") or ""))
    channels = int(info.get("channels") or 0)
    if color_space is None or channels < 1:
        raise IccProfileError("unsupported or malformed ICC profile")
    if str(info.get("pcs") or "") not in INTERNAL_PCS_NAMES:
        raise IccProfileError("unsupported or malformed ICC profile")
    return IccTransform(
        profile=profile,
        color_space=color_space,
        input_channels=channels,
        digest=hashlib.sha256(profile).digest(),
    )
