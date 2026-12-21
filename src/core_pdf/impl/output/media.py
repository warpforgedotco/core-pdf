# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Self

from core_pdf.impl.base.types import Rectangle


@dataclass(frozen=True, slots=True)
class DrawingRecord:
    kind: str
    seqno: int
    fill: tuple[float, ...] | None
    fill_pattern: Mapping[object, object] | None = None
    fill_opacity: float | None = None
    stroke_color: tuple[float, ...] | None = None
    stroke_pattern: Mapping[object, object] | None = None
    stroke_opacity: float | None = None
    line_width: float = 1.0
    line_cap: int = 0
    line_join: int = 0
    dash_pattern: tuple[list[float], float] | None = None
    fill_rule: str = "nonzero"
    blend_mode: str | None = None
    soft_mask_alpha: float | None = None
    raw_data: bytes | memoryview | None = None
    dictionary: Mapping[object, object] | None = None
    image_source: object | None = None
    image_clip: Rectangle | None = None
    path: object | None = None
    items: tuple[object, ...] = ()
    rect: Rectangle | None = None

    @classmethod
    def from_captured(cls, source: object, **overrides: object) -> Self:
        values = {name: getattr(source, name) for name in DRAWING_FIELD_NAMES}
        values.update(overrides)
        return cls(**values)


DRAWING_FIELD_NAMES: tuple[str, ...] = tuple(field.name for field in fields(DrawingRecord))


@dataclass(frozen=True, slots=True)
class ImageMetadata:
    width: int
    height: int
    channels: int
    color_model: str
    alpha: bool
    stride: int
    source_rect: Rectangle
    transform: object | None
    clipping: Rectangle | None


@dataclass(frozen=True, slots=True)
class ImageRecord(DrawingRecord):
    data: object | None = None
    image_metadata: ImageMetadata | None = None


__all__ = ("DRAWING_FIELD_NAMES", "DrawingRecord", "ImageMetadata", "ImageRecord")
