# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from enum import IntEnum
from typing import TYPE_CHECKING, Any

lazy import numpy

from core_pdf.impl.base.caches import BoundedDict
from core_pdf.impl.base.geometry import clamp01
from core_pdf.impl.graphics.device_profiles import cmyk_floats_to_srgb, component_byte
from core_pdf.impl.spec.s_07_syntax_primitives.coercion import is_pdf_number
from core_pdf.impl.spec.s_11_transparency.blend import (
    BLEND_MODES,
    BlendMode,
    blend_colors,
    revised_blending,
)
from core_pdf.impl.spec.standards import PdfVersion, SemanticContext
lazy from core_pdf_cythonized._blend_visible import blend_visible_rgba

if TYPE_CHECKING:
    from core_pdf.impl.render.raster_lookahead import Lookahead

RASTER_NUMPY_SPAN_MIN_PIXELS = 32


class BlendOp(IntEnum):
    """Each standard blend mode, its value the mode's index in BLEND_MODES: the blend code
    the compiled kernels take. BACKDROP and SOURCE are no PDF blend modes but B(cb, cs) = cb
    and B(cb, cs) = cs, which the K component of a CMYK colour takes under Hue, Saturation
    and Color, and under Luminosity (ISO 32000-2 11.3.5.3); SOURCE, unlike NORMAL, blends.
    UNSUPPORTED stands for a name core does not know, which paints as Normal."""

    NORMAL = 0
    MULTIPLY = 1
    SCREEN = 2
    COLOR_DODGE = 3
    COLOR_BURN = 4
    OVERLAY = 5
    DARKEN = 6
    LIGHTEN = 7
    HARD_LIGHT = 8
    SOFT_LIGHT = 9
    DIFFERENCE = 10
    EXCLUSION = 11
    HUE = 12
    SATURATION = 13
    COLOR = 14
    LUMINOSITY = 15
    BACKDROP = 16
    SOURCE = 17
    UNSUPPORTED = 18


BLEND_OPS: dict[str, BlendOp] = {
    mode.lower(): BlendOp(code) for code, mode in enumerate(BLEND_MODES)
}
# The specification's name of each supported op.
BLEND_OP_MODES: dict[BlendOp, BlendMode] = {
    BlendOp(code): mode for code, mode in enumerate(BLEND_MODES)
}
KERNEL_BLEND_CODES = (*range(len(BLEND_MODES)), BlendOp.BACKDROP.value, BlendOp.SOURCE.value, 0)
# The op that blends the K component of a CMYK colour painted in op: the backdrop's K for
# Hue, Saturation and Color, the source's for Luminosity, and op itself for any other.
BLACK_BLEND_OPS: dict[BlendOp, BlendOp] = {
    BlendOp.HUE: BlendOp.BACKDROP,
    BlendOp.SATURATION: BlendOp.BACKDROP,
    BlendOp.COLOR: BlendOp.BACKDROP,
    BlendOp.LUMINOSITY: BlendOp.SOURCE,
}


def blend_op(name: object, *, casefold: bool = False) -> BlendOp | None:
    if not isinstance(name, str):
        return None
    return BLEND_OPS.get(name.casefold() if casefold else name.lower(), BlendOp.UNSUPPORTED)


def kernel_blend_code(op: BlendOp | None) -> int:
    return 0 if op is None else KERNEL_BLEND_CODES[op]


def declared_blend(name: str | None) -> str | None:
    return None if name == "Normal" else name


FALLBACK_BLEND_CONTEXT = SemanticContext(PdfVersion(2, 0))


def blend_context(context: SemanticContext | None) -> SemanticContext:
    if context is None or context.version is None or not context.version.recognized:
        return FALLBACK_BLEND_CONTEXT
    return context


def blend_normal_solid_array_numpy(
    target: numpy.ndarray[Any, numpy.dtype[numpy.uint8]], rgba: tuple[int, int, int, int]
) -> None:
    sr, sg, sb, sa = rgba
    if sa <= 0 or target.size == 0:
        return
    if sa >= 255:
        target[...] = rgba
        return
    if not numpy.any(target[..., 3]):
        target[..., :3] = (sr, sg, sb)
        target[..., 3] = sa
        return
    source_alpha = sa / 255.0
    inverse_source_alpha = 1.0 - source_alpha
    if numpy.all(target[..., 3] == 255):
        destination_rgb = target[..., :3].astype(numpy.float32)
        destination_rgb[..., 0] = numpy.rint(
            sr * source_alpha + destination_rgb[..., 0] * inverse_source_alpha
        )
        destination_rgb[..., 1] = numpy.rint(
            sg * source_alpha + destination_rgb[..., 1] * inverse_source_alpha
        )
        destination_rgb[..., 2] = numpy.rint(
            sb * source_alpha + destination_rgb[..., 2] * inverse_source_alpha
        )
        target[..., :3] = numpy.clip(destination_rgb, 0.0, 255.0).astype(numpy.uint8)
        return

    destination_float = target.astype(numpy.float32)
    destination_alpha = destination_float[..., 3] / 255.0
    output_alpha = source_alpha + destination_alpha * inverse_source_alpha
    destination_rgb = destination_float[..., :3]
    destination_rgb[..., 0] = (
        sr * source_alpha + destination_rgb[..., 0] * destination_alpha * inverse_source_alpha
    ) / output_alpha
    destination_rgb[..., 1] = (
        sg * source_alpha + destination_rgb[..., 1] * destination_alpha * inverse_source_alpha
    ) / output_alpha
    destination_rgb[..., 2] = (
        sb * source_alpha + destination_rgb[..., 2] * destination_alpha * inverse_source_alpha
    ) / output_alpha
    destination_float[..., 3] = numpy.rint(output_alpha * 255.0)
    numpy.rint(destination_float, out=destination_float)
    numpy.clip(destination_float, 0.0, 255.0, out=destination_float)
    target[...] = destination_float.astype(numpy.uint8)


def blend_channels_f64(
    src_r: numpy.ndarray | float,
    src_g: numpy.ndarray | float,
    src_b: numpy.ndarray | float,
    src_a: numpy.ndarray | float,
    dr: numpy.ndarray,
    dg: numpy.ndarray,
    db: numpy.ndarray,
    da: numpy.ndarray,
    mode: BlendOp | None,
    *,
    semantic_context: SemanticContext | None = None,
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    one_minus_src_a = 1.0 - src_a
    dst_a = da / 255.0
    if mode is BlendOp.MULTIPLY:
        src_r = src_r * (1.0 - dst_a) + dst_a * (src_r * (dr / 255.0))
        src_g = src_g * (1.0 - dst_a) + dst_a * (src_g * (dg / 255.0))
        src_b = src_b * (1.0 - dst_a) + dst_a * (src_b * (db / 255.0))
    elif mode is BlendOp.SCREEN:
        src_r = src_r * (1.0 - dst_a) + dst_a * (1.0 - (1.0 - src_r) * (1.0 - dr / 255.0))
        src_g = src_g * (1.0 - dst_a) + dst_a * (1.0 - (1.0 - src_g) * (1.0 - dg / 255.0))
        src_b = src_b * (1.0 - dst_a) + dst_a * (1.0 - (1.0 - src_b) * (1.0 - db / 255.0))
    elif mode is BlendOp.BACKDROP:
        src_r = src_r * (1.0 - dst_a) + dst_a * (dr / 255.0)
        src_g = src_g * (1.0 - dst_a) + dst_a * (dg / 255.0)
        src_b = src_b * (1.0 - dst_a) + dst_a * (db / 255.0)
    elif mode is BlendOp.SOURCE:
        src_r = src_r * (1.0 - dst_a) + dst_a * src_r
        src_g = src_g * (1.0 - dst_a) + dst_a * src_g
        src_b = src_b * (1.0 - dst_a) + dst_a * src_b
    elif mode is not None and mode is not BlendOp.NORMAL and mode is not BlendOp.UNSUPPORTED:
        blend_r, blend_g, blend_b = blend_colors(
            (dr / 255.0, dg / 255.0, db / 255.0),
            (src_r, src_g, src_b),
            BLEND_OP_MODES[mode],
            context=blend_context(semantic_context),
        )
        src_r = src_r * (1.0 - dst_a) + dst_a * blend_r
        src_g = src_g * (1.0 - dst_a) + dst_a * blend_g
        src_b = src_b * (1.0 - dst_a) + dst_a * blend_b
    out_a = src_a + dst_a * one_minus_src_a
    safe_out_a = numpy.where(out_a > 0.0, out_a, 1.0)
    out_r = numpy.round(((src_r * 255.0) * src_a + dr * dst_a * one_minus_src_a) / safe_out_a)
    out_g = numpy.round(((src_g * 255.0) * src_a + dg * dst_a * one_minus_src_a) / safe_out_a)
    out_b = numpy.round(((src_b * 255.0) * src_a + db * dst_a * one_minus_src_a) / safe_out_a)
    out_a_i = numpy.round(out_a * 255.0)
    transparent = out_a <= 0.0
    out_r = numpy.where(transparent, 0.0, out_r)
    out_g = numpy.where(transparent, 0.0, out_g)
    out_b = numpy.where(transparent, 0.0, out_b)
    out_a_i = numpy.where(transparent, 0.0, out_a_i)
    return out_r, out_g, out_b, out_a_i


def blend_solid_array_numpy(
    target: numpy.ndarray[Any, numpy.dtype[numpy.uint8]],
    rgba: tuple[int, int, int, int],
    mode: BlendOp | None,
    *,
    semantic_context: SemanticContext | None = None,
) -> None:
    sr, sg, sb, sa = rgba
    if sa <= 0 or target.size == 0:
        return
    if sa >= 255 and mode is None:
        target[..., 0] = sr
        target[..., 1] = sg
        target[..., 2] = sb
        target[..., 3] = 255
        return
    dr = target[..., 0].astype(numpy.float64)
    dg = target[..., 1].astype(numpy.float64)
    db = target[..., 2].astype(numpy.float64)
    da = target[..., 3].astype(numpy.float64)
    out_r, out_g, out_b, out_a_i = blend_channels_f64(
        sr / 255.0,
        sg / 255.0,
        sb / 255.0,
        sa / 255.0,
        dr,
        dg,
        db,
        da,
        mode,
        semantic_context=semantic_context,
    )
    target[..., 0] = numpy.clip(out_r, 0.0, 255.0).astype(numpy.uint8)
    target[..., 1] = numpy.clip(out_g, 0.0, 255.0).astype(numpy.uint8)
    target[..., 2] = numpy.clip(out_b, 0.0, 255.0).astype(numpy.uint8)
    target[..., 3] = numpy.clip(out_a_i, 0.0, 255.0).astype(numpy.uint8)


def composite_blended_group_numpy(
    destination: numpy.ndarray[Any, numpy.dtype[numpy.uint8]],
    source: numpy.ndarray[Any, numpy.dtype[numpy.uint8]],
    source_alpha_scale: float | None,
    target_alpha_scale: float | None,
    mode: BlendOp | None,
    *,
    semantic_context: SemanticContext | None = None,
) -> None:
    if destination.size == 0:
        return
    source_alpha = source[..., 3].astype(numpy.float64)
    if source_alpha_scale is not None:
        source_alpha = numpy.clip(numpy.rint(source_alpha * source_alpha_scale), 0.0, 255.0)
    if target_alpha_scale is not None:
        source_alpha = numpy.clip(numpy.rint(source_alpha * target_alpha_scale), 0.0, 255.0)
    visible = source_alpha > 0.0
    if not numpy.any(visible):
        return
    dr = destination[..., 0][visible].astype(numpy.float64)
    dg = destination[..., 1][visible].astype(numpy.float64)
    db = destination[..., 2][visible].astype(numpy.float64)
    da = destination[..., 3][visible].astype(numpy.float64)
    out_r, out_g, out_b, out_a_i = blend_channels_f64(
        source[..., 0][visible].astype(numpy.float64) / 255.0,
        source[..., 1][visible].astype(numpy.float64) / 255.0,
        source[..., 2][visible].astype(numpy.float64) / 255.0,
        source_alpha[visible] / 255.0,
        dr,
        dg,
        db,
        da,
        mode,
        semantic_context=semantic_context,
    )
    for channel, values in ((0, out_r), (1, out_g), (2, out_b), (3, out_a_i)):
        destination[..., channel][visible] = numpy.clip(values, 0.0, 255.0).astype(numpy.uint8)


def color_component(value: Any, default: int = 0) -> int:
    if type(value) is bool:
        return default
    try:
        return component_byte(float(value))
    except TypeError, ValueError:
        return default


def resolve_constant_alpha(opacity: object, soft_mask_alpha: object) -> float:
    return (float(opacity) if is_pdf_number(opacity) else 1.0) * (
        float(soft_mask_alpha) if is_pdf_number(soft_mask_alpha) else 1.0
    )


def blend_visible_pixels(
    destination: numpy.ndarray[Any, numpy.dtype[numpy.uint8]],
    visible: numpy.ndarray[Any, numpy.dtype[numpy.bool_]],
    red: float | numpy.ndarray[Any, numpy.dtype[numpy.float64]],
    green: float | numpy.ndarray[Any, numpy.dtype[numpy.float64]],
    blue: float | numpy.ndarray[Any, numpy.dtype[numpy.float64]],
    alpha: numpy.ndarray[Any, numpy.dtype[numpy.float64]],
    blend_mode: BlendOp | None,
    *,
    semantic_context: SemanticContext | None = None,
) -> None:
    code = kernel_blend_code(blend_mode)
    revised = (
        revised_blending(blend_context(semantic_context))
        if code in {BlendOp.COLOR_DODGE, BlendOp.COLOR_BURN}
        else True
    )
    blend_visible_rgba(
        destination, visible.view(numpy.uint8), red, green, blue, alpha, code, revised
    )


COLOR_RGBA_CACHE_LIMIT = 4096
COLOR_RGBA_CACHE: BoundedDict[tuple[tuple[float, ...], object, type], tuple[int, int, int, int]] = (
    BoundedDict(COLOR_RGBA_CACHE_LIMIT)
)


def color_rgba(
    color: Any, opacity: Any, ahead: Lookahead | None = None
) -> tuple[int, int, int, int]:
    """The sRGB bytes and alpha color paints as. ahead: the raster painting it, which converts
    the DeviceCMYK colours it is yet to paint along with one that is not converted yet."""
    if type(color) is not tuple:
        return convert_color_rgba(color, opacity, ahead)
    for component in color:
        if type(component) is not float:
            return convert_color_rgba(color, opacity, ahead)
    key = (color, opacity, type(opacity))
    try:
        return COLOR_RGBA_CACHE[key]
    except KeyError:
        pass
    except TypeError:
        return convert_color_rgba(color, opacity, ahead)
    return COLOR_RGBA_CACHE.put(key, convert_color_rgba(color, opacity, ahead))


def opacity_alpha(opacity: Any) -> int:
    return color_component(opacity, 255) if is_pdf_number(opacity) else 255


def convert_color_rgba(
    color: Any, opacity: Any, ahead: Lookahead | None = None
) -> tuple[int, int, int, int]:
    alpha = opacity_alpha(opacity)
    if isinstance(color, (list, tuple)) and color:
        if len(color) == 1:
            gray = color_component(color[0])
            return gray, gray, gray, alpha
        if len(color) == 4:
            try:
                cyan, magenta, yellow, black = (clamp01(float(c)) for c in color)
            except TypeError, ValueError:
                return 0, 0, 0, alpha
            if ahead is not None:
                ahead.convert_color(cyan, magenta, yellow, black)
            red, green, blue = cmyk_floats_to_srgb(cyan, magenta, yellow, black)
            return red, green, blue, alpha
        rgb = [color_component(c) for c in color[:3]]
        while len(rgb) < 3:
            rgb.append(rgb[-1] if rgb else 0)
        return rgb[0], rgb[1], rgb[2], alpha
    return 0, 0, 0, alpha


def scale_rgba_alpha(
    rgba: tuple[int, int, int, int], alpha_scale: Any
) -> tuple[int, int, int, int]:
    return (rgba[0], rgba[1], rgba[2], max(0, min(255, int(round(rgba[3] * float(alpha_scale))))))
