# SPDX-License-Identifier: AGPL-3.0-only

from collections.abc import Callable, Sequence
from typing import Any

def plumber_char_dicts(
    glyphs: Sequence[Any],
    marks: Sequence[Any],
    skipped: set[int],
    ligatures: dict[int, Any],
    embedded_unusable: Callable[[Any], bool],
    glyph_text: Callable[[Any], str],
    normalized_width: Callable[[Any, str | None], float],
    descent_of: Callable[[Any], float],
    font_name: Callable[[Any], Any],
    ctm: tuple[float, ...],
    page_number: int,
    media_x0_value: float,
    media_top_value: float,
    page_height_value: float,
    doctop_value: float,
    nfc: bool,
) -> list[dict[str, Any]]: ...
def ligature_overrides(
    glyphs: Sequence[Any],
    plan_of: Callable[[Any], tuple[str, str] | None],
    override_at: Callable[[tuple[Any, ...], int, tuple[str, str], dict[int, Any], set[int]], None],
) -> tuple[dict[int, Any], set[int]]: ...
def no_char() -> object: ...
def run_matrices(
    matrices: dict[int, Any], start: int, cursors: list[float], line_ctm: tuple[float, ...]
) -> None: ...
def run_marks(
    marks: list[Any],
    mark_type: type,
    start: int,
    linear: tuple[float, float, float, float],
    placed: list[float],
    before: tuple[Any, ...],
    after: tuple[Any, ...],
) -> None: ...
def place_glyphs(
    array: Sequence[Any],
    decode_glyphs: Callable[[bytes], Sequence[Any]],
    string_type: type,
    empty_text: str,
    decoder: Any,
    places: tuple[float, ...],
    widths: dict[tuple[Any, ...], float],
    decoder_widths: dict[int, tuple[Any, float]],
    width_of: Callable[[tuple[Any, ...]], float],
    show_run: Callable[[list[Any], list[str], list[float], list[float]], None],
    show_alone: Callable[[Any, str, float, float, float], float | None],
) -> float: ...
def pdfminer_chars(
    glyphs: Sequence[Any],
    glyph_matrices: dict[int, Any],
    strict_resources: bool,
    skipped: set[int],
    ligatures: dict[int, Any],
    embedded_unusable: Callable[[Any], bool],
    is_clipped: Callable[[dict[str, Any]], bool],
    glyph_text: Callable[[Any], str],
    projected_widths: Callable[[Any, int | None, str | None], tuple[float | None, float]],
    descent_of: Callable[[Any], float],
    font_name: Callable[[Any], Any],
    char_type: Callable[..., Any],
    empty_glyph_text: str,
) -> list[Any]: ...
