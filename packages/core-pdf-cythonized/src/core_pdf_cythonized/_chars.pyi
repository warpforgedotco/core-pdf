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
    runs: list[tuple[Any, ...]] | None = None,
    plan_of: Callable[[Any], tuple[str, str] | None] | None = None,
    probe_of: Callable[[tuple[Any, ...]], Any] | None = None,
    memo: tuple[dict[Any, Any], dict[Any, Any], dict[Any, Any]] | None = None,
    least_seqno: list[int] | None = None,
) -> list[dict[str, Any]]: ...
def direct_run_fits(glyphs: tuple[Any, ...], texts: list[str], glyph_type: type) -> bool: ...
def ligature_overrides(
    glyphs: Sequence[Any],
    plan_of: Callable[[Any], tuple[str, str] | None],
    override_at: Callable[[tuple[Any, ...], int, tuple[str, str], dict[int, Any], set[int]], None],
) -> tuple[dict[int, Any], set[int]]: ...
def no_char() -> object: ...
def run_matrices(
    matrices: dict[int, Any], start: int, cursors: list[float], line_ctm: tuple[float, ...]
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
    decoded_strings: dict[bytes, Any] | None = None,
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
    placed_type: type | None = None,
    probe_of: Callable[[tuple[Any, ...]], Any] | None = None,
    plan_of: Callable[[Any], tuple[str, str] | None] | None = None,
) -> list[Any]: ...
def pdfminer_line_breaks(
    chars: list[Any], line_overlap: float, char_margin: float, detect_vertical: object
) -> tuple[list[int], list[bool]] | None: ...
def pdfminer_line_items(
    chars: list[Any], word_margin: float, vertical_line: object, anno: Callable[[str], Any]
) -> tuple[bool, list[Any], tuple[float, float, float, float]] | None: ...
def pdfminer_text_boxes(
    lines: list[Any],
    margin: float,
    plane_bbox: tuple[float, float, float, float],
    horizontal_type: type,
    vertical_type: type,
) -> list[tuple[bool, list[Any], tuple[float, float, float, float]]] | None: ...
def plumber_words(
    chars: list[Any],
    x_tolerance: float,
    y_tolerance: float,
    keep_blank_chars: bool,
    split_at_punctuation: str,
    expansions: dict[str, str],
    line_dir: str,
    char_dir: str,
    line_dir_rotated: str,
    char_dir_rotated: str,
    mode: int,
    line_dir_render: str | None = None,
    layout: tuple[Any, ...] | None = None,
) -> Any: ...
def plumber_cell_chars(
    chars: list[Any],
    rows: list[
        tuple[tuple[float, float, float, float], list[tuple[float, float, float, float] | None]]
    ],
) -> list[list[list[Any] | None]] | None: ...
def plumber_clusters(
    xs: list[Any], values: list[Any], tolerance: float, preserve_order: bool
) -> list[list[Any]] | None: ...
