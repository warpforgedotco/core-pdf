# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from contextlib import suppress
from typing import Any

from core_pdf.impl.base.types import PdfName, PdfReference
from core_pdf.impl.base.values import lenient_int, recover_pdf_name
from core_pdf.impl.graphics.filter_registry import (
    CCITT_FILTERS,
    FILTER_NAME_ALIASES,
    PREDICTOR_FILTERS,
)
from core_pdf.impl.spec.s_07_filters import decode_spec
from core_pdf.impl.spec.s_07_filters.decode_spec import FilterStep, StreamDecodeSpec
from core_pdf.impl.spec.s_07_filters.errors import FilterParseError
from core_pdf.impl.spec.s_07_syntax_primitives.coercion import is_pdf_null


class FilterParams(decode_spec.FilterParams):
    __slots__ = ()

    @classmethod
    def from_parms(cls, parms: object) -> FilterParams:
        if not isinstance(parms, dict):
            if is_pdf_null(parms) or isinstance(parms, PdfReference):
                return cls()
            raise ValueError("invalid DecodeParms dictionary")
        normalized = dict(parms)
        integer_names = (
            "EarlyChange",
            "Predictor",
            "Columns",
            "Colors",
            "BitsPerComponent",
            "K",
            "Rows",
            "DamagedRowsBeforeError",
        )
        for name in integer_names:
            value = parms.get(name)
            if is_pdf_null(value):
                normalized.pop(name, None)
                continue
            if name == "DamagedRowsBeforeError" and type(value) is bool:
                normalized[name] = int(value)
                continue
            if not isinstance(value, (int, bytes, str)):
                raise ValueError(f"invalid DecodeParms {name}")
            parsed = lenient_int(value, None)
            if parsed is None:
                raise ValueError(f"invalid DecodeParms {name}")
            normalized[name] = parsed
        for name in ("BlackIs1", "EncodedByteAlign"):
            value = parms.get(name)
            if is_pdf_null(value):
                normalized.pop(name, None)
            elif type(value) is bool:
                normalized[name] = value
            elif value in (0, 1):
                normalized[name] = bool(value)
            else:
                raise ValueError(f"invalid DecodeParms {name}")
        if is_pdf_null(parms.get("JBIG2Globals")):
            normalized["JBIG2Globals"] = None
        return super().from_parms(normalized)


def filter_params(parms: object) -> FilterParams:
    return parms if type(parms) is FilterParams else FilterParams.from_parms(parms)


def with_ccitt_image_rows(parms: object, dictionary: object) -> object:
    """parms with the image's Height for its Rows, where it gives none: a Rows that is
    absent or 0 leaves the height to the data's end (ISO 32000-2 Table 11), and an image
    says what its height is."""
    if type(parms) is FilterParams:
        return parms
    height = dictionary.get("Height") if isinstance(dictionary, dict) else None
    if is_pdf_null(height):
        return parms
    if is_pdf_null(parms):
        return {"Rows": height}
    if not isinstance(parms, dict):
        return parms
    rows = parms.get("Rows")
    if not is_pdf_null(rows) and lenient_int(rows, None) != 0:
        return parms
    updated = dict(parms)
    updated["Rows"] = height
    return updated


PARAMETERIZED_FILTERS = PREDICTOR_FILTERS | CCITT_FILTERS | {"JBIG2Decode"}
# The entries that describe the rows a predictor works on (ISO 32000-2 Table 8).
PREDICTOR_ROW_ENTRIES = ("Columns", "Colors", "BitsPerComponent")


def without_unused_row_entries(parms: object) -> object:
    """The parameters of a Flate or LZW filter without the entries that describe a
    predictor's rows, when they name no predictor (Predictor absent or 1). Those entries
    say nothing then, so a value no row can have, a Columns of 0, is no reason to lose the
    stream, which MuPDF, poppler and qpdf all read."""
    if not isinstance(parms, dict):
        return parms
    predictor = parms.get("Predictor")
    if not (is_pdf_null(predictor) or lenient_int(predictor, None) == 1):
        return parms
    if not any(name in parms for name in PREDICTOR_ROW_ENTRIES):
        return parms
    return {key: value for key, value in parms.items() if key not in PREDICTOR_ROW_ENTRIES}


SINGLE_FILTER_SPECS: dict[PdfName, StreamDecodeSpec] = {}


def normalize_stream_decode_spec(dictionary: object) -> StreamDecodeSpec:
    if not isinstance(dictionary, dict):
        raise FilterParseError("invalid stream dictionary")
    # A lone filter name without parameters decodes the same way in every stream.
    only_filter = dictionary.get("Filter")
    if (
        type(only_filter) is PdfName
        and is_pdf_null(dictionary.get("DecodeParms"))
        and is_pdf_null(dictionary.get("FDecodeParms"))
        and is_pdf_null(dictionary.get("DP"))
    ):
        spec = SINGLE_FILTER_SPECS.get(only_filter)
        if spec is None:
            spec = decode_spec_for(dictionary)
            if len(SINGLE_FILTER_SPECS) < 64 and not any(
                step.name in CCITT_FILTERS for step in spec.steps
            ):
                SINGLE_FILTER_SPECS[only_filter] = spec
        return spec
    return decode_spec_for(dictionary)


def decode_spec_for(dictionary: dict[Any, Any]) -> StreamDecodeSpec:
    raw_filters = dictionary.get("Filter")
    if is_pdf_null(raw_filters):
        raw_filters = dictionary.get("FFilter")
    if is_pdf_null(raw_filters):
        raw_filters = dictionary.get("F")
    if is_pdf_null(raw_filters):
        filters: list[object] = []
    else:
        filters = list(raw_filters) if isinstance(raw_filters, (list, tuple)) else [raw_filters]
    parms_raw = dictionary.get("DecodeParms")
    if is_pdf_null(parms_raw):
        parms_raw = dictionary.get("FDecodeParms")
    if is_pdf_null(parms_raw):
        parms_raw = dictionary.get("DP")
    raw_param_items = list(parms_raw) if isinstance(parms_raw, (list, tuple)) else None

    names: list[str] = []
    kept_filter_indexes: list[int] = []
    for filter_index, item in enumerate(filters):
        if is_pdf_null(item) or recover_pdf_name(item) == "null":
            continue
        name = recover_pdf_name(item)
        if name is None:
            raise FilterParseError("invalid stream decode filter")
        name = FILTER_NAME_ALIASES.get(name.lower(), name)
        names.append(name)
        kept_filter_indexes.append(filter_index)

    if is_pdf_null(parms_raw) or recover_pdf_name(parms_raw) == "null":
        decode_parms: list[object] = []
    elif raw_param_items is not None:
        decode_parms = [
            None if is_pdf_null(item) or recover_pdf_name(item) == "null" else item
            for item in raw_param_items
        ]
        if len(decode_parms) >= len(filters):
            decode_parms = [
                decode_parms[index] for index in kept_filter_indexes if index < len(decode_parms)
            ]
    else:
        if len(names) > 1:
            raise FilterParseError("invalid stream decode parameters")
        decode_parms = [parms_raw]

    if not names:
        decode_parms = []

    if isinstance(parms_raw, (list, tuple)) and len(decode_parms) < len(names):
        decode_parms.extend([None] * (len(names) - len(decode_parms)))

    if isinstance(parms_raw, (list, tuple)) and len(decode_parms) > len(names):
        decode_parms = decode_parms[: len(names)]

    steps: list[FilterStep] = []
    for index, filter_name in enumerate(names):
        parms = decode_parms[index] if decode_parms else None
        if filter_name in CCITT_FILTERS:
            parms = with_ccitt_image_rows(parms, dictionary)
        elif filter_name in PREDICTOR_FILTERS:
            parms = without_unused_row_entries(parms)
        if filter_name in PARAMETERIZED_FILTERS and type(parms) is not FilterParams:
            with suppress(Exception):
                parms = FilterParams.from_parms(parms)
        steps.append(FilterStep(filter_name, parms))
    return StreamDecodeSpec(tuple(steps))
