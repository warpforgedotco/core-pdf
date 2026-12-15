# SPDX-License-Identifier: AGPL-3.0-only

"""ISO 32000-2 7.4: the errors a filter or predictor raises."""

from __future__ import annotations

from core_pdf.impl.spec.exceptions import PdfParseError


class FilterError(Exception):
    pass


class FilterParseError(FilterError, PdfParseError, ValueError):
    """Data a filter cannot decode. It is a PdfParseError too, so that what tolerates a damaged
    object tolerates a damaged stream."""


class FilterUnsupportedError(FilterError):
    pass


class PredictorError(ValueError):
    pass


class UnsupportedPngFilterError(PredictorError):
    pass


__all__ = (
    "FilterError",
    "FilterParseError",
    "FilterUnsupportedError",
    "PredictorError",
    "UnsupportedPngFilterError",
)
