# SPDX-License-Identifier: AGPL-3.0-only

"""ISO 32000-2 7.4: the errors a filter or predictor raises."""

from __future__ import annotations

from core_pdf.impl.spec.exceptions import PdfError, PdfParseError


class FilterError(PdfError):
    """A stream a filter cannot decode: damaged data (FilterParseError) or a filter, or a
    parameter of one, that core does not implement (FilterUnsupportedError). It is a
    PdfError, so that catching PdfError catches every failure to read a file."""


class FilterParseError(FilterError, PdfParseError, ValueError):
    """Data a filter cannot decode. It is a PdfParseError too, so that what tolerates a damaged
    object tolerates a damaged stream."""


class FilterUnsupportedError(FilterError):
    pass


class FilterLimitError(FilterUnsupportedError):
    """A stream that decodes to more than this reader takes: the data may be sound, so it is
    not a FilterParseError, and it is a FilterUnsupportedError to what catches those."""


class PredictorError(ValueError):
    pass


class UnsupportedPngFilterError(PredictorError):
    pass


__all__ = (
    "FilterError",
    "FilterLimitError",
    "FilterParseError",
    "FilterUnsupportedError",
    "PredictorError",
    "UnsupportedPngFilterError",
)
