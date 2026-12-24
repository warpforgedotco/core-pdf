# SPDX-License-Identifier: AGPL-3.0-only

"""ISO 32000-2 Annex C: the limits this reader keeps to, which a caller may change.

The format bounds little (C.2 gives the largest integer and the longest name; 7.5.2 leaves
a file's size open), and the sizes that matter to a reader are numbers the file states: how
much a stream decodes to, how large an image is, how much content a page runs. Limits holds
the ones that are a choice rather than a fact of a format, with defaults that take any file
this reader can hold in memory. A document is opened with its own, and what reads its
streams and pages reads them under those: within(limits) sets them for the time a stream is
decoded or a page is read, and current_limits() is what a decoder asks.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass, fields


@dataclass(frozen=True, slots=True)
class Limits:
    """The limits a document is read under. Each is a positive integer."""

    # The bytes one filter may decode a stream to. Flate gives up to 1032 bytes for one and
    # LZW more, and filters nest, so with no limit a file of a few kilobytes asks for any
    # amount of memory. Past it a page's own content raises FilterLimitError, and an image,
    # a form or a font program is left out.
    max_decoded_bytes: int = 1 << 31
    # The samples an image may decode to, a JBIG2 image's pixels among them. A JPEG, JPEG
    # 2000, CCITT or JBIG2 image's size is a number in its header, and its decoder allocates
    # that whatever the data holds. Past it the image is left out.
    max_image_samples: int = 1 << 31
    # What the content streams a page invokes (forms, Type 3 glyphs, pattern cells) may cost
    # together: their bytes, and 1024 for each time one is entered. A form that draws a
    # form several times over, ten deep, is otherwise run as many times as the product.
    # Past it the streams not yet entered are not run.
    max_content_work: int = 1 << 28
    # The pixels a page may be drawn to when the caller of rasterize names no maximum. A
    # page's size is four numbers of its MediaBox and a UserUnit, and a raster of that
    # size is allocated before anything is drawn. Past it rasterize raises
    # PdfRasterTooLargeError.
    max_raster_pixels: int = 1 << 30

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field.name} must be a positive integer")


DEFAULT_LIMITS = Limits()

CURRENT: ContextVar[Limits] = ContextVar("core_pdf_limits", default=DEFAULT_LIMITS)


def current_limits() -> Limits:
    """The limits of the document being read, or the defaults outside one."""
    return CURRENT.get()


class within:  # noqa: N801 - read as a phrase: with within(limits):
    """The time something of a document is read under its limits."""

    __slots__ = ("limits", "token")

    def __init__(self, limits: Limits) -> None:
        self.limits = limits
        self.token: Token[Limits] | None = None

    def __enter__(self) -> Limits:
        self.token = CURRENT.set(self.limits)
        return self.limits

    def __exit__(self, *args: object) -> None:
        token = self.token
        if token is not None:
            self.token = None
            CURRENT.reset(token)


__all__ = ("DEFAULT_LIMITS", "Limits", "current_limits", "within")
