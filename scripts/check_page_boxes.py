# SPDX-License-Identifier: AGPL-3.0-only

"""Check that a page is the same whichever corners its boxes are given by.

ISO 32000-2 7.9.5 lets a rectangle name any two opposite corners, in either order. This writes
one page with its MediaBox, and a CropBox, given by each pair of corners, at each rotation, and
fails if its text, its boxes, its size or its pixels differ from those of the page whose boxes
start at the lower-left corner.

uv run --all-packages python scripts/check_page_boxes.py
"""

from __future__ import annotations

from itertools import product

from core_pdf import PdfDocument

CONTENT = b"BT /F 12 Tf 20 40 Td (Corners) Tj ET 20 60 50 20 re f"
MEDIA = (0, 0, 200, 100)
CROP = (10, 10, 190, 90)
# The lower-left corner first, then the other three.
ORDERS = ((0, 1, 2, 3), (0, 3, 2, 1), (2, 3, 0, 1), (2, 1, 0, 3))


def corners(box: tuple[int, ...], order: tuple[int, ...]) -> bytes:
    return b"[%d %d %d %d]" % tuple(box[index] for index in order)


def one_page(media: bytes, crop: bytes | None, rotation: int) -> bytes:
    bodies = (
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/Contents 4 0 R/Resources<</Font<</F 5 0 R>>>>"
        + b"/Rotate %d/MediaBox" % rotation
        + media
        + (b"" if crop is None else b"/CropBox" + crop)
        + b">>",
        b"<</Length %d>>\nstream\n%b\nendstream" % (len(CONTENT), CONTENT),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    )
    data = b"%PDF-1.7\n"
    rows = b""
    for number, body in enumerate(bodies, 1):
        rows += b"%010d 00000 n \n" % len(data)
        data += b"%d 0 obj\n%b\nendobj\n" % (number, body)
    size = len(bodies) + 1
    return (
        data
        + b"xref\n0 %d\n0000000000 65535 f \n%b" % (size, rows)
        + b"trailer\n<</Root 1 0 R/Size %d>>\nstartxref\n%d\n%%%%EOF\n" % (size, len(data))
    )


def reading(data: bytes) -> tuple[object, ...]:
    with PdfDocument.open(data) as document:
        page = document.pages[0]
        text = "".join(run.text for run in page.chars)
        boxes = (page.media_box, page.crop_box, page.trim_box, page.width, page.height)
        return text, boxes, bytes(page.render().rasterize().pixels)


def main() -> int:
    failures = []
    count = 0
    for rotation, cropped in product((0, 90, 180, 270), (False, True)):
        expected = reading(
            one_page(
                corners(MEDIA, ORDERS[0]), corners(CROP, ORDERS[0]) if cropped else None, rotation
            )
        )
        if expected[0] != "Corners":
            failures.append(f"rotation {rotation}: the plain page reads {expected[0]!r}")
        for media, crop in product(ORDERS, ORDERS if cropped else ORDERS[:1]):
            count += 1
            data = one_page(
                corners(MEDIA, media), corners(CROP, crop) if cropped else None, rotation
            )
            found = reading(data)
            if found != expected:
                failures.append(
                    f"rotation {rotation}, MediaBox {corners(MEDIA, media)!r}, "
                    f"CropBox {corners(CROP, crop) if cropped else None!r}: {found[:2]}"
                )
    print(f"{count} pages: {len(failures)} differ from the page with its corners in order")
    for failure in failures[:10]:
        print(failure)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
