# SPDX-License-Identifier: AGPL-3.0-only

"""Check what an image draws when its mask, its data or its palette is not the plain case.

Each case is a blue page 40 by 40 under an image of a few samples drawn over all of it, so
a sample is a square of pixels, and the middle of each square must be the colour named. The
diagnostics the document records must be the ones named too: none for a file with nothing
wrong.

- An image's Mask stream (ISO 32000-2 8.9.6.3) is an image mask laid over the image: where
  it would paint, the image shows, and where it would not, the page does. Its own Decode
  says which sample value paints, and it has its own size, which need not be the image's.
  A Mask that is not an image mask is read as the image it is, its light samples showing
  the image, and one whose data ends early masks nothing where the data is missing; both
  are what MuPDF draws, and both are recorded.
- An image whose data ends before its last sample is drawn as far as the data goes, with
  the samples that are missing as zeros, at 8 bits a component and at 1.
- An Indexed colour space (8.6.6.3) whose lookup has fewer entries than its hival says, or
  whose hival is over 255, uses the entries that are there: the others are zeros, which is
  black in DeviceRGB, as an image's sample and as a fill's colour.

uv run --all-packages python scripts/check_image_samples.py
"""

from __future__ import annotations

import sys

from core_pdf import PdfDocument

SIZE = 40
NEAR = 1

RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

IMAGE = b"/Type/XObject/Subtype/Image"
RGB = IMAGE + b"/Width 2/Height 2/BitsPerComponent 8/ColorSpace/DeviceRGB"
MASK = IMAGE + b"/Width 2/Height 2/BitsPerComponent 1/ImageMask true"
# Four entries, where a hival of 255 asks for 256.
PALETTE = b"<ff0000 00ff00 0000ff ffffff>"

type Color = tuple[int, int, int]
type Notes = set[tuple[str, str]]


def stream(dictionary: bytes, data: bytes) -> bytes:
    return b"<<%b/Length %d>>\nstream\n%b\nendstream" % (dictionary, len(data), data)


def document(content: bytes, resources: bytes, objects: dict[int, bytes]) -> bytes:
    """A blue page under content, whose resources are resources."""
    bodies = {
        1: b"<</Type/Catalog/Pages 2 0 R>>",
        2: b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        3: b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d %d]/Contents 4 0 R/Resources<<%b>>>>"
        % (SIZE, SIZE, resources),
        4: stream(b"", b"0 0 1 rg 0 0 %d %d re f " % (SIZE, SIZE) + content),
        **objects,
    }
    data = b"%PDF-1.7\n"
    offsets = {}
    for number, body in sorted(bodies.items()):
        offsets[number] = len(data)
        data += b"%d 0 obj\n%b\nendobj\n" % (number, body)
    size = max(bodies) + 1
    table = b"".join(b"%010d 00000 n \n" % offsets[number] for number in range(1, size))
    return (
        data
        + b"xref\n0 %d\n0000000000 65535 f \n%b" % (size, table)
        + b"trailer\n<</Root 1 0 R/Size %d>>\nstartxref\n%d\n%%%%EOF\n" % (size, len(data))
    )


def imaged(image: bytes, *others: bytes) -> bytes:
    """A page that draws image, object 5, over all of it; others are objects 6 and on."""
    objects = {5: image} | {6 + index: other for index, other in enumerate(others)}
    content = b"q %d 0 0 %d 0 0 cm /X Do Q" % (SIZE, SIZE)
    return document(content, b"/XObject<</X 5 0 R>>", objects)


def filled(space: bytes, index: int) -> bytes:
    """A page filled with the colour index of space."""
    content = b"/CS0 cs %d sc 0 0 %d %d re f" % (index, SIZE, SIZE)
    return document(content, b"/ColorSpace<</CS0 %b>>" % space, {})


def drawn(data: bytes, side: int) -> tuple[list[Color], Notes]:
    """The colours at the middles of side by side squares of the page, row by row from the
    top, and the kind and context of each diagnostic drawing it recorded."""
    with PdfDocument.open(data) as opened:
        raster = opened.pages[0].render().rasterize()
        pixels = bytes(raster.pixels)
        channels = len(pixels) // (raster.width * raster.height)
        colours = []
        for row in range(side):
            for column in range(side):
                x = (2 * column + 1) * raster.width // (2 * side)
                y = (2 * row + 1) * raster.height // (2 * side)
                at = (y * raster.width + x) * channels
                colours.append((pixels[at], pixels[at + 1], pixels[at + 2]))
        return colours, {(entry.kind, entry.context) for entry in opened.diagnostics}


def bits(*rows: str) -> bytes:
    """Rows of 1-bit samples, each padded to a byte."""
    return b"".join(int(row.ljust(8, "0"), 2).to_bytes(1) for row in rows)


def cases() -> dict[str, tuple[bytes, list[Color], Notes]]:
    """Each case's file, the colours of its squares, and the diagnostics it must record."""
    red = bytes(RED) * 4
    masked = stream(RGB + b"/Mask 6 0 R", red)
    cut: Notes = {("malformed", "image")}
    short: Notes = {("malformed", "color-space")}
    indexed = IMAGE + b"/Width 2/Height 2/BitsPerComponent 8/ColorSpace[/Indexed/DeviceRGB "
    gray = IMAGE + b"/Width 2/Height 2/BitsPerComponent 8/ColorSpace/DeviceGray"
    levels = [(200, 200, 200), (150, 150, 150), (100, 100, 100), (50, 50, 50)]
    return {
        "an image whose data is whole": (
            imaged(stream(gray, bytes((200, 150, 100, 50)))),
            levels,
            set(),
        ),
        "a Mask stream": (
            imaged(masked, stream(MASK, bits("01", "10"))),
            [RED, BLUE, BLUE, RED],
            set(),
        ),
        "a Mask stream with a Decode of its own": (
            imaged(masked, stream(MASK + b"/Decode[1 0]", bits("01", "10"))),
            [BLUE, RED, RED, BLUE],
            set(),
        ),
        "a Mask stream of more samples than its image": (
            imaged(
                masked,
                stream(
                    IMAGE + b"/Width 4/Height 4/BitsPerComponent 1/ImageMask true",
                    bits("0111", "1011", "1101", "1110"),
                ),
            ),
            [RED if row == column else BLUE for row in range(4) for column in range(4)],
            set(),
        ),
        "a Mask stream that is not an image mask": (
            imaged(
                masked,
                stream(
                    IMAGE + b"/Width 2/Height 2/BitsPerComponent 1/ColorSpace/DeviceGray",
                    bits("01", "10"),
                ),
            ),
            [BLUE, RED, RED, BLUE],
            cut,
        ),
        "a Mask stream without its last row": (
            imaged(masked, stream(MASK, bits("01"))),
            [RED, BLUE, RED, RED],
            cut,
        ),
        "an 8-bit image without its last sample": (
            imaged(stream(gray, bytes((200, 150, 100)))),
            [*levels[:3], BLACK],
            cut,
        ),
        "an 8-bit image of three components without its last row": (
            imaged(stream(RGB, bytes(RED + GREEN))),
            [RED, GREEN, BLACK, BLACK],
            cut,
        ),
        "a 1-bit image without its last row": (
            imaged(
                stream(
                    IMAGE + b"/Width 2/Height 2/BitsPerComponent 1/ColorSpace/DeviceGray",
                    bits("10"),
                )
            ),
            [WHITE, BLACK, BLACK, BLACK],
            cut,
        ),
        "an Indexed image whose lookup is whole": (
            imaged(stream(indexed + b"3 %b]" % PALETTE, bytes((0, 1, 2, 3)))),
            [RED, GREEN, BLUE, WHITE],
            set(),
        ),
        "an Indexed image of four entries and a hival of 255": (
            imaged(stream(indexed + b"255 %b]" % PALETTE, bytes((0, 1, 3, 4)))),
            [RED, GREEN, WHITE, BLACK],
            short,
        ),
        "an Indexed image with a hival of 300": (
            imaged(stream(indexed + b"300 %b]" % PALETTE, bytes((2, 3, 4, 255)))),
            [BLUE, WHITE, BLACK, BLACK],
            short,
        ),
        "an Indexed fill of four entries and a hival of 255": (
            filled(b"[/Indexed/DeviceRGB 255 %b]" % PALETTE, 1),
            [GREEN],
            short,
        ),
        "an Indexed fill past the entries of its lookup": (
            filled(b"[/Indexed/DeviceRGB 255 %b]" % PALETTE, 9),
            [BLACK],
            short,
        ),
        "an Indexed fill with a hival of 300": (
            filled(b"[/Indexed/DeviceRGB 300 <ff0000 00ff00>]", 1),
            [GREEN],
            short,
        ),
    }


def near(first: Color, second: Color) -> bool:
    return all(abs(a - b) <= NEAR for a, b in zip(first, second, strict=True))


def main() -> int:
    failures = []
    for name, (data, wanted, notes) in cases().items():
        side = round(len(wanted) ** 0.5)
        colours, recorded = drawn(data, side)
        if not all(near(colour, want) for colour, want in zip(colours, wanted, strict=True)):
            failures.append(f"{name}: drawn {colours}, {wanted} wanted")
        if recorded != notes:
            failures.append(f"{name}: recorded {sorted(recorded)}, {sorted(notes)} wanted")
    for failure in failures:
        print(failure)
    print(f"{len(cases())} images and fills: {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
