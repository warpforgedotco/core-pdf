# SPDX-License-Identifier: AGPL-3.0-only

"""Check that a colour comes out the same by each route core has to it.

Some colours are found by one of two routes, chosen by something that should not change the
colour: an image's bit depth, or whether the page names a rendering intent. Each case draws
a colour by both and compares the pixels:

- an image preblended with its soft mask's Matte (ISO 32000-2 11.6.5.3), at 8 and at 16
  bits a component, in DeviceGray, DeviceRGB and DeviceCMYK, over black: the Matte must be
  undone at both depths, so the two agree, and for the RGB images the pixel is the colour
  the image was blended from, times its alpha;
- a colour of a CalGray, CalRGB or Lab space whose WhitePoint is D65 or D50 (8.6.5), under
  the default rendering intent, which is RelativeColorimetric, and under Perceptual: the
  two agree, and the space's white is the page's white, as a relative intent maps it,
  whatever the WhitePoint is; and the same colour as the one sample of an image. The CalRGB
  spaces have the sRGB primaries as seen under their white, so a colour is the same under
  both whites, and a primary is the page's: moving the white must not change a hue.

uv run --all-packages python scripts/check_color_routes.py
"""

from __future__ import annotations

import struct
import sys

from core_pdf import PdfDocument

# How far two routes' 8-bit components may be apart: each rounds once, and the two colour
# engines (core's matrices, and Little CMS through a Lab profile) round differently.
NEAR = 2

D65 = b"0.9505 1 1.089"
D50 = b"0.9642 1 0.8249"
# The sRGB primaries seen under each white, so every colour of the space is one of sRGB.
PRIMARIES = {
    D65: b"0.4124 0.2126 0.0193 0.3576 0.7152 0.1192 0.1805 0.0722 0.9505",
    D50: b"0.4361 0.2225 0.0139 0.3851 0.7169 0.0971 0.1431 0.0606 0.7141",
}


def stream(dictionary: bytes, data: bytes) -> bytes:
    return b"<<%b/Length %d>>\nstream\n%b\nendstream" % (dictionary, len(data), data)


def document(content: bytes, resources: bytes, objects: dict[int, bytes]) -> bytes:
    """A page 200 by 100 with content, whose resources are resources."""
    bodies = {
        1: b"<</Type/Catalog/Pages 2 0 R>>",
        2: b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        3: b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 100]/Contents 4 0 R/Resources<<%b>>>>"
        % resources,
        4: stream(b"", content),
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


def pixel(data: bytes) -> tuple[tuple[int, int, int], int]:
    """The colour at the middle of the page, and how many diagnostics drawing it made."""
    with PdfDocument.open(data) as opened:
        raster = opened.pages[0].render().rasterize()
        pixels = bytes(raster.pixels)
        width, height = raster.width, raster.height
        channels = len(pixels) // (width * height)
        middle = (height // 2 * width + width // 2) * channels
        red, green, blue = pixels[middle : middle + 3]
        return (red, green, blue), len(opened.diagnostics)


def near(first: tuple[int, ...], second: tuple[int, ...]) -> bool:
    return all(abs(a - b) <= NEAR for a, b in zip(first, second, strict=True))


def samples(values: tuple[float, ...], bits: int) -> bytes:
    if bits == 16:
        return b"".join(struct.pack(">H", round(value * 65535)) for value in values)
    return bytes(round(value * 255) for value in values)


def matte_page(
    space: bytes, colour: tuple[float, ...], matte: tuple[float, ...], alpha: float, bits: int
) -> bytes:
    """A black page under an image of one sample of colour, blended with matte at alpha as
    11.6.5.3 has it (c' = m + alpha * (c - m)), whose soft mask says so."""
    blended = tuple(m + alpha * (c - m) for c, m in zip(colour, matte, strict=True))
    image = stream(
        b"/Type/XObject/Subtype/Image/Width 1/Height 1/BitsPerComponent %d/ColorSpace/%b"
        b"/SMask 6 0 R" % (bits, space),
        samples(blended, bits),
    )
    mask = stream(
        b"/Type/XObject/Subtype/Image/Width 1/Height 1/BitsPerComponent 8/ColorSpace/DeviceGray"
        b"/Matte[%b]" % b" ".join(b"%g" % value for value in matte),
        samples((alpha,), 8),
    )
    content = b"0 g 0 0 200 100 re f q 200 0 0 100 0 0 cm /X Do Q"
    return document(content, b"/XObject<</X 5 0 R>>", {5: image, 6: mask})


MATTES: dict[str, tuple[bytes, tuple[float, ...], tuple[float, ...], float]] = {
    "red on a white Matte": (b"DeviceRGB", (1.0, 0.0, 0.0), (1.0, 1.0, 1.0), 0.5),
    "green on a black Matte": (b"DeviceRGB", (0.0, 1.0, 0.0), (0.0, 0.0, 0.0), 0.25),
    "blue on a grey Matte": (b"DeviceRGB", (0.2, 0.4, 1.0), (0.5, 0.5, 0.5), 0.75),
    "grey on a white Matte": (b"DeviceGray", (0.2,), (1.0,), 0.5),
    "red in CMYK on a white Matte": (b"DeviceCMYK", (0.0, 1.0, 1.0, 0.0), (0.0,) * 4, 0.5),
}


def check_mattes() -> list[str]:
    failures = []
    for name, (space, colour, matte, alpha) in MATTES.items():
        eight, eight_notes = pixel(matte_page(space, colour, matte, alpha, 8))
        sixteen, sixteen_notes = pixel(matte_page(space, colour, matte, alpha, 16))
        if eight_notes or sixteen_notes:
            failures.append(f"{name}: drawing it made diagnostics")
        if not near(eight, sixteen):
            failures.append(f"{name}: {eight} at 8 bits, {sixteen} at 16")
        if space == b"DeviceRGB":
            # Over black, what shows is the colour before it was blended, times alpha.
            wanted = tuple(round(255 * alpha * component) for component in colour)
            if not near(eight, wanted):
                failures.append(f"{name}: {eight} at 8 bits, {wanted} wanted")
    return failures


def calibrated_spaces() -> dict[str, tuple[bytes, tuple[tuple[float, ...], ...]]]:
    """Each space with the colours to draw in it, its white first."""
    rgb = (
        (1.0, 1.0, 1.0),
        (0.5, 0.5, 0.5),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.2, 0.6, 0.9),
    )
    gray = ((1.0,), (0.5,), (0.1,))
    lab = ((100.0, 0.0, 0.0), (50.0, 0.0, 0.0), (60.0, 30.0, -20.0))
    spaces = {}
    for name, white in (("D65", D65), ("D50", D50)):
        spaces[f"CalRGB, {name}"] = (
            b"[/CalRGB<</WhitePoint[%b]/Gamma[2.2 2.2 2.2]/Matrix[%b]>>]"
            % (white, PRIMARIES[white]),
            rgb,
        )
        spaces[f"CalGray, {name}"] = (b"[/CalGray<</WhitePoint[%b]/Gamma 2.2>>]" % white, gray)
        spaces[f"Lab, {name}"] = (
            b"[/Lab<</WhitePoint[%b]/Range[-100 100 -100 100]>>]" % white,
            lab,
        )
    return spaces


def filled(space: bytes, colour: tuple[float, ...], intent: bytes) -> bytes:
    operands = b" ".join(b"%g" % component for component in colour)
    content = intent + b"/CS0 cs " + operands + b" sc 0 0 200 100 re f"
    return document(content, b"/ColorSpace<</CS0 %b>>" % space, {})


def imaged(space: bytes, colour: tuple[float, ...]) -> bytes:
    """colour as the one sample of a 16-bit image, which holds it as closely as a fill's
    operands do. Lab's components are stored over their ranges (8.9.5.2)."""
    if space.startswith(b"[/Lab"):
        colour = (colour[0] / 100.0, (colour[1] + 100.0) / 200.0, (colour[2] + 100.0) / 200.0)
    image = stream(
        b"/Type/XObject/Subtype/Image/Width 1/Height 1/BitsPerComponent 16/ColorSpace %b" % space,
        samples(colour, 16),
    )
    return document(b"q 200 0 0 100 0 0 cm /X Do Q", b"/XObject<</X 5 0 R>>", {5: image})


def check_calibrated() -> list[str]:
    failures = []
    drawn: dict[tuple[str, tuple[float, ...]], tuple[int, int, int]] = {}
    for name, (space, colours) in calibrated_spaces().items():
        kind, _, white = name.partition(", ")
        for index, colour in enumerate(colours):
            default, _ = pixel(filled(space, colour, b""))
            other = drawn.setdefault((kind, colour), default)
            if not near(default, other):
                failures.append(f"{kind}, {colour}: {other} under D65, {default} under {white}")
            if kind == "CalRGB" and set(colour) <= {0.0, 1.0}:
                wanted = tuple(round(255 * component) for component in colour)
                if not near(default, wanted):
                    failures.append(f"{name}, {colour}: drawn {default}, {wanted} wanted")
            relative, _ = pixel(filled(space, colour, b"/RelativeColorimetric ri "))
            perceptual, _ = pixel(filled(space, colour, b"/Perceptual ri "))
            image, _ = pixel(imaged(space, colour))
            label = f"{name}, {colour}"
            if default != relative:
                failures.append(f"{label}: {default} by default, {relative} RelativeColorimetric")
            if not near(default, perceptual):
                failures.append(f"{label}: {default} by default, {perceptual} Perceptual")
            if not near(default, image):
                failures.append(f"{label}: {default} as a fill, {image} as an image")
            if index == 0 and not near(default, (255, 255, 255)):
                failures.append(f"{label}: the space's white is drawn {default}")
    return failures


def main() -> int:
    failures = check_mattes() + check_calibrated()
    for failure in failures:
        print(failure)
    print(f"colours by two routes: {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
