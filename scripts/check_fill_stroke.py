# SPDX-License-Identifier: AGPL-3.0-only

"""Check that the stroke of a fill and stroke replaces the fill under it.

B, B*, b and b* paint a path's fill and its stroke as one object: a non-isolated knockout
group of the two, each with its own opacity and the current blend mode (ISO 32000-2
11.7.4.4). So where the stroke lies over the fill, the page shows the stroke composited
with what was there before the fill, and the fill not at all. That differs from painting
the fill and then the stroke only when the stroke lets its backdrop through: when its
opacity is under 1, or its blend mode is not Normal.

Each case is a page 40 by 40 of one backdrop colour with a square of 20 filled and stroked
8 wide, so the stroke's inner half lies over the fill. Three pixels are compared with the
colours the compositing formulas give, to within a level: the stroke's outer half, its
inner half, which must be the same, and the fill. The cases are each of the four operators
at an opacity of a half, an opacity for the stroke alone and for the fill alone, an opaque
stroke in Multiply, the same inside a form that is a transparency group, and an opaque fill
and stroke. A stroke of no opacity leaves the fill whole, as MuPDF draws it.

uv run --all-packages python scripts/check_fill_stroke.py
"""

from __future__ import annotations

import sys

from core_pdf import PdfDocument

SIZE = 40
NEAR = 1.0
BACKDROP = (1.0, 0.8, 0.2)
FILL = (1.0, 0.0, 0.0)
STROKE = (0.5, 0.5, 1.0)
SQUARE = b"10 10 20 20 re"
CORNERS = b"10 10 m 30 10 l 30 30 l 10 30 l"

type Color = tuple[float, float, float]


def stream(dictionary: bytes, data: bytes) -> bytes:
    return b"<<%b/Length %d>>\nstream\n%b\nendstream" % (dictionary, len(data), data)


def states(fill: float, stroke: float, mode: bytes) -> bytes:
    return b"/ExtGState<</G<</ca %g/CA %g/BM/%b>>>>" % (fill, stroke, mode)


def document(content: bytes, resources: bytes, group: bool) -> bytes:
    """A page of BACKDROP under content, which is a form that is a transparency group if
    group."""
    paint = b"%g %g %g rg 0 0 %d %d re f " % (*BACKDROP, SIZE, SIZE)
    bodies = {
        1: b"<</Type/Catalog/Pages 2 0 R>>",
        2: b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        3: b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d %d]/Contents 4 0 R/Resources<<%b>>>>"
        % (SIZE, SIZE, b"/XObject<</X 5 0 R>>" if group else resources),
        4: stream(b"", paint + (b"/X Do" if group else content)),
    }
    if group:
        bodies[5] = stream(
            b"/Type/XObject/Subtype/Form/BBox[0 0 %d %d]/Group<</S/Transparency>>"
            b"/Resources<<%b>>" % (SIZE, SIZE, resources),
            content,
        )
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


def over(color: Color, alpha: float, backdrop: Color, multiply: bool = False) -> Color:
    """color at alpha composited with an opaque backdrop (11.3.3), in Normal or Multiply."""
    blended = tuple(c * b for c, b in zip(color, backdrop, strict=True)) if multiply else color
    red, green, blue = (
        (1.0 - alpha) * b + alpha * c for c, b in zip(blended, backdrop, strict=True)
    )
    return red, green, blue


def drawn(data: bytes) -> list[Color]:
    """The pixels in the stroke's outer half, in its inner half and in the fill."""
    with PdfDocument.open(data) as opened:
        raster = opened.pages[0].render().rasterize()
        pixels = bytes(raster.pixels)
        channels = len(pixels) // (raster.width * raster.height)
        colours = []
        for x in (7, 12, 20):
            at = (SIZE // 2 * raster.width + x) * channels
            colours.append((float(pixels[at]), float(pixels[at + 1]), float(pixels[at + 2])))
        return colours


def cases() -> dict[str, tuple[bytes, list[Color]]]:
    """Each case's file and the colours of its three pixels, from 0 to 1."""
    paints = b"/G gs %g %g %g rg %g %g %g RG 8 w " % (*FILL, *STROKE)
    half_stroke = over(STROKE, 0.5, BACKDROP)
    half_fill = over(FILL, 0.5, BACKDROP)
    halves = [half_stroke, half_stroke, half_fill]
    multiplied = over(STROKE, 1.0, BACKDROP, multiply=True)
    listed: dict[str, tuple[bytes, list[Color]]] = {
        f"{operator.decode()} at an opacity of a half": (
            document(paints + path + b" " + operator, states(0.5, 0.5, b"Normal"), False),
            halves,
        )
        for operator, path in ((b"B", SQUARE), (b"B*", SQUARE), (b"b", CORNERS), (b"b*", CORNERS))
    }
    return listed | {
        "B with a stroke of half opacity": (
            document(paints + SQUARE + b" B", states(1.0, 0.5, b"Normal"), False),
            [half_stroke, half_stroke, FILL],
        ),
        "B with a fill of half opacity": (
            document(paints + SQUARE + b" B", states(0.5, 1.0, b"Normal"), False),
            [STROKE, STROKE, half_fill],
        ),
        "B with a stroke of no opacity": (
            document(paints + SQUARE + b" B", states(0.5, 0.0, b"Normal"), False),
            [BACKDROP, half_fill, half_fill],
        ),
        "B in Multiply": (
            document(paints + SQUARE + b" B", states(1.0, 1.0, b"Multiply"), False),
            [multiplied, multiplied, over(FILL, 1.0, BACKDROP, multiply=True)],
        ),
        "B at an opacity of a half in a transparency group": (
            document(paints + SQUARE + b" B", states(0.5, 0.5, b"Normal"), True),
            halves,
        ),
        "B, opaque": (
            document(paints + SQUARE + b" B", states(1.0, 1.0, b"Normal"), False),
            [STROKE, STROKE, FILL],
        ),
    }


def main() -> int:
    failures = []
    for name, (data, wanted) in cases().items():
        colours = drawn(data)
        levels = [tuple(round(255.0 * value, 1) for value in colour) for colour in wanted]
        if any(
            abs(got - want) > NEAR + 0.5
            for colour, level in zip(colours, levels, strict=True)
            for got, want in zip(colour, level, strict=True)
        ):
            failures.append(f"{name}: drawn {colours}, {levels} wanted")
    for failure in failures:
        print(failure)
    print(f"{len(cases())} fills and strokes: {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
