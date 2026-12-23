# SPDX-License-Identifier: AGPL-3.0-only

"""Check that a glyph run paints the pixels its glyphs' items paint one at a time, and
that the kernel that adds glyphs to a run adds what lowering them one by one adds.

A display list holds consecutive glyph outlines of one style, filled with a plain colour,
as one GlyphRunItem rather than a PathPaintItem for each, and the rasterizer paints a run
with one call of the fill_glyph_run kernel for the glyphs that take paint_glyph_fill's
route, giving any other glyph to paint_item as its own item. Nothing about a run may show
in the pixels.

This writes pages of filled Helvetica-Bold text, each made to take some of the routes a
glyph can: in a text object's knockout group, clear of the earlier glyphs and over them,
with more glyphs than the boxes the group keeps, and with text knockout off; at a
constant alpha, and with alpha as shape; under a rectangular clip that cuts glyphs and
leaves others out, and under one that is no rectangle; off the page's edges, and with
a word moved off the page inside a line; among glyphs whose outline is a rectangle,
which stay items of their own; in a tiling pattern's cell and in a soft mask's group,
whose lists are painted moved; under a soft mask; in a knockout group form; before a
fill the text clips; in Multiply; and in DeviceCMYK and a Separation space with and
without overprint, with overprint simulated, where a page is painted in passes over
process and spot plates.

Each page is composed once and rasterized twice from the same display list, at several
scales, backgrounds and crops: as composed, and with every run replaced by its glyphs'
items (flat_items), which paint_item paints as it did before there were runs. The pixels
must be the same bytes, and so must what each group ends with: the boxes its members
painted, which decide the members painted as elementary groups, and the window they
painted in, which is what the group composites.

So that a page cannot pass by never forming a run or never reaching the route it is for,
each says whether its list has runs and names the routes it must take, counted as it is
painted: "run", glyphs fill_glyph_run painted, "process pass", those it painted in a pass
of a DeviceCMYK group, and "given back", glyphs it left to paint_item; and, in the
reference, "plain" and "knockout", glyphs filled by fill_glyph_coverage_at and by
fill_glyph_knockout_at, "other", glyphs filled by neither, and "whole page", a knockout
group's boxes emptied to the whole page.

Lowering adds the glyphs that continue an open run to it in the extend_glyph_run kernel,
which leaves to the loop that calls it any glyph that is not such a one: invisible, of
another style, without an outline, or of one contour of four points. Each page is
therefore also composed with the kernel taking no glyph, so that the loop lowers every
one, and the two display lists must hold the same items, runs of the same glyphs with the
same boxes, outlines and matrices, and the same group boxes. The pages together must have
glyphs the kernel takes and glyphs it leaves.

uv run --all-packages python scripts/check_glyph_run_items.py
"""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core_pdf import PdfDocument  # noqa: E402
from core_pdf.impl.capture.records import CapturedPath  # noqa: E402
from core_pdf.impl.render import commands, raster_coverage  # noqa: E402
from core_pdf.impl.render.model import (  # noqa: E402
    GlyphRunItem,
    PathPaintItem,
    RenderOptions,
    SpaceMode,
    flat_items,
)
from core_pdf.impl.render.target import RasterTarget  # noqa: E402
from scripts.check_strokes import SIZE, document, stream  # noqa: E402

FONT = b"/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> >>"
# Eight lines of 20 letters: more glyphs than the 96 boxes a knockout group keeps.
LINES = (
    b"Sphinx of black quartz",
    b"judge my vow: waltzing",
    b"nymphs vex Bud; quick",
    b"zephyrs blow, vexing a",
    b"daft Jim. Pack my box",
    b"with five dozen liquor",
    b"jugs; how vexingly the",
    b"quick daft zebras jump",
)


def text(
    origin: tuple[float, float] = (8.3, 270.6),
    size: float = 17.0,
    lines: tuple[bytes, ...] = LINES,
    setup: bytes = b"",
) -> bytes:
    """A text object showing lines from origin down, after setup's operators."""
    shown = b" T* ".join(b"(" + line + b") Tj" for line in lines)
    return b"BT %s /F %g Tf %g TL %g %g Td %s ET\n" % (
        setup,
        size,
        size * 1.21,
        origin[0],
        origin[1],
        shown,
    )


class Case:
    """A page: its content, the entries of its resources beside the font, its objects
    from number 5 on, the overprint mode it is rendered in, whether its display list has
    glyph runs, and the routes it must take."""

    def __init__(
        self,
        name: str,
        content: bytes,
        routes: set[str],
        *,
        resources: bytes = b"",
        extra: tuple[bytes, ...] = (),
        overprint: str = "auto",
        runs: bool = True,
    ) -> None:
        self.name = name
        self.content = content
        self.routes = routes
        self.resources = resources
        self.extra = extra
        self.overprint = overprint
        self.runs = runs

    def pdf(self) -> bytes:
        return document(self.content, b"<< " + FONT + b" " + self.resources + b" >>", self.extra)


HALF = b"/ExtGState << /H << /ca 0.5 >> /S << /ca 0.5 /AIS true >> >>"
BACKDROP = b"0.9 0.6 0.2 rg 20.5 30.5 250 240 re f\n"
FORM = b"/Type /XObject /Subtype /Form /BBox [0 0 %d %d] /Resources << %s >>" % (SIZE, SIZE, FONT)


def cases() -> list[Case]:
    cell = stream(
        b"/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 90 70]"
        b" /XStep 90 /YStep 70 /Matrix [1 0 0 1 3.3 5.7] /Resources << " + FONT + b" >>",
        b"0.1 0.3 0.7 rg " + text((2.2, 50.4), 15.0, (b"Tile of", b"glyph run", b"letters")),
    )
    mask_group = stream(
        FORM + b" /Group << /S /Transparency /CS /DeviceGray >>",
        b"0.2 g 0 0 300 300 re f 1 g " + text(size=19.0),
    )
    knockout_form = stream(
        FORM + b" /Group << /S /Transparency /K true >>",
        b"0.2 0.5 0.3 rg " + text() + b"0.6 0.1 0.4 rg " + text((12.9, 266.2)),
    )
    spot = (
        b"/ColorSpace << /Spot [/Separation /Varnish /DeviceCMYK << /FunctionType 2"
        b" /Domain [0 1] /C0 [0 0 0 0] /C1 [0.1 0.8 0.3 0] /N 1 >>] >>"
        b" /ExtGState << /O << /op true /OP true /OPM 1 >> >>"
    )
    plate = b"0.7 0.1 0 0 k 20.5 30.5 250 240 re f\n"
    every = {"run", "plain", "knockout", "whole page", "other"}
    return [
        # A text object is a knockout group (ISO 32000-2 11.7.4.2): its 149 glyphs are more
        # than the boxes the group keeps, and the six whose outline is a rectangle stay
        # items of their own.
        Case("in a text object", text(), every),
        Case(
            "text knockout off",
            BACKDROP + b"/T gs 0.1 0.2 0.8 rg " + text(),
            {"run", "plain", "other"},
            resources=b"/ExtGState << /T << /TK false /ca 0.5 >> >>",
        ),
        Case(
            "at half alpha, glyphs apart",
            BACKDROP + b"/H gs 0.1 0.2 0.8 rg " + text(lines=LINES[:3]),
            {"run", "plain", "knockout", "other"},
            resources=HALF,
        ),
        Case(
            "at half alpha, glyphs over one another",
            BACKDROP + b"/H gs 0.1 0.2 0.8 rg " + text(setup=b"-5.5 Tc", lines=LINES[:3]),
            {"run", "plain", "knockout", "other"},
            resources=HALF,
        ),
        Case(
            "alpha as shape",
            BACKDROP + b"/S gs 0.7 0.1 0.2 rg " + text(setup=b"-4 Tc"),
            every,
            resources=HALF,
        ),
        Case(
            "under a rectangular clip",
            b"q 40.3 55.7 170.4 150.2 re W n " + text() + b"Q\n",
            {"run", "given back", "plain", "knockout", "other"},
        ),
        Case(
            "under a rectangular clip, at half alpha",
            BACKDROP + b"q 40.3 55.7 170.4 150.2 re W n /H gs 0 0.4 0.4 rg " + text() + b"Q\n",
            {"run", "given back", "plain", "knockout", "other"},
            resources=HALF,
        ),
        # No glyph takes paint_glyph_fill's route under a clip that is no rectangle.
        Case(
            "under a triangular clip",
            b"q 10.5 20.5 m 290.5 60.5 l 120.5 290.5 l h W n " + text() + b"Q\n",
            {"other", "whole page"},
        ),
        # The glyphs beyond the edges are left out of the list painted, as items are.
        Case("off the page's edges", text((-31.6, 292.4), 23.0), every),
        # A glyph shown beyond the page is invisible and has no item; the glyphs shown
        # back on the page after it go on in the run it interrupted.
        Case(
            "with a word moved off the page inside a line",
            b"BT /F 17 Tf 8.3 250.6 Td [(Sphinx of) -40000 (black) 40000 (quartz, judge)] TJ ET\n",
            {"run", "plain", "knockout"},
        ),
        Case(
            "among rectangle glyphs",
            text(lines=(b"A-B_C|D-E_F", b"-_|", b"l-I_i|.", b"G|H")),
            {"run", "plain", "other"},
        ),
        # A cell's list and a soft mask's are painted moved, glyph by glyph; so is text
        # under a soft mask.
        Case(
            "in a tiling pattern's cell",
            b"/Pattern cs /P scn 12.5 9.5 270 280 re f\n",
            {"plain", "knockout", "other"},
            resources=b"/Pattern << /P 5 0 R >>",
            extra=(cell,),
            runs=False,
        ),
        Case(
            "in a soft mask's group, and under the mask",
            b"/M gs 0.1 0.5 0.2 rg 0 0 300 300 re f 0.6 0 0.5 rg " + text((30.7, 250.1)),
            {"plain", "knockout", "whole page", "other"},
            resources=b"/ExtGState << /M << /SMask << /S /Luminosity /G 5 0 R >> >> >>",
            extra=(mask_group,),
        ),
        Case(
            "in a knockout group form",
            BACKDROP + b"/H gs /K Do\n",
            every,
            resources=HALF + b" /XObject << /K 5 0 R >>",
            extra=(knockout_form,),
        ),
        Case(
            "filled, then clipping",
            b"q 0.3 0.3 0.9 rg "
            + text(size=30.0, setup=b"4 Tr", lines=LINES[:3])
            + b"0.9 0.2 0.1 rg 0 0 300 300 re f Q\n",
            {"run", "plain", "knockout", "other"},
        ),
        # Not plain fills: no run.
        Case(
            "in Multiply",
            BACKDROP + b"/B gs 0.2 0.6 0.9 rg " + text(lines=LINES[:3]),
            {"other"},
            resources=b"/ExtGState << /B << /BM /Multiply >> >>",
            runs=False,
        ),
        # A page that overprints is painted in DeviceCMYK, in passes; text that does not
        # overprint is painted by fill_glyph_run in each.
        Case(
            "DeviceCMYK on a page that overprints, overprint simulated",
            b"q /O gs " + plate + b"Q 0 0.6 0.9 0.1 k " + text(),
            every | {"process pass"},
            resources=spot,
            overprint="simulate",
        ),
        # An overprinting glyph, and one painted where a spot plate may be erased, goes
        # through paint_item.
        Case(
            "DeviceCMYK overprinting, overprint simulated",
            plate + b"/O gs 0 0.6 0.9 0 k " + text(),
            {"other", "whole page"},
            resources=spot,
            overprint="simulate",
        ),
        Case(
            "a spot colour under and over process text, overprint simulated",
            plate
            + b"/Spot cs 0.8 scn 60.5 80.5 150 120 re f 0 0.6 0.9 0.1 k "
            + text()
            + b"/O gs /Spot cs 0.6 scn "
            + text((14.2, 262.3)),
            {"plain", "knockout", "whole page", "other"},
            resources=spot,
            overprint="simulate",
        ),
    ]


VIEWS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("as rendered", {}),
    ("scale 2.3 on white", {"scale": 2.3, "background": (255, 255, 255, 255)}),
    ("scale 0.6", {"scale": 0.6}),
    ("a crop", {"scale": 1.7, "crop": (61.3, 88.9, 212.6, 207.4)}),
    ("a strip", {"scale": 3.1, "crop": (25.5, 140.2, 280.1, 163.8)}),
)


@contextmanager
def counted(counts: Counter[str], ended: list[str], reference: bool) -> Generator[None]:
    """Count into counts the routes glyphs take while a page is painted: with runs, what
    fill_glyph_run painted and gave back; in the reference, which kernel filled each glyph
    item and whether a knockout group's boxes became the whole page. Each group that ends
    adds to ended the boxes its members painted and the window they painted in."""
    module: Any = raster_coverage
    names = ("fill_glyph_run", "fill_glyph_coverage_at", "fill_glyph_knockout_at")
    kernels = {name: getattr(module, name) for name in names}
    paint_item = RasterTarget.paint_item
    paint_glyph_run = RasterTarget.paint_glyph_run
    pop_group = RasterTarget.pop_group
    # Whether the run being painted is painted in a pass of a DeviceCMYK group.
    in_pass = [False]

    def counted_run(self: RasterTarget, run: GlyphRunItem) -> None:
        in_pass[0] = self.space_mode is not SpaceMode.RGB and self.space_mode is not SpaceMode.GRAY
        try:
            paint_glyph_run(self, run)
        finally:
            in_pass[0] = False

    def pop(self: RasterTarget) -> Any:
        group = pop_group(self)
        ended.append(f"{group.painted_boxes!r} {group.paint_window!r}")
        return group

    def run(glyphs: list[Any], start: int, *rest: Any) -> Any:
        stop, window = kernels["fill_glyph_run"](glyphs, start, *rest)
        counts["run"] += (~stop if stop < 0 else stop) - start
        if in_pass[0]:
            counts["process pass"] += (~stop if stop < 0 else stop) - start
        if 0 <= stop < len(glyphs) >> 2:
            counts["given back"] += 1
        return stop, window

    def plain(*arguments: Any) -> Any:
        counts["plain"] += 1
        return kernels["fill_glyph_coverage_at"](*arguments)

    def knockout(*arguments: Any) -> Any:
        counts["knockout"] += 1
        return kernels["fill_glyph_knockout_at"](*arguments)

    def counted_item(self: RasterTarget, item: Any) -> None:
        glyph = type(item) is PathPaintItem and item.edge_array is not None
        before = counts["plain"] + counts["knockout"]
        paint_item(self, item)
        if glyph and counts["plain"] + counts["knockout"] == before:
            counts["other"] += 1
        if self.buffer_stack[-1].painted_boxes == [(0, 0, self.width, self.height)]:
            counts["whole page"] += 1

    module.fill_glyph_run = run
    RasterTarget.paint_glyph_run = counted_run  # type: ignore[method-assign]
    RasterTarget.pop_group = pop  # type: ignore[method-assign]
    if reference:
        module.fill_glyph_coverage_at = plain
        module.fill_glyph_knockout_at = knockout
        RasterTarget.paint_item = counted_item  # type: ignore[method-assign]
    try:
        yield
    finally:
        for name, kernel in kernels.items():
            setattr(module, name, kernel)
        RasterTarget.paint_item = paint_item  # type: ignore[method-assign]
        RasterTarget.paint_glyph_run = paint_glyph_run  # type: ignore[method-assign]
        RasterTarget.pop_group = pop_group  # type: ignore[method-assign]


def check(case: Case) -> list[str]:
    """What is wrong with case's page: the views whose pixels differ or whose groups end
    with other bookkeeping, and the routes it was to take and did not."""
    problems: list[str] = []
    counts: Counter[str] = Counter()
    with PdfDocument(case.pdf()) as pdf:
        rendered = pdf.pages[0].render(RenderOptions(overprint=case.overprint))
        display_list = rendered.display_list
        runs = display_list.items
        glyphs = list(flat_items(runs))
        if case.runs != any(type(item) is GlyphRunItem for item in runs):
            problems.append("has no glyph run" if case.runs else "has a glyph run")
        for name, view in VIEWS:
            ended: list[str] = []
            ended_reference: list[str] = []
            with counted(counts, ended, reference=False):
                with_runs = bytes(rendered.rasterize(**view).pixels)
            display_list.items = glyphs
            try:
                with counted(counts, ended_reference, reference=True):
                    reference = bytes(rendered.rasterize(**view).pixels)
            finally:
                display_list.items = runs
            if with_runs != reference:
                differing = sum(a != b for a, b in zip(with_runs, reference, strict=True))
                problems.append(f"{name}: {differing} bytes differ")
            if ended != ended_reference:
                problems.append(f"{name}: groups end with other boxes or windows")
    taken = {route for route, count in counts.items() if count}
    if taken != case.routes:
        problems.append(f"took {sorted(taken)}, not {sorted(case.routes)}")
    return problems


def described(value: Any, depth: int = 0) -> Any:
    """value as text that does not depend on which objects hold it: arrays and bytes by
    their bytes, a path by its points, any other object by its slots or fields."""
    if isinstance(value, numpy.ndarray):
        return f"{type(value).__name__}{value.dtype}{value.shape}:{value.tobytes().hex()}"
    if isinstance(value, bytes | bytearray | memoryview):
        return "bytes:" + bytes(value).hex()
    if isinstance(value, list | tuple):
        return "[" + ",".join(described(member, depth + 1) for member in value) + "]"
    if isinstance(value, dict):
        members = (f"{key!r}:{described(member, depth + 1)}" for key, member in value.items())
        return "{" + ",".join(members) + "}"
    if value is None or isinstance(value, int | float | str):
        return repr(value)
    cls = type(value)
    if cls is CapturedPath:
        points = [(subpath.points, subpath.closed) for subpath in value.subpaths]
        return f"path({described(points)},{value.bbox()!r})"
    names = [name for base in cls.__mro__ for name in getattr(base, "__slots__", ())]
    if not names:
        names = sorted(getattr(value, "__dict__", ()))
    if depth > 8 or not names:
        return cls.__name__
    members = (f"{name}={described(getattr(value, name, None), depth + 1)}" for name in names)
    return cls.__name__ + "(" + ",".join(members) + ")"


def held(rendered: Any) -> tuple[Any, ...]:
    """What a composed page's display list holds, as values that compare: its items, a
    run's glyphs among them, and the groups' boxes."""
    display_list = rendered.display_list
    return (
        [described(item) for item in display_list.items],
        list(display_list.group_member_boxes.values()),
    )


def check_lowering(case: Case, taken: Counter[str]) -> list[str]:
    """What is wrong with how case's page is lowered: its display list is not the one the
    loop makes when extend_glyph_run takes no glyph. taken counts the glyphs the kernel
    took and the calls that ended at a glyph it left."""
    module: Any = commands
    kernel = module.extend_glyph_run

    def counted_kernel(program: tuple[Any, ...], index: int, *rest: Any) -> Any:
        after, box = kernel(program, index, *rest)
        taken["taken"] += after - index
        if after < len(program) and type(program[after]) is rest[0]:
            taken["left"] += 1
        return after, box

    def no_kernel(program: tuple[Any, ...], index: int, *rest: Any) -> Any:
        return index, None

    lists = []
    try:
        for stand_in in (counted_kernel, no_kernel):
            module.extend_glyph_run = stand_in
            with PdfDocument(case.pdf()) as pdf:
                lists.append(held(pdf.pages[0].render(RenderOptions(overprint=case.overprint))))
    finally:
        module.extend_glyph_run = kernel
    return [] if lists[0] == lists[1] else ["the kernel lowers other items than the loop"]


def main() -> int:
    selected = cases()
    failed = 0
    taken: Counter[str] = Counter()
    for case in selected:
        problems = check(case) + check_lowering(case, taken)
        if problems:
            failed += 1
            print(f"{case.name}: " + "; ".join(problems))
    if not taken["taken"] or not taken["left"]:
        failed += 1
        print(f"extend_glyph_run took {taken['taken']} glyphs and left {taken['left']}")
    print(
        f"{len(selected)} pages of glyph runs, {len(VIEWS)} views each, "
        f"{taken['taken']} glyphs lowered in the kernel: {failed} failed"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
