# SPDX-License-Identifier: AGPL-3.0-only

"""Check that sharing idle elementary planes between depths changes no pixel and saves memory.

A non-isolated group, and the elementary group each member of a knockout group paints in
(ISO 32000-2 11.4.6, 11.4.8), paints on planes kept for its depth of the group stack: a copy
of its backdrop, its source alpha and its source shape (raster_groups.push_scratch_group).
The renderer lends one depth's planes to another while no group paints on them and they
hold no knockout group's backdrop, and lets a popped knockout group go
(RasterTarget.share_idle_scratch, from raster_groups.SHARE_IDLE_SCRATCH). Planes another
depth left are a stale copy of some backdrop, as the planes another group at the same depth
left always were, so a group starting on them copies its backdrop again and paints the same
pixels.

This writes pages that move between depths: soft-masked fills on the page, knockout groups
with translucent overlapping fills, a fill and stroke and translucent stroked text, a
knockout group nested in a non-isolated group nested in a knockout group, soft masks
inside them, a group whose bounding box crosses the page's edge, one whose bounding box is
empty, one whose bounding box reaches far past the page, and one whose bounding box is not
finite on the page, which core fails to render either way. Each renders, in each overprint
mode, with the sharing on and off, and the two must agree byte for byte. With it on, the
peak of traced memory, the lower of two runs of each after an untraced one, must be lower by
a page buffer at least on every page that renders (each reaches more depths than it nests at
once, or pops a knockout group before the next), and no higher, but for a few small objects,
on the one that fails. The page has no group colour space, so "simulate" composites it in
DeviceCMYK, through the CMYK passes and their spot plates.

uv run --all-packages python scripts/check_knockout_memory.py
"""

from __future__ import annotations

import sys
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core_pdf import PdfDocument  # noqa: E402
from core_pdf.impl.render import raster_groups  # noqa: E402
from core_pdf.impl.render.model import RenderOptions  # noqa: E402
from scripts.check_patterns import document, stream  # noqa: E402

SCALE = 1.5
MODES = ("groups", "simulate", "ignore", "auto")
# Bytes the peak may grow by with the sharing on, on the page that fails before it could save
# anything: the few small objects idle_scratch makes.
PEAK_SLACK = 1 << 16
# 10^200, written out, as PDF numbers have no exponent.
HUGE = b"1" + b"0" * 200

# A Luminosity soft mask: a gray ramp of rectangles over the page.
MASK = stream(
    b"/Type /XObject /Subtype /Form /BBox [0 0 400 400] "
    b"/Group << /S /Transparency /CS /DeviceGray >> /Resources << >>",
    b"0.2 g 0 0 200 400 re f 0.9 g 200 0 200 400 re f 0.5 g 100 100 200 200 re f",
)
RESOURCES = (
    b"/ExtGState << /M << /SMask << /S /Luminosity /G 4 0 R >> /ca 0.8 >> "
    b"/A << /ca 0.5 /CA 0.6 >> /N << /SMask /None /ca 1 /CA 1 >> "
    b"/O << /OP true /op true /OPM 1 >> >> /Font << /F 5 0 R >> /XObject << %s >>"
)


def form(
    bbox: bytes, body: bytes, *, knockout: bool, isolated: bool = False, extra: bytes = b""
) -> bytes:
    group = b"/Group << /S /Transparency /I %s /K %s >>" % (
        b"true" if isolated else b"false",
        b"true" if knockout else b"false",
    )
    resources = RESOURCES % b"/K 6 0 R /NI 7 0 R"
    return stream(
        b"/Type /XObject /Subtype /Form /BBox [%s] %s %s /Resources << %s >>"
        % (bbox, group, extra, resources),
        body,
    )


# Members of a knockout group: translucent overlapping fills, a soft-masked one, a fill and
# stroke, translucent stroked text and a CMYK fill that overprints.
MEMBERS = (
    b"/A gs 1 0 0 rg 20 20 120 80 re f 0 0 1 rg 60 50 120 80 re f "
    b"/M gs 0 1 0 rg 90 30 60 120 re f /N gs "
    b"/A gs 0.9 0.6 0.1 rg 0.1 0.2 0.8 RG 8 w 30 120 m 160 140 l 120 30 l h B "
    b"BT /F 36 Tf 2 Tr 1 w 0 0.5 0 rg 1 0 0 RG 15 150 Td (Knock) Tj ET "
    b"/O gs 0 1 0 0 k 100 100 50 50 re f /N gs"
)

PAGES = {
    # Soft-masked fills on the page, then knockout groups, then the page again: the page's
    # depth and the knockout group's member depth are never in use at once.
    "depths": (
        b"/M gs 0.3 0.3 0.9 rg 10 10 300 300 re f /N gs "
        b"q 1 0 0 1 50 400 cm /K Do Q "
        b"/M gs 0.9 0.3 0.3 rg 300 300 250 250 re f /N gs "
        b"q 1 0 0 1 350 100 cm /K Do Q "
        b"/M gs 0.1 0.8 0.3 rg 100 600 400 100 re f /N gs",
        form(b"0 0 200 200", MEMBERS, knockout=True),
        # A non-isolated group holding a knockout group whose members nest another.
        form(
            b"0 0 200 200",
            b"0.5 0.5 0.5 rg 0 0 200 200 re f q 0.8 0 0 0.8 20 20 cm /K Do Q",
            knockout=False,
        ),
    ),
    "nested": (
        b"q 1 0 0 1 100 100 cm /NI Do Q q 2 0 0 2 150 350 cm /NI Do Q "
        b"/M gs 0.2 0.2 0.2 rg 0 0 612 792 re f",
        form(b"0 0 200 200", MEMBERS + b" q 0.5 0 0 0.5 50 50 cm /NI Do Q", knockout=True),
        form(
            b"0 0 200 200",
            b"/M gs 1 0 1 rg 0 0 120 120 re f /N gs /A gs 0 0 1 rg 10 10 150 150 re f "
            b"q 0.7 0 0 0.7 30 30 cm /K Do Q",
            knockout=False,
        ),
    ),
    # Groups whose bounding boxes cross the page's edges.
    "edge": (
        b"q 1 0 0 1 -80 -60 cm /K Do Q q 2 0 0 2 500 680 cm /NI Do Q q 1 0 0 1 540 -90 cm /K Do Q",
        form(b"-50 -50 200 200", MEMBERS, knockout=True),
        form(
            b"-30 -30 200 200",
            b"/M gs 1 1 0 rg -30 -30 230 230 re f /N gs q 1 0 0 1 10 10 cm /K Do Q",
            knockout=False,
        ),
    ),
    # A knockout group whose bounding box is empty, and one clipped away.
    "empty": (
        b"/M gs 0 0 1 rg 20 20 200 200 re f /N gs q 1 0 0 1 100 100 cm /K Do Q "
        b"q 0 0 0 0 re W n 1 0 0 1 300 300 cm /NI Do Q q 1 0 0 1 300 300 cm /K Do Q",
        form(b"50 50 50 50", MEMBERS, knockout=True),
        form(b"0 0 200 200", MEMBERS, knockout=True),
    ),
    # A knockout group whose bounding box reaches 10^200 past the page, and a non-isolated
    # one whose bounding box is the whole of that range.
    "huge": (
        b"/M gs 0 1 1 rg 20 20 200 200 re f /N gs q 1 0 0 1 100 100 cm /K Do Q "
        b"q 1 0 0 1 200 200 cm /NI Do Q",
        form(b"0 0 %s %s" % (HUGE, HUGE), MEMBERS, knockout=True),
        form(b"-%s -%s %s %s" % (HUGE, HUGE, HUGE, HUGE), MEMBERS, knockout=False),
    ),
    # A knockout group whose BBox times its Matrix overflows a double, infinite on the page:
    # core raises OverflowError on it (DeviceGrid.page_box_to_pixels), with or without the
    # sharing, and the two must fail alike.
    "infinite": (
        b"/M gs 0 1 1 rg 20 20 200 200 re f /N gs q 1 0 0 1 100 100 cm /K Do Q",
        form(
            b"0 0 %s %s" % (HUGE, HUGE),
            MEMBERS,
            knockout=True,
            extra=b"/Matrix [%s 0 0 %s 0 0]" % (HUGE, HUGE),
        ),
        form(b"0 0 200 200", MEMBERS, knockout=True),
    ),
}


def pdf(body: bytes, knockout_form: bytes, other_form: bytes) -> bytes:
    return document(
        [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 8 0 R "
            # No group colour space: "simulate" composites the page in DeviceCMYK.
            b"/Group << /S /Transparency >> "
            b"/Resources << " + RESOURCES % b"/K 6 0 R /NI 7 0 R" + b" >> >>",
            MASK,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
            knockout_form,
            other_form,
            stream(b"", body),
        ]
    )


def render(data: bytes, mode: str, share: bool) -> tuple[bytes | str, int, int]:
    """The page's pixels, or the error rasterizing it raised, the peak of traced memory
    while it rasterizes, and the size of its page buffer. The targets it makes share idle
    planes when share is set (RasterTarget.share_idle_scratch takes the module's choice)."""
    saved = raster_groups.SHARE_IDLE_SCRATCH
    raster_groups.SHARE_IDLE_SCRATCH = share
    try:
        with PdfDocument(data) as document_:
            rendered = document_.pages[0].render(RenderOptions(overprint=mode))
            width, height = rendered.unrotated_raster_size(SCALE)
            tracemalloc.start()
            try:
                image = rendered.rasterize(scale=SCALE)
                result: bytes | str = bytes(image.pixels)
            except Exception as error:  # noqa: BLE001 - compared between the two renders
                result = f"{type(error).__name__}: {error}"
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            return result, peak, width * height * 4
    finally:
        raster_groups.SHARE_IDLE_SCRATCH = saved


def compare(data: bytes, mode: str) -> tuple[bytes | str, bytes | str, int, int, int]:
    """Both renders' pixels, their peaks and the page buffer's size. An untraced render first
    fills the caches either render would otherwise pay for, and each runs twice, in turns,
    keeping its lower peak, so neither pays for running first."""
    render(data, mode, True)
    shared, shared_peak, page = render(data, mode, True)
    kept, kept_peak, _ = render(data, mode, False)
    kept_peak = min(kept_peak, render(data, mode, False)[1])
    shared_peak = min(shared_peak, render(data, mode, True)[1])
    return shared, kept, shared_peak, kept_peak, page


def main() -> int:
    failures: list[str] = []
    checked = 0
    for name, (body, knockout_form, other_form) in PAGES.items():
        data = pdf(body, knockout_form, other_form)
        for mode in MODES:
            shared, kept, shared_peak, kept_peak, page = compare(data, mode)
            checked += 1
            if shared != kept:
                failures.append(f"{name} ({mode}): pixels differ with idle planes shared")
            if name == "infinite":
                # It fails before reaching a second depth: nothing to save.
                if shared_peak > kept_peak + PEAK_SLACK:
                    failures.append(
                        f"{name} ({mode}): peak {shared_peak} sharing idle planes, {kept_peak} not"
                    )
                if not isinstance(shared, str):
                    failures.append(f"{name} ({mode}): rendered; update this case")
                continue
            # Every other page reaches more depths than it nests at once, or pops a
            # knockout group before the next: sharing must save a page buffer at least.
            if shared_peak + page > kept_peak:
                failures.append(
                    f"{name} ({mode}): peak {shared_peak} sharing idle planes, {kept_peak} not, "
                    f"less than a page buffer ({page}) saved"
                )
            if isinstance(shared, str):
                failures.append(f"{name} ({mode}): {shared}")
            elif not any(shared[3::4]):
                failures.append(f"{name} ({mode}): the page painted nothing")
    for failure in failures:
        print(failure)
    print(f"{checked} renders compared: {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
