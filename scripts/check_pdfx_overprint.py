# SPDX-License-Identifier: AGPL-3.0-only

"""Render the Ghent PDF Output Suite in each overprint mode and compare it with MuPDF and
Ghostscript, local only.

The Ghent Workgroup's PDF Output Suite 5.0 (gwg.org) is a set of PDF/X-1a, X-3 and X-4
test patches, most of them about overprinting, spot colour and transparency, made so that a
wrong rendering shows: a clear cross appears, or the patch departs from a reference image
drawn beside it. Its licence reserves all rights and forbids any use but testing workflow
setup, so it cannot be vendored or downloaded in CI: fetch it with --fetch, which stores
the two archives and their contents under .upstream-results/gwg/, or pass the directory
holding an unpacked copy.

For each PDF the script prints whether RenderOptions(overprint="auto") takes it for PDF/X
(PdfDocument.is_pdfx: an output intent of subtype GTS_PDFX, or a PDF/X claim in the Info
dictionary or XMP), then renders each page with overprint "groups", "simulate" and "auto"
at --dpi (default 100) and prints, per mode, how far the rendering is from MuPDF's with
overprint simulation (mutool draw's default: the page's spot colorants as separations
composited into the process ones; --mupdf, PyMuPDF installed) and from Ghostscript's
(-dOverprint=/simulate on its RGB device; --gs, gs on PATH): the share of BLOCK x BLOCK
cells, averaged, more than DELTA apart in some channel. Averaging drops antialiasing and
pixel-grid differences, but not each renderer's own CMYK to RGB conversion, so this proxy
only flags pages to look at: --out writes each rendering as a PNG. The ground truth is the
suite's ReadMe for each patch; REVIEWED holds the patches each mode failed when its renders
were checked against them by eye, and the script prints that tally for the patches it found.

With --time each mode is also rendered --repeat times and the fastest time and the peak
traced memory are printed; time it on AC power.

uv run --all-packages --with pymupdf python -I scripts/check_pdfx_overprint.py \
    [--fetch] [SUITE_DIR] [--dpi N] [--mupdf] [--gs] [--out DIR] [--time] [--repeat N]
    [--only NAME]
"""

from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import tracemalloc
import urllib.request
import zipfile
import zlib
from pathlib import Path

import numpy

from core_pdf import PdfDocument
from core_pdf.impl.render.model import RasterImage, RenderOptions

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SUITE = ROOT / ".upstream-results" / "gwg"
ARCHIVES = (
    "https://gwg.org/wp-content/uploads/2026/05/Ghent_PDF_Output_Suite_V50_Testpages.zip",
    "https://gwg.org/wp-content/uploads/2026/05/Ghent_PDF_Output_Suite_V50_Patches-2.zip",
)
MODES = ("groups", "simulate", "auto")
# The patches (by their GWG number) whose renders failed their ReadMe in each mode, reviewed
# by eye at 100 dpi. Overprint: groups ignores it on a page without a group colour space.
# In every mode: optional content (150 to 152), and colour converted for the output intent's
# profile, which core does not take for DeviceCMYK's (130, the ICCBased RGB 161, 172, 221,
# 230).
OVERPRINT_FAILS = frozenset(
    {
        "010",
        "011",
        "020",
        "030",
        "031",
        "040",
        "041",
        "080",
        "081",
        "082",
        "120",
        "190",
        "191",
        "192",
    }
)
EVERY_MODE_FAILS = frozenset({"150", "151", "152", "130", "161-ICC", "172", "221", "230"})
REVIEWED = {
    "groups": OVERPRINT_FAILS | EVERY_MODE_FAILS,
    "simulate": EVERY_MODE_FAILS,
    "auto": EVERY_MODE_FAILS,
}
DELTA = 40
BLOCK = 4
AGREE = 0.002


def fetch(target: Path) -> Path:
    """Download the suite's archives into target/zips and unpack them into target/suite."""
    archives = target / "zips"
    suite = target / "suite"
    archives.mkdir(parents=True, exist_ok=True)
    suite.mkdir(parents=True, exist_ok=True)
    for url in ARCHIVES:
        archive = archives / url.rsplit("/", 1)[1]
        if not archive.exists():
            # Into a file of its own first, renamed into place once whole, so a download
            # that fails leaves nothing a later --fetch would take for the archive.
            partial = archive.with_name(archive.name + ".part")
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})  # noqa: S310
            try:
                with urllib.request.urlopen(request) as response, partial.open("wb") as out:  # noqa: S310
                    shutil.copyfileobj(response, out)
                partial.replace(archive)
            finally:
                partial.unlink(missing_ok=True)
        with zipfile.ZipFile(archive) as unpacked:
            for member in unpacked.infolist():
                name = Path(member.filename)
                if name.is_absolute() or ".." in name.parts or "__MACOSX" in name.parts:
                    continue
                unpacked.extract(member, suite)
    return suite


def suite_files(directory: Path) -> list[Path]:
    """Every patch and test page: the PDFs other than ReadMes, the press release and the
    reference screenshots, each once."""
    files: dict[str, Path] = {}
    for path in sorted(directory.rglob("*.pdf")):
        name = path.name
        if any(word in name.lower() for word in ("readme", "font-report", "reference")):
            continue
        if name.startswith("PR_"):
            continue
        files.setdefault(name, path)
    return sorted(files.values(), key=lambda path: path.name)


def patch_id(path: Path) -> str | None:
    """A patch's GWG number, telling apart the two patches numbered 161."""
    if not path.name.startswith("GWG"):
        return None
    number = path.name[3:].split("_", 1)[0]
    return f"{number}-ICC" if number == "161" and "ICC" in path.name else number


def detection(pdf: PdfDocument) -> str:
    """What makes is_pdfx true: the output intent subtypes and the profile claims."""
    document = pdf
    resolver = document.resolver
    subtypes = []
    intents = resolver.resolve(document.catalog().get("OutputIntents"))
    for intent in intents if isinstance(intents, (list, tuple)) else ():
        entry = resolver.resolve(intent)
        if isinstance(entry, dict):
            subtypes.append(str(resolver.resolve(entry.get("S"))))
    claims = sorted(
        {
            f"{claim.identifier or claim.family}@{claim.source.split('/')[0]}"
            for claim in document.get_standards().profile_claims
            if claim.family == "PDF/X"
        }
    )
    return f"intents={','.join(subtypes) or '-'} claims={','.join(claims) or '-'}"


def rgb(image: RasterImage) -> numpy.ndarray:
    pixels = numpy.frombuffer(bytes(image.pixels), numpy.uint8)
    return pixels.reshape(image.height, image.width, 4)[..., :3]


def core_render(data: bytes, index: int, mode: str, scale: float) -> numpy.ndarray:
    with PdfDocument(data) as pdf:
        page = pdf.pages[index]
        # The CropBox, as MuPDF and Ghostscript (-dUseCropBox) render, not the MediaBox.
        image = page.render(RenderOptions(overprint=mode)).rasterize(
            scale=scale, background=(255, 255, 255, 255), crop=page.crop_box
        )
        return rgb(image)


def mupdf_render(data: bytes, index: int, scale: float) -> numpy.ndarray:
    import pymupdf  # noqa: PLC0415  # ty: ignore[unresolved-import]
    from pymupdf import mupdf  # noqa: PLC0415  # ty: ignore[unresolved-import]

    document = pymupdf.open("pdf", data)
    page = mupdf.fz_load_page(document.this, index)
    separations = mupdf.fz_page_separations(page)
    if separations.m_internal:
        for colorant in range(mupdf.fz_count_separations(separations)):
            mupdf.fz_set_separation_behavior(separations, colorant, mupdf.FZ_SEPARATION_COMPOSITE)
    else:
        separations = mupdf.fz_new_separations(0)
    matrix = mupdf.fz_scale(scale, scale)
    bbox = mupdf.fz_round_rect(mupdf.fz_transform_rect(mupdf.fz_bound_page(page), matrix))
    pixmap = mupdf.fz_new_pixmap_with_bbox(mupdf.fz_device_rgb(), bbox, separations, 0)
    mupdf.fz_clear_pixmap_with_value(pixmap, 255)
    device = mupdf.fz_new_draw_device(mupdf.FzMatrix(), pixmap)
    mupdf.fz_run_page(page, device, matrix, mupdf.FzCookie())
    mupdf.fz_close_device(device)
    rgb_pixmap = (
        mupdf.fz_convert_pixmap(
            pixmap,
            mupdf.fz_device_rgb(),
            mupdf.FzColorspace(),
            mupdf.FzDefaultColorspaces(),
            mupdf.FzColorParams(),
            0,
        )
        if pixmap.n() != 3
        else pixmap
    )
    raw = bytes(mupdf.fz_pixmap_samples_memoryview(rgb_pixmap))
    width, height = rgb_pixmap.w(), rgb_pixmap.h()
    stride = rgb_pixmap.stride()
    rows = numpy.frombuffer(raw, numpy.uint8).reshape(height, stride)
    return rows[:, : width * rgb_pixmap.n()].reshape(height, width, -1)[..., :3]


def gs_renders(path: Path, dpi: float) -> list[numpy.ndarray]:
    """Ghostscript's rendering of every page with overprint simulated, as RGB."""
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(  # noqa: S603
            [  # noqa: S607
                "gs",
                "-q",
                "-dSAFER",
                "-dBATCH",
                "-dNOPAUSE",
                "-dUseCropBox",
                "-sDEVICE=ppmraw",
                f"-r{dpi}",
                "-dOverprint=/simulate",
                "-dTextAlphaBits=4",
                "-dGraphicsAlphaBits=4",
                f"-sOutputFile={directory}/page%04d.ppm",
                str(path),
            ],
            check=True,
            capture_output=True,
        )
        return [read_ppm(page) for page in sorted(Path(directory).glob("page*.ppm"))]


def read_ppm(path: Path) -> numpy.ndarray:
    data = path.read_bytes()
    fields: list[bytes] = []
    position = 0
    while len(fields) < 4:
        while data[position : position + 1].isspace():
            position += 1
        if data[position : position + 1] == b"#":
            position = data.index(b"\n", position)
            continue
        end = position
        while not data[end : end + 1].isspace():
            end += 1
        fields.append(data[position:end])
        position = end
    width, height = int(fields[1]), int(fields[2])
    pixels = numpy.frombuffer(data, numpy.uint8, width * height * 3, position + 1)
    return pixels.reshape(height, width, 3)


def write_png(path: Path, pixels: numpy.ndarray) -> None:
    height, width, _ = pixels.shape
    rows = b"".join(b"\0" + pixels[row].tobytes() for row in range(height))

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows, 6))
        + chunk(b"IEND", b"")
    )


def far_share(ours: numpy.ndarray, theirs: numpy.ndarray) -> float:
    """The share of BLOCK x BLOCK cells, averaged, more than DELTA apart in some channel over
    the common area: averaging drops the antialiasing and the pixel grid each renderer
    rounds edges and glyphs to its own way, and keeps a cross or a wrong patch."""
    height = min(ours.shape[0], theirs.shape[0]) // BLOCK * BLOCK
    width = min(ours.shape[1], theirs.shape[1]) // BLOCK * BLOCK

    def cells(pixels: numpy.ndarray) -> numpy.ndarray:
        area = pixels[:height, :width].astype(numpy.float64)
        return area.reshape(height // BLOCK, BLOCK, width // BLOCK, BLOCK, 3).mean(axis=(1, 3))

    difference = numpy.abs(cells(ours) - cells(theirs))
    return float(numpy.any(difference > DELTA, axis=2).mean())


def timed(data: bytes, index: int, mode: str, scale: float, repeat: int) -> tuple[float, int]:
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        core_render(data, index, mode, scale)
        best = min(best, time.perf_counter() - start)
    tracemalloc.start()
    core_render(data, index, mode, scale)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return best, peak


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("suite", nargs="?", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--dpi", type=float, default=100.0)
    parser.add_argument("--mupdf", action="store_true")
    parser.add_argument("--gs", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--only", help="render only files whose name contains this")
    args = parser.parse_args(argv)
    suite = args.suite or DEFAULT_SUITE / "suite"
    if args.fetch:
        suite = fetch(args.suite or DEFAULT_SUITE)
    files = suite_files(suite)
    if args.only:
        files = [path for path in files if args.only in path.name]
    if not files:
        print(f"no suite under {suite}: run with --fetch")
        return 1
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    scale = args.dpi / 72.0
    references = [name for name, wanted in (("MuPDF", args.mupdf), ("gs", args.gs)) if wanted]
    agree = {(mode, reference): 0 for mode in MODES for reference in references}
    pages = 0
    differing = 0
    misdetected = []
    totals = {mode: [0.0, 0] for mode in MODES}
    failed: list[str] = []
    for path in files:
        try:
            data = path.read_bytes()
            with PdfDocument(data) as pdf:
                count = len(pdf.pages)
                is_pdfx = pdf.is_pdfx
                how = detection(pdf)
            if not is_pdfx:
                misdetected.append(path.name)
            print(f"{path.name}: pdfx={is_pdfx} {how}")
            gs_pages = []
            if args.gs:
                try:
                    gs_pages = gs_renders(path, args.dpi)
                except (OSError, subprocess.CalledProcessError) as error:
                    print(f"  gs failed: {error}")
            for index in range(count):
                pages += 1
                renders = {mode: core_render(data, index, mode, scale) for mode in MODES}
                refs: dict[str, numpy.ndarray] = {}
                if args.mupdf:
                    refs["MuPDF"] = mupdf_render(data, index, scale)
                if args.gs and index < len(gs_pages):
                    refs["gs"] = gs_pages[index]
                same = numpy.array_equal(renders["auto"], renders["groups"])
                simulated = numpy.array_equal(renders["auto"], renders["simulate"])
                differing += not same
                cells = []
                for mode in MODES:
                    shares = []
                    for reference, pixels in refs.items():
                        share = far_share(renders[mode], pixels)
                        agree[mode, reference] += share <= AGREE
                        shares.append(f"{reference} {share:6.2%}")
                    cells.append(f"{mode} [{', '.join(shares)}]" if shares else mode)
                note = "auto=groups" if same else "auto=simulate" if simulated else "auto differs"
                print(f"  page {index + 1}: {note}; " + "; ".join(cells))
                if args.time:
                    line = []
                    for mode in MODES:
                        seconds, peak = timed(data, index, mode, scale, args.repeat)
                        totals[mode][0] += seconds
                        totals[mode][1] = max(totals[mode][1], peak)
                        line.append(f"{mode} {seconds * 1000:7.1f} ms {peak / 1e6:6.1f} MB")
                    print("    " + "; ".join(line))
                if args.out:
                    stem = path.stem.replace(" ", "_")
                    for mode, pixels in renders.items():
                        write_png(args.out / f"{stem}-p{index + 1}-{mode}.png", pixels)
                    for reference, pixels in refs.items():
                        write_png(args.out / f"{stem}-p{index + 1}-{reference}.png", pixels)
        except Exception as error:  # noqa: BLE001 -- one bad file must not end the run
            failed.append(path.name)
            print(f"{path.name}: failed: {type(error).__name__}: {error}")
    print(f"{len(files)} files, {pages} pages; auto differs from groups on {differing}")
    if misdetected:
        print(f"not taken for PDF/X: {', '.join(misdetected)}")
    if failed:
        print(f"failed: {', '.join(failed)}")
    for reference in references:
        counts = ", ".join(f"{mode} {agree[mode, reference]}/{pages}" for mode in MODES)
        cells = f"{AGREE:.1%} of {BLOCK}x{BLOCK} cells > {DELTA} apart"
        print(f"agree with {reference} (<= {cells}): {counts}")
    patches = [patch for path in files if (patch := patch_id(path)) is not None]
    if patches:
        counts = ", ".join(
            f"{mode} {sum(patch not in REVIEWED[mode] for patch in patches)}/{len(patches)}"
            for mode in MODES
        )
        print(f"reviewed against the ReadMes, patches passing: {counts}")
    if args.time:
        for mode, (seconds, peak) in totals.items():
            print(f"{mode}: {seconds:.2f} s in all, peak {peak / 1e6:.1f} MB")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
