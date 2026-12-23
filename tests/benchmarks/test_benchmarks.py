"""CodSpeed benchmarks for core and the core_pdf_compat facades, on upstream test PDFs.

    uv run --all-packages --group benchmark pytest tests/benchmarks --codspeed

CI runs them under CodSpeed's CPU simulation (.github/workflows/codspeed.yml), which counts
instructions, so a result moves only when the code does. The calls are the ones
scripts/benchmark_facades.py times against the real libraries, on files picked from its run:
each takes tens of milliseconds, and most are where a facade was slowest next to its library.
Core's own extraction and rendering run on files picked for what they exercise: CJK text,
columns, dense tables, images. test_core_render builds a page's display list;
test_core_rasterize also draws its pixels. Both read a file's first page, so
test_core_render_pages builds the display lists of PAGES pages of the files in STEADY.
Reading a file's bytes happens outside the timed call.

Each facade's main calls read the first PAGES pages of the files in STEADY, each of 15 or 16
pages: past the first page, most of what a call costs is the pages rather than opening the
file. A case that reads pages says how many, as the last value of its row, and FILE_PAGES
says how many each file has. A case on a file of one or two pages reads all of it and says so:
it measures mostly the open and what a first page costs, the fonts it loads and the caches it
fills. The saves, the clones and the object reads walk a file's objects, not its pages.
scripts/check_benchmark_pages.py, run in CI, fails if a case asks for more pages than its
file has, or if FILE_PAGES is wrong. It also fails unless exactly one simulation shard of the
workflow selects each benchmark: a shard selects by a facade's name in the test's name.

Those calls are made once, with the garbage collector off, as pytest-codspeed turns it off
around every measured call. Three more kinds of benchmark measure what that leaves out:

- a *_document benchmark reads every page of a file of 15 or 16 pages, so what one page
  leaves for the next (a font's caches, the resolver's objects) is in the measurement.
  llama_index's, unstructured's and x-ray's calls take no page limit, so on those files
  they are *_document benchmarks too. test_core_render_document builds every page's display
  list and keeps them all, so the memory shard records what composed pages hold, and
  test_core_rasterize_document draws each page and lets it go before the next, so the
  shard records the most that drawing one page takes;
- a *_collector benchmark makes one of the calls above with the collector on, as a
  caller's process has it: a save or a clone, which allocate the most, or PAGES pages of
  text, which leave the collector a page's objects to traverse five times over;
- a *_repeated benchmark makes a call REPEATS times with the collector on, so what a call
  leaves behind for the next is in the time, and in the peak memory the memory shard of
  the workflow records.

Costs that grow faster than the page are measured apart, as the files above hold few of what
sets them off: test_core_rasterize_generated draws pages written here (GENERATED) of slanted
strokes, of DeviceCMYK colours and of a shading in a DeviceCMYK group, test_pypdf_images reads
pages' images, and test_pdfplumber has a case that drops duplicate chars and one that finds
tables by the text's alignment.

A benchmark's id is its history on CodSpeed: renaming one starts it again without a baseline.
"""

import asyncio
import gc
import io
import itertools
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "tests" / "upstream"

PLUMBER = "pdfplumber/tests/pdfs"
FILES = {
    "pr-138": f"{PLUMBER}/pr-138-example.pdf",
    "federal-register": f"{PLUMBER}/federal-register-2020-17221.pdf",
    "issue-598": f"{PLUMBER}/issue-598-example.pdf",
    "issue-982": f"{PLUMBER}/issue-982-example.pdf",
    "issue-914-xmp": "pypdf/resources/issue-914-xmp-data.pdf",
    "fontsampler": "pypdf/resources/fontsampler.pdf",
    "rect-ordering": "x-ray/tests/assets/rect_ordering_3.20.pdf",
    "whitespace-redactions": "x-ray/tests/assets/whitespace_redactions.pdf",
    # Stale xref offsets: opening it falls back to a scan of the whole file.
    "da-1p": "unstructured/example-docs/pdf/DA-1p.pdf",
    # CJK text in CID fonts, with ruled tables.
    "korean-tables": "unstructured/example-docs/pdf/korean-text-with-tables.pdf",
    # A two-column paper with figures and a table.
    "layout-parser": "unstructured/example-docs/pdf/layout-parser-paper.pdf",
    # One dense ruled table, rotated text in its header.
    "nics": f"{PLUMBER}/nics-background-checks-2015-11.pdf",
    # Pages of small-print tables, the slowest file per page core extracts in pdfplumber's tests.
    "warn-report": f"{PLUMBER}/WARN-Report-for-7-1-2015-to-03-25-2016.pdf",
    # Mostly embedded images.
    "embedded-images": "unstructured/example-docs/pdf/embedded-images.pdf",
    # nics turned a quarter: its text aligns at many more places, which the text strategy of
    # pdfplumber's table finder makes thousands of intersections of.
    "nics-rotated": f"{PLUMBER}/nics-background-checks-2015-11-rotated.pdf",
    # An image among many path operators.
    "issue-301": "pypdf/resources/issue-301.pdf",
    # One RGB image of 3048 by 3942 samples, drawn a fifth as wide on a page whose group blends
    # in DeviceCMYK, so every sample is converted to the group's space. No other file here has
    # a page group in a space other than DeviceRGB.
    "chevron-page": "unstructured/example-docs/pdf/chevron-page.pdf",
}
# The pages each file has. scripts/check_benchmark_pages.py compares them with the files.
FILE_PAGES = {
    "pr-138": 2,
    "federal-register": 15,
    "issue-598": 1,
    "issue-982": 8,
    "issue-914-xmp": 1,
    "fontsampler": 1,
    "rect-ordering": 1,
    "whitespace-redactions": 1,
    "da-1p": 1,
    "korean-tables": 1,
    "layout-parser": 16,
    "nics": 1,
    "warn-report": 16,
    "embedded-images": 1,
    "nics-rotated": 1,
    "issue-301": 1,
    "chevron-page": 1,
}
# The files every facade reads PAGES pages of: running text in columns, small-print tables
# that change the graphics state around each string, and a paper with many fonts and figures.
STEADY = ("federal-register", "warn-report", "layout-parser")
PAGES = 5
REPEATS = 3


def paged(names: str, *rows: tuple[Any, ...]) -> pytest.MarkDecorator:
    """Parametrize over rows whose last value is the pages the case reads.

    The ids leave the page count out, so a case keeps its id, and its history, whatever
    it reads: ("federal-register", "chars", PAGES) is [federal-register-chars].
    """
    return pytest.mark.parametrize(f"{names},pages", rows, ids=["-".join(row[:-1]) for row in rows])


def data(name: str) -> bytes:
    path = UPSTREAM / FILES[name]
    if not path.exists():
        pytest.skip(f"{path} is missing; run git submodule update --init --recursive --depth 1")
    return path.read_bytes()


def path_of(name: str) -> str:
    data(name)
    return str(UPSTREAM / FILES[name])


def collecting(run: Callable[[], object]) -> Callable[[], None]:
    """run, with the garbage collector on while it runs.

    Everything already allocated is frozen first, so the collector traverses only what the
    call allocates: its cost then does not depend on what pytest and the earlier benchmarks
    left in the process. A call that pauses the collector (core_pdf.impl.base.collector)
    finds it on, and so turns it back on when it ends, as it does for a caller.
    """

    def collected() -> None:
        enabled = gc.isenabled()
        gc.freeze()
        gc.enable()
        try:
            run()
        finally:
            if not enabled:
                gc.disable()
            gc.unfreeze()

    return collected


def repeated(run: Callable[[], object]) -> Callable[[], None]:
    def runs() -> None:
        for _ in range(REPEATS):
            run()

    return runs


def edited(editor: Any) -> Any:
    """The edit scripts/check_document_rewrite.py makes: a new Info dictionary."""
    from core_pdf.impl.base.types import PdfString  # noqa: PLC0415

    editor.trailer["Info"] = editor.add_object({"Title": PdfString(b"Rewritten")})
    return editor


@pytest.mark.parametrize("name", ["pr-138", "issue-598", "issue-914-xmp"])
def test_core_rewrite(benchmark: Any, name: str) -> None:
    from core_pdf import EditableDocument, PdfDocument  # noqa: PLC0415

    source = data(name)

    def run() -> None:
        with PdfDocument.open(source) as document:
            edited(EditableDocument(document)).save()

    benchmark(run)


@pytest.mark.parametrize("name", ["pr-138", "issue-914-xmp", "issue-982"])
def test_core_incremental(benchmark: Any, name: str) -> None:
    from core_pdf import EditableDocument, PdfDocument  # noqa: PLC0415

    source = data(name)

    def run() -> None:
        with PdfDocument.open(source) as document:
            edited(EditableDocument(document)).save_incremental()

    benchmark(run)


def core_extract(name: str, pages: int) -> Callable[[], None]:
    from core_pdf import PdfDocument  # noqa: PLC0415

    source = data(name)

    def run() -> None:
        with PdfDocument.open(source) as document:
            document.extract(pages=range(1, pages + 1))

    return run


# The files of one page are each picked for what that page holds, and measure the open too.
@paged(
    "name",
    ("federal-register", PAGES),
    ("korean-tables", 1),
    ("layout-parser", PAGES),
    ("nics", 1),
    ("warn-report", PAGES),
    ("embedded-images", 1),
)
def test_core_extract(benchmark: Any, name: str, pages: int) -> None:
    benchmark(core_extract(name, pages))


# A display list, and below its pixels, of a file's first page alone.
@pytest.mark.parametrize("name", ["pr-138", "nics", "layout-parser"])
def test_core_render(benchmark: Any, name: str) -> None:
    from core_pdf import PdfDocument  # noqa: PLC0415

    source = data(name)

    def run() -> None:
        with PdfDocument.open(source) as document:
            document.pages[0].render()

    benchmark(run)


@pytest.mark.parametrize(
    "name", ["pr-138", "nics", "layout-parser", "embedded-images", "chevron-page"]
)
def test_core_rasterize(benchmark: Any, name: str) -> None:
    from core_pdf import PdfDocument  # noqa: PLC0415

    source = data(name)

    def run() -> None:
        with PdfDocument.open(source) as document:
            document.pages[0].render().rasterize()

    benchmark(run)


# The display lists of a file's first PAGES pages, as test_core_extract reads their text: past
# the first page the fonts are loaded, so most of the time is the pages' own.
@paged("name", ("federal-register", PAGES), ("layout-parser", PAGES), ("warn-report", PAGES))
def test_core_render_pages(benchmark: Any, name: str, pages: int) -> None:
    from core_pdf import PdfDocument  # noqa: PLC0415

    source = data(name)

    def run() -> None:
        with PdfDocument.open(source) as document:
            for page in document.pages[:pages]:
                page.render()

    benchmark(run)


def one_page(size: int, group: str, resources: str, content: str, *objects: str) -> bytes:
    """A PDF of one square page; objects are numbered from 5."""
    bodies = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {size} {size}] {group} "
        f"/Resources << {resources} >> /Contents 4 0 R >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
        *objects,
    ]
    out = "%PDF-1.7\n"
    offsets = []
    for number, body in enumerate(bodies, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    table = "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    size = len(bodies) + 1
    return (
        f"{out}xref\n0 {size}\n0000000000 65535 f \n{table}"
        f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{len(out)}\n%%EOF\n"
    ).encode()


def slanted_strokes(call: int) -> bytes:
    """Thin diagonals from one side of the page to the other, as hatching draws them."""
    lines = (f"{10 + step} 10 m 590 {590 - step} l S" for step in range(0, 500, 20))
    return one_page(600, "", "", f"1 w {call % 7} 0 0 RG\n" + "\n".join(lines))


def cmyk_colors(call: int) -> bytes:
    """256 squares, each of a DeviceCMYK colour of its own, and of its own to this call."""
    squares = (
        f"{column / 16} {row / 16} {call % 256 / 255:.4f} 0 k {column * 12} {row * 12} 12 12 re f"
        for row in range(16)
        for column in range(16)
    )
    return one_page(192, "", "", "\n".join(squares))


def cmyk_shading(call: int) -> bytes:
    """A shading whose function is evaluated at each pixel, in a page whose group blends in
    DeviceCMYK. It gives 81 colours, not one for each pixel: a colour converted alone takes
    about 2 ms."""
    step = "8 mul round 8 div"
    program = f"{{ {step} exch {step} {call % 256 / 255:.4f} 0 }}"
    return one_page(
        150,
        "/Group << /S /Transparency /CS /DeviceCMYK >>",
        "/Shading << /S 5 0 R >>",
        "/S sh",
        "<< /ShadingType 1 /ColorSpace /DeviceCMYK /Matrix [150 0 0 150 0 0] /Function 6 0 R >>",
        "<< /FunctionType 4 /Domain [0 1 0 1] /Range [0 1 0 1 0 1 0 1] "
        f"/Length {len(program)} >>\nstream\n{program}\nendstream",
    )


# Pages no upstream file the benchmark job checks out has. Each is given the number of the call
# it is for: core keeps the colours it has converted, and CodSpeed makes a call once unmeasured
# before the one it measures, so a page of the same colours would find them all converted.
GENERATED: dict[str, Callable[[int], bytes]] = {
    "slanted-strokes": slanted_strokes,
    "cmyk-colors": cmyk_colors,
    "cmyk-shading": cmyk_shading,
}


@pytest.mark.parametrize("name", list(GENERATED))
def test_core_rasterize_generated(benchmark: Any, name: str) -> None:
    from core_pdf import PdfDocument  # noqa: PLC0415

    calls = itertools.count()

    def run(source: bytes) -> None:
        with PdfDocument.open(source) as document:
            document.pages[0].render().rasterize()

    # setup runs before each call, outside what is measured.
    benchmark.pedantic(run, setup=lambda: ((GENERATED[name](next(calls)),), {}))


def pypdf_text(source: bytes, pages: int, options: dict[str, Any]) -> None:
    from core_pdf_compat import pypdf  # noqa: PLC0415

    reader = pypdf.PdfReader(io.BytesIO(source))
    for page in reader.pages[:pages]:
        page.extract_text(**options)


def pypdf_write(make: Callable[[bytes], Any]) -> Callable[[bytes], None]:
    def run(source: bytes) -> None:
        make(source).write(io.BytesIO())

    return run


def pypdf_incremental(source: bytes) -> Any:
    from core_pdf_compat import pypdf  # noqa: PLC0415

    writer = pypdf.PdfWriter(io.BytesIO(source), incremental=True)
    writer.add_metadata({"/Title": "x"})
    return writer


def pypdf_clone(source: bytes) -> Any:
    from core_pdf_compat import pypdf  # noqa: PLC0415

    return pypdf.PdfWriter(clone_from=io.BytesIO(source))


def pypdf_append(source: bytes) -> Any:
    from core_pdf_compat import pypdf  # noqa: PLC0415

    writer = pypdf.PdfWriter()
    writer.append(pypdf.PdfReader(io.BytesIO(source)))
    return writer


def pypdf_reads(source: bytes) -> None:
    from core_pdf_compat import pypdf  # noqa: PLC0415

    reader = pypdf.PdfReader(io.BytesIO(source))
    numbers = [(n, g) for g, entries in reader.xref.items() for n in entries]
    numbers += [(n, 0) for n in reader.xref_objStm]
    for number, generation in numbers:
        value = reader.get_object(pypdf.generic.IndirectObject(number, generation, reader))
        if value is not None:
            value.write_to_stream(io.BytesIO())
        if isinstance(value, pypdf.generic.StreamObject):
            value.get_data()


PYPDF_TEXT: dict[str, dict[str, Any]] = {"text": {}, "layout": {"extraction_mode": "layout"}}
# These walk a file's objects, not its pages.
PYPDF_OBJECTS: dict[str, Callable[[bytes], None]] = {
    "incremental": pypdf_write(pypdf_incremental),
    "clone": pypdf_write(pypdf_clone),
    "append": pypdf_write(pypdf_append),
    "reads": pypdf_reads,
}


# pr-138 has two pages, so its text is mostly the open and the fonts. warn-report's layout
# text takes three times its plain text, so layout mode leaves that file out. The other
# operations take None for the pages: they walk the file's objects.
@paged(
    "operation,name",
    ("text", "pr-138", 2),
    ("text", "federal-register", PAGES),
    ("text", "warn-report", PAGES),
    ("text", "layout-parser", PAGES),
    ("layout", "pr-138", 2),
    ("layout", "federal-register", PAGES),
    ("layout", "layout-parser", PAGES),
    ("incremental", "issue-914-xmp", None),
    ("incremental", "issue-982", None),
    ("clone", "pr-138", None),
    ("clone", "issue-598", None),
    ("append", "pr-138", None),
    ("append", "fontsampler", None),
    ("reads", "pr-138", None),
    ("reads", "issue-598", None),
)
def test_pypdf(benchmark: Any, operation: str, name: str, pages: int | None) -> None:
    source = data(name)
    if pages is None:
        benchmark(PYPDF_OBJECTS[operation], source)
    else:
        benchmark(pypdf_text, source, pages, PYPDF_TEXT[operation])


# nics has no image to find, and issue-301 one, both among thousands of other operators.
@paged("name", ("nics", 1), ("issue-301", 1))
def test_pypdf_images(benchmark: Any, name: str, pages: int) -> None:
    from core_pdf_compat import pypdf  # noqa: PLC0415

    source = data(name)

    def run() -> None:
        for page in pypdf.PdfReader(io.BytesIO(source)).pages[:pages]:
            for image in page.images:
                _ = image.data

    benchmark(run)


def pdfminer_text(name: str, pages: int) -> Callable[[], object]:
    """pages: pdfminer's maxpages, where 0 is every page."""
    import core_pdf_compat.pdfminer as high_level  # noqa: PLC0415

    path = path_of(name)
    return lambda: high_level.extract_text(path, maxpages=pages)


# da-1p, of one page, has stale xref offsets: its time is the scan of the whole file that
# opens it. warn-report changes the colour or the graphics state around each string it shows.
@paged("name", ("da-1p", 1), ("warn-report", PAGES), ("layout-parser", PAGES))
def test_pdfminer_extract_text(benchmark: Any, name: str, pages: int) -> None:
    benchmark(pdfminer_text(name, pages))


# The layout tree of running text in columns, walked for the text of every item.
@paged("name", ("federal-register", PAGES))
def test_pdfminer_extract_pages(benchmark: Any, name: str, pages: int) -> None:
    import core_pdf_compat.pdfminer as high_level  # noqa: PLC0415

    def walk(item: Any) -> None:
        if hasattr(item, "get_text"):
            item.get_text()
        if hasattr(type(item), "__iter__"):
            for child in item:
                walk(child)

    path = path_of(name)

    def run() -> None:
        for page in high_level.extract_pages(path, maxpages=pages):
            walk(page)

    benchmark(run)


PLUMBER_CHECKS: dict[str, Callable[[Any], object]] = {
    "chars": lambda page: page.chars,
    "words": lambda page: page.extract_words(),
    "text": lambda page: page.extract_text(),
    "layout": lambda page: page.extract_text(layout=True),
    "tables": lambda page: page.extract_tables(),
    "text-tables": lambda page: page.extract_tables(
        {"vertical_strategy": "text", "horizontal_strategy": "text"}
    ),
    "deduped": lambda page: page.dedupe_chars(),
}


def pdfplumber_pages(name: str, check: str, pages: int | None) -> Callable[[], None]:
    """pages: None is every page."""
    from core_pdf_compat import pdfplumber  # noqa: PLC0415

    path = path_of(name)
    measure = PLUMBER_CHECKS[check]

    def run() -> None:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages[:pages]:
                measure(page)

    return run


# Each check parses the pages first, so the checks are spread over the files rather than
# all made on each: the words and the layout text of running text, the text of a paper,
# the tables of pages of them. pr-138, of two pages, is mostly the open and the fonts, and
# nics is one page holding one dense table. One page is enough for the chars without their
# duplicates: what can make that slow is the number of chars on a page, not of pages.
@paged(
    "name,check",
    ("pr-138", "chars", 2),
    ("federal-register", "chars", PAGES),
    ("federal-register", "words", PAGES),
    ("federal-register", "layout", PAGES),
    ("layout-parser", "text", PAGES),
    ("warn-report", "tables", PAGES),
    ("nics", "tables", 1),
    ("nics-rotated", "text-tables", 1),
    ("federal-register", "deduped", 1),
)
def test_pdfplumber(benchmark: Any, check: str, name: str, pages: int) -> None:
    benchmark(pdfplumber_pages(name, check, pages))


def xray_inspect(name: str) -> Callable[[], object]:
    from core_pdf_compat import xray  # noqa: PLC0415

    source = data(name)
    return lambda: asyncio.run(xray.inspect(source))


# inspect takes no page limit. Each of these files is one page with redaction rectangles
# over text, so they measure the open and the checks a rectangle sets off.
@pytest.mark.parametrize("name", ["rect-ordering", "whitespace-redactions"])
def test_xray_inspect(benchmark: Any, name: str) -> None:
    benchmark(xray_inspect(name))


def core_rewrite(name: str) -> Callable[[], None]:
    from core_pdf import EditableDocument, PdfDocument  # noqa: PLC0415

    source = data(name)

    def run() -> None:
        with PdfDocument.open(source) as document:
            edited(EditableDocument(document)).save()

    return run


def pypdf_document_text(name: str) -> Callable[[], None]:
    from core_pdf_compat import pypdf  # noqa: PLC0415

    source = data(name)

    def run() -> None:
        for page in pypdf.PdfReader(io.BytesIO(source)).pages:
            page.extract_text()

    return run


def pypdf_operation(operation: str, name: str) -> Callable[[], None]:
    run = PYPDF_OBJECTS[operation]
    source = data(name)
    return lambda: run(source)


@pytest.mark.parametrize("name", ["warn-report"])
def test_core_document(benchmark: Any, name: str) -> None:
    from core_pdf import PdfDocument  # noqa: PLC0415

    source = data(name)

    def run() -> None:
        with PdfDocument.open(source) as document:
            document.extract()

    benchmark(run)


# Every page's display list, each kept until the last is built, as a caller holds them that
# composes a document before it draws any of it. The memory shard's peak is then what composed
# pages keep. federal-register is running text: nearly all a page of it holds is glyph outlines.
@pytest.mark.parametrize("name", ["federal-register"])
def test_core_render_document(benchmark: Any, name: str) -> None:
    from core_pdf import PdfDocument  # noqa: PLC0415

    source = data(name)

    def run() -> list[Any]:
        with PdfDocument.open(source) as document:
            return [page.render() for page in document.pages]

    benchmark(run)


# Every page's pixels, each page composed, drawn and let go before the next, as a caller draws
# a document page by page. The memory shard's peak is then the most one page takes to draw,
# and nothing else draws pages past a file's first. layout-parser's pages hold what costs the
# most to draw across the upstream files: text in runs of glyph outlines, transparency groups,
# and five figures of 1 to 7 million RGB samples under soft masks, each drawn far smaller.
@pytest.mark.parametrize("name", ["layout-parser"])
def test_core_rasterize_document(benchmark: Any, name: str) -> None:
    from core_pdf import PdfDocument  # noqa: PLC0415

    source = data(name)

    def run() -> None:
        with PdfDocument.open(source) as document:
            for page in document.pages:
                page.render().rasterize()

    benchmark(run)


@pytest.mark.parametrize("name", ["layout-parser"])
def test_pypdf_document(benchmark: Any, name: str) -> None:
    benchmark(pypdf_document_text(name))


@pytest.mark.parametrize("name", ["federal-register", "warn-report"])
def test_pdfminer_document(benchmark: Any, name: str) -> None:
    benchmark(pdfminer_text(name, 0))


@pytest.mark.parametrize(("name", "check"), [("federal-register", "chars")])
def test_pdfplumber_document(benchmark: Any, check: str, name: str) -> None:
    benchmark(pdfplumber_pages(name, check, None))


# PDFReader.load_data reads every page, through the pypdf facade.
@pytest.mark.parametrize("name", ["federal-register", "layout-parser"])
def test_llamaindex_document(benchmark: Any, name: str) -> None:
    from core_pdf_compat.llamaindex import PDFReader  # noqa: PLC0415

    path = Path(path_of(name))
    benchmark(lambda: PDFReader().load_data(path))


# partition_pdf reads every page. The one file: this is the slowest call here, and the other
# two files take a fifth to a half longer still.
@pytest.mark.parametrize("name", ["layout-parser"])
def test_unstructured_document(benchmark: Any, name: str) -> None:
    from core_pdf_compat.unstructured import partition_pdf  # noqa: PLC0415

    path = path_of(name)
    benchmark(lambda: [element.text for element in partition_pdf(path, strategy="fast")])


# inspect reads every page. federal-register draws few rectangles, so its pages cost little;
# layout-parser's figures draw more. warn-report's ruled tables take about eight times as
# long as layout-parser, so it is left out.
@pytest.mark.parametrize("name", ["federal-register", "layout-parser"])
def test_xray_document(benchmark: Any, name: str) -> None:
    benchmark(xray_inspect(name))


@pytest.mark.parametrize("name", ["issue-598"])
def test_core_collector(benchmark: Any, name: str) -> None:
    benchmark(collecting(core_rewrite(name)))


# Each collector case that reads pages, here and below, has a twin above that reads the same
# pages with the collector off: the difference between the two is what the collector costs.
@paged("name", ("federal-register", PAGES))
def test_core_extract_collector(benchmark: Any, name: str, pages: int) -> None:
    benchmark(collecting(core_extract(name, pages)))


@pytest.mark.parametrize(("operation", "name"), [("clone", "issue-598"), ("reads", "issue-598")])
def test_pypdf_collector(benchmark: Any, operation: str, name: str) -> None:
    benchmark(collecting(pypdf_operation(operation, name)))


@paged("name", ("layout-parser", PAGES))
def test_pdfminer_collector(benchmark: Any, name: str, pages: int) -> None:
    benchmark(collecting(pdfminer_text(name, pages)))


@paged("name,check", ("federal-register", "chars", PAGES))
def test_pdfplumber_collector(benchmark: Any, check: str, name: str, pages: int) -> None:
    benchmark(collecting(pdfplumber_pages(name, check, pages)))


@pytest.mark.parametrize(("operation", "name"), [("clone", "issue-598")])
def test_pypdf_repeated(benchmark: Any, operation: str, name: str) -> None:
    benchmark(collecting(repeated(pypdf_operation(operation, name))))


@paged("name,check", ("federal-register", "chars", PAGES))
def test_pdfplumber_repeated(benchmark: Any, check: str, name: str, pages: int) -> None:
    benchmark(collecting(repeated(pdfplumber_pages(name, check, pages))))
