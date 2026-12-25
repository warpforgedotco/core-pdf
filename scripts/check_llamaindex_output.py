"""Check that the llama_index facade returns the same Documents as llama-index-readers-file.

uv run --all-packages --with llama-index-readers-file==0.8.0 \
    --with llama-index-core==0.14.25 --with "pypdf[full]==6.21.4" \
    python scripts/check_llamaindex_output.py [--limit N]

Each upstream sample PDF goes through llama_index's PDFReader and the facade's PDFReader the
same way, and the Documents are compared: how many there are and their order, each one's text,
its metadata (keys in order, and values such as page_label and file_name), and its
get_content() under every MetadataMode. A file the real reader cannot read must fail in the
facade with the same exception class.

pages: PDFReader().load_data(path), one Document per page.
full: PDFReader(return_full_document=True).load_data(path), one Document for the file.
extra: PDFReader().load_data(path, extra_info), with extra_info overriding file_name.

pypdf is pinned, since llama_index's text is pypdf's extract_text(). The pypdf facade follows
pypdf 7.4.2, but llama-index-readers-file 0.8.0 requires pypdf<7, so the real reader runs on
pypdf 6.21.4, the newest it accepts. The facade's PDFReader calls the pypdf facade, so its text
is pypdf 7.4.2's, and the files where 7.4.2's text differs from 6.21.4's are DEPARTURES.

That run alone would let the facade's reader differ from llama_index's in any white-space of a
listed file. So the check also runs with the real reader on the pypdf the facade follows, which
only an override of llama_index's requirement installs, and uv run takes none. This changes
.venv; a uv sync puts it back:

uv sync --all-packages --group test
uv pip install --overrides <(echo "pypdf[full]==7.4.2") llama-index-readers-file==0.8.0 \
    llama-index-core==0.14.25 "pypdf[full]==7.4.2"
uv run --no-sync python scripts/check_llamaindex_output.py --same-pypdf [--limit N]

The check reads the version of the pypdf installed. Where it is the facade's, the departures
do not apply, and every file must be identical. --same-pypdf fails the check if it is another,
so that this run cannot pass as a repeat of the first.

llama_index wraps load_data in tenacity's @retry, so a file it cannot read raises
tenacity.RetryError after three attempts. The facade cannot raise tenacity's class without
depending on it, so the check compares the class of the error the last attempt raised.

Files run in sorted order, at most --limit of them (default 200, all the samples, about a minute
or two). Every difference fails the check unless DEPARTURES lists it, with the reason the
facade does not follow llama_index there, and the real reader runs on another pypdf than the
facade follows. A listed file may differ only as its reason says:
the same Documents and metadata, with text that differs in white-space, or in its characters
where the reason is those. A listed file that matches fails the check too, so the list stays
true.
"""

import argparse
import collections
import glob
import importlib.metadata
import logging
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import tenacity  # ty: ignore[unresolved-import]
from llama_index.core.schema import MetadataMode as RealMetadataMode  # ty: ignore[unresolved-import]
from llama_index.readers.file import PDFReader as RealPDFReader  # ty: ignore[unresolved-import]

from core_pdf_compat.llamaindex import MetadataMode as FacadeMetadataMode
from core_pdf_compat.llamaindex import PDFReader as FacadePDFReader
from core_pdf_compat.pypdf import __version__ as facade_pypdf

PATTERNS = (
    "tests/upstream/pdfplumber/tests/pdfs/*.pdf",
    "tests/upstream/pdfminer.six/samples/*.pdf",
    "tests/upstream/pdfminer.six/samples/contrib/*.pdf",
    "tests/upstream/pypdf/resources/*.pdf",
    "tests/upstream/pypdf/sample-files/**/*.pdf",
)
EXTRA_INFO = {"source": "check", "file_name": "renamed.pdf"}
# (mode, file name) -> why the facade's Documents differ from llama_index's there.
# llama_index's text is pypdf's extract_text(), and pypdf 7 reworked how it places spaces and
# line breaks. Only pypdf's text differs: with real pypdf 7.4.2 installed under the real
# reader, which its requirement of pypdf<7 rules out, the facade matches it on every file, and
# the check's second run holds it to that.
#
# Since 7.0.0: a text fragment that the line span keeps on the current line but that moved to
# another baseline is separated with a space (#4254).
PYPDF_7_0_TEXT = (
    "issue-1061-colour-space-stack.pdf",
    "issue_495_pdfobjref.pdf",
    "issue-1279-example.pdf",
    "issue-192-example.pdf",
    "issue-336-example.pdf",
    "issue-71-duplicate-chars-2.pdf",
    "issue-982-example.pdf",
    "GeoBase_NHNC1_Data_Model_UML_EN.pdf",
    "issue-604.pdf",
    "GeoTopo-komprimiert.pdf",
    "GeoTopo.pdf",
)
# By 7.4.2: a space or a line break stands elsewhere than in 6.21.4's text, as in
# "troublemakers" for "troublem akers" and "Foo:\tbar" for "Foo:\n\tbar".
PYPDF_7_4_TEXT = (
    "issue_566_test_2.pdf",
    "issue-00352-asw-oct96-p41.pdf",
    "issue-791-non-unicode-cmap.pdf",
    "pr-00530-ml-lines.pdf",
    "simple5.pdf",
    "2023-06-20-PV.pdf",
    "chelsea_pdta.pdf",
    "cupertino_usd_4-6-16.pdf",
    "federal-register-2020-17221.pdf",
    "issue-1147-example.pdf",
    "issue-13-151201DSP-Fond-581-90D.pdf",
    "issue-316-example.pdf",
    "issue-461-example.pdf",
    "issue-463-example.pdf",
    "issue-71-duplicate-chars.pdf",
    "issue-842-example.pdf",
    "issue-912.pdf",
    "la-precinct-bulletin-2014-p1.pdf",
    "nics-background-checks-2015-11-rotated.pdf",
    "nics-background-checks-2015-11.pdf",
    "page-boxes-example.pdf",
    "pr-136-example.pdf",
    "example.pdf",
    "issue-301.pdf",
    "outline-without-title.pdf",
    "outlines-with-invalid-destinations.pdf",
    "pdflatex-outline.pdf",
    "reportlab-inline-image.pdf",
    "Sample_Td-matrix.pdf",
    "SF424_page2.pdf",
    "superscript-pdftex.pdf",
    "two-different-pages.pdf",
    "visitor_text_position.pdf",
    "inline-image.pdf",
    "google-doc-document.pdf",
    "reportlab-overlay.pdf",
    "mistitled_outlines_example.pdf",
    "habibi-oneline-cmap.pdf",
    "habibi-rotated.pdf",
    "habibi.pdf",
    "crazyones-pdfa.pdf",
    "pdfkit.pdf",
    "multicolumn.pdf",
)
# By 7.4.2: the characters of an embedded font, which 6.21.4 and 7.0.0 take from the font
# program when fontTools is installed, and get wrong here ("o(h\u00f4..i.p3xSTRxt" for
# "37,499.96DISTRICT"). Only in these files may the text differ in more than white-space.
PYPDF_7_4_CHARACTERS = ("senate-expenditures.pdf",)
DEPARTURES: dict[tuple[str, str], str] = {
    (mode, name): reason
    for names, reason in (
        (PYPDF_7_0_TEXT, "pypdf 7 text: a space before a fragment on another baseline (#4254)"),
        (PYPDF_7_4_TEXT, "pypdf 7.4.2 text: a space or line break placed differently"),
        (PYPDF_7_4_CHARACTERS, "pypdf 7.4.2 text: the characters of an embedded font"),
    )
    for name in names
    for mode in ("pages", "full", "extra")
}


def pages(reader: Any, path: Path) -> list[Any]:
    return reader().load_data(path)


def full(reader: Any, path: Path) -> list[Any]:
    return reader(return_full_document=True).load_data(path)


def extra(reader: Any, path: Path) -> list[Any]:
    return reader().load_data(path, dict(EXTRA_INFO))


MODES: dict[str, Callable[[Any, Path], list[Any]]] = {"pages": pages, "full": full, "extra": extra}


def summary(documents: list[Any], modes: Any) -> list[tuple[object, ...]]:
    return [
        (
            document.text,
            list(document.metadata.items()),
            *(document.get_content(metadata_mode=mode) for mode in modes),
        )
        for document in documents
    ]


FIELDS = ("text", "metadata", "content NONE", "content LLM", "content EMBED", "content ALL")
REAL_MODES = (
    RealMetadataMode.NONE,
    RealMetadataMode.LLM,
    RealMetadataMode.EMBED,
    RealMetadataMode.ALL,
)
FACADE_MODES = (
    FacadeMetadataMode.NONE,
    FacadeMetadataMode.LLM,
    FacadeMetadataMode.EMBED,
    FacadeMetadataMode.ALL,
)


def first_difference(expected: list[tuple[object, ...]], actual: list[tuple[object, ...]]) -> str:
    if len(expected) != len(actual):
        return f"llama_index {len(expected)} documents, facade {len(actual)}"
    for index, (want, got) in enumerate(zip(expected, actual, strict=True)):
        for field, x, y in zip(FIELDS, want, got, strict=True):
            if x != y:
                if isinstance(x, str) and isinstance(y, str):
                    at = next(
                        (i for i, (a, b) in enumerate(zip(x, y, strict=False)) if a != b),
                        min(len(x), len(y)),
                    )
                    x, y = x[max(0, at - 10) : at + 30], y[max(0, at - 10) : at + 30]
                    field = f"{field} at char {at}"
                return f"document {index} {field}: llama_index {x!r}, facade {y!r}"
    return "same"


def without_white_space(value: object) -> object:
    return "".join(value.split()) if isinstance(value, str) else value


def differs_as_listed(
    name: str, expected: list[tuple[object, ...]], actual: list[tuple[object, ...]]
) -> bool:
    """Whether the Documents differ only in what a departure covers: as many of them, with
    the same metadata, and each text the same once its white-space is left out. In a file of
    PYPDF_7_4_CHARACTERS the text may differ in its characters too.
    """
    if len(expected) != len(actual):
        return False
    metadata = FIELDS.index("metadata")
    if name in PYPDF_7_4_CHARACTERS:
        return all(
            want[metadata] == got[metadata] for want, got in zip(expected, actual, strict=True)
        )
    return all(
        without_white_space(x) == without_white_space(y)
        for want, got in zip(expected, actual, strict=True)
        for x, y in zip(want, got, strict=True)
    )


def real_error(error: BaseException) -> BaseException:
    if isinstance(error, tenacity.RetryError):
        inner = error.last_attempt.exception()
        if inner is not None:
            return inner
    return error


def error_name(error: BaseException | None) -> str:
    """The class's dotted name, the facade's read as the library it stands for."""
    if error is None:
        return "no error"
    kind = type(error)
    return f"{kind.__module__.removeprefix('core_pdf_compat.')}.{kind.__qualname__}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--same-pypdf", action="store_true")
    arguments = parser.parse_args()
    limit = arguments.limit
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    counts: collections.Counter[str] = collections.Counter()
    problems: list[str] = []
    # The departures are what pypdf's text became by the version the facade follows: with the
    # real reader on that version, none applies.
    real_pypdf = importlib.metadata.version("pypdf")
    departures = {} if real_pypdf == facade_pypdf else DEPARTURES
    print(
        f"llama_index on pypdf {real_pypdf}, the facade follows {facade_pypdf}: "
        + ("the listed departures apply" if departures else "every file must be identical")
    )
    if arguments.same_pypdf and real_pypdf != facade_pypdf:
        print(f"--same-pypdf: install pypdf {facade_pypdf} under llama_index's reader")
        return 1
    paths = sorted({path for pattern in PATTERNS for path in glob.glob(pattern, recursive=True)})
    for name_path in paths[:limit]:
        path = Path(name_path)
        for name, load in MODES.items():
            listed = departures.get((name, path.name))
            expected_error: BaseException | None = None
            actual_error: BaseException | None = None
            expected: list[tuple[object, ...]] = []
            actual: list[tuple[object, ...]] = []
            try:
                expected = summary(load(RealPDFReader, path), REAL_MODES)
            except Exception as error:  # noqa: BLE001
                expected_error = real_error(error)
            try:
                actual = summary(load(FacadePDFReader, path), FACADE_MODES)
            except Exception as error:  # noqa: BLE001
                actual_error = error
            if expected_error is not None or actual_error is not None:
                same = error_name(expected_error) == error_name(actual_error)
                difference = (
                    f"llama_index raises {expected_error!r}, facade {actual_error!r}"
                    if actual_error is not None
                    else f"llama_index raises {expected_error!r}, facade reads it"
                )
                if actual_error is not None and expected_error is None:
                    difference = f"facade raises {actual_error!r}"
                kind = "same error"
            else:
                same = expected == actual
                difference = "" if same else first_difference(expected, actual)
                kind = "identical"
            if same:
                counts[f"{name}: {kind}"] += 1
                if listed is not None:
                    counts[f"{name}: LISTED BUT IDENTICAL"] += 1
                    problems.append(f"{name} {path}: listed as a departure but identical")
            elif listed is not None and kind == "identical":
                # A departure is a difference in pypdf's text, and nothing else: an error on
                # one side, other metadata or a difference of another kind still fail.
                if differs_as_listed(path.name, expected, actual):
                    counts[f"{name}: differ, listed departure"] += 1
                else:
                    counts[f"{name}: DIFFERS BEYOND ITS DEPARTURE"] += 1
                    problems.append(f"{name} {path} more than its departure: {difference}"[:400])
            else:
                counts[f"{name}: DIFFER"] += 1
                problems.append(f"{name} {path} {difference}"[:400])
    print(f"{min(limit, len(paths))} of {len(paths)} files")
    for key, count in sorted(counts.items()):
        print(f"{count:>6}  {key}")
    for problem in problems:
        print(problem)
    failed = any(key.split(": ", 1)[1].isupper() for key in counts)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
