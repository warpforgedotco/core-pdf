# SPDX-License-Identifier: AGPL-3.0-only

"""Check the compiled PypdfTextWalker against the pypdf facade's own text loop.

extract_text() without a visitor runs PypdfTextWalker, which reads a content stream and applies
its operators in C; with one it runs LegacyTextExtractor.extract's Python loop. The two must
give the same text, warnings and errors. This compares them on the first pages of the upstream
test PDFs, on the same pages with bytes of their content streams changed, added and removed,
and on content streams of random operators, operands and syntax errors shown with those
pages' fonts. Differences are printed with the case that reproduces them.

The Python loop parses a whole stream before applying any of it, and the compiled one as it
goes. So warnings are compared without their order; a page that draws an XObject and has a
syntax error may fail in the XObject first, with other warnings than the Python loop's; and
one the facade reads again, after an XObject it cannot read, may repeat them other times.

uv run --all-packages python scripts/check_pypdf_text_kernel.py [--pages N] [--rounds N] [files]
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import random
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple
from unittest.mock import patch

from core_pdf_compat import pypdf
from core_pdf_compat.pypdf import _text

CORPUS = ("tests/upstream/**/*.pdf",)
SIZE_LIMIT = 4_000_000
# A reference's repr has its reader's address.
ADDRESS = re.compile(r"(IndirectObject\(\d+, \d+), \d+")
ORIENTATIONS = ((0, 90, 180, 270), (0,), (90, 270), (180,))

type Rewrite = Callable[[bytes], bytes]

TOKENS = (
    b"BT ET q Q cm TL Tf Td TD Tm T* Tj TJ ' \" Do BDC EMC re W n f gs Tc Tw Tz g rg BI ID EI "
    b"true false null R obj xyz T Tjx ) ] > } { >> % %c\n ( < << [ / + - . 5Tm 1.2.3 7-5 --3"
).split(b" ")
BYTES = b"()<>[]/%\\ \n\r\x00.-+0123456789TjJmdfqQBEc*'\"\xe9"


class Outcome(NamedTuple):
    text: str
    raised: bool
    drew: bool
    read_again: bool
    messages: Counter[str]


def agree(python: Outcome, compiled: Outcome) -> bool:
    if python.raised and compiled.raised and compiled.drew:
        return True
    if python.text != compiled.text:
        return False
    if python.read_again and compiled.read_again:
        return python.messages.keys() == compiled.messages.keys()
    return python.messages == compiled.messages


class Collected(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(f"{record.name}: {record.getMessage()}")


def number(source: random.Random) -> bytes:
    return source.choice(
        (
            b"0",
            b"1",
            b"-1",
            b"12",
            b"+4",
            b"-0",
            b".5",
            b"-.25",
            b"3.",
            b"0.0000001",
            b"123456789012345",
            b"1234567890123456",
            b"1.23456789012345678",
            b"%d" % source.randint(-900, 900),
            b"%.3f" % source.uniform(-20, 20),
            b"%.6f" % source.uniform(-1, 1),
        )
    )


def string(source: random.Random) -> bytes:
    codes = bytes(
        source.choice((source.randrange(256), source.randrange(32, 127), 32))
        for _ in range(source.choice((0, 1, 2, 3, 8, 20)))
    )
    match source.randrange(7):
        case 0:
            return b"<" + codes.hex().encode() + b">"
        case 1:
            return b"<" + codes.hex(" ").encode() + source.choice((b"", b"a", b" ")) + b">"
        case 2:
            return b"(" + codes + b")"
        case 3:
            return b"(" + b"".join(b"\\%03o" % code for code in codes) + b"\\7\\53\\\r\n\\\n\\q)"
        case 4:
            return b"(a(b)\\)\\(c\r\nd\re\nf\\n\\r\\t\\b\\f\\\\)"
        case 5:
            return b"(" + b"".join(source.choices((b"\n", b"\r", b"\\", b"a"), k=8)) + b" )"
        case _:
            return b"(" + bytes(code for code in codes if code not in b"()\\") + b")"


def array(source: random.Random) -> bytes:
    separator = source.choice((b"", b" ", b"\n"))
    items = [source.choice((number, string))(source) for _ in range(source.choice((0, 1, 4, 9)))]
    if source.random() < 0.1:
        items.append(source.choice((b"/N", b"[1]", b"null", b"true", b"<<>>", b"%c\n")))
    return b"[" + separator.join(items) + b"]"


def dictionary(source: random.Random) -> bytes:
    entries = (b"/MCID 4", b"/Lang (en-US)", b"/A<FEFF>", b"/A/B", b"/B [1 2]", b"/C true", b"/D")
    return b"<<" + b"".join(source.choices(entries, k=source.randrange(4))) + b">>"


def operation(source: random.Random, fonts: list[bytes]) -> bytes:
    def numbers(count: int) -> bytes:
        return b" ".join(number(source) for _ in range(count))

    def matrix() -> bytes:
        size = source.choice((b"1", b"9.96", b"-1", b"0.5", b"0"))
        turned = b"0 %b -%b 0 " % (size, size.lstrip(b"-"))
        straight = b"%b 0 0 %b " % (size, size)
        return source.choice((straight, straight, turned)) + numbers(2)

    match source.randrange(20):
        case 0 | 1 | 2:
            return string(source) + source.choice((b"Tj", b" Tj", b" '"))
        case 3 | 4 | 5:
            return array(source) + source.choice((b"TJ", b" TJ"))
        case 6 | 7:
            return numbers(2) + source.choice((b" Td", b" TD", b" Td", b" TL"))
        case 8 | 9:
            return matrix() + source.choice((b" Tm", b" Tm", b" cm"))
        case 10 | 11:
            name = source.choice((*fonts, *fonts, b"None", b"F#31", b"\xe9"))
            return b"/" + name + b" " + source.choice((b"12", b"9.96", b"0", b"-8")) + b" Tf"
        case 12:
            return source.choice((b"BT", b"ET", b"T*", b"q", b"Q", b"Q", b"ET BT"))
        case 13:
            return b"/P " + dictionary(source) + b" BDC"
        case 14:
            return numbers(source.randrange(8)) + b" " + source.choice(TOKENS)
        case 15:
            return source.choice((string(source), array(source), b"/N")) + source.choice(TOKENS)
        case 16:
            return numbers(2) + b" " + string(source) + b' "'
        case 17:
            return numbers(18) + b" re"
        case 18:
            return source.choice(TOKENS) if source.random() < 0.3 else b"0 0 10 10 re W* n"
        case _:
            return b"/Span BMC 1 0 0 rg 0.5 g /GS0 gs EMC"


def soup(seed: int, fonts: list[bytes]) -> Rewrite:
    source = random.Random(seed)
    separator = source.choice((b" ", b"\n", b"\r\n"))
    data = separator.join(operation(source, fonts) for _ in range(source.choice((5, 40, 200))))
    return lambda _: data


def damage(seed: int) -> Rewrite:
    def rewrite(data: bytes) -> bytes:
        source = random.Random(seed)
        damaged = bytearray(data)
        for _ in range(source.choice((1, 2, 10))):
            at = source.randrange(len(damaged) + 1)
            match source.randrange(4):
                case 0:
                    damaged[at : at + 1] = bytes((source.choice(BYTES),))
                case 1:
                    damaged[at:at] = bytes(source.choices(BYTES, k=source.choice((1, 1, 5))))
                case 2:
                    del damaged[at : at + source.choice((1, 1, 2, 30))]
                case _:
                    damaged[at:at] = b" " + source.choice(TOKENS) + b" "
        return bytes(damaged)

    return rewrite


def outcome(
    data: bytes, page: int, rewrite: Rewrite | None, orientations: tuple[int, ...], compiled: bool
) -> Outcome:
    collected = Collected()
    logger = logging.getLogger("core_pdf_compat")
    logger.addHandler(collected)
    extract = _text.LegacyTextExtractor.extract

    page_data: bytes | None = None
    raised = drew = False
    page_reads = 0

    def rewritten(self: Any, streams: Any = None, data: bytes | None = None) -> str:
        nonlocal page_data, page_reads
        page_reads += streams is None
        if rewrite is not None and streams is None and page_data is not None:
            # The facade reads a page again, another way, after some errors.
            data = page_data
        else:
            if data is None:
                content = self.page.content_streams if streams is None else streams
                data = b"\n".join(_text.pypdf_data(stream) for stream in content)
            if rewrite is not None:
                data = rewrite(data)
                if streams is None:
                    page_data = data
        if not compiled and not _text.has_text_operator(data):
            # Content with no operator that shows text is left unread unless a visitor is
            # to see it, as in pypdf. The Python loop runs here as if one were, with none.
            return ""
        return extract(self, data=data)

    paint = _text.LegacyTextExtractor.paint_form_xobject

    def painted(self: Any, operands: tuple[object, ...]) -> None:
        # A Do that enters no form, warns of nothing and does not fail leaves no trace.
        nonlocal drew
        before = self.invocations.count, len(collected.messages)
        try:
            paint(self, operands)
        except Exception:
            drew = True
            raise
        drew = drew or before != (self.invocations.count, len(collected.messages))

    try:
        with (
            patch.object(_text.LegacyTextExtractor, "extract", rewritten),
            patch.object(_text.LegacyTextExtractor, "paint_form_xobject", painted),
            patch.object(
                _text.TextOptions,
                "has_visitor",
                _text.TextOptions.has_visitor if compiled else True,
            ),
        ):
            reader: Any = pypdf.PdfReader(io.BytesIO(data))
            text = reader.pages[page].extract_text(orientations=orientations)
    except Exception as error:  # noqa: BLE001 - the two loops must fail alike, however they do.
        text = f"{type(error).__name__}: {error}"
        raised = True
    finally:
        logger.removeHandler(collected)
    messages = Counter(ADDRESS.sub(r"\1", message) for message in collected.messages)
    return Outcome(ADDRESS.sub(r"\1", text), raised, drew, page_reads > 1, messages)


def cases(page_count: int, rounds: int, fonts: list[list[bytes]]) -> Iterator[tuple[Any, ...]]:
    for page in range(page_count):
        for orientations in ORIENTATIONS:
            yield f"page {page} {orientations}", page, None, orientations
    for seed in range(rounds):
        page = seed % page_count
        yield f"page {page} damaged {seed}", page, damage(seed), ORIENTATIONS[0]
        orientations = ORIENTATIONS[seed % 8 % 4 if seed % 8 < 4 else 0]
        yield f"page {page} random {seed}", page, soup(seed, fonts[page]), orientations


def page_fonts(page: Any) -> list[bytes]:
    try:
        fonts = page["/Resources"]["/Font"]
        return [str(name)[1:].encode("latin-1") for name in fonts][:4]
    except Exception:  # noqa: BLE001 - a page without fonts shows its text with the unknown one.
        return []


def compare(path: str, pages: int, rounds: int) -> tuple[int, int, list[str]]:
    logging.getLogger("core_pdf_compat").propagate = False
    data = Path(path).read_bytes()
    try:
        read = list(pypdf.PdfReader(io.BytesIO(data)).pages)[:pages]
    except Exception:  # noqa: BLE001 - a file the facade cannot open has no text to compare.
        return 0, 0, []
    if not read:
        return 0, 0, []
    fonts = [page_fonts(page) for page in read]
    problems = []
    count = characters = 0
    for name, page, rewrite, orientations in cases(len(read), rounds, fonts):
        python = outcome(data, page, rewrite, orientations, False)
        compiled = outcome(data, page, rewrite, orientations, True)
        count += 1
        characters += len(python.text)
        if not agree(python, compiled):
            problems.append(f"{path} {name}:\n  python   {python!r}\n  compiled {compiled!r}")
    return count, characters, problems


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("files", nargs="*")
    options = parser.parse_args(argv)
    paths = options.files or sorted(
        path.as_posix()
        for pattern in CORPUS
        for path in Path().glob(pattern)
        if path.is_file() and path.stat().st_size <= SIZE_LIMIT
    )
    if not paths:
        print("no files: check out the submodules")
        return 1
    with ProcessPoolExecutor(os.process_cpu_count()) as pool:
        results = list(
            pool.map(
                compare,
                paths,
                [options.pages] * len(paths),
                [options.rounds] * len(paths),
                chunksize=4,
            )
        )
    count = sum(count for count, _, _ in results)
    if not count:
        print("no texts: no page of the files could be read")
        return 1
    problems = [problem for _, _, found in results for problem in found]
    for problem in problems[:20]:
        print(problem[:1500])
    print(
        f"{count} texts of {len(paths)} files, "
        f"{sum(size for _, size, _ in results)} characters: {len(problems)} differ"
    )
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
