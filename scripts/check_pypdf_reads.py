"""Check that the pypdf facade reads every object as pypdf does, on the upstream PDFs.

uv run --all-packages --with "pypdf[full]==7.0.0" python scripts/check_pypdf_reads.py

Each file that real pypdf opens unencrypted is read three ways: as it is, and encrypted by real
pypdf with RC4-128 and with AES-256, then opened with the password. Every object in the xref
and in object streams is read through both libraries and compared: its bytes as each
library's write_to_stream writes them, a stream's decoded data, and the error class when a
read fails. An encrypted file is also opened without its password, and what the document
then gives for LOCKED, a value or the error raised with its message, is compared. Any
difference fails the check.

One file is also encrypted by real pypdf with each of its algorithms and a permission value
of its own, which pypdf writes as it is given, the reserved bits of /P clear. Its objects
are compared with either password, and so is what a wrong password raises.
"""

import collections
import glob
import io
import logging
import sys
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import pypdf as real  # ty: ignore[unresolved-import]

from core_pdf_compat import pypdf as facade

PATTERNS = (
    "tests/upstream/pdfplumber/tests/pdfs/*.pdf",
    "tests/upstream/pdfminer.six/samples/*.pdf",
    "tests/upstream/pdfminer.six/samples/contrib/*.pdf",
    "tests/upstream/pypdf/resources/*.pdf",
    "tests/upstream/pypdf/sample-files/**/*.pdf",
)
ALGORITHMS = ("RC4-128", "AES-256")
PASSWORD = "user"
PERMISSION_FILE = "tests/upstream/pypdf/resources/crazyones.pdf"
PERMISSION_ALGORITHMS = ("RC4-40", "RC4-128", "AES-128", "AES-256-R5", "AES-256")


def variants(data: bytes) -> Iterator[tuple[str, bytes, str | None]]:
    yield "plain", data, None
    for algorithm in ALGORITHMS:
        try:
            writer = real.PdfWriter(clone_from=io.BytesIO(data))
            writer.encrypt(PASSWORD, "owner", algorithm=algorithm)
            output = io.BytesIO()
            writer.write(output)
        except Exception:  # noqa: BLE001, S112
            continue
        yield algorithm, output.getvalue(), PASSWORD


# What a reader is asked for before its password is given.
LOCKED: dict[str, Callable[[Any], Any]] = {
    "the page count": lambda reader: len(reader.pages),
    "page_labels": lambda reader: list(reader.page_labels),
    "page_layout": lambda reader: reader.page_layout,
    "page_mode": lambda reader: reader.page_mode,
    "metadata": lambda reader: dict(reader.metadata or {}),
    "outline": lambda reader: len(reader.outline),
}


def locked(library: Any, data: bytes) -> dict[str, str]:
    """What each of LOCKED gives on the file opened without its password."""
    reader = library.PdfReader(io.BytesIO(data))
    outcomes = {}
    for name, ask in LOCKED.items():
        try:
            outcomes[name] = repr(ask(reader))
        except Exception as error:  # noqa: BLE001
            outcomes[name] = f"{type(error).__name__}: {error}"
    return outcomes


def written(value: Any) -> bytes:
    output = io.BytesIO()
    value.write_to_stream(output)
    return output.getvalue()


def read(library: Any, reader: Any, number: int, generation: int) -> Any:
    try:
        value = reader.get_object(library.generic.IndirectObject(number, generation, reader))
    except Exception as error:  # noqa: BLE001
        return ("error", type(error).__name__)
    if value is None:
        return None
    try:
        body: Any = written(value)
    except Exception as error:  # noqa: BLE001
        body = ("write error", type(error).__name__)
    data: Any = None
    if isinstance(value, library.generic.StreamObject):
        try:
            data = value.get_data()
        except Exception as error:  # noqa: BLE001
            data = ("data error", type(error).__name__)
    return body, data


def objects(library: Any, data: bytes, password: str | None) -> dict[int, Any]:
    reader = library.PdfReader(io.BytesIO(data))
    if password is not None:
        reader.decrypt(password)
    found: dict[int, Any] = {}
    for generation, entries in reader.xref.items():
        for number in entries:
            found[number] = read(library, reader, number, generation)
    for number in reader.xref_objStm:
        if number not in found:
            found[number] = read(library, reader, number, 0)
    return found


def wrong_password(library: Any, data: bytes) -> str:
    try:
        library.PdfReader(io.BytesIO(data), password="definitely wrong")
    except Exception as error:  # noqa: BLE001
        return f"{type(error).__name__}: {error}"
    return "opened"


def check_permission_values(counts: collections.Counter[str], problems: list[str]) -> None:
    """Files whose /P is the permission value given: 4, with bits 7, 8 and 13 to 32 clear."""
    for algorithm in PERMISSION_ALGORITHMS:
        writer = real.PdfWriter(clone_from=PERMISSION_FILE)
        writer.encrypt(
            PASSWORD,
            "owner",
            algorithm=algorithm,
            permissions_flag=real.constants.UserAccessPermissions.PRINT,
        )
        output = io.BytesIO()
        writer.write(output)
        data = output.getvalue()
        name = f"{algorithm} with /P 4"
        for password in (PASSWORD, "owner"):
            expected = objects(real, data, password)
            try:
                actual = objects(facade, data, password)
            except Exception as error:  # noqa: BLE001
                counts[f"{name}: FACADE FAILS"] += 1
                problems.append(f"{name}, password {password!r}: {error!r}"[:200])
                continue
            same = expected == actual
            counts[f"{name}: files identical" if same else f"{name}: OBJECTS DIFFER"] += 1
        refusal, answer = wrong_password(real, data), wrong_password(facade, data)
        if refusal == answer:
            counts[f"{name}: wrong password refused alike"] += 1
        else:
            counts[f"{name}: WRONG PASSWORD ANSWERS DIFFER"] += 1
            problems.append(f"{name}, a wrong password: pypdf {refusal}, facade {answer}")


def main() -> int:
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    counts: collections.Counter[str] = collections.Counter()
    problems: list[str] = []
    check_permission_values(counts, problems)
    paths = sorted({path for pattern in PATTERNS for path in glob.glob(pattern, recursive=True)})
    for path in paths:
        with open(path, "rb") as handle:
            data = handle.read()
        try:
            encrypted = real.PdfReader(io.BytesIO(data)).is_encrypted
        except Exception:  # noqa: BLE001
            counts["pypdf cannot open"] += 1
            continue
        if encrypted:
            counts["encrypted source, skipped"] += 1
            continue
        for name, variant, password in variants(data):
            if password is not None:
                asked, answered = locked(real, variant), locked(facade, variant)
                differing_answers = [key for key in asked if asked[key] != answered[key]]
                counts[f"{name}: without the password, answers compared"] += len(asked)
                if differing_answers:
                    counts[f"{name}: without the password, ANSWERS DIFFER"] += len(
                        differing_answers
                    )
                    key = differing_answers[0]
                    problems.append(
                        f"{name} {path} {key} without the password: pypdf {asked[key][:120]}, "
                        f"facade {answered[key][:120]}"
                    )
            try:
                expected = objects(real, variant, password)
            except Exception:  # noqa: BLE001
                counts[f"{name}: pypdf cannot read"] += 1
                continue
            try:
                actual = objects(facade, variant, password)
            except Exception as error:  # noqa: BLE001
                counts[f"{name}: FACADE FAILS"] += 1
                problems.append(f"{name} {path}: {error!r}"[:200])
                continue
            counts[f"{name}: objects compared"] += len(expected)
            differing = [number for number in expected if expected[number] != actual.get(number)]
            if differing:
                counts[f"{name}: OBJECTS DIFFER"] += len(differing)
                number = differing[0]
                problems.append(
                    f"{name} {path} object {number}: pypdf {str(expected[number])[:120]}, "
                    f"facade {str(actual.get(number))[:120]}"
                )
            else:
                counts[f"{name}: files identical"] += 1
    for key, count in sorted(counts.items()):
        print(f"{count:>8}  {key}")
    for problem in problems[:40]:
        print(problem)
    failed = any(key.split(": ", 1)[-1].isupper() for key in counts)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
