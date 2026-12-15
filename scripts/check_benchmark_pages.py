# SPDX-License-Identifier: AGPL-3.0-only

"""Check that the benchmarks read the pages they say they read.

tests/benchmarks/test_benchmarks.py gives each case that reads pages a page count, and lists
in FILE_PAGES the pages each of its files has. A case that asks for more pages than its file
has reads fewer than it says, and its time is then mostly the open rather than the pages.
This collects the benchmarks as pytest does, without running any, opens each file, and fails if

- FILE_PAGES gives a file a count other than the one core reads, or lacks a file;
- a case asks for more pages than its file has;
- a page in GENERATED, which the benchmarks write themselves, is not a PDF of one page;
- a file in STEADY, which the facades read PAGES pages of, has no more than PAGES pages;
- a *_document benchmark, which reads every page, is on a file of no more than PAGES pages:
  it would then measure what a case reading PAGES pages already does;
- a file is missing, as a check of nothing would pass;
- a benchmark is selected by no simulation shard of .github/workflows/codspeed.yml, and so
  would never run, or by two, and so would be reported twice.

uv run --all-packages --group test python scripts/check_benchmark_pages.py
"""

from __future__ import annotations

import contextlib
import io
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from core_pdf import PdfDocument

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "tests" / "benchmarks" / "test_benchmarks.py"
WORKFLOW = ROOT / ".github" / "workflows" / "codspeed.yml"
SHARD = re.compile(r"- shard: (.+)\n\s+select: (.+)\n\s+mode: (\w+)")


class Collected:
    def __init__(self) -> None:
        self.items: list[Any] = []

    def pytest_collection_finish(self, session: Any) -> None:
        # After -k has deselected, which pytest_collection_modifyitems may run before.
        self.items = list(session.items)


def collect(select: str | None = None) -> list[Any]:
    """The benchmarks pytest collects, or those of them its -k option selects."""
    collected = Collected()
    # -p no:codspeed: the benchmark fixture is never resolved, so its plugin need not be there.
    arguments = ["--collect-only", "-qq", "-p", "no:cacheprovider", "-p", "no:codspeed"]
    if select is not None:
        arguments += ["-k", select]
    with contextlib.redirect_stdout(io.StringIO()):
        status = pytest.main([*arguments, str(BENCHMARKS)], plugins=[collected])
    if select is None and (status != 0 or not collected.items):
        sys.exit(f"could not collect {BENCHMARKS.relative_to(ROOT)}")
    return collected.items


def shard_problems(items: list[Any]) -> list[str]:
    shards = [
        (shard, select)
        for shard, select, mode in SHARD.findall(WORKFLOW.read_text())
        if mode == "simulation"
    ]
    if not shards:
        return [f"no simulation shard found in {WORKFLOW.relative_to(ROOT)}"]
    selected: dict[str, list[str]] = {item.name: [] for item in items}
    for shard, select in shards:
        chosen = collect(select)
        if not chosen:
            return [f"shard {shard!r} selects no benchmark"]
        for item in chosen:
            selected[item.name].append(shard)
    return [
        f"{name} runs in {len(names)} simulation shards ({'; '.join(names)})"
        if names
        else f"{name} runs in no simulation shard"
        for name, names in selected.items()
        if len(names) != 1
    ]


def problems(items: list[Any]) -> list[str]:
    module = items[0].module
    upstream = module.UPSTREAM
    found: list[str] = []
    actual: dict[str, int] = {}
    for name, relative in module.FILES.items():
        path = upstream / relative
        if not path.exists():
            found.append(
                f"{name}: {path.relative_to(ROOT)} is missing; "
                "run git submodule update --init --recursive --depth 1"
            )
            continue
        with PdfDocument.open(path.read_bytes()) as document:
            actual[name] = len(document.pages)
        declared = module.FILE_PAGES.get(name)
        if declared != actual[name]:
            found.append(f"FILE_PAGES[{name!r}] is {declared}, and the file has {actual[name]}")
    for name, make in module.GENERATED.items():
        with PdfDocument.open(make(0)) as document:
            actual[name] = len(document.pages)
        if actual[name] != 1:
            found.append(f"GENERATED[{name!r}] has {actual[name]} pages, not one")
    found += [
        f"STEADY file {name} has {actual[name]} pages, no more than PAGES ({module.PAGES})"
        for name in module.STEADY
        if name in actual and actual[name] <= module.PAGES
    ]
    for item in items:
        parameters = item.callspec.params
        name = parameters["name"]
        if name not in actual:
            if name not in module.FILES:
                found.append(f"{item.name}: {name} is in neither FILES nor GENERATED")
            continue
        pages = parameters.get("pages")
        if pages is not None and pages > actual[name]:
            found.append(f"{item.name} asks for {pages} pages, and {name} has {actual[name]}")
        if item.originalname.endswith("_document") and actual[name] <= module.PAGES:
            found.append(
                f"{item.name} reads the whole of {name}, which has {actual[name]} pages: "
                f"a *_document benchmark needs more than PAGES ({module.PAGES})"
            )
    return found


def main() -> int:
    items = collect()
    found = problems(items) + shard_problems(items)
    for problem in found:
        print(problem)
    if found:
        return 1
    paged = sum(item.callspec.params.get("pages") is not None for item in items)
    documents = sum(item.originalname.endswith("_document") for item in items)
    print(
        f"{len(items)} benchmarks: {paged} read a stated number of pages their files have, "
        f"{documents} read whole documents of more than {items[0].module.PAGES} pages, "
        "and each runs in one simulation shard"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
