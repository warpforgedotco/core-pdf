"""Build core-pdf-cythonized's kernels with profile-guided optimisation, into the workspace.

    uv run --no-project python scripts/build_pgo_kernels.py
    uv run --no-project python scripts/build_pgo_kernels.py --files 120

Three steps, each a `uv sync --reinstall-package core-pdf-cythonized` or a run on it: build
the kernels instrumented (CORE_PDF_CYTHONIZED_PGO=generate:..., read by the package's
setup.py), run the training workload below, then rebuild them with the profile it recorded
(clang's .profraw files merged by llvm-profdata, or GCC's .gcda directory). If any step fails,
the kernels are rebuilt without a profile, so an instrumented build is never left installed.

The training runs core's and the facades' main calls (extraction, display lists and pixels,
saves, pdfplumber, pdfminer, pypdf) on upstream test PDFs other than the ones
tests/benchmarks times, so the benchmarks measure the profile rather than replay it. Run
`uv sync --all-packages --reinstall-package core-pdf-cythonized` to go back to plain -O3.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import importlib.util
import io
import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
import sysconfig
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "tests" / "upstream"
PROFILE_ROOT = ROOT / ".upstream-results" / "pgo"
VARIABLE = "CORE_PDF_CYTHONIZED_PGO"
PAGES = 3
SECONDS_PER_FILE = 20
# The benchmark group brings pytest, which tests/benchmarks/test_benchmarks.py imports: the
# training reads that module's FILES to leave the benchmarks' PDFs out.
SYNC = [
    "uv",
    "sync",
    "--all-packages",
    "--group",
    "benchmark",
    "--inexact",
    "--reinstall-package",
    "core-pdf-cythonized",
]
# Launchers a CC of "ccache clang" puts before the compiler, as setup.py skips them.
COMPILER_WRAPPERS = {"ccache", "sccache", "distcc", "icecc"}


class Expired(BaseException):
    """A file's time is up: a BaseException, so the facades' `except Exception` cannot catch it."""


def benchmark_files() -> set[Path]:
    spec = importlib.util.spec_from_file_location(
        "test_benchmarks", ROOT / "tests" / "benchmarks" / "test_benchmarks.py"
    )
    assert spec is not None and spec.loader is not None
    benchmarks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmarks)
    return {(UPSTREAM / relative).resolve() for relative in benchmarks.FILES.values()}


def training_files(count: int) -> list[str]:
    """Every n-th upstream PDF under 5 MB, by sorted path, leaving out the benchmarks' files."""
    excluded = benchmark_files()
    candidates = sorted(
        path
        for path in glob.glob(str(UPSTREAM / "**" / "*.pdf"), recursive=True)
        # isfile drops the checkouts' dangling links.
        if os.path.isfile(path)
        and Path(path).resolve() not in excluded
        and os.path.getsize(path) < 5_000_000
    )
    step = max(1, len(candidates) // count)
    return candidates[::step][:count]


def exercise(path: str) -> None:
    from core_pdf import EditableDocument, PdfDocument  # noqa: PLC0415
    from core_pdf_compat import pdfminer as high_level  # noqa: PLC0415
    from core_pdf_compat import pdfplumber, pypdf  # noqa: PLC0415

    source = Path(path).read_bytes()

    def core() -> None:
        with PdfDocument.open(source) as document:
            document.extract(pages=range(1, min(PAGES, len(document.pages)) + 1))
            for page in document.pages[:2]:
                page.render().rasterize()
            EditableDocument(document).save()

    def plumber() -> None:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages[:PAGES]:
                page.extract_words()
                page.extract_tables()

    def miner() -> None:
        high_level.extract_text(path, maxpages=PAGES)

    def pdf() -> None:
        reader = pypdf.PdfReader(io.BytesIO(source))
        for page in reader.pages[:PAGES]:
            page.extract_text()
        pypdf.PdfWriter(clone_from=io.BytesIO(source)).write(io.BytesIO())

    for step in (core, plumber, miner, pdf):
        # Broken and encrypted files are part of the corpus; what they reach still trains.
        with contextlib.suppress(Exception):
            step()


def train(count: int) -> int:
    def expire(*_: object) -> None:
        raise Expired

    signal.signal(signal.SIGALRM, expire)
    # The corpus's broken files make the facades log what their libraries would; none of it
    # concerns the training.
    logging.disable(logging.WARNING)
    warnings.simplefilter("ignore")
    files = training_files(count)
    start = time.monotonic()
    for index, path in enumerate(files, 1):
        signal.alarm(SECONDS_PER_FILE)
        try:
            exercise(path)
        except Expired:
            # A signal interrupts Python code only: a kernel holding the thread finishes first.
            print(f"  timed out: {os.path.relpath(path, ROOT)}")
        finally:
            signal.alarm(0)
        if index % 20 == 0:
            print(f"  {index}/{len(files)} files, {time.monotonic() - start:.0f}s")
    print(f"trained on {len(files)} files in {time.monotonic() - start:.0f}s")
    return 0


def compiler_is_clang() -> bool:
    """Whether the kernels build with clang: CC as setuptools reads it, the environment's first."""
    command = os.environ.get("CC") or sysconfig.get_config_var("CC") or "cc"
    compiler = next(
        (
            token
            for token in shlex.split(command)
            if os.path.basename(token) not in COMPILER_WRAPPERS
        ),
        "cc",
    )
    output = subprocess.run([compiler, "--version"], capture_output=True, text=True, check=True)
    return "clang" in output.stdout


def kernels_without_gcda(raw: Path) -> list[str]:
    """Kernels with no .gcda: GCC names each after its object's path, which ends in the stem."""
    stems = {path.name.removesuffix(".gcda").rpartition("#")[2] for path in raw.rglob("*.gcda")}
    sources = ROOT / "packages" / "core-pdf-cythonized" / "src"
    return sorted(
        str(path.relative_to(sources))
        for pattern in ("*.py", "*.pyx")
        for path in sources.rglob(pattern)
        if path.name != "__init__.py" and path.stem not in stems
    )


def llvm_profdata() -> str:
    if sys.platform == "darwin":
        found = subprocess.run(["xcrun", "-f", "llvm-profdata"], capture_output=True, text=True)
        if found.returncode == 0:
            return found.stdout.strip()
    for name in ("llvm-profdata", *(f"llvm-profdata-{v}" for v in range(30, 13, -1))):
        if path := shutil.which(name):
            return path
    raise SystemExit("llvm-profdata not found: it must match the clang that builds the kernels")


def sync(setting: str | None) -> None:
    environment = {key: value for key, value in os.environ.items() if key != VARIABLE}
    if setting is not None:
        environment[VARIABLE] = setting
    subprocess.run(SYNC, cwd=ROOT, env=environment, check=True)


def train_in_subprocess(count: int) -> None:
    """Run the training in its own process group, under a deadline for the whole run.

    The per-file alarm cannot interrupt a kernel running native code, so this deadline catches
    one that never returns. The group is killed, not only uv, which would leave its Python
    running.
    """
    deadline = 2 * count * SECONDS_PER_FILE
    command = ["uv", "run", "--no-sync", "python", __file__, "--train", "--files", str(count)]
    process = subprocess.Popen(command, cwd=ROOT, start_new_session=True)
    try:
        code = process.wait(timeout=deadline)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        raise SystemExit(f"the training ran past {deadline}s: a kernel may be stuck") from None
    except BaseException:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        raise
    if code:
        raise subprocess.CalledProcessError(code, command)


def build(count: int) -> int:
    raw = PROFILE_ROOT / "raw"
    shutil.rmtree(PROFILE_ROOT, ignore_errors=True)
    raw.mkdir(parents=True)
    clang = compiler_is_clang()
    try:
        print("==> building instrumented kernels")
        sync(f"generate:{raw}")
        print("==> training")
        train_in_subprocess(count)
        if clang:
            profiles = sorted(raw.glob("*.profraw"))
            if not profiles:
                raise SystemExit("the training wrote no .profraw files")
            profile = PROFILE_ROOT / "kernels.profdata"
            subprocess.run(
                [llvm_profdata(), "merge", "-o", str(profile), *map(str, profiles)], check=True
            )
            print(f"==> merged {len(profiles)} profiles into {profile.relative_to(ROOT)}")
        else:
            profile = raw
            if not any(raw.rglob("*.gcda")):
                raise SystemExit("the training wrote no .gcda files")
            if missing := kernels_without_gcda(raw):
                print(f"==> no profile for {len(missing)} kernels: {', '.join(missing)}")
        print("==> building kernels with the profile")
        sync(f"use:{profile}")
    except BaseException:
        print("==> failed: rebuilding the kernels without a profile", file=sys.stderr)
        sync(None)
        raise
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=int, default=80, help="training PDFs (default 80)")
    parser.add_argument("--train", action="store_true", help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    return train(arguments.files) if arguments.train else build(arguments.files)


if __name__ == "__main__":
    sys.exit(main())
