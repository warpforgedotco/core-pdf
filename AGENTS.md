# Build and Development Commands

Use `uv` for environments and locked dependencies:

```sh
uv sync --all-packages --all-groups --extra unstructured                 # install development dependencies
uv run --all-packages --group lint ruff check .     # lint Python files
uv run --all-packages --group lint ruff format --check .
uv run --all-packages --group lint mypy             # static type checking
uv run --all-packages --group lint --group test ty check
prek run --all-files                 # run repository hooks across all files
```

## Dependency Management

Never edit `pyproject.toml` or `uv.lock` manually when adding or removing dependencies. Use `uv add --group <group> <package>` or `uv remove --group <group> <package>`; these commands update project metadata and the lockfile, and both generated changes should be reviewed and committed. Use the existing groups for their intended purpose: `lint` for Ruff, mypy, and ty, and `compiling` for Nuitka. For example, add a lint dependency with `uv add --group lint ruff`; do not create a new group when an existing group fits. A dependency of a workspace member is added with `uv add --package <member> <package>`; for another member, pass a version range such as `"core-records>=0.2.0,<0.3.0"` and uv records the `{ workspace = true }` source itself.

## Commit & Pull Request Guidelines

Use short Conventional Commit-style subjects such as `feat(ocr): ...`, `fix: ...`, and `ci: ...`. Keep commits focused and explain the user-visible or correctness impact. Pull requests should describe the change, motivation, validation commands, compatibility impacts, and link related issues. Include representative output or screenshots when changing CLI behavior or documentation.

## Local and CI Validation

To run a reference library's own test suite against its `core_pdf_compat` facade, initialize the submodules under `tests/upstream` with `git submodule update --init --recursive --depth 1`, then run `uv run --group test python scripts/run_upstream_suite.py <suite>`. Add `--reference` to run the same tests on the real library, which separates environment failures from facade gaps. Reports go to `.upstream-results/`. For pypdf, `--network` first downloads the files its tests fetch, listed in `tests/compat/pypdf_test_files.tsv`, and also runs the tests marked `enable_socket`; add `-m enable_socket` to run only those.

To prove a workspace member works alone, install it on its own (`uv sync --locked --package <member>`) and run `scripts/check_package_isolation.py <member>`, which checks that the members above it are absent. This replaces `.venv`, so run a full `uv sync --all-packages` afterwards.

To validate against the locked dependencies, use `uv run --locked` with the relevant group, such as `uv run --locked --group lint mypy`. Do not use `--locked` while intentionally changing dependencies; update them with `uv add` or `uv remove` first.

## Benchmarks

`tests/benchmarks` holds CodSpeed benchmarks of core's saves and each facade's main calls, on upstream test PDFs (it needs the pdfplumber, pypdf, unstructured and x-ray submodules). Run them locally with `uv run --all-packages --group benchmark --extra unstructured pytest tests/benchmarks --codspeed`. The `CodSpeed` workflow runs them under CPU simulation on every pull request and on main, and reports each change against main. Core, pypdf, pdfminer and pdfplumber read the first five pages of three files of 15 or 16 pages (`STEADY`: running text, small-print tables, a paper with figures), so those benchmarks measure pages rather than the open. A case that reads pages gives its page count as the last value of its row, and `FILE_PAGES` lists the pages each file has; a case on a file of one or two pages reads all of it and measures mostly the open. The saves, clones and object reads walk a file's objects, not its pages. pytest-codspeed turns the garbage collector off around every measured call, so only the `*_collector` and `*_repeated` benchmarks, which turn it back on inside the call, measure what the collector costs; those that read pages read five. The `*_document` benchmarks read every page of one of the three files; llama_index's, unstructured's and x-ray's calls take no page limit, so their benchmarks on those files are `*_document` ones. `test_core_rasterize_generated` draws pages the suite writes itself (`GENERATED`), for costs no upstream file the job checks out sets off; each call gets a page of new colours, as CodSpeed makes every call once unmeasured first, which would leave core's colour memos full. The workflow's memory shard runs the `*_document` and `*_repeated` benchmarks, other than unstructured's, again in CodSpeed's memory mode, for their peak memory and allocations. Each simulation shard selects benchmarks by a facade's name in the test's name, so a new test function needs exactly one of `core`, `pypdf`, `pdfplumber`, `pdfminer`, `unstructured`, `llamaindex` and `xray` in its name. `uv run --all-packages --group test python scripts/check_benchmark_pages.py`, run in CI, fails if a case asks for more pages than its file has, if `FILE_PAGES` is wrong, if a `*_document` benchmark is on a file of five pages or fewer, or if a benchmark runs in no simulation shard or in two. A benchmark's id is its history on CodSpeed, so do not rename one whose workload is unchanged. To compare a facade's speed with the real library's, use `scripts/benchmark_facades.py`.

## Compiled modules

`core-pdf-cythonized` compiles its Python files with Cython, and a build can leave `.so` files beside them in `packages/core-pdf-cythonized/src/`. Those shadow later edits to the `.py` files. After changing that package, rebuild it with `uv sync --all-packages --reinstall-package core-pdf-cythonized` before testing.

`uv run --no-project python scripts/build_pgo_kernels.py` builds the kernels with profile-guided optimisation instead: an instrumented build, a training run on upstream test PDFs the benchmarks do not use, then a rebuild with the recorded profile (clang or GCC, through the `CORE_PDF_CYTHONIZED_PGO` variable `setup.py` reads). The same sync command goes back to the plain build. A profile changes inlining and code layout, not arithmetic, so the golden vectors and `scripts/check_render_pixels.py` must still match the plain build.

## Layout of `core_pdf.impl`

`core_pdf.impl` is split into subpackages, lowest first: the floor packages `spec`, `adobe_fonts`, `jbig2`, `crypto`, `postscript` and `data`; `base` (shared types, geometry, values, caches, glyphs, runs); `output` (the structured `Document` and its serializers); `fonts`, `graphics` and `layout`; `recovery`; `capture`; `render` and `extract`; and `document`, which drives the rest. Each subpackage imports only the layers below it, never a package on its own layer or above (`if TYPE_CHECKING:` imports are exempt); `scripts/check_impl_layers.py` holds the layer list and fails on an import that points up, so code a lower layer needs moves down rather than being imported from above. Any subpackage, `spec` included, may import `core-pdf-cythonized`'s kernels: spec is no longer a separate pure-Python distribution, so a spec function can call a kernel rather than keep a Python twin of it. Every subpackage's `__init__.py` is empty: import modules by their full path, never through a package re-export, so a package import loads nothing. `scripts/check_impl_imports.py` imports every module and resolves every lazy import, which catches an import left pointing at a moved module.

The modules were flat (`fonts_cmap.py`, `render_target.py`) until `scripts/restructure_impl.py` moved them. A branch made before that: merge or rebase it onto the commit before the restructure, run `uv run --no-project python scripts/restructure_impl.py`, commit, then rebase or merge onto the restructure. The script maps every old module to its new one, rewrites imports, strings and paths, and `--check` lists anything left.

## Specification citations

Code whose behaviour depends on the PDF version, or that implements a feature an edition, extension or embedded standard adds, carries a `@cites(...)` marker from `core_pdf.impl.spec.citations` naming the specification (an id of `SPECIFICATIONS`), the clause, a one-line `rule`, and `since`/`until` for a version rule (`introduced` for a feature read in every version, `extension` or `profile` for what adds it). A module implementing one specification starts its docstring with the citation, `<spec id> <clause>: <description>.` as in `"""ISO 32000-2 7.8: ..."""` (the clause may be left out, as in `"""ITU-T T.88: ..."""`); every module of `spec` and of the floor packages `adobe_fonts`, `jbig2`, `crypto`, `postscript` and `data` (other than `__init__.py`) must have one, naming the most specific clause it implements. `uv run --all-packages python scripts/spec_index.py` rewrites `docs/spec-index.md`, and its `--check`, in CI, fails on a stale index, an unknown id, a function comparing a PDF version without a `since`/`until` marker, a spec or floor module without a module citation, a docstring whose first line starts like a citation but names no known specification, or a clause the specification does not have: `scripts/spec_clauses/` lists each specification's clauses, extracted from its PDF's outline by `scripts/spec_clauses.py`. Every `since`/`until` marker also needs a case in `scripts/check_version_rules.py`, run in CI, which checks the function just before and at the boundary.

`uv run --all-packages python scripts/spec_coverage.py` rewrites `docs/spec-coverage.md`, the keys the Arlington PDF Model defines for each PDF version and extension that core's source never reads (a literal used as a dictionary key, not merely mentioned), and the name values of the keys it reads that it never compares; it downloads the Arlington commit it pins into `.upstream-results/`. Rerun it after adding support for a key, or when moving the pin.

## Lazy imports

CI, development and the packages are Python 3.15 only. Modules import what a text extraction does not need with `lazy import` / `lazy from ... import`, which loads the module on first use; a `lazy` import must be at module level, outside `try` blocks, and cannot be `*`. Do not use `__lazy_modules__`. An eager `from module import name` of a name that module imported lazily loads it, so import such names from where they are defined. Code at module level that touches a lazily imported name (a constant, a default argument, a type alias assigned rather than declared with `type`) loads it at import, so keep such uses inside functions. `scripts/check_lazy_imports.py` fails if a text extraction loads a module that should stay deferred.

## Upstream versions

The facades support the latest release of each library they follow (pypdf, pdfminer.six, pdfplumber, unstructured, llama-index-readers-file, x-ray). The upstream suites in `scripts/run_upstream_suite.py` pin those latest versions, and the comparison scripts (`scripts/check_*_output.py`, `check_pypdf_bytes.py`, `check_pypdf_reads.py`, `check_encrypt_readers.py`) compare against the same pins. The `Upstream releases` workflow checks the pins against PyPI each week and keeps one open issue while any is behind; `uv run --no-project python scripts/check_upstream_versions.py` does the same check locally.

To move to a new release: move the library's submodule under `tests/upstream` to that release's tag, change its pins in `run_upstream_suite.py`, the comparison scripts and `.github/workflows/tests.yml`, update its tag and commit in `RELEASES` next to the pins in `run_upstream_suite.py`, run the suite with `--reference` first, then the facade and the comparison scripts, and fix the facade until both match. For pypdf, also run `uv run --group test python scripts/fetch_pypdf_test_files.py --record --write`, which reruns pypdf's suite to list the files its tests download in `tests/compat/pypdf_test_files.tsv`; CI fetches that list and fails on any file it cannot get. Read the library's diff for the code the facade mirrors; a test run alone can miss behaviour changes.

The suites run the tests in the checkout, so each checkout must sit at the commit of the pinned release's tag. CI's quality job runs `uv run --no-project python scripts/check_upstream_versions.py --checkouts`, which needs no network: it compares the commits `git ls-tree HEAD tests/upstream/` records with `RELEASES` and fails on any checkout elsewhere. llama_index tags only llama-index-core, so its entry is the tag of the pinned core release, v0.14.25, whose `llama-index-readers-file` directory is that package's 0.7.0 release; when moving either pin, pick the core tag whose readers-file directory matches the pinned readers-file sdist.

## Submodules

The upstream checkouts under `tests/upstream` are submodules, and `git pull` does not move them. After pulling, run `git submodule update --init --recursive --depth 1`, or test against stale tests. Don't commit with `git commit -a` while a submodule is out of date: it records the stale commit and moves the checkout back for everyone. Stage files by name, and stage a submodule only when moving it on purpose.
