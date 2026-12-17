# Plan: a faster content-stream dispatch loop, with byte-identical output

Base: origin/main 8fea8d70 (#509). CodSpeed numbers come from the latest main run with a flamegraph,
`6b2384f38f9173a1196891ef` (e6079ee, #508). #509 and #510 do not touch dispatch. Local numbers come from
macOS arm64 runs of the benchmark workloads. Instruction counts are the `instructions retired` reported
by `/usr/bin/time -l`, as the median of 3, each the difference between 11 runs and 1 run, divided by 10.
Allocations are gross counts from memray, pymalloc included. Scripts, raw data and the prototype diff
are beside this file (see the appendix). The repository was left unchanged: the kernel was rebuilt with
`uv sync … --reinstall-package core-pdf-cythonized`, and the outputs match the baseline hashes.

---

## 0. Summary

**What dispatch costs today.** The loop already applies many operators natively. #163 added
`NativeOperators`, the native path operators and `apply_native`: q, Q, cm, Tm, Td, TD, T*, TL, the
device colours, w, d, J, j and M, plus m, l, c, v, y, h and re all run without a handler for core,
pdfminer, unstructured and x-ray. So the "pure state operators" candidate is mostly done already.

Two things remain:

1. Python handlers for the operators each text string is wrapped in: `BDC <<dict>>`, EMC, BT, ET, Tf,
   W* and n, and f*.
2. The allocations the scanner itself makes for every operand: `PdfString`s built through
   `__init__` with a keyword argument, bytes objects to parse integers, `(name, args)` tuples, and
   the dictionary operand parsed by the Python fallback lexer.

pdfplumber is the exception. `PlumberTextState` overrides 40 operators to keep pdfminer's graphics
state and path, so the native path is off for it, and 94% of its operators reach Python.

**Recommended design: "native effects, declared per facade".** Grow the existing `NativeOperators`
and `ContentScanner` design rather than replace it. Each frequent operator gets a kernel
implementation of its effect. Each facade says which effects apply to it through data that
`native_state_operators` can check, never through Python callbacks. That data covers:

- the marked-content entry fields it reads;
- the text-boundary state machine it runs;
- its pdfminer shadow state (pdfplumber);
- its line-matrix bookkeeping (pdfminer's cm).

A handler that is overridden in a way the table does not describe keeps its Python call, as today.
Text showing stays a Python call at first. The last step moves the pdfminer TJ glue into the kernel,
which comes close to batching a whole text object (BT … ET).

**Expected gain** if all seven steps land (CodSpeed Simulation, ranges from the flamegraph shares each
step removes, checked against the prototype):

| Benchmark | Today | Expected |
|---|---|---|
| `pdfminer_document[warn-report]` | 3.5 s | −25 to −30% (to about 2.5 s) |
| `pdfminer_extract_text[warn-report]` | 1.4 s | −20 to −25% |
| `pdfplumber[warn-report-tables]` | 2.5 s | −18 to −25% |
| `core_document[warn-report]` | 8.4 s | −10 to −15% |
| `core_extract[warn-report]` | 2.9 s | −10 to −15% |
| federal-register / layout-parser benchmarks (all facades) | — | −1 to −6% |

On federal-register and layout-parser, dispatch time is mostly glyph kernels and first-use font
loading, which this plan does not touch.

**Staged steps** (each one a PR, lowest risk first):

| Step | Change | Effort | Expected gain |
|---|---|---|---|
| S1 | Scanner allocations: PdfString without `__init__`, integers without bytes, no result tuple, simple `<<…>>` parsed natively | 1–2 days | **prototyped:** −6.1% instructions on pdfminer warn-report, −3.7% core, −4.3% plumber |
| S2 | Tf: per-state decoder memo, then native Tf | 1–2 days | −2.5 to −3% pdfminer warn-report |
| S3 | Native marked content (BDC/BMC/EMC) and text boundaries (BT/ET, "matrix", "move", "shown") | 4–6 days | about −4 to −5% |
| S4 | Cheaper native q/Q (graphics copy, capture save/restore in the kernel) | 2–3 days | about −2% |
| S5 | Native clip and fill completion for the axis-aligned rectangle paths | 4–6 days | about −3 to −4% pdfminer warn-report, −1 to −2% core/plumber |
| S6 | pdfplumber's pdfminer shadow (MinerGraphics, miner path) in the kernel, so plumber gets the native operators | 1–1.5 weeks | −8 to −12% `pdfplumber[warn-report-tables]` |
| S7 | Kernel-side TJ glue for pdfminer, PdfString-free TJ arrays, and a core text-layout memo | 1.5–2 weeks | about −5% pdfminer warn-report, about −3% core warn-report |

**Main risks:**

- Byte-identity on the edge cases a handler rejects. Every native path must decline, and fall back to
  the handler, on anything that is not exactly the common case: operand counts, types, non-finite
  values, unbalanced q/Q, encrypted strings, OC and Span marked content, and so on.
- The order of recovery records and of `sequence` and `text_object_id` increments.
- Facade overrides that native code would silently bypass.
- pdfminer's errors on invalid content dictionaries.

The defence is the pattern `check_native_state_operators.py` already uses: a differential runner that
captures every page twice, once natively and once through the handlers, and compares the full
recorded event stream. Each step adds its own cases to it.

---

## 1. Measured profile

### 1.1 Share of time in the dispatch loop (CodSpeed Simulation, run 6b2384f3)

`ContentScanner.run` is rooted at `__pyx_pw_…ContentScanner_9run`. "Text showing" means everything
under the TJ and Tj handlers, including the glyph kernels.

| Benchmark | Total | In `ContentScanner.run` | Of which text showing (TJ/Tj) | Dispatch outside text showing |
|---|---:|---:|---:|---:|
| pdfminer_document[warn-report] | 3.5 s | **55.4%** | 22.6% | **32.8%** |
| pdfplumber[warn-report-tables] | 2.5 s | **36.5%** | 11.0% | **25.5%** |
| core_document[warn-report] | 8.4 s | 51.2% | 34.5% | 16.7% |
| core_extract[warn-report] | 2.8 s | 49.9% | 33.8% | 16.1% |
| core_extract[federal-register] | 1.7 s | 34.2% | 28.5% (Tj) | 5.7% |
| core_extract[layout-parser] | 1.6 s | 34.8% | 24.7% | 10.1% (Tf font loading 6.3%) |
| pdfplumber[federal-register-chars] | 0.79 s | 44.5% | 35.6% | 8.9% |
| pdfminer_extract_text[layout-parser] | 0.70 s | 47.9% | 22.1% | 25.8% (Tf font loading 14.2%) |
| unstructured_document[layout-parser] | 5.0 s | 12.5% | 7.8% | 4.7% |
| xray_document[layout-parser] | 0.70 s | 68.5% | 33.0% | 35.5% (Tf font loading 16.2%) |
| pypdf text[warn-report], llamaindex_document | 0.22 s, 0.24 s | **0%** | — | — |

pypdf's `extract_text`, and so llama_index, does not use this loop. It runs its own kernel,
`PypdfTextWalker` in `_pypdf_text.py`; `pypdf[text-warn-report]` spends 70% of its time opening the
file. This plan therefore leaves pypdf and llama_index alone, though S1's string construction can be
copied into `PypdfTextWalker` if it builds `PdfString`s.

The "Tf font loading" figures are a font's first use (`FontDecoder.initialize`, Type1 parsing). That
is not dispatch, and S2 does not change it.

**Breakdown of `pdfminer_document[warn-report]`'s 55.4%**, as a share of the whole benchmark:

| Piece | Share | Notes |
|---|---:|---|
| TJ → `append_tj_array` → `append_glyphs` | 22.6% | `place_glyphs` 10.2%, of which `show_run` callbacks 5.3%; `pdfminer_chars` 5.1%; Python glue about 7% |
| `scan_operation` | 10.3% | `scan_numeric_array` 4.0%, of which `scan_string` 3.3% (`PdfString.__init__` with a keyword argument); `apply_native` 3.6%; the scan itself about 2.7% |
| `n` (`op_paint_clear` → `complete_path` → `clip_path`) | 4.1% | `flatten_path`, bbox, `emit_clip_scope_push` |
| Tf | 3.5% | `get_decoder` 2.1%: `lookup_page_resource`, `resolve` and `decoder_for` on every Tf, because Q restores a state with no decoder |
| `ContentFallback` (BDC's `<<…>>`) | 3.4% | `parse_content_token` → the Python lexer → `ObjectScanner.parse_dictionary` |
| BDC handler | 3.15% | `resolve_name` twice, `resolve_marked_content_properties`, `MarkedContentEntry`, `text_boundary` |
| f* | 2.5% | `paint_path` and `PaintedPath` |
| EMC, BT, ET | 1.0%, 0.68%, 0.39% | mostly `text_boundary` and `end_marked_content` |
| `run()` itself | about 1.3% | `__Pyx_PyObject_SetAttrStr` for `state.text_layout = None` and the like; `ContainsTF` on the keep sets; `FastCallDict` |

Within `apply_native` (3.6%), most of the cost is Python called from the kernel:

- `__Pyx_PyObject_SetAttrStr` 0.77%;
- `GraphicsState.__copy__` 0.66%;
- `PdfminerTextState.restore_graphics` 0.41%;
- `TextState.save_graphics` 0.40%;
- `text_boundary` 0.26%;
- `new_matrix` 0.23%.

The run is **54% cache misses, 18% memory and 28% instructions**, the same proportions as the whole
benchmark. Cutting objects and pointer chasing (allocations, attribute dictionaries, frames) pays
more than cutting instructions alone, which is what #507 to #509 found.

### 1.2 Operator frequency on the STEADY files

These counts cover the operators in every content stream run, forms and Type3 procedures included.
"Python" means an operator call that reached a Python handler. Source:
`data/opcount-summary.txt` and `data/ops-*.json`.

**warn-report, 5 pages (1,472 text strings):** 22,995 operators, or 15.6 per string.

| op | count | | op | count |
|---|---:|---|---|---:|
| re | 2,150 | | BT / Tm / TJ / ET | 1,472 each |
| q / Q / W* / n | 1,680 each | | Tf | 1,470 |
| g | 1,678 | | G | 1,466 |
| BDC / EMC | 1,477 each | | f* | 470 |
| Tc | 186 | | gs | 10 |
| cm, rg, Do | 1 each | | | |

Each string is wrapped as `/P <</MCID n>> BDC q x y w h re W* n BT /F Tf a b c d e f Tm g G [ … ] TJ ET Q EMC`.
A TJ array holds 12.7 strings on average (18,751 `PdfString`s for 1,472 TJs).

**federal-register, 15 pages (pdfminer document):** 4,870 operators, mostly running text:

- Tj 1,709, T* 972, Td 413, Tw 348, Tf 275, Tm 218, TD 125;
- q, Q and cm 90 each;
- m, l and w 79 each.

**layout-parser, 5 pages:** 8,033 to 8,278 operators, mostly vector paths:

- c 2,372, l 2,139, m 681, h 657;
- TJ 487, Tm 354, Tf 234, Td 117;
- q, Q and cm about 110 each;
- d1 241 (Type3).

**Share of operators that reach a Python handler:**

| Workload | Operators | Python calls | Share |
|---|---:|---:|---:|
| core_extract[warn-report] | 22,995 | 12,867 | 56% |
| pdfminer_text[warn-report] | 22,995 | 12,867 | 56% |
| pdfplumber[warn-report-tables] | 22,995 | **21,523** | **94%** |
| core_extract[federal-register] | 3,985 | 1,639 | 41% |
| pdfplumber[federal-register-chars] | 2,945 | 1,821 | 62% |
| pdfminer_text[layout-parser] | 8,033 | 1,162 | 14% |
| pdfplumber[layout-parser-text] | 8,033 | **7,538** | **94%** |
| unstructured_document[layout-parser] | 10,527 | 2,312 | 22% |
| xray_document[layout-parser] | 12,252 | 2,732 | 22% |

### 1.3 Handlers each facade installs (measured, from `operation_table()` and `native_state_operators`)

| Facade | Capture state | `layout_only` | Native state ops | Native path ops | Python overrides that matter for dispatch |
|---|---|---|---|---|---|
| core (`extract`) | `TextState` | n/a: full records, `CapturedTextBoundary`, `CapturedDrawing` | all 19 (G g RG rg K k w d J j M Td TD Tm T* TL q Q **cm**) | yes | none |
| pdfminer | `PdfminerTextState` | **True** (`LAYOUT_ONLY`) | 18, **not cm** (overridden for `pdfminer_ctms`) | yes | `Tj`, `"`, `Do`, `BDC`, `BMC`, `EMC` (set `current_tag`/`current_mcid`), `cm`; sink overrides `text_boundary`, `clip_path`, `paint_path`, `restore_graphics`, `emit_clip_scope_push` |
| unstructured | `PdfminerTextState` (`strict_cmaps` from its policy) | True | 18 | yes | as pdfminer |
| pdfplumber | `PlumberTextState(PdfminerTextState)` | **False** (full clip and boundary records) | **only J M T* TD TL Td Tm j** | **no** | 40 overrides: q Q cm g rg k G RG K CS cs SC SCN sc scn w d m l re h c v y S s f F f* B b B* b* n BDC BMC `"`, each keeping `MinerGraphics`/`miner_path` and then calling super |
| x-ray | `_XrayCapture`, `_DrawingsProbe` (TextState) | n/a | all 19 | yes | BT Tj TJ ' " (the probe skips text); `paint_path` |
| pypdf, llama_index | (not this loop: `PypdfTextWalker`) | — | — | — | — |

The scanner also runs, per operator, `name not in keep_paint` / `line_moving` / `keep_layout`, which
clears `state.shared_glyph_paint` and `state.text_layout` through Python `setattr`. Every colour and
graphics-state operator drops the text layout, so core rebuilds it for every string:
`new_text_layout` is 4.4–4.6% of core warn-report.

### 1.4 Cost per operator, and what it allocates (pdfminer_text[warn-report], baseline)

| op | calls | µs/call (local, wrapped) | Gross allocations per call (memray) | Python frames per call | What allocates |
|---|---:|---:|---:|---:|---|
| TJ | 1,472 | 10.8 | 142 in handler + about 35 in scanner | about 60 | PdfString × 12.7 (2 objects each), integer kerning values (2 objects each: bytes + int), list, tuple; then `place_glyphs`, `show_run`, `PlacedRun`, layout style, `_replace` |
| BDC (with `<<…>>`) | 1,477 | 1.65 + fallback | **46** (20 handler + 26 fallback) | about 18 | `ContentFallback` → Python lexer → `ObjectScanner` dict, PdfName hashes; `resolve_name` × 2, `resolve_int`, `MarkedContentEntry` |
| n (after `re W*`) | 1,680 | 1.9 | 23 | about 12 | `flatten_path` → `CapturedPath`, bbox tuples, `intersect_bbox` |
| f* | 470 | 3.6 | 50 | about 15 | `PaintedPath` (bytes of ops, tuple of coords, capture colours, dash), `paint_path` |
| Tf | 1,470 | 2.0 | 18 | about 12 | `resolve_name`, `as_float`/`parse_float_strict`, `lookup_page_resource`, `resolve`, `decoder_for` |
| EMC | 1,477 | 0.67 | 5 | 4 | `end_marked_content`, `text_boundary` |
| BT / ET | 1,472 each | 0.47 / 0.27 | 2 / 1 | 3 / 2 | `text_boundary`; `begin_text` |
| W* | 1,680 | 0.10 | 1 | 1 | |
| q / Q (native) | 1,680 each | — | 2 + 1 | 3 (`__copy__`, `save_graphics`, `CaptureGraphicsSave.__init__`) / 1 (`restore_graphics`) | `GraphicsState` copy, `CaptureGraphicsSave` |
| Tm (native) | 1,472 | — | 7 | 1 (`text_boundary`) | a 6-float `Matrix` |
| g / G (native) | about 1,670 each | — | 2 | 0 | colour tuple and float |
| re (native path) | 2,150 | — | about 0.2 (array growth) | 0 | |

Totals per string (warn-report, under `dispatch_frame`; source `data/pycalls-baseline.txt` and
`data/allocs-summary.txt`):

| Facade | Python frames per string | Allocations per string | Python frames on the run | Allocations on the run |
|---|---:|---:|---:|---:|
| pdfminer | 130 | 336 | 192k | 494k (47% of the run's 1.06M) |
| core | 220 | 742 | 324k | 1.09M (57% of 1.91M) |
| pdfplumber | 209 | 481 | 308k | 709k (52% of 1.35M) |

The scanner itself makes **75 allocations per string** (110,589 in all), before any handler runs.
`PdfString.__init__` is the most-called Python frame under dispatch for all three facades: 18,751
calls, 13 per string.

For pdfplumber, the overrides that cost the most allocations (warn-report, 5 pages) are:

| Override | Allocations |
|---|---:|
| `op_paint_clear` | 81.9k |
| `op_re` | 37.8k |
| `op_g` | 25.6k |
| `op_Q` | 23.5k |
| `op_G` | 22.0k |
| `op_q` | 18.5k |

These come from `safe_float` and generator expressions, `color_components`, `MinerGraphics.copy`,
and `set_device_color`/`set_paint` running again in Python because the native path is off.

---

## 2. Candidate designs

### A. Scanner without per-operand allocations (S1). Prototyped.

**What it changes.** Everything is in `_content.py` and its `.pxd`; nothing in the facades.

1. Build `PdfString` without a Python `__init__` and without a kwargs dict. At `enable_strings`, read
   the member offsets of `PdfString.data` and `PdfString.is_literal` from their slot descriptors.
   Then call `tp_alloc` and store both slots, as the existing `core_pdf_new_record` in
   `_xref_entries.pxd` does for records. `PdfString.__init__` checks only `isinstance(data, bytes)`,
   which always holds here. If the type ever changes (no slots, or a different layout), the offsets
   are not found and the old call is used.
2. Parse integer operands (pending, and inside numeric arrays) from the digits, as `scan_operation`
   already does for doubles, and not through `bytes` + `PyLong_FromString`. At most 15 digits
   (`NUMBER_LIMIT` is 16 bytes with the sign) fits a `long long` exactly.
3. Stop building the `(name, arguments)` tuple for every operation. `scan_operation` returns the
   name and leaves the arguments in a field. `next_operation` keeps returning the tuple for
   `iter_content_operations`.
4. Parse simple dictionary operands (`<<`) natively: keys are names, each key appears once, values
   are names without `#`, integers or plain strings, and no `stream` keyword follows. Anything else,
   including any decipher context (`string_type is None`), goes to `ContentFallback` exactly as
   today. This mirrors `ObjectScanner.dictionary`'s bail rules, so pdfminer's
   `InvalidContentDictionaryError` → `PSSyntaxError` path is reached by exactly the same inputs.

**Facades affected.** Every facade on this loop: core, pdfminer, unstructured, pdfplumber and x-ray.
Also `iter_content_operations` users, and pypdf's generic content parser, which uses the same
scanner with `enable_strings`.

**Evidence.** The prototype in `prototype-scanner.diff` gave identical output hashes for all three
STEADY files × (pdfminer text, plumber chars + rects + lines + curves + tables, core extract).

| Workload | Instructions (baseline → prototype) | Allocations (baseline → prototype) |
|---|---|---|
| pdfminer_text[warn-report] | 1,284M → 1,206M (**−6.1%**) | 1,063k → 1,005k (−5.5%); scanner 110.6k → 86.4k; the `ContentFallback` 38.9k is gone |
| core_extract[warn-report] | 2,720M → 2,619M (**−3.7%**) | 1,910k → 1,841k (−3.6%) |
| pdfplumber[warn-report-tables] | 1,762M → 1,686M (**−4.3%**) | 1,354k → 1,291k (−4.7%) |
| pdfminer_text[layout-parser] | 637.5M → 630.1M (−1.2%) | |
| pdfplumber[federal-register-chars] | 736.1M → 731.0M (−0.7%) | |

**Expected gain on CodSpeed.**

- −5 to −7% on pdfminer warn-report (`scan_string` 3.3% + `ContentFallback` 3.4% + part of the
  scan's 2.7%).
- −3 to −5% on pdfplumber warn-report-tables and core warn-report.
- About −1% elsewhere.

**Risks.**

- The slot offsets must follow the class. Assert at `enable_strings`, and keep the fallback.
- A native dictionary must be the same `dict` (same key objects through `PdfName.of`, same order)
  as the fallback's.
- `operands` overflow past `OPERAND_CAPACITY` must drop values exactly as today.
- Comments (`%`) inside a dictionary: the prototype declines them, so they keep the fallback.

**Effort.** 1–2 days with the checks.

### B. Native operator effects, declared per facade (the recommended core: S2 to S6)

Extend `NativeOperators` from "the spec handler is unoverridden" to "the handler is the spec one, or
an override whose extra effect is one the kernel implements and the facade declares". The facade
declares it as data on its state class, which `native_state_operators` checks with the same
identity tests it uses now, so an unknown override still disables the native form.

Effects to add, in order:

- **Tf.** First a per-state memo `(id(resources), font name) → decoder`, checked by identity (Python;
  it removes `get_decoder`'s lookup, resolve and `decoder_for`). Then a native Tf: the name operand →
  `str` through a memo on the PdfName, the size → float through the native operand, setting
  `current_font`, `font_size`, `current_decoder` and `decoder_resources`. It declines when a reject
  would be needed (operand count, non-name, non-finite size, missing font).

  Evidence: the memo alone, monkeypatched (`scripts/proto_tf.py`), with output identical:

  | Workload | Memo alone | On top of A |
  |---|---|---|
  | pdfminer_text[warn-report] | −1.4% instructions | −1.5% more (1,206M → 1,188M) |
  | core_extract[warn-report] | −1.1% | |
  | pdfplumber[warn-report-tables] | −0.6% | |

  The flamegraph puts Tf at 3.5% of pdfminer warn-report (2.1% in `get_decoder`).

- **Marked content.** BDC, BMC and EMC become native when the properties operand is a direct
  dictionary (now parsed natively by A) or a name, and the tag is neither `OC` nor `Span`: no layer,
  no ActualText or expansion, only MCID. The scanner pushes a `MarkedContentEntry`.
  `MarkedContentEntry` gains the tag, so pdfminer's and pdfplumber's `current_tag`/`current_mcid`
  become reads of the stack top (or are mirrored by the kernel, as declared) and their BDC, BMC and
  EMC overrides go away. Hidden layers keep the handler. Gain: BDC 3.15% + EMC 1.0%; with A this
  removes the about 46 allocations per BDC.

- **Text boundaries.** Today `text_boundary` is a Python call about six times a string. It is called
  from BT, ET, BDC and EMC, from native Tm ("matrix") and Td/T* ("move"), and from TJ ("shown").
  Make it a small cdef sink with a mode per facade:
  - pdfminer `layout_only`: cursor reset, `capture_text_open`, `text_object_id`,
    `run_accumulator.flush()` (already a kernel class), `pending_line_break`;
  - core and pdfplumber: also appends a `CapturedTextBoundary`, as `text_painting.text_boundary`
    does, kept in Python at first and ported once A to C are in.

  With it, BT and ET become native. Gain: BT 0.68% + ET 0.39% + the boundary share of BDC, EMC and
  Tm.

- **q and Q.** `GraphicsState.__copy__` is a Python method; `save_graphics`/`restore_graphics`
  push and pop a `CaptureGraphicsSave(clip_bbox, group_alpha)`. Copy the GraphicsState slots in the
  kernel (the same `tp_alloc` + slot copy helper as A, declined for a subclass) and keep the
  capture-save stack natively for the sink modes that only save and restore `clip_bbox`,
  `group_alpha` and `clip_scope_emitted`. For core, `restore_graphics` emits a marker drawing when a
  clip scope was pushed. That stays Python, but only when `clip_scope_emitted` is set. Gain: about
  2 of `apply_native`'s 3.6%.

- **Clip and fill completion (S5).** Today `re W* n` costs a Python `n` with `flatten_path`, bbox
  and `intersect_bbox`. When the path is one `re`, or m/l/h rectangles, and the CTM is a float
  matrix with b = c = 0, the clip bbox is four multiplies and a min/max. The kernel then does what
  `clip_path` does:
  - pdfminer `layout_only`: intersect `clip_bbox`, `emit_clip_scope_push`, `sequence += 1`;
  - core and pdfplumber: build the `CapturedDrawing` through a declared Python factory called once,
    or keep Python.

  `f*`/`f` on a rectangle: pdfminer appends `PaintedPath` plus a layout event. The kernel can build
  the tuple fields (bytes of ops, tuple of coords) directly but must call `capture_color`. Here the
  gain is mostly frames and flattening. Gain: n 4.1% and f* 2.5% on pdfminer warn-report, about half
  recoverable.

- **pdfplumber's shadow (S6).** Move `MinerGraphics` into a cdef class, and give the scanner a
  "miner" mode:
  - q and Q push and pop it;
  - g, G, rg, RG, k and K store the operand values as pdfminer would. `color_components` keeps the
    operand objects as written, int or float, so the kernel keeps the materialized operand objects
    when an operand is not a plain number;
  - w stores `width * hypot(ctm.a, ctm.b)`; d stores the dash;
  - m, l, c, v, y, h and re append the segments to a native list that `miner_paint` reads.

  With that, `PlumberTextState` keeps only its paint-op overrides (S, f, f*, n and so on, which
  already call Python to paint), and q, Q, the colours, w, d and the path operators become native for
  pdfplumber. Ops reaching Python on warn-report go from 94% to about 45%. Gain: the override
  allocations listed in §1.4 (about 210k of plumber's 709k dispatch allocations) and about 6–8k
  frames per page. Expected −8 to −12% on `pdfplumber[warn-report-tables]` and −3 to −5% on
  `pdfplumber[layout-parser-text]` (paths). Risk: medium-high, because pdfminer's colour semantics
  differ from core's (it keeps operands unclamped, as written, and handles Pattern names);
  `check_pdfplumber_output.py` and the upstream suite catch differences.

**Facades.** core, pdfminer, unstructured, x-ray and pdfplumber (S6 is plumber only).

**Risks.**

- Each effect has decline conditions to get right.
- Ordering: the paint and layout clearing `run()` does before a handler must happen in the same
  order before a native effect (`NativeOperators.action` already models this).
- `sequence` and `text_object_id` increments, and recovery records, must happen in the same order.

**Effort.** S2 1–2 days; S3 4–6 days; S4 2–3 days; S5 4–6 days; S6 1–1.5 weeks.

### C. Text showing with no Python frame between the scanner and the glyph kernels (S7)

This is #502's `PlacedRun` taken one level up. For pdfminer `layout_only`, the path is now:

`op_TJ` → `append_tj_array` → `append_glyphs` (closures `show_run`/`show_alone`) → `place_glyphs`
kernel → back to Python `show_run` → `show_glyph_run` → `new_layout_style`, `current_text_layout` →
`place_run` → `PlacedRun`

That is 7% of pdfminer warn-report in Python glue and about 60 frames per TJ.

S7 moves it into the kernel:

- the scanner calls a cdef TJ entry directly with the raw array;
- the string elements are passed as `(offset, length)` slices of the content buffer, not
  `PdfString`s, when no decipher is active and the handler is the declared one. This saves about
  25 allocations per TJ;
- the kernel calls `place_glyphs`' internals and appends `PlacedRun`s;
- it falls back to the Python path whenever `show_glyph_run` would decline: vertical fonts, Type3,
  hidden depth, a non-float line matrix.

For core, `append_tj_array` is already one kernel call (`show_text_array`). There the gain is a text
layout memo: key `new_text_layout`'s result on (decoder, the graphics fields it reads, the text
matrix's linear part, the CTM's linear part) and stop dropping it on colour operators. Only the
paint depends on colour; `new_text_layout` is 4.4–4.6% of core warn-report and `shared_paint` 2.5%
of it.

Batching a whole BT … ET object into one kernel call (the brief's candidate) is what B, S3 and C
together amount to: once BT, ET, Tf, Tm, Td, T*, the colours and TJ are native, a text object runs
inside `scan_operation` with no Python frame unless a decline happens. A separate batching kernel
would duplicate the decline logic, so it is not proposed as its own step.

- **Expected gain:** about −5% pdfminer warn-report; about −3% core warn-report (layout memo);
  pdfplumber federal-register-chars about −2 to −3% (Tj glue).
- **Risks:** high. The text paths are the most-checked behaviour (`check_glyph_run_capture`,
  `check_pdfminer_chars`, `check_plumber_direct_chars`). The PdfString-free arrays must not leak to
  any handler that reads `.data`, so the slices are used only when the handler is the known one.
- **Effort:** 1.5–2 weeks.

### D. Considered and not recommended on its own: a fully native interpreter loop for all operators

A table-driven native interpreter for every operator (colour spaces, patterns, gs/ExtGState, shading,
images, forms) would remove the rest of the Python calls. Those operators are rare on the benchmark
files (gs 10, cs/scn a few hundred on layout-parser, Do 1–24), and their handlers do resource
resolution that is already cached. The cost is a second implementation of most of
`ContentInterpreter`. B is chosen instead: it covers the 15 operators that make up 98% of the
benchmark streams.

---

## 3. Proof strategy

### 3.1 Existing checks that cover dispatch (from `.github/workflows/tests.yml`)

**Quality job:**

- `check_native_state_operators.py`: **the template.** It captures with the native operators and with
  `native_state_operators` reporting nothing, and compares the captured program and the state at
  every handler call, bit for bit. It runs on upstream first pages, edge-case content and random
  operator sequences.
- `check_glyph_run_capture.py`: TJ shown as one run versus glyph by glyph, for pdfminer (full and
  `layout_only`) and pdfplumber.
- `check_pdfminer_chars.py`: kernel LTChars and `layout_only` versus the full capture and the Python
  loop, on every page of the upstream PDFs.
- `check_plumber_direct_chars.py`: placed-run chars versus observed chars.
- `check_plumber_words.py`, `check_char_gaps.py`, `check_styled_spans.py`.
- `check_damaged_streams.py`: truncated dictionaries and damaged streams: what is before the damage
  must still be found.
- `check_strict_object_scanner.py` and `check_indirect_object_scanner.py`: lexer parity, the model
  for A's dictionary parity.
- `check_lazy_imports.py`, `check_impl_layers.py`.

**Output comparisons against the real libraries:**

- `check_pdfminer_output.py`: text plus the layout tree, on every upstream PDF;
- `check_pdfplumber_output.py`;
- `check_unstructured_output.py`;
- `check_llamaindex_output.py`;
- `check_xray_output.py`;
- `check_pypdf_text.py`;
- `check_mupdf_text.py` (core text and pages against MuPDF, with known differences in
  `tests/compat/mupdf_differences.tsv`).

**Upstream suites:** `scripts/run_upstream_suite.py <suite>` for pdfminer, pdfplumber, unstructured,
llama_index, x-ray and pypdf. pdfminer's suite covers PSSyntaxError on invalid content dictionaries.

### 3.2 New: a differential dispatch runner, `scripts/check_dispatch_events.py`, extended at each step

Generalize `check_native_state_operators.py` into a runner that records **the full event stream** for
each facade's capture state. It runs each content stream twice: as shipped, and with every native
feature off. That needs one switch on `ContentScanner`/`CaptureStreamExecutor` (for example
`native_features=0`) instead of the monkeypatching that check does today.

The recorded events are:

- every Python handler call (name and repr of operands, so A's dictionaries and PdfStrings are
  compared by value and type);
- every sink call (`text_boundary` kind, `save_graphics`, `restore_graphics`, `end_marked_content`,
  `paint_path`, `clip_path`);
- the state after each shared point: graphics fields bit for bit, `marked_content_stack`, `sequence`,
  `text_object_id`, `cursor`, `clip_bbox`, the capture-save stack, `miner`/`miner_path` for
  pdfplumber, and `content_recovery`'s log;
- the final `captured_program()`.

It compares them for:

- core `TextState`, `PdfminerTextState` with `layout_only` on and off, `PlumberTextState` with
  `direct_chars` on and off, `_XrayCapture`/`_DrawingsProbe`, and unstructured's `strict_cmaps=False`
  variant;
- three corpora:
  1. every page (not just the first) of the STEADY files and the first 5 pages of every upstream PDF;
  2. generated edge cases per step (below);
  3. random operator sequences, seeded, with operands drawn from valid, borderline and invalid
     values (counts ±1, wrong types, NaN/Inf, huge integers, 15- and 16-digit numbers, negative zero,
     `+`-prefixed numbers).

Edge cases each step must add:

- **S1:**
  - strings with escapes, nesting and line ends (must decline);
  - hex strings of odd length or with whitespace;
  - dictionaries with comments, duplicate keys, nested dictionaries or arrays, references (`1 0 R`),
    reals, booleans and nulls, `#` escapes in names, a `stream` keyword after `>>`, and truncation
    before `>>`; all must decline;
  - an encrypted document (decipher on);
  - more than 16 operands;
  - an integer with 15 digits, and one of 16 characters with a sign.

  Also a direct parity check of the native `<<…>>` against `parse_content_token` on every dictionary
  operand in the upstream content streams. This is the `check_strict_object_scanner.py` pattern.

  Errors: pdfminer's `PSSyntaxError` text for invalid dictionaries, through `PdfminerRecovery`, must
  be identical. Assert that the native path never accepts a dictionary the fallback would reject:
  run the fallback lexer on every natively accepted dictionary in debug mode.
- **S2:** Tf with 1 or 3 operands, a non-name font, a missing font resource, the font resource as a
  stream, non-finite sizes, Tf repeated across q/Q and across forms with other resources (the memo
  is keyed on resources identity), and a font reference that resolves differently per page.
- **S3:**
  - BDC with a name properties operand (resource lookup), `OC` with hidden layers, Span with
    ActualText and expansion;
  - an EMC without a BDC (must reject exactly as now);
  - BMC;
  - marked content across a form boundary and across Type3 glyph procedures;
  - text boundaries inside and outside BT;
  - the `'` and `"` operators (the "quoted" boundary).
- **S4:** unbalanced Q at `graphics_stack_floor`, q/Q in forms, a clip pushed between q and Q
  (`clip_scope_emitted`), and a soft mask or group alpha in the saved state.
- **S5:**
  - rotated, skewed and negative-scale CTMs (must decline or match);
  - zero-width and zero-height rectangles;
  - `W n` versus `W* n`;
  - an `n` with no path;
  - a clip inside hidden marked content (`is_graphics_visible`);
  - `re` followed by `f`, `f*`, `B` and `S`.
- **S6:** colours with int versus float operands, out-of-range colours, Pattern colour spaces, too
  few operands, `d` with odd arrays, paths with `l` before any `m`, `v`/`y`, `h` twice, form XObjects
  (fresh MinerGraphics), and q/Q at stream start (`enter_stream` pops a save).
- **S7:** vertical fonts, Type3 fonts, CID fonts, `Tz`/`Ts`/`Tc`/`Tw` combinations, TJ arrays with
  non-string, non-number items, empty TJ, kerning values that are huge or NaN, hidden depth, and a
  ToUnicode that splits glyphs. Also compare the PlacedRun expansion as `check_glyph_run_capture`
  does.

Each PR runs the new runner, the existing checks above, and the five output comparisons. It adds the
runner to the quality job in `tests.yml`. It also reports the local instruction and allocation deltas
with measurement scripts like those behind §7, and CodSpeed's diff on the PR.

### 3.3 Error behaviour to preserve

- **Malformed operators and unknown keywords:** `scan_operation` returns the position to
  `ContentFallback`, whose recovery is unchanged. Native features only act on operations the
  scanner fully parsed.
- **Operand-count and operand-type errors:** natives decline before touching state (as `apply_native`
  does), so the handler's `reject(...)` records the same recovery entry, at the same point in the
  event order.
- **pdfminer's invalid dictionaries:** the native parser accepts a strict subset of what
  `ScannedLexer.parse_dictionary` accepts, never a superset. The S1 parity check enforces it.
- **Exceptions from handlers** (`Tj requires one string` and the like) are untouched, since only
  declared handlers are replaced.

---

## 4. Staged rollout

Each step is a PR that lands on its own with a CodSpeed-visible gain. The gains below are on
CodSpeed Simulation; the benchmarks named are those that should move.

| Step | PR | Effort | Expected gain | Benchmarks that should move | Risk |
|---|---|---|---|---|---|
| **S1** | `perf(content): build operands without Python constructors, and parse simple dictionaries in the scanner`: A's four changes, plus the S1 parity check and edge cases in the new runner | 1–2 d | pdfminer warn-report −5 to −7%; plumber warn-tables −3 to −5%; core warn-report −3 to −4%; others about −1% (prototype: −6.1%, −4.3% and −3.7% instructions; −5.5% allocations) | `pdfminer_document[warn-report]`, `pdfminer_extract_text[warn-report]`, `pdfplumber[warn-report-tables]`, `core_document[warn-report]`, `core_extract[warn-report]`, `core_extract_collector`, `pdfminer_collector` | low |
| **S2** | `perf(capture): select a page's fonts once per resources and name, and apply Tf in the scanner` | 1–2 d | pdfminer warn-report −2.5 to −3%; core and plumber warn-report −1 to −2% (memo alone: −1.4%, −1.1% and −0.6% instructions) | same as S1, plus `core_extract[federal-register]` slightly | low |
| **S3** | `perf(capture): apply marked content and text boundaries in the scanner` (MarkedContentEntry gains its tag; pdfminer's and plumber's BDC, BMC and EMC overrides become declarations; cdef boundary sink with a pdfminer `layout_only` mode) | 4–6 d | pdfminer warn-report −4 to −5%; plumber −2 to −3%; core −1 to −2% | warn-report benchmarks | medium |
| **S4** | `perf(content): copy the graphics state and keep capture saves in the kernel` | 2–3 d | about −2% pdfminer and core warn-report | warn-report, `xray_document` slightly | low to medium |
| **S5** | `perf(capture): complete rectangle clips and fills natively` | 4–6 d | pdfminer warn-report −3 to −4%; core and plumber −1 to −2% | warn-report, `pdfplumber[nics-tables]`, `core_extract[nics]` | medium |
| **S6** | `perf(pdfplumber): keep pdfminer's graphics state and path in the kernel` (plumber gets the native q, Q, colours, w, d and path ops) | 1–1.5 w | `pdfplumber[warn-report-tables]` −8 to −12%; `layout-parser-text`, `nics-tables` and `federal-register-*` −2 to −5% | all `test_pdfplumber[*]`, `pdfplumber_document`, `pdfplumber_repeated` | medium to high |
| **S7** | `perf(pdfminer): show TJ arrays from the scanner without PdfStrings or Python glue`, plus `perf(capture): keep the text layout across colour operators` (core) | 1.5–2 w | pdfminer warn-report about −5%; pdfminer federal-register −2 to −4%; core warn-report about −3% | `pdfminer_*`, `unstructured_document`, `core_*[warn-report]` | high |

S6 can be done in parallel with S3 to S5 once S1 has landed, because it touches a different capture
class. But it edits `packages/core-pdf-compat/src/core_pdf_compat/pdfplumber/_capture.py`. Coordinate
with the agent changing pdfplumber's table finder (`table.py`): S6 does not touch `table.py`, only
the capture.

---

## 5. Recommended design, in one paragraph

Keep `ContentScanner` as the single dispatch loop. Grow `NativeOperators` into a per-facade **effect
table**: which operators the kernel applies, and with which declared facade effects (pdfminer cm
bookkeeping, layout-only boundaries, the tag and MCID of marked content, the pdfplumber miner
shadow). Make the scanner allocate nothing it does not hand to Python. Python handlers remain the
reference implementation and the fallback for every case a kernel declines. A differential event
runner proves each step against them, on every upstream page and on generated edge cases. When
S1 to S7 are done, a warn-report string costs one Python frame, the TJ glue only when a run is
declined, where it costs about 130 today (pdfminer). The allocations per string fall from about 336
to under 150, nearly all of them chars the output keeps.

---

## 6. Risks, in one place

1. **Byte-identity.** Covered by §3. The riskiest steps are S6 (pdfminer colour semantics) and S7
   (text paths).
2. **Override drift.** A future facade override of a natively applied operator must turn the native
   form off. Keep the identity checks of `native_state_operators`/`applies_paths_natively` for every
   new effect, and add a CI assertion that lists each facade's native set. A new override then
   changes the list visibly.
3. **Encrypted content.** Natives that make strings or dictionaries are off whenever `decipher` is
   set, as `content_scanner` already does for strings.
4. **Recursion and frames.** `Do` and Type3 still return child frames through Python. Native effects
   must flush any kernel-held state (paths, the miner shadow, the boundary sink) before a child frame
   or a fallback, as `flush_paths()` does today.
5. **Instruction gains that do not show on CodSpeed** (the #504 lesson). Every step here removes
   objects or frames, not only calls, and S1's prototype shows the allocation cut. Each PR should
   still quote memray allocation counts, not only wall time.
6. **Lazy imports.** Kernel modules cannot import facade code. The effect table carries types and
   constants, so `scripts/check_lazy_imports.py` and `check_impl_layers.py` keep passing.

---

## 7. Prototype evidence (S1 and the S2 memo)

**Prototype 1: the scanner (A).** Diff: `prototype-scanner.diff`, against `_content.py` and
`_content.pxd`. It was compiled in place (`scripts/build_one.py`), measured, then reverted. The kernel
was rebuilt with `uv sync --all-packages --all-groups --extra unstructured --reinstall-package
core-pdf-cythonized`. `git status` is clean, and the outputs match the baseline again
(`data/outputs-after-revert.txt`).

- **Output:** identical hashes for pdfminer `extract_text`, pdfplumber chars, rects, lines, curves and
  `extract_tables` (6 pages), and core `extract()` on federal-register, warn-report and layout-parser
  (`data/outputs-baseline.txt` = `data/outputs-proto1.txt`).
- **Instructions per run** (median of 3; `data/instr-*.txt`):

| Workload | Baseline | A | A + Tf memo | Tf memo alone |
|---|---:|---:|---:|---:|
| pdfminer_text[warn-report] | 1,284.4M | 1,206.4M (−6.1%) | 1,188.1M (−7.5%) | 1,266.9M (−1.4%) |
| core_extract[warn-report] | 2,720.0M | 2,619.2M (−3.7%) | 2,592.9M (−4.7%) | 2,690.9M (−1.1%) |
| pdfplumber[warn-report-tables] | 1,762.3M | 1,685.7M (−4.3%) | 1,666.8M (−5.4%) | 1,751.4M (−0.6%) |
| pdfminer_text[layout-parser] | 637.5M | 630.1M (−1.2%) | 628.6M (−1.4%) | 637.4M (0%) |
| pdfplumber[federal-register-chars] | 736.1M | 731.0M (−0.7%) | 729.9M (−0.8%) | 737.6M (0%) |

  The noise between repeats is about ±0.5% after taking the median; single runs vary ±1.5%.
- **Allocations** (memray, gross, one run; `data/allocs-*.txt`):

| Workload | Baseline | A | Change | Where |
|---|---:|---:|---:|---|
| pdfminer_text[warn-report] | 1,063,275 | 1,004,513 | −58.8k (−5.5%) | scanner 110.6k → 86.4k; `ContentFallback` 38.9k → 0 |
| core_extract[warn-report] | 1,910,252 | 1,841,146 | −69.1k | |
| pdfplumber[warn-report-tables] | 1,354,308 | 1,291,076 | −63.2k | |

- **Python frames:** `PdfString.__init__` (18,751 per 5 warn-report pages, the most-called frame under
  dispatch for every facade) and the 1,515 fallback chains of 6–8 frames each disappear.

**Prototype 2: the Tf memo** (`scripts/proto_tf.py`, a monkeypatch of `get_decoder`, with identical
output; `data/outputs-proto2.txt`). Its numbers are in the table above. A native Tf would also remove
the `op_Tf` frame, `resolve_name` and `as_float`: the other 1.4% of Tf's 3.5% CodSpeed share.

---

## Appendix: measurements

The profiling scripts, raw data and the S1 prototype diff behind §1 and §7 were scratch work and are not
in the repository. They counted operators per workload (in the streams, reaching Python, cost per
handler, native sets and overrides), memray allocations and Python frames under `dispatch_frame`,
instructions per run, and output hashes of each facade on the STEADY files. Each step's PR brings the
measurement it needs.

**CodSpeed:** run `6b2384f38f9173a1196891ef` (main, e6079ee). Flamegraphs queried, rooted at
`ContentScanner.run`, `apply_native`, `ContentFallback.__call__`, `op_Tf`, `op_BT`, `op_ET` and
`op_EMC`:

- `pdfminer_document[warn-report]`, `pdfminer_extract_text[layout-parser]`;
- `pdfplumber[warn-report-tables]`, `pdfplumber[federal-register-chars]`;
- `core_document[warn-report]`, `core_extract[warn-report|federal-register|layout-parser]`;
- `unstructured_document[layout-parser]`, `xray_document[layout-parser]`;
- `pypdf[text-warn-report]`.
