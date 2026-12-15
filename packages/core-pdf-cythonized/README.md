# core-pdf-cythonized

Compiled kernels for `core-pdf` hot paths.

`core-pdf` depends on this distribution and imports from it directly. There is
no pure-Python fallback: when a kernel lands here, the Python it replaced is
deleted -- with five exceptions, `ObjectScanner`, `ObjectWriter`, `pdfminer_chars`, `scan_to_unicode_cmap` and `type1_glyph_bounds`, described below. That makes `core-pdf` a compiled distribution — it needs a wheel for
the target platform, or a C compiler at install time.

## Source form

The kernels are written in Cython's [pure Python mode](https://cython.readthedocs.io/en/latest/src/tutorial/pure.html):
each `_*.py` module is Python syntax with PEP 484/526 annotations (`cython.int`,
`cython.uchar[:, :]`, `cython.pointer[...]`), `@cython.cfunc`/`@cython.inline`/
`@cython.nogil` decorators and `from cython.cimports... import` C imports. The
`.py` files are still compile-only: they cimport C functions and use pointers,
so importing one uncompiled fails; the built extension shadows it.

What pure mode cannot spell stays in `.pxd` files. A module's own `.pxd`
augments it with `cdef enum` constants, `cdef extern` blocks and the
declarations other modules cimport. The header-only `.pxd` files
(`_alpha_blend`, `_byte_clamp`, `_knockout_math`, `_ndarray`, `_pixel_blend`,
`_pymath`) hold shared `cdef inline` helpers. They are inlined into each caller
only because their bodies live in a `.pxd`; moving them into a `.py` module
would turn every per-pixel call into a cross-module function-pointer call.

`_pixel_blend` also holds the blend functions of all sixteen PDF blend modes,
operation for operation as `core_pdf.impl.spec.s_11_transparency.blend` writes them,
and the blend codes (a mode's index in that module's `BLEND_MODES`) every blending
kernel takes, plus two more, `MODE_BACKDROP` (B(cb, cs) = cb) and `MODE_SOURCE`
(B(cb, cs) = cs), the K component's rules for the non-separable modes in a CMYK
blending space;
`scripts/check_blend_modes.py` compares each kernel's bytes with the specification
module's.

The conversion from `.pyx` kept the generated C function-for-function; the
pure-mode spellings that differ from what one would guess:

- `except -1` is `@cython.exceptval(-1, check=False)`. A bare
  `exceptval(-1)` means `except? -1`, and its callers pay a
  `PyErr_Occurred()` on every -1.
- `noexcept` is `@cython.exceptval(check=False)`.
- A `@cython.cfunc` without an `exceptval` is `except? -1`. A method of a `cclass`
  declared so has its callers ask `PyErr_Occurred()` after every call, not only after a
  -1, and a `cython.void` one always does: give each the `exceptval` that fits, and
  return an int rather than void.
- A `cclass` nothing subclasses is `@cython.final`, so its methods are called directly
  rather than through its table of methods.
- An argument annotated with a Python type or a memoryview rejects `None`
  unless it is `typing.Optional[...]` or defaults to `None`.
- Module-level annotations are ignored: type a C global with
  `NAME = cython.declare(T, value)`.
- A variable read or address-taken before its first assignment (C arrays,
  out-parameters) is `x = cython.declare(T)`, not a bare annotation.
- `cython.declare(T[A][B])` is C `T[B][A]`.
- An array size must be a single constant name or literal; derive products
  as further enum members in the `.pxd`.
- Ruff's rewrites of chained comparisons into `in`, and of conditional
  expressions into `min()`/`max()`, change the C, so those rules are ignored
  for the kernel sources in the root `pyproject.toml`.

Rebuild in place after editing a kernel:
`python setup.py build_ext --inplace` in this directory, with Cython and
setuptools available.

## Two kernels own their algorithms

`composite_knockout_element` is the exception to everything below. It is not
a mirror of code owned elsewhere — it *is* the ISO 32000-2 11.4.x knockout
algorithm, moved out of what was then the separate `core-pdf-spec` distribution
rather than copied, so that distribution would not become a compiled one. Spec has
since been folded into `core_pdf.impl.spec`, which may import kernels like any other
module of core.

It came here because 60% of the cost sat in core's wrapper — a mask, three
boolean fancy-index copies and a scatter, all of it marshalling to hand
compacted arrays to a Python callee. Marshalling cannot be removed while the
callee stays in Python, so the two had to be compiled together.

`decode_arithmetic_generic_template0` is the second, on the same terms: the
ITU-T T.88 MQ arithmetic decoder and generic region template 0, moved out of
`core-jbig2`. Compiling it in place would have made `core-jbig2` -- and spec,
which depends on it -- compiled distributions; mirroring it would have left
two decoders to drift. So `core-jbig2` 0.2.0 dropped `JBIG2MQDecoder`, the
`MQ_*` tables and both `decode_arithmetic_generic_*` functions, and its base
decoder now reports arithmetic generic regions as unsupported, as it already
did MMR and text regions. Core's `RecoveryJBIG2PageDecoder` checks the region
header and calls the kernel.

## Five kernels keep their Python

`ObjectScanner` is the other exception, in the opposite direction: it mirrors
code that is not deleted. The Python it mirrors is `core_pdf.impl.spec`'s object
lexer, which other lexers subclass and override (spec's object-stream lexer, the
pdfminer and pypdf facades' lexers), and core's reader subclass of it still parses
everything the scanner declines. So the
scanner owns a subset of the grammar exactly -- well-formed dictionaries and
arrays under the reader's rules -- and returns None for the rest, after which
the reader parses the same bytes in Python from the same position.

Built with `strict=True`, it serves the spec's strict lexer the same way, through
`core_pdf.impl.recovery.lexer.StrictPdfLexer`: it also declines what the strict
lexer reads differently from the reader -- an invalid or null name escape, a
reference that is not plain digits or names object 0, and an `endobj` glued to a
value -- so the lexer raises or reads those as it always has.
`scripts/check_strict_object_scanner.py` parses every object of the upstream test
files, and objects generated around those cases, with both and fails on any
difference.

`parse_indirect` takes a whole indirect object for both lexers' `parse_indirect_object`:
a header each reads alike (plain digits without a leading zero, white-space, `obj`), the
value, and `endobj`, or a dictionary whose stream and `endobj` the lexer reads next. It
declines the rest -- comments or missing white-space in the header, object 0, an empty
object, a glued or missing `endobj` -- and lexer subclasses keep their own code.
`scripts/check_indirect_object_scanner.py` reads every uncompressed object of the
upstream test files, deciphered and not, and objects generated around those cases,
with each lexer and with a subclass keeping the lexer's code, and fails on any
difference.

It also looks like it breaks the object-churn rule below, and does not: it
builds dicts, lists, ints and floats, which cost the same from C as from the
interpreter, and a repeated name is a dict hit. Rebuilding the object graphs
of the benchmark corpus in Python costs 12% of parsing them; the other 88% was
per-token dispatch, which is what compiling removes.

`ObjectWriter` mirrors `core_pdf.impl.spec`'s `serialize_object` the same way: core's
`core_pdf.impl.document.object_writer`, which core's saves and the pypdf facade write through,
takes the bytes from it, and it hands the spec's serializer what it does not write itself
-- reals, bytes, mappings and sequences other than dicts, lists and tuples.
`scripts/check_object_writer.py` serializes every object of the upstream test files in
both layouts, and values generated around those cases, both ways and fails on any
difference.

`pdfminer_chars` keeps its Python too: it makes `core_pdf_compat.pdfminer`'s LTChars for
plain horizontal text, and leaves the projection loop the glyphs it declines -- vertical
text, the centring rule for a lone wide flat glyph, a number other than a float -- which
is the general projection rather than a copy of it; `scripts/check_pdfminer_chars.py` lays
out every page both ways and compares the trees.

`scan_to_unicode_cmap` keeps its Python on the same terms. It parses a
ToUnicode CMap straight from bytes to the mapping dict, for the well-formed
subset: `bfchar` and `bfrange` blocks whose operands are clean hex strings,
with array destinations. Anything else -- literal operands, whitespace or an
odd digit count inside a hex string, `cidrange` blocks, an unterminated token,
a `bfrange` block that would be rejected -- returns None, and
`core_pdf.impl.fonts.cmap` parses the same bytes with the tokenizer and block
parsers it always used.
`scripts/check_to_unicode_cmaps.py` parses every ToUnicode stream of the upstream
test files, and CMaps generated around what it declines, both ways and fails on
any difference.

`type1_glyph_bounds` keeps its Python on the same terms. It interprets a Type 1
charstring and measures it the way fontTools' `T1CharString.draw` into a
`BoundsPen` behind a `TransformPen` does -- their operand stack, their flex and
hint-replacement handling, their cubic extrema and their min/max tie order -- so
the bounds are the same doubles. `seac`, a malformed operand count, a subr index
Python would resolve differently (negative, fractional, out of range), division
by zero and truncated numbers return None, and
`core_pdf.impl.fonts.program_type1` draws the same glyph with core's Python Type 1
interpreter (`core_pdf.impl.fonts.outline_pens`), which follows fontTools to the same
doubles. `type1_glyph_contours` runs the same interpreter collecting the outline: each
curve flattened in eight steps as `recording_to_contours` does (libm `pow` for the cubes,
as Python's `**`), each contour closed back to its start, and the points mapped through
the font matrix in `transform_contours`' order. It declines what the bounds do, and
`Type1FontProgram.glyph_contours` records and flattens those glyphs in Python, which the
bounds fallback keeps anyway. `scripts/check_font_programs.py` measures and outlines every
sampled Type 1 glyph of the upstream test files both ways, and against fontTools, and fails
on any bounds or point whose bits differ.

Each of these makes divergence possible where elsewhere it is not, so a change to either
side has to be made in both.

## What belongs here

A kernel earns its place by clearing two bars, in order:

1. **Measured.** The function is a named share of a profiled workload, and
   compiling it is worth a stated percentage of a real page. Compiling things
   that merely look numeric is how this package becomes dead weight that still
   has to be built on every platform.
2. **Scalar, on data too small for its abstraction.** The work is arithmetic,
   and the data is too small to amortize the per-call overhead of whatever is
   running it. That abstraction is usually the CPython interpreter, but numpy
   counts too: `signed_area_coverage` had no Python loop at all — it ran about
   thirty array operations to fill a forty-pixel buffer, and a scalar C loop
   beat it 4.3x. The inverse also holds, so check the size distribution before
   assuming: numpy wins once the arrays are genuinely large.

   What does *not* belong here is Python object churn. Cython loses to
   CPython's specializing interpreter on object-heavy code — measured at about
   2x slower for per-item construction.

## Float arithmetic is part of the contract

Match the width the original computed in. numpy promoted uint8 buffers to
**float32** for compositing, so `_blend` uses C `float` and typed float
constants — a bare `1.0` is a double in C and would promote the expression,
compute in double and narrow on assignment, landing on different bytes.
Cython has no float-literal suffix, so named constants are how that is said.

The kernels must also reproduce CPython's float semantics bit for bit, and a C
compiler will not do that on its own. Left alone it contracts expressions like
`b*b - 4*a*c` into an FMA — more accurate, and wrong here, because it moves a
root by one ULP. `setup.py` builds with `-ffp-contract=off` for that reason.
Nothing checks the result on the platforms that build wheels.

## Current contents

| kernel | replaces | measured |
| ------ | -------- | -------- |
| `cubic_sample_times` | `cubic_sample_times` and its `cubic_is_flat` helper in `core_pdf.impl.fonts_font_program` (deleted) | 7.57x on the kernel; 3.7% of a glyph-outline page, 0% on pages needing no outlines |
| `signed_area_coverage` | `signed_area_coverage` and `group_offsets` in `core_pdf.impl.render.paths` (deleted) | 4.26x on the kernel; ~20% off full render on glyph-heavy pages |
| `blend_normal_alpha_array_numpy` | `blend_normal_alpha_array_numpy` in `core_pdf.impl.render.blend` (deleted) | 9.04x on the kernel, over 26,315 calls averaging 38 elements |
| `fill_rect_coverage` | the blend and group-plane records of `fill_rect`'s partially covered rectangles, and their two coverage-plane calls (deleted; the coverage plane was first `rect_coverage_plane`, 8.57x over the numpy `rect_coverage_plane` in `core_pdf.impl.render.paths`, -21% on a vector-heavy page render) | five kernel round trips per rectangle become one pass; -5% render on final-r3-report-emergency p4, test_2533, chinese-tables |
| `outline_edges` | `core_pdf.impl.render.commands` (edge half only) | 2.01x on the kernel; -2.5 to -4.4% on text-page render |
| `glyph_outline_edges` | the translation and the four numpy bound reductions around `outline_edges` in `core_pdf.impl.render.commands.transformed_outline` (deleted), then the linear part of the glyph matrix, `xs * a + ys * c` and `xs * b + ys * d`, with its cache (`GlyphOutlineArrays.linear_columns`, deleted); `scripts/check_glyph_outline_edges.py` compares it with that numpy over every outline the corpus draws, under random matrices and on edge cases | six array operations per drawn glyph become one call; -5% on ISO 32000-2 text-page render. The four bounds are one pass per column since, not four scans whose runtime min-or-max select kept the compiler from vectorizing: 3.1 to 2.1 us on a 58-point glyph, -7% on lyft text-page render. Placing the points itself saved the cache's key and lookup on every glyph and four numpy operations on each new glyph and matrix: part of -7% on pr-138 and -11% on layout-parser render |
| `glyph_coverage_plane` | the device-edge preparation in `core_pdf.impl.render.raster_fills.fill_path` (deleted) | 8.3us of numpy prep per call removed, against 3.3us of actual coverage; -10.6% / -7.5% on text-page render |
| `fill_glyph_coverage` | the uint8 quantization of that plane, its blend and both group-plane records in `fill_path` (deleted) | four kernel round trips and two numpy passes per glyph become one pass; text-page render -6% (ISO 32000-2) / -8% (lyft, glyphs in knockout groups) |
| `sample_opaque_pixels` | the tiled advanced-indexing gather of `core_pdf.impl.render.raster_images.blit_opaque_sampled_tiles` (deleted) | one byte copy per pixel instead of a scratch tile and a copy; PyMuPDF test_5001 render 0.80 to 0.65 s |
| `interleave_soft_mask` | the gather and two strided copies of `core_pdf.impl.graphics.images.apply_soft_mask` (deleted) | 10x on a 12-megapixel image with a half-size mask (128 to 13 ms) |
| `supersampled_coverage_plane` | the 4x4 supersampling deltas loop of `core_pdf.impl.render.raster_fills.fill_path` (deleted), which is what even-odd fills took | 15,426 corpus fills in 0.2 s against about 4.7 s; -31% on test_3806 rasterize (5.55 to 3.85 s), the slowest page in the corpus |
| `flatten_path_commands` | `flatten_path`, `CapturedPath.derived_lines` and the CTM transform in the `core_pdf.impl.capture_*` modules, and `line_coordinate_columns` in `core_pdf.impl.extract.grids` (all deleted) | one pass instead of four walks and a `CapturedLine` per segment (733,122 on one page); -39% / -34% on the two stroke-heavy extraction pages, nothing elsewhere. It writes the lines into the page's one line table rather than an array per path, which `StrokeLineRows` then copied into a chunk of its own (deleted): -11% on circuit-schematic extraction |
| `ContentScanner` | the regular-expression fast path in `core_pdf.impl.capture.recovery.iter_content_operations` (deleted) | 1.1x to 2.1x on the tokenizer, by document; -16% on a vector-heavy page render, nothing on text pages. It also builds each operation's name and operand tuple, which the Python loop did (deleted): -2% on circuit-schematic extraction With a capture state it also applies m, l, c, v, y, re and h itself -- numbers held as doubles, no operand objects or handler calls -- where the Python handlers in spec remain for every other interpreter and for operands it declines: test_3806 extraction 0.96 to 0.50 s. Given a `NativeOperators` it applies G, g, RG, rg, K, k, w, d, J, j, M, Td, TD, Tm, T*, TL, q, Q and cm the same way, when `core_pdf.impl.capture.recording.native_state_operators` finds the spec handlers and helpers unoverridden; the handlers keep what it declines -- an operand count other than the handler's own, a non-number operand, a real J or j, a dash array with a non-number or an out-of-range integer, colour in a d1 glyph, a Q below the stack floor, a cm or text move on a matrix holding a non-float -- and `scripts/check_native_state_operators.py` compares the two over corpus pages, edge cases and random operands, state at every handler call included: extraction of issue-301 198 to 178 ms (-10%), test_2885 110 to 95 ms (-14%), fhhd0346 -3.5%, lyft_2021 -3% |
| `composite_elementary_normal` | the opaque-normal branch of `core_pdf.impl.render.raster_support.composite_nonisolated_group` (deleted) | nine numpy passes over an 8-to-32-pixel plane removed; -4.2 to -4.8% on text-page render |
| `composite_elementary_knockout` | `core_pdf.impl.render.raster_groups.composite_group`'s element copy, its two kernel calls and the numpy shape update for an opaque normal elementary group in a knockout parent (deleted for that case) | one pass instead of three kernels and three array operations per glyph in a text knockout group; -8% on lyft text-page render |
| `fill_glyph_knockout` | the backdrop copy, the two zeroed float32 planes and the `fill_glyph_coverage` + `composite_elementary_knockout` pair in `core_pdf.impl.render.raster_coverage.knockout_glyph_fill` (deleted); both kernels stay, and the composition of them is the reference it is tested against | three scratch arrays and two passes per glyph of a text knockout group become one pass; -4% on lyft text-page render |
| `shading_values`, `shading_blend`, `shading_t` | `core_pdf.impl.render.raster_shading.paint_shading`'s per-pixel loop and `core_pdf.impl.render_patterns.axial_shading_t`/`radial_shading_t` (all deleted): the parameter, the extend clamps, and `blend_px`'s blending and plane records for all sixteen blend modes (`_pixel_blend.blend_mode_pixel`, which refuses a code it does not know rather than burn), including where the loop failed part way; the colour of each distinct value stays in Python. | -30% on PyMuPDF test_4466 render (0.82 to 0.58 s); every corpus shading paints the same |
| `composite_normal_group` | `core_pdf.impl.render.blend.composite_normal_group_numpy` (deleted), all four of its routes | 9.3x on 256 corpus groups (9.56 to 1.03 ns/px); test_3450's 2,556 isolated groups |
| `composite_masked_normal` | the isolated normal branch of `core_pdf.impl.render.raster_support.composite_masked_group` (deleted) | 16.6x on the kernel over 400 corpus planes (39.4 to 2.4 ns/px); every soft-masked group on test_3450 |
| `luminosity_channel` | nothing deleted: it came with Luminosity soft masks, which core skipped before. It turns the raster a mask group composites into (sRGB, a gray level, or a CMYK group's two passes) into each pixel's luminosity as a byte, operation for operation as `core_pdf.impl.spec.s_11_transparency.soft_masks.device_luminosity` computes it, and the bytes that occur, which the transfer function is evaluated at; `scripts/check_soft_masks.py` compares its bytes with the specification module's | 5.2x over the equivalent numpy on a 1080x1527 raster (18.6 to 3.6 ms, 11.3 to 2.2 ns/px) |
| `composite_nonisolated_blend` | the general branch of `core_pdf.impl.render.raster_support.composite_nonisolated_group` (deleted): the effective-alpha quantization, the boolean gathers into float64, the clip and the `blend_visible_pixels` scatter, for all sixteen blend modes: each pixel's three components are removed and clipped first, then blended together, so the non-separable modes see the whole colour. Its backdrop removal is `backdrop_removed`, PDF 2.0's formula in float64 | 14.3x over the 114 non-isolated groups a census of the fixture corpus reaches (79.3 to 5.6 ns/px); PyMuPDF test_4479 render 46.6 to 19.0 ms (-59%, one 428x951 Darken group), test_2885 251 to 227 ms (-10%) |
| `object_headers_match` | the anchored `OBJECT_HEADER_RE` match and its two `int()` comparisons in `core_pdf.impl.document.xref_recovery.xref_entry_matches_header` (deleted), run per in-use xref entry at open | one pass over every entry instead of a match object and two conversions each (471,099 over the corpus); corpus open 2.80 to 2.73 s. An object number too large for 63 bits is settled by core by digits |
| `xref_table_entries`, `xref_stream_entries` | the numpy columns of `core_pdf.impl.spec.s_07_syntax.xref.canonical_table_entries` and `core_pdf.impl.recovery.xref.xref_stream_entries`, and the `XREF_ROWS` match before the first (all deleted). Rows not in the standard's form, fields of over 8 bytes and object numbers over 2^46 stay with the Python loops, which `scripts/check_xref_entries.py` compares them with | with the next row, opening the WARN report (9,855 table and 9,854 stream entries) 8.4 to 4.6 ms in core and 12.2 to 5.8 in pypdf |
| `pypdf_table_entries`, `pypdf_stream_entries` | the row loops of `core_pdf_compat.pypdf._reader_scan.XrefScan` for regular tables and streams (deleted); other rows are still read one at a time there | the passes themselves 2.04 to 0.27 ms and 1.30 to 0.37 on the WARN report |
| `decrypt_type1` | nothing deleted: mirrors `core_pdf.impl.adobe_fonts.type1.program.decrypt_type1`, which that pure-Python package keeps; core's `Type1FontProgram` decrypts its eexec section and every charstring with this | 1.36 s of a 400-document extraction sample over 41,241 calls, at about 100 ns a byte in Python; first-page extract of f1040nr 0.17 to 0.13 s, layout-parser-paper 0.11 to 0.09 s |
| `pdfminer_chars` | nothing deleted: mirrors the plain horizontal path of `core_pdf_compat.pdfminer._projection.project_page`, which makes what it leaves | 99.4% of corpus chars compiled; pdfminer text and pages -9 to -23% (pr-138 172 to 152 ms), unstructured -3% |
| `RunAccumulator` | `RunAccumulator`, `PendingRun`, `gap_separator` and `can_merge_cross_font_word` of `core_pdf.impl.capture.text_runs` (deleted); every capture state collects its runs with it, and a string shown inline is merged with its values before a `TextRun` is made, which only a string starting a run needs | core extraction of the WARN report 175 to 157 ms (-10%), layout-parser-paper -5%, NICS -4% |
| `show_text_array`, `show_string`, `show_decoded`, `show_text` | the text showing of `core_pdf.impl.spec.s_07_content.interpreter.ContentInterpreter` (`append_tj_array`, `append_text` and `append_decoded_text` now call these), `core_pdf.impl.capture.text_painting.show_text`, the horizontal advance of `FontDecoder.text_advance_vector` (`text_advance`), `text_adjustment_vector` and `core_pdf.impl.capture.text_runs` (all deleted). A capture state hands over what it captures with as `text_capture_context`; one with the stock show_text, text_boundary, current_text_layout and update_pending_run, its own sink, has each string shown inline and merged into the pending run before any TextRun is made, and any other state has its sink's methods called. Type 3 glyph procedures, vertical advances and glyphs whose text splits stay with the Python that owns them (`render_type3_glyphs`, `vertical_glyph_metric`, `capture_glyphs`) | core extraction of the WARN report (a cell's characters kerned pair by pair) 222 to 174 ms (-22%) for TJ arrays; Tj strings: federal-register and NICS -3% |
| `plumber_char_dicts` | the char loop of `core_pdf_compat.pdfplumber`'s `char_objects` (deleted): every page's chars, vertical text included, numbers read as Python's float arithmetic reads them | 346 of 356 corpus pages (the rest fail before any chars); pdfplumber chars of federal-register 423 to 365 ms (-14%), the pr-138 checks -5 to -7% |
| `ligature_overrides` | the glyph loop of `core_pdf_compat.pdfminer._fonts.pdfminer_ligature_overrides` (deleted), which pdfminer, pdfplumber and unstructured run on every page: a glyph's plan is found by its decoder and code bytes without building a key, its fields are read from their slots, and a glyph `/ToUnicode` maps alone gets its override here; a glyph that may start a cluster or a ligature goes back to `_ligature_override` | the pass itself -42 to -85% (federal-register 5.7 to 1.0 ms over five pages, pr-138 3.3 to 1.4 ms); pdfplumber chars of federal-register -5%, pdfminer text of pr-138 -3%. The same overrides as the Python loop on 3,555,409 glyphs of the upstream test PDFs |
| `PypdfGlyphs`, `PypdfTextWalker` | nothing deleted: mirrors `core_pdf_compat.pypdf._text.LegacyTextExtractor`'s loop over a page's operators, which a call with a visitor still runs and `scripts/check_pypdf_text_kernel.py` compares it with | pypdf text of the WARN report 144 to 28 ms, federal-register 22 to 6.5, layout-parser 43 to 16 |
| `place_glyphs`, `run_matrices`, `run_origins`, `run_visibility` | the per-glyph loops of a horizontal `TJ` array in `core_pdf_compat.pdfminer._capture` (`append_glyphs`, `show_run`) and `core_pdf.impl.capture.text_painting.show_glyph_run` (deleted), which pdfminer, pdfplumber and unstructured run for every string shown | pdfminer's text of a 15-page file 8% faster, pdfplumber's chars of it 6% |
| `direct_run_fits`, and `run_char_dicts` inside `plumber_char_dicts` | `core_pdf_compat.pdfplumber`'s chars of a run of glyphs written from the run as placed (its decoded glyphs, texts and origins, with its mark's fields), with no `GlyphObservation` made for each glyph; `direct_run_fits` says whether a run can be kept so. A capture for anything but the chars observes every glyph as before, as does a glyph shown alone | pdfplumber's chars of a 15-page file 38% faster, its words and text of a 16-page one 22%; 99.8% of the corpus's glyphs are in runs kept as placed |
| `ObjectWriter` | nothing deleted: mirrors `serialize_object` of `core_pdf.impl.spec.s_07_syntax.serialize`, which writes what it hands back | -8 to -21% on the pypdf reads, clones, appends and incremental writes and core rewrites of the benchmarks (pypdf reads of issue-598 236 to 197 ms, core rewrite of issue-914-xmp 16.6 to 13.1 ms) |
| `ObjectScanner` | nothing deleted: mirrors `parse_dictionary`, `parse_array` and `parse_indirect_object` of `core_pdf.impl.recovery.lexer.PdfLexer`, which falls back to them, and in strict mode those of the spec's `PdfLexer`, for `StrictPdfLexer` | 5.5x on parsing the indirect objects of the benchmark corpus (201 to 37 ms), 99% of calls taking the compiled path; -30 to -46% on document open, -3 to -55% on first-page extraction. Whole indirect objects (40,762 of 40,775 corpus objects): core rewrite of issue-598 141 to 80 ms, pypdf reads 246 to 193 ms and clone 286 to 234 ms of it, pdfminer text of DA-1p 84 to 65 ms |
| `AreaGapQueue` | `_PairQueue` of `core_pdf_compat.pdfminer._layout` (deleted), which took boxes with non-float coordinates: the kernel takes ints as doubles, and every distance it compares is exact for coordinates up to 2^24, so the order is the same | layout analysis of 256 test pages 1.46 to 0.73 s (2.18 s before the distances were inlined) |
| `CharGapRules` | the rules of `core_pdf.impl.layout.reconstruction.GlyphLineBuilder.atom_separator` for two atoms of one character each, neither whitespace, on a line that is not formula-like (`atom_separator` stays, for every other pair and for what the kernel declines: a number neither a float nor an int a double holds exactly, a box not a tuple of four); `scripts/check_char_gaps.py` compares the two on random, edge-case and corpus pairs | with the build loop that calls it, line reconstruction of the upstream corpus's first pages 1.20 to 0.70 s, about 10% of corpus extraction; layout-parser-paper 5-page extract 103 to 90 ms, multi-column 158 to 138 ms |
| `fill_edge_rows` | the edge-index lists and ten numpy calls of `core_pdf.impl.capture.records.CapturedPath.fill_edge_array` (deleted) | 9.9x over 22,830 corpus render calls (447 to 45 ms, median 31 points); rasterize of test_3362 352 to 218 ms, test_3806 1530 to 1316 ms |
| `glyph_bitmap_rows` | the per-row numpy scanline loop of `core_pdf.impl.fonts.raster_kernel.rasterize_contours`, which keeps it only for the inputs the kernel declines (a non-finite coordinate, a width past 62) | 42x over corpus glyph bitmaps; cold first-page extract of the NASA JBIG2 scan 538 to 412 ms |
| `blend_visible_rgba` | the gather, float64 blend and scatter of `core_pdf.impl.render.blend.blend_visible_pixels` (deleted), for all sixteen blend modes; color dodge and burn left numpy for it with the same bytes | 10.9x over 2,287 corpus render calls (561 to 52 ms); rasterize of test_3806, 408 multiply image blits, 1324 to 1062 ms |
| `scan_to_unicode_cmap` | nothing deleted: mirrors `core_pdf.impl.fonts.cmap.parse_to_unicode_program` and the `core_pdf.impl.adobe_fonts` tokenizer under it, which parse whatever it declines | 6.8x on the 1,978 distinct ToUnicode streams of the fixture corpus (570 to 84 ms), 99% of them taking the compiled path; first-page extract of the NASA JBIG2 scan 463 to 310 ms (29 distinct 52 KB CMaps), lyft_2021 -5.5% |
| `composite_knockout_element`, `composite_knockout_group` | `core_pdf.impl.spec.s_11_transparency.groups` and `core_pdf.impl.render.target` (both deleted) | 7.06x on the fused wrapper |
| `decode_arithmetic_generic_template0` | `core_pdf.impl.jbig2.codec` (deleted, with `JBIG2MQDecoder` and the `MQ_*` tables) | 69x over the 18 generic regions the JBIG2 fixtures decode (168 to 2.4 ns/px); render of no_bad_redactions.4.1 1424 to 77 ms, the two SCORE-Bench JBIG2 scans -31% and -40% |
| `merge_collinear_rows` | the sequential merge loop over `tolist()` rows in `core_pdf.impl.extract.grids.merge_collinear_segments` (deleted); the same comparisons, `min`/`max` and averaging in double precision, pinned to that loop by a randomized test | table detection on issue-301 (18,560 ruled segments) 11.2 to 4.8 ms per first-page extract |
| `type1_glyph_contours` | nothing deleted: `Type1FontProgram.glyph_contours`' recording, flattening and transform, which the bounds fallback's interpreter keeps for what it declines | 13,954 of 14,263 corpus Type 1 glyphs with bit-identical contours; first-page render of layout-parser-paper, whose glyph outlines were 46% of it, 57 to 34 ms (-41%) |
| `type1_glyph_bounds` | nothing deleted: mirrors fontTools' `T1CharString.draw` into a `BoundsPen`, which `core_pdf.impl.fonts.program_type1.Type1FontProgram.glyph_bbox_for_gid` keeps, in core's own interpreter, for what it declines | about 500 us per glyph in Python, 99% of 10,222 corpus Type 1 glyphs taking the compiled path with bit-identical bounds; 3-page extract of layout-parser-paper 72 to 44 ms, Type1-Font-Format 92 to 64 ms, 2201.00069 143 to 119 ms |
| `glyph_feature_cells` | the numpy cell measurement of `core_pdf.impl.fonts.cff_repair.feature_from_contours` (deleted), which keeps `feature_from_points` for the non-finite inputs the kernel declines | 57 to 18 us per glyph feature over the NASA CMap sample's CFF repair glyphs (about 200 points each), where some twenty array operations ran on arrays too small to amortize them |
| `outline_coordinate_arrays` | the list build and two `numpy.asarray` calls of `core_pdf.impl.fonts.glyph_geometry.outline_arrays` (deleted) | 16.8 to 3.0 us per glyph outline over 919 corpus render outlines (median 202 points) |

`area_coverage_plane`, `glyph_coverage_plane`, `fill_glyph_coverage`,
`fill_glyph_knockout` and `signed_area_coverage` share one row engine: the dense sums of
signed areas for a small window and row-by-row sums for a large one, each cell's sum added in
the same order, and an exact measure, from the outline's pieces alone, for the rows whose
windings meet inside a pixel (+1 against -1, or beyond 1), where those sums cancel or count
twice. Rows the search for those runs out of work before (unknown, so taken as mixed), and
mixed rows with more than 256 active edges, are supersampled 4x4 by winding instead, at a
cost bounded by their edges: a trade of their antialiasing, no finer than main's 4x4 route
gave such fills, for time, which an exact measure of such a row would spend on crossings
among every pair of its edges. Unmixed rows are summed however many edges they have.
`scripts/check_large_fills.py` checks `area_coverage_plane` against a Python reference
of the engine, supersampled rows included, for equality (the reference has no budget, so it
takes the rows the kernel left unchecked from the kernel) and against an independent span
measure. Core reaches the engine
through the fused entry points only.

Together the two render kernels took full `render().rasterize()` down by
21-32% across the corpus, with byte-identical pixels when they came in:

| page | before | after |
| ---- | ------ | ----- |
| i1040nr | 907 ms | ~615 ms |
| lyft_2021 | 635 ms | ~443 ms |
| billionaires | 505 ms | ~388 ms |
| issue-301 | 1007 ms | ~794 ms |

## Wheels

`core-pdf` depends on this distribution, so it cannot be installed from source
without a compiler. `[tool.cibuildwheel]` in `pyproject.toml` configures wheel
builds for CPython 3.15, and `.github/workflows/wheels.yml` builds them on
`v*` tags and pull requests.

Float behaviour is exactly what a different compiler on a different platform
changes, so `setup.py` picks the contraction flag per compiler -- passing the
GCC/Clang spelling to MSVC would be worse than passing nothing, because MSVC
warns and carries on, and the build would succeed with the wrong semantics.

## Building

Needs a C compiler. From the workspace root:

```sh
uv sync --all-packages --all-groups
```

The build takes any Cython from 3.1 on. Cython 3.2 and later crash compiling a tuple
unpacking of a slice whose start is not a constant, such as `a, b = values[i:]` or
`x, y = coords[i : i + 2]` ([cython/cython#8122](https://github.com/cython/cython/issues/8122),
open as of 3.3.1). Bind the slice first (`pair = values[i:]`, then `a, b = pair`), or index
the items one by one.
