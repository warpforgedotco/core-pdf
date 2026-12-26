# Public API and compatibility facades

`core_pdf` exports the public API: `PdfDocument`, `PdfPage`, the structured output
records, runtime controls, and errors. Every recognized PDF version goes through the
same document API.

```python
from core_pdf import PdfDocument

with PdfDocument.open("document.pdf") as document:
    print(document.structured_document.text)
```

`PdfDocument.extract()` returns a structured `Document`; `PdfPage.extract()` returns a
structured `Page`. `structured_document` and `structured_view` are property forms of
the same calls.

A document without pages extracts to a `Document` with none, and `extract_images()` gives
nothing; a selection that names a page it lacks raises `IndexError`, and one that names no
page raises `ValueError`. Once a document is closed, `pages`, `page_count()` and the
extraction calls raise `PdfDocumentClosedError`.

## Page coordinates and physical size

`PdfPage`'s boxes, a page program's records and raster crop arguments use the PDF's
default user space. `PdfPage.width` and `height` are those raw units;
`user_unit` (default 1, read from the page) scales them: one raw unit is
`user_unit / 72` inches. `width_points` and `height_points` give the unrotated physical
size in points. Structured `Page` records carry the same three values, and JSON output
includes the scale so exported geometry stays interpretable.

What `extract()` returns is in page space: the same units and directions, with the origin
at the lower-left corner of the page's MediaBox, so every box of a `Page` (blocks, lines,
tables, figures, links, annotations, form fields, and its `cropbox`) lies between (0, 0)
and (`width`, `height`) wherever the MediaBox is. The two spaces are the same for a page
whose MediaBox starts at (0, 0), which is nearly every page. For one that does not, add
`page.media_box[0]` and `page.media_box[1]` to an extracted box before passing it as a
raster crop. Such a page's text used to be lost: it was laid out against a page at the
origin.

Text is read in the direction it runs, not in the direction `Rotate` turns the page: when
most of a page's text is set sideways or upside down, its lines are ordered along that
direction, and a line set at 90, 180 or 270 degrees is read as the same line upright
would be, with the same word spacing. A page reads the same whether its content is
turned by a matrix, by `Rotate`, or by both.

```python
with PdfDocument("document.pdf") as document:
    page = document.pages[0]
    print(page.width, page.height, page.user_unit)  # raw units and scale
    print(page.width_points, page.height_points)  # physical points
    raster = page.render().rasterize(scale=2)  # 144 pixels per physical inch
```

Rendering works in physical points: `user_unit` is applied once, including crops and
annotations, before page rotation. Raster-size limits are unchanged. Compatibility
facades follow their reference library's conventions: pypdf exposes raw boxes and
`user_unit`, pdfplumber keeps its reference's raw geometry and raster sizing, and x-ray
uses MuPDF-style physical coordinates.

## Page programs and capture options

`PdfPage.get_page_program(options=CaptureOptions(...))` returns the captured page
program that extraction and rendering both consume. `CaptureOptions` selects what the
capture records beyond the text: `ink_bounds` (glyph ink boxes), `text_runs` (layout
runs and clusters), and `render_details` (glyph transforms and bitmap requests). All
three default to on. A program captured with `render_details=False` describes the text
correctly but cannot be drawn, and rendering it raises `ValueError` rather than
producing a page without glyphs.

Optional content (layers) that the document's default configuration turns off is left
out of the program, and so of extraction and rendering: marked content tagged `OC`, and
form XObjects, images and annotations with an `OC` entry, each by the group or membership
dictionary it refers to. `PdfDocument.oc_hidden_layers()` gives the groups that are off, as
`(object number, generation)` pairs, and `get_page_program(hidden_layers=...)` captures
with another set. `CaptureOptions(optional_content=False)` reads every layer instead, as
the pypdf, pdfminer and pdfplumber facades do.

## Extraction adapters

`DocumentAdapter` describes one method, `apply(document: Document) -> Document`.
Adapters run in the given order after extraction and transform the structured result.
Any object with that method works; inheriting from the protocol is optional.

```python
from dataclasses import replace

from core_pdf import Document, PdfDocument


class AddTag:
    def apply(self, document: Document) -> Document:
        return replace(document, metadata={**document.metadata, "tag": "review"})


with PdfDocument.open("document.pdf") as document:
    result = document.extract(adapters=(AddTag(),))
```

## OCR extraction

`core_pdf.PdfDocument` and the `core-pdf-compat` facades extract PDF-native text only,
including existing hidden text layers. Image-only or flattened vector text needs the
separate `core-pdf-ocr` package. Installing it does not change core's behavior.

```python
from core_pdf_ocr import PdfDocument

with PdfDocument("scanned.pdf") as document:
    print(document.extract(pages=[1, 2]).to_markdown())
```

`core_pdf_ocr.PdfDocument` and `PdfPage` subclass the core classes, keep their
constructor, selection, adapter, rendering, and close/cancel behavior, and return the
same structured types. Shared records and errors stay exported from `core_pdf`. The
companion pins its exact core release; its internal stage modules are not an extension
API. The `core-pdf-ocr` command accepts the same options as `core-pdf`.

## Structured JSON

`Document.to_json_dict()` and `to_json()` emit schema 5.0: a normalized graph where
`pages` reference ordered `nodes`, each node references one block, table, or figure
payload, and blocks reference canonical lines. IDs have the form
`p{page_number}:{kind}:{zero_based_index}`. There is no encoder for the older schema 4.

Metadata must already consist of JSON scalars, mappings, lists, or tuples. Anything
else raises a `TypeError` naming the offending path rather than being stringified.

A few records carry what the PDF says about the content beside the content itself. A
`TextSpan` showing an abbreviation has the `expansion` its `Span` marked content or
structure element gives as `/E` (ISO 32000-2 14.9.5); JSON spans include `expansion` only
when there is one, and HTML and Markdown wrap such a span in `<abbr title="...">`.
`StructureElement.expansion` reads the same entry. A text or choice `FormField` has the
`alignment` (`left`, `center` or `right`) its `/Q` gives, inherited from parent fields and
the AcroForm dictionary (12.7.4.3), and `None` for other fields. An `Annotation` records
the annotation it replies to (`in_reply_to`, `/IRT`) and how (`reply_type`, `R` or `Group`
from `/RT`), a markup annotation's `popup`, and a pop-up's `popup_parent` (12.5.6.2,
12.5.6.14): indexes in `Page.annotations`, which JSON gives as annotation ids.

## Diagnostics

A file with a malformed object, a stream that cannot be decoded, or content past one of
core's limits is still read: the object is declined and the rest kept. `PdfDocument.diagnostics`
lists what was declined, so that a page that is empty can be told from a page that could
not be read. It is a tuple of `Diagnostic`, in the order each was first met, and it grows as
pages are read, since a page's damage is met when the page is captured, extracted or drawn.

Each `Diagnostic` has a `kind`, a `context` naming what was being read (`content-stream`,
`image`, `xref`, `object`, an operator's operands, ...), a `message`, the `page` it was met
on (from 1, `None` outside a page), and a `count` of how many times it was met. A font's
contexts are `font-program` (its program or one of the program's tables), `font-cmap` (the
program's character map), `glyph` (one glyph's outline), `tounicode`, `encoding` and `cmap`
(a CMap that is either). `page-box` is a page's MediaBox or CropBox, `text` is text
placed where no layout can use it, and `shading` is a shading with a colour that could not
be found, which is painted up to that colour, or one whose function, colour space or mesh could
not be read, which is not painted. `encryption` is AES data that is not an initialization
vector and whole padded blocks: a stream gives what decrypts of it (its whole blocks, with
padding that is not valid left on, or nothing), as does a string of whole blocks, and a string
too short or too uneven to be ciphertext is read as it is written. AES-GCM data that fails its
tag is not read: the error is raised. `pdf-mac` is an AES-256 file whose `/P` has a zero bit
13, which ISO/TS 32004 reads as calling for a PDF MAC, and that has none: it is opened, since
nothing in it says whether it was written so or its MAC was taken off. `stream` is stream data
that breaks a rule of its filter and is read as other readers read it: LZW data with no clear
code at its start or when its table is full, predictor data with bytes after its last whole
row, ASCII85 data that ends in half an end marker. `function` is a function with a `Range` of
too few pairs for its outputs, which is not used, or an exponential function whose `Domain` has
inputs its exponent gives no value (a negative one under an `N` that is no integer, zero under
a negative `N`), whose outputs are zero. A CCITT image whose two-dimensional rows start on byte
boundaries (`EncodedByteAlign` with a `K` other than 0) is not decoded row by row: it has an
`unreadable` diagnostic of `image`, and its rows after the first may be wrong. `object-stream`
is an object stream that could not be decoded, whose objects are left out: a page among them is
not in the document, and a font among them leaves its text read without it. `tiling-pattern` is
a tiling pattern with more cells than core paints. An `image` whose data, or whose mask's data,
ends before its last sample is drawn with the missing samples as zeros, and recorded as
`malformed`; so is a `color-space` that is Indexed with a lookup shorter than its hival says,
or a hival over 255, whose missing entries are zeros. The kinds:

- `malformed`: the file breaks a rule of its format and was read as other readers read it,
  which may lose nothing (a colour set with `sc` in a space that calls for `scn`) or may
  lose the object (an outline item with no valid destination, a rebuilt cross-reference
  table).
- `unreadable`: a stream, image or font program could not be decoded, because it is damaged
  or uses something core does not implement, and was left out.
- `limit`: something is past a limit of this reader and was left out or simplified: forms
  nested more than 100 deep, content repeated past the page's work limit, the operands of
  an operator before its last 33, an image or stream that decodes to more than core
  takes, a dash pattern too fine to draw, a glyph of more parts or operators than
  a glyph has, ToUnicode ranges wider than core expands, a page's box or a run of text that
  reaches farther than 10^9 units from the origin.

A file that keeps to the format and to the limits has no diagnostics. At most 1,024
distinct diagnostics are kept for a document; a last `limit` entry counts the rest. A font
program or a ToUnicode CMap parsed for one document is kept for the next with the same
bytes, which is told what the first was. Not every place that reads around damage reports
yet: a Type 1 glyph whose charstring stops short draws what it had and says nothing.

### Numbers too large to be numbers

A PDF real has no exponent, but nothing stops a file writing one of 400 digits, and
arithmetic on large numbers makes larger ones. Core never reads or keeps an infinite number
or one that is not a number, so what it extracts is always valid JSON and a page with one
bad number keeps the rest of its text:

- A real past the largest a file may hold (the largest single-precision value, about
  3.4 × 10^38) is read as that value, as MuPDF reads it.
- A `cm`, or a form's `Matrix`, whose product with the current matrix has an element past
  that largest real is left out (`malformed`, `matrix`), so a coordinate times the
  current matrix is always a number; and so is a line cap or join style there is not
  (`line-cap`, `line-join`).
- Text whose size, spacing or matrix puts it farther than 10^9 units from the origin is
  kept, moved to that distance (`limit`, `text`). Text that is merely off the page is not
  on the page, as before.
- A page's MediaBox or CropBox with an edge past 10^9 units is cut there (`limit`,
  `page-box`). A page with no MediaBox, or one of no width or height, is read as US Letter
  (`malformed`, `page-box`), as MuPDF, pdf.js and pdfminer.six read it; `PdfPage.media_box`
  is never `None`. A `UserUnit` past 10^6 is read as 1.

## Limits

The sizes that matter to a reader are numbers a file states, and a small file can state
large ones. `PdfDocument.open(source, limits=Limits(...))` sets the limits a document is
read under; without it the defaults apply, which take any file core can hold in memory.

- `max_decoded_bytes` (default 2 GiB): what one filter may decode a stream to. Past it a
  page's own content raises `FilterLimitError`, and an image, form or font program is left
  out and recorded.
- `max_image_samples` (default 2^31): the samples an image may decode to, read from a JPEG,
  JPEG 2000, CCITT or JBIG2 image's header before it is decoded. Past it the image is left
  out and recorded.
- `max_content_work` (default 2^28): what the forms, Type 3 glyphs and pattern cells a page
  invokes may cost together, in bytes run plus 1,024 for each entry. Past it the streams not
  yet entered are not run, and that is recorded.

- `max_raster_pixels` (default 2^30): the pixels a page may be drawn to when `rasterize` is
  given no `max_pixels`. A page's size is four numbers of its MediaBox, and the raster is
  allocated before anything is drawn. Past it `rasterize` raises `PdfRasterTooLargeError`.

A service reading files it does not trust lowers them; a caller with very large scans or
maps raises them. A document's streams are decoded under its limits wherever their data is
asked for, and its pages are captured, drawn and extracted under them. The limits on a
glyph's outline and on a font's character map follow from the font formats and are fixed.

## Associated and embedded files

`Document.associated_files` lists the files that `AF` arrays (ISO 32000-2 14.13, PDF 2.0,
and PDF/A-3 in PDF 1.7 files) attach to the catalog, to the extracted pages, and to the
annotations, structure elements, XObjects, and marked-content property lists on those pages.
Hybrid invoices such as ZUGFeRD and Factur-X carry their XML this way. Each `AssociatedFile`
names its `owner` (`document`, `page`, `annotation`, `structure-element`, `xobject`, or
`marked-content`) and where it is: `page_number`, the annotation's index in
`Page.annotations`, the structure element's type, `/ID`, and object reference, or the
resource name. Its `file` is an `EmbeddedFile` with the `F` and `UF` names, `name` (the first
of them set), `description`, `relationship` (`AFRelationship`, `Unspecified` when absent),
`mime_type`, and the `Params` entries `size`, `creation_date`, `modification_date` (PDF date
strings), and `checksum` (hex). Structure elements are found through the selected pages'
marked content, so an element with no content on those pages is not listed. Structure
elements are read only where they may hold `AF`: from PDF 2.0, in files claiming PDF/A-3 or
PDF/A-4, or once an `AF` has turned up elsewhere in the document; other tagged files skip
the walk up their structure trees.

No record holds file bytes. `PdfDocument.embedded_file_data(file)` reads them, decrypted and
decoded through the stream's filters. `PdfDocument.associated_files(pages=...)` returns the
same records without extracting text; `embedded_files` lists the catalog's `EmbeddedFiles`
name tree, with each key in `tree_key`; and `file_attachments(pages=...)` returns the files
of `FileAttachment` annotations as `PageScoped` records.

```python
with PdfDocument.open("invoice.pdf") as document:
    for associated in document.associated_files():
        if associated.relationship in {"Data", "Alternative"}:
            xml = document.embedded_file_data(associated.file)
```

JSON output carries a top-level `associated_files` list only when the document has
associated files, so other documents serialize as before:

```json
"associated_files": [
  {
    "id": "af:0", "owner": "document", "page_id": null, "annotation_id": null,
    "structure_type": null, "structure_id": null, "structure_ref": null,
    "resource_name": null, "relationship": "Data", "name": "factur-x.xml",
    "file_name": "factur-x.xml", "unicode_file_name": "factur-x.xml",
    "description": "Factur-X invoice", "mime_type": "text/xml", "size": 1566,
    "creation_date": "D:20240102030405+01'00'", "modification_date": "D:20240203040506Z",
    "checksum": "56e9d732896717cab89ac9800a125675", "embedded": true, "stream_ref": "1 0 R"
  },
  {
    "id": "af:6", "owner": "structure-element", "page_id": "p1", "annotation_id": null,
    "structure_type": "Formula", "structure_id": "formula-1", "structure_ref": "26 0 R",
    "resource_name": null, "relationship": "Source", "name": "formula.tex", "...": "..."
  }
]
```

## Compatibility facades

`core_pdf_compat` holds local projections of common third-party PDF interfaces:
`pdfminer`, `pdfplumber`, `pypdf`, `unstructured`, `llamaindex`, and x-ray.
Each facade imports independently; the package root resolves its convenience exports
lazily. They follow the semantics of the library each stands for: the same results, errors
and warnings for the same calls. The facades ship in the separately installable `core-pdf-compat`
package, which pins the exact core release because they use internal core stages; core
never imports or discovers them.

```python
import asyncio

from core_pdf_compat import inspect_xray
from core_pdf_compat.pdfminer import extract_text
from core_pdf_compat.pdfplumber import open as open_pdf

print(extract_text("document.pdf"))
with open_pdf("document.pdf") as pdf:
    print(pdf.pages[0].extract_words())
findings = asyncio.run(inspect_xray("document.pdf"))  # async, as x-ray 0.4.0 is
```

### pdfplumber geometry and image display

`merge_edges` snaps parallel edges and joins collinear intervals using independent
`snap_x_tolerance`, `snap_y_tolerance`, `join_x_tolerance`, and `join_y_tolerance`
arguments (each defaults to 3). It accepts iterables, leaves input dictionaries unchanged,
and rejects unknown options. Table discovery and debugging share this normalization;
`edge_min_length_prefilter` applies before merging and `edge_min_length` afterward.

`PageImage.show()` displays the current annotated page through Pillow's platform viewer.
It uses the same PNG pixels as `save()` and `_repr_png_()`; viewer exceptions propagate.
Pillow ships in the optional `pdfplumber` extra and is imported only when display is
requested; without it `show()` raises `ImportError` naming `core-pdf-compat[pdfplumber]`. Rendering,
drawing, `save()`, and `_repr_png_()` do not require Pillow.

PDFMiner's stale-reference and malformed-xref recovery remains facade policy, including
its distinct page selection and lazy iterator/resource lifetime.

### Where a facade does not write what its library writes

A facade's call takes its library's parameters in its library's order, and gives the
library's result or raises its error. The exceptions are these, which change nothing or
write another form rather than a wrong one under the library's name:

- `pdfminer.extract_text_to_fp`: the `text` output is pdfminer's, `rotation` included, and
  is written as UTF-8 to a binary stream whatever the `codec`, as pdfminer writes it. The
  `html` and `xml` outputs are short forms of the facade's own (a page's text boxes with
  their bounding boxes), not pdfminer's markup, so `scale`, `layoutmode` and `strip_control`
  change nothing; `hocr` is accepted too; `tag` raises `PDFValueError`.
- `pdfplumber.open`: `strict_metadata` changes nothing, as core-pdf decodes every metadata
  value. A keyword pdfplumber does not have raises `TypeError`, as there.
- `unstructured.partition_pdf`: the parameters of unstructured's models, images, forms and
  chunking are taken and change nothing, `chunking_strategy` among them: the elements are
  not chunked. Every strategy reads the text as `fast` does;
  on a document unstructured would hand to its `hi_res` or OCR models, which the facade has
  none of, a strategy other than `fast` returns no elements.

### Unstructured NLP requirements

The Unstructured facade needs the `unstructured` extra with spaCy, langdetect,
python-iso639 and the pinned `en_core_web_sm` 3.8.0 model; the [README](../README.md) has
the install commands.
Importing `core_pdf_compat.unstructured`, any of its element classes, or the parent
package's `partition_pdf` loads that pipeline once and reuses it. A missing dependency
or model raises an `ImportError` with the original cause. There is no lexical fallback
and no runtime model download. Importing `core_pdf`, `core_pdf_compat`, or another
facade never loads the model.

## Low-level specification library

`core_pdf.impl.spec` ships inside `core-pdf`, with one
module group per PDF chapter (`s_07_syntax`, `s_08_graphics`, `s_09_fonts`, and so on).
It provides strict algorithms, PDF primitives, standard data, and semantic service
protocols, with no document facade or command line. Its supported exports are the names
in each module's `__all__`; other names, such as `INTERNAL_` constants, are private. Parser extension methods are
documented next to their strict implementations. Spec reports malformed input rather
than repairing it, except where a referenced standard prescribes a fallback, and it is
not a complete conformance validator.

Core requires `core-pdf-cythonized>=0.1.9,<0.2.0`, which carries compiled kernels with
no pure-Python fallback, so core needs a wheel for the target platform or a C compiler at
install time. The referenced-standard kernels for the PostScript calculator, JBIG2,
ciphers and PDF MAC, and the Adobe font formats with their CMap data ship inside
`core-pdf` as `core_pdf.impl.postscript`, `core_pdf.impl.jbig2`, `core_pdf.impl.crypto`,
and `core_pdf.impl.adobe_fonts`. The JBIG2 MQ
arithmetic decoder lives in `core-pdf-cythonized`. The PNG and TIFF predictor kernels are
small enough that they live in spec itself, as
`core_pdf.impl.spec.s_07_filters.predictors`. Core's public exceptions keep their names
and share spec's error identities. Reader recovery, font program readers, Unicode guesses,
device color conversion, capture, extraction, and rendering stay in core.

## PDF versions and conformance claims

`PdfDocument.standards` returns an immutable `core_pdf.impl.spec.standards.DocumentStandards`
with the header, catalog, and effective versions, declared extensions, unverified
profile claims, and declaration diagnostics. Its `.context` drives version-sensitive
low-level semantics.

Structure elements keep their original tag in `type`; `role` follows transitive root
and namespace role mappings, with `role_namespace`, `role_resolution` (path and terminal
status, including cycles), and `role_error` describing how it was resolved. These
projections do not certify logical hierarchy or accessibility conformance.

The separate `core_pdf_validate.validate(source, *, profiles, backend=None)` returns a
`ValidationReport` with one result per requested profile ID, or for
`profiles="declared"`. It runs a configured local validator on the original bytes and
does not need core to parse the file. See [standards interfaces and coverage](standards.md)
and the [validation companion](../packages/core-pdf-validate/README.md).
