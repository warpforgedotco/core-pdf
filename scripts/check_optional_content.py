# SPDX-License-Identifier: AGPL-3.0-only

"""Check that optional content is shown or hidden by the group it belongs to.

Content belongs to an optional content group, or to a membership dictionary over groups,
by the object it refers to (ISO 32000-2 8.11): the Properties resource an OC marked-content
sequence names, or the OC entry of a form XObject, an image or an annotation. Neither the
resource's name nor the group's Name says which group it is. Each case is a page of two
groups, A (object 20) and B (object 21), with a red half on the left and a blue half on the
right, and says which halves are painted and what text is extracted:

- a group that the default configuration turns off, however its resource is named, and
  two groups of one Name; a document with no configuration, which turns nothing off; a
  BaseState of OFF; a group that OCProperties does not list, which is not optional content;
- a form XObject, an image and an annotation with an OC entry;
- a membership dictionary with each policy P, with one group, with none and with null
  entries, and with a visibility expression VE;
- sequences inside one another, and one left open at the end of the stream;
- what hidden content leaves behind: the text position, the matrix and the clipping path
  are those of the content shown (8.11.3.1), though it paints nothing and its text is not
  extracted.

The expectations are the specification's. poppler's pdftoppm and pdftotext give all of
them; MuPDF gives them except for the policies AllOn and AnyOff, null entries and VE, which
it does not read as the specification has them.

A capture with CaptureOptions(optional_content=False) reads every layer, as the facades of
libraries that take no notice of optional content do.

uv run --all-packages python scripts/check_optional_content.py
"""

from __future__ import annotations

import sys

from core_pdf import PdfDocument
from core_pdf.impl.capture.program import CaptureOptions

RED = b"1 0 0 rg 0 0 300 792 re f"
BLUE = b"0 0 1 rg 312 0 300 792 re f"
# The red half in group MC0 and the blue in MC1.
TWO = b"/OC /MC0 BDC " + RED + b" EMC /OC /MC1 BDC " + BLUE + b" EMC"
# The red half in the membership dictionary MD, object 22, and the blue in no group.
MEMBERS = b"/OC /MD BDC " + RED + b" EMC " + BLUE
OFF_B = b"<< /OCGs [20 0 R 21 0 R] /D << /OFF [21 0 R] >> >>"
OFF_BOTH = b"<< /OCGs [20 0 R 21 0 R] /D << /OFF [20 0 R 21 0 R] >> >>"
ALL_ON = b"<< /OCGs [20 0 R 21 0 R] /D << >> >>"
PROPERTIES = b"/MC0 20 0 R /MC1 21 0 R /MD 22 0 R"
SHOWN = b"BT /F1 20 Tf 320 400 Td (shown) Tj ET "
ANNOTATION = b"<</Type/Annot/Subtype/Square/Rect[0 0 300 792]/F 4/OC 21 0 R/AP<</N 6 0 R>>>>"


def stream(dictionary: bytes, data: bytes) -> bytes:
    return b"<<%b/Length %d>>\nstream\n%b\nendstream" % (dictionary, len(data), data)


def document(
    content: bytes,
    configuration: bytes | None = OFF_B,
    *,
    properties: bytes = PROPERTIES,
    names: tuple[bytes, bytes] = (b"LayerA", b"LayerB"),
    resources: bytes = b"",
    page: bytes = b"",
    objects: dict[int, bytes] | None = None,
) -> bytes:
    """A Letter page with content, the groups A and B as objects 20 and 21, and
    configuration as the catalog's OCProperties."""
    bodies = {
        1: b"<</Type/Catalog/Pages 2 0 R%b>>"
        % (b"/OCProperties " + configuration if configuration else b""),
        2: b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        3: b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R%b"
        b"/Resources<</Font<</F1 5 0 R>>/Properties<<%b>>%b>>>>" % (page, properties, resources),
        4: stream(b"", content),
        5: b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica/Encoding/WinAnsiEncoding>>",
        20: b"<</Type/OCG/Name(%b)>>" % names[0],
        21: b"<</Type/OCG/Name(%b)>>" % names[1],
        **(objects or {}),
    }
    data = b"%PDF-1.7\n"
    offsets = {}
    for number, body in sorted(bodies.items()):
        offsets[number] = len(data)
        data += b"%d 0 obj\n%b\nendobj\n" % (number, body)
    size = max(bodies) + 1
    table = b"".join(
        b"%010d 00000 n \n" % offsets[number] if number in offsets else b"0000000000 65535 f \n"
        for number in range(1, size)
    )
    return (
        data
        + b"xref\n0 %d\n0000000000 65535 f \n%b" % (size, table)
        + b"trailer\n<</Root 1 0 R/Size %d>>\nstartxref\n%d\n%%%%EOF\n" % (size, len(data))
    )


def membership(entries: bytes, configuration: bytes = OFF_B) -> bytes:
    """The red half in a membership dictionary of these entries."""
    return document(MEMBERS, configuration, objects={22: b"<</Type/OCMD %b>>" % entries})


def with_xobject(xobject: bytes, content: bytes, configuration: bytes = OFF_B) -> bytes:
    return document(
        content + b" " + BLUE,
        configuration,
        resources=b"/XObject<</X1 6 0 R>>",
        objects={6: xobject, 22: b"<</Type/OCMD/OCGs[20 0 R 21 0 R]/P/AllOn>>"},
    )


def form(group: bytes) -> bytes:
    """The red half as a form XObject belonging to group."""
    return stream(b"/Type/XObject/Subtype/Form/BBox[0 0 300 792]/OC %b" % group, RED)


IMAGE = stream(
    b"/Type/XObject/Subtype/Image/Width 1/Height 1/BitsPerComponent 8"
    b"/ColorSpace/DeviceRGB/OC 21 0 R",
    b"\xff\x00\x00",
)
DRAW_IMAGE = b"q 300 0 0 792 0 0 cm /X1 Do Q"
APPEARANCE = stream(b"/Type/XObject/Subtype/Form/BBox[0 0 300 792]", RED)

# Each case: its name, the file, whether the red half and the blue half are painted, and
# the text extracted.
CASES: tuple[tuple[str, bytes, bool, bool, str], ...] = (
    ("B off", document(TWO), True, False, ""),
    (
        "B off, the resources named as the groups are",
        document(
            b"/OC /LayerA BDC " + RED + b" EMC /OC /LayerB BDC " + BLUE + b" EMC",
            properties=b"/LayerA 20 0 R /LayerB 21 0 R",
        ),
        True,
        False,
        "",
    ),
    (
        "B off, each resource named as the other group is",
        document(
            b"/OC /LayerB BDC " + RED + b" EMC /OC /LayerA BDC " + BLUE + b" EMC",
            properties=b"/LayerB 20 0 R /LayerA 21 0 R",
        ),
        True,
        False,
        "",
    ),
    ("B off, both groups named alike", document(TWO, names=(b"Layer", b"Layer")), True, False, ""),
    ("no configuration", document(TWO, b"<< /OCGs [20 0 R 21 0 R] >>"), True, True, ""),
    ("no optional content properties", document(TWO, None), True, True, ""),
    (
        "OFF an indirect array",
        document(
            TWO, b"<< /OCGs [20 0 R 21 0 R] /D << /OFF 30 0 R >> >>", objects={30: b"[21 0 R]"}
        ),
        True,
        False,
        "",
    ),
    (
        "BaseState OFF, A on",
        document(TWO, b"<< /OCGs [20 0 R 21 0 R] /D << /BaseState /OFF /ON [20 0 R] >> >>"),
        True,
        False,
        "",
    ),
    (
        "B off but not listed in OCGs",
        document(TWO, b"<< /OCGs [20 0 R] /D << /OFF [21 0 R] >> >>"),
        True,
        True,
        "",
    ),
    ("a form of B, off", with_xobject(form(b"21 0 R"), b"/X1 Do"), False, True, ""),
    ("a form of B, on", with_xobject(form(b"21 0 R"), b"/X1 Do", ALL_ON), True, True, ""),
    ("a form of all on, B off", with_xobject(form(b"22 0 R"), b"/X1 Do"), False, True, ""),
    ("an image of B, off", with_xobject(IMAGE, DRAW_IMAGE), False, True, ""),
    ("an image of B, on", with_xobject(IMAGE, DRAW_IMAGE, ALL_ON), True, True, ""),
    (
        "an annotation of B, off",
        document(BLUE, page=b"/Annots[7 0 R]", objects={6: APPEARANCE, 7: ANNOTATION}),
        False,
        True,
        "",
    ),
    (
        "an annotation of B, on",
        document(BLUE, ALL_ON, page=b"/Annots[7 0 R]", objects={6: APPEARANCE, 7: ANNOTATION}),
        True,
        True,
        "",
    ),
    ("any on of A and B, B off", membership(b"/OCGs[20 0 R 21 0 R]"), True, True, ""),
    ("all on of A and B, B off", membership(b"/OCGs[20 0 R 21 0 R]/P/AllOn"), False, True, ""),
    ("any off of A and B, B off", membership(b"/OCGs[20 0 R 21 0 R]/P/AnyOff"), True, True, ""),
    ("all off of A and B, B off", membership(b"/OCGs[20 0 R 21 0 R]/P/AllOff"), False, True, ""),
    ("any on of A and B, both off", membership(b"/OCGs[20 0 R 21 0 R]", OFF_BOTH), False, True, ""),
    (
        "all off of A and B, both off",
        membership(b"/OCGs[20 0 R 21 0 R]/P/AllOff", OFF_BOTH),
        True,
        True,
        "",
    ),
    (
        "any off of A and B, both on",
        membership(b"/OCGs[20 0 R 21 0 R]/P/AnyOff", ALL_ON),
        False,
        True,
        "",
    ),
    (
        "all on of A and B, both on",
        membership(b"/OCGs[20 0 R 21 0 R]/P/AllOn", ALL_ON),
        True,
        True,
        "",
    ),
    ("membership of B alone, off", membership(b"/OCGs 21 0 R"), False, True, ""),
    ("membership of A alone, on", membership(b"/OCGs 20 0 R"), True, True, ""),
    ("membership of no group", membership(b"/OCGs[]/P/AllOn"), True, True, ""),
    (
        "membership of B, a null and a missing object",
        membership(b"/OCGs[null 21 0 R 99 0 R]"),
        False,
        True,
        "",
    ),
    ("A and B, B off", membership(b"/OCGs[20 0 R]/VE[/And 20 0 R 21 0 R]"), False, True, ""),
    ("A or B, B off", membership(b"/OCGs[21 0 R]/VE[/Or 20 0 R 21 0 R]"), True, True, ""),
    ("not B, B off", membership(b"/OCGs[21 0 R]/VE[/Not 21 0 R]"), True, True, ""),
    ("not A, B off", membership(b"/VE[/Not 20 0 R]"), False, True, ""),
    ("A and not (or B), B off", membership(b"/VE[/And 20 0 R[/Not[/Or 21 0 R]]]"), True, True, ""),
    (
        "an expression that is none, then the policy",
        membership(b"/OCGs[21 0 R]/VE[/Xor 20 0 R 21 0 R]"),
        False,
        True,
        "",
    ),
    (
        "A inside B, B off",
        document(b"/OC /MC1 BDC /OC /MC0 BDC " + RED + b" EMC EMC " + BLUE),
        False,
        True,
        "",
    ),
    (
        "B inside A, B off",
        document(b"/OC /MC0 BDC " + RED + b" /OC /MC1 BDC " + BLUE + b" EMC EMC"),
        True,
        False,
        "",
    ),
    ("B off and left open", document(RED + b" /OC /MC1 BDC " + BLUE), True, False, ""),
    (
        "a resource that is missing",
        document(b"/OC /Nope BDC " + RED + b" EMC " + BLUE),
        True,
        True,
        "",
    ),
    (
        "text of B, off",
        document(SHOWN + b"/OC /MC1 BDC BT /F1 20 Tf 320 300 Td (HIDDEN) Tj ET EMC"),
        False,
        False,
        "shown",
    ),
    (
        "a matrix set inside B, off",
        document(b"/OC /MC1 BDC 1 0 0 1 312 0 cm EMC 0 0 1 rg 0 0 300 792 re f"),
        False,
        True,
        "",
    ),
    (
        "a clipping path set inside B, off",
        document(b"/OC /MC1 BDC 312 0 300 792 re W n EMC 1 0 0 rg 0 0 612 792 re f"),
        False,
        True,
        "",
    ),
)

# Where each half is sampled, in the page's points.
LEFT = (150, 400)
RIGHT = (460, 600)
WHITE = (255, 255, 255)


def painted(pdf: PdfDocument) -> tuple[bool, bool]:
    """Whether the left and the right half of the first page are painted."""
    raster = pdf.pages[0].render().rasterize(background=(255, 255, 255, 255))
    pixels = bytes(raster.pixels)
    width, height = raster.width, raster.height
    channels = len(pixels) // (width * height)
    found = []
    for x, y in (LEFT, RIGHT):
        at = (int((792 - y) * height / 792) * width + int(x * width / 612)) * channels
        found.append(tuple(pixels[at : at + 3]) != WHITE)
    return found[0], found[1]


def check_cases() -> list[str]:
    failures = []
    for name, data, left, right, text in CASES:
        with PdfDocument(data) as pdf:
            got = (*painted(pdf), pdf.extract().pages[0].text)
        if got != (left, right, text):
            failures.append(f"{name}: {got} != {(left, right, text)}")
    return failures


def check_state() -> list[str]:
    """Hidden text moves the text position as shown text does; the groups that are off are
    given by their references; and a capture told to read every layer reads them all."""
    failures = []
    content = b"BT /F1 20 Tf 320 400 Td /OC /MC1 BDC (HIDDEN) Tj EMC (shown) Tj ET"
    with PdfDocument(document(content)) as pdf:
        program = pdf.pages[0].get_page_program()
        hidden = pdf.oc_hidden_layers()
        every = pdf.pages[0].get_page_program(options=CaptureOptions(optional_content=False))
        other = pdf.pages[0].get_page_program(hidden_layers=frozenset({(20, 0)}))
    with PdfDocument(document(content, ALL_ON)) as pdf:
        shown = pdf.pages[0].get_page_program()
    runs = [(run.text, round(run.x0, 2)) for run in program.runs]
    wanted = [(run.text, round(run.x0, 2)) for run in shown.runs if run.text == "shown"]
    if runs != wanted or not wanted:
        failures.append(f"text after hidden text: {runs} != {wanted}")
    if hidden != frozenset({(21, 0)}):
        failures.append(f"the groups that are off: {sorted(hidden)}")
    if [run.text for run in every.runs] != ["HIDDEN", "shown"]:
        failures.append(f"every layer: {[run.text for run in every.runs]}")
    if [run.text for run in other.runs] != ["HIDDEN", "shown"]:
        failures.append(f"with A off instead: {[run.text for run in other.runs]}")
    with PdfDocument(membership(b"/OCGs[20 0 R]/P/AllOff", ALL_ON)) as pdf:
        every = pdf.pages[0].get_page_program(options=CaptureOptions(optional_content=False))
        program = pdf.pages[0].get_page_program()
    fills = [len([d for d in p.drawings if d.kind == "fill"]) for p in (program, every)]
    if fills != [1, 2]:
        failures.append(f"fills of a hidden membership, and with every layer read: {fills}")
    return failures


def main() -> int:
    failures = check_cases() + check_state()
    for failure in failures:
        print(failure)
    print(f"{len(CASES)} optional content pages: {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
