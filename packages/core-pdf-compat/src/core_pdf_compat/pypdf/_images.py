# The shape of this API and its file formats follow pypdf._page and
# pypdf.generic._image_xobject, Copyright (c) 2006, Mathieu Fenniak, under its BSD-style
# license. core-pdf decodes the samples.
"""pypdf's page images, over core-pdf's image decoder."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any

from core_pdf_compat.pypdf._generic_content import image_operations
from core_pdf_compat.pypdf.constants import (
    _INLINE_IMAGE_KEY_MAPPING,
    _INLINE_IMAGE_VALUE_MAPPING,
    ImageAttributes,
)
from core_pdf_compat.pypdf.errors import PdfReadError
from core_pdf_compat.pypdf.generic import (
    ArrayObject,
    DictionaryObject,
    IndirectObject,
    NameObject,
    NullObject,
    StreamObject,
    is_null_or_none,
)

logger = logging.getLogger(__name__)


def _pillow() -> Any:
    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError as error:
        raise ImportError(
            "pillow is required to do image extraction. "
            "It can be installed via 'pip install pypdf[image]'"
        ) from error
    return Image


def xobject_image(
    x_object: Any, pillow_parameters: dict[str, Any] | None = None, visited: set[int] | None = None
) -> tuple[str | None, bytes, Any]:
    """The file extension, file bytes and Pillow image for an image XObject, as pypdf makes
    them: core-pdf decodes the filters and pypdf's conversion builds the image.
    """
    _pillow()
    from core_pdf_compat.pypdf._image_xobject import _xobj_to_image  # noqa: PLC0415

    return _xobj_to_image(x_object, pillow_parameters, visited)


def _human_readable_bytes(count: int) -> str:
    if count < 10**3:
        return f"{count} Byte"
    if count < 10**6:
        return f"{count / 10**3:.1f} kB"
    if count < 10**9:
        return f"{count / 10**6:.1f} MB"
    return f"{count / 10**9:.1f} GB"


@dataclass
class _ImageData:
    """What converting an image gave: its file extension, file bytes and Pillow image."""

    extension: str
    data: bytes | None
    image: Any


@dataclass
class ImageFile:
    """An image of a page. It is converted when its name, data or image is first read."""

    _name_stem: str = field(default="", init=False, repr=False)
    _inline_image_data: Any = field(default=None, init=False, repr=False)
    _image_data: _ImageData | None = field(default=None, init=False, repr=False)

    _indirect_reference: IndirectObject | None = None
    _is_inline: bool = False
    _is_displayed: bool = False

    @property
    def indirect_reference(self) -> IndirectObject | None:
        return self._indirect_reference

    @property
    def is_inline(self) -> bool:
        return self._is_inline

    @property
    def is_displayed(self) -> bool:
        return self._is_displayed

    @property
    def _stream(self) -> Any:
        if self.is_inline:
            if self._inline_image_data is None:
                raise ValueError("Inline image data is missing.")
            return self._inline_image_data
        if self.indirect_reference is None:
            raise ValueError("Image indirect reference is missing.")
        return self.indirect_reference.get_object()

    def _load(self) -> _ImageData:
        if self._image_data is None:
            extension, data, image = xobject_image(self._stream)
            self._image_data = _ImageData(extension=extension or "", data=data, image=image)
        return self._image_data

    @property
    def name(self) -> str:
        return f"{self._name_stem}{self._load().extension}"

    @property
    def data(self) -> bytes | None:
        return self._load().data

    @property
    def image(self) -> Any:
        return self._load().image

    @property
    def width(self) -> int | None:
        """The width the stream declares, read without converting the image."""
        return self._stream.get(ImageAttributes.WIDTH)

    @property
    def height(self) -> int | None:
        """The height the stream declares, read without converting the image."""
        return self._stream.get(ImageAttributes.HEIGHT)

    def replace(self, new_image: Any, **kwargs: Any) -> None:
        # pypdf imports Pillow with its page module; here it loads on first use.
        Image = _pillow().Image  # noqa: N806
        from . import PdfReader  # noqa: PLC0415
        from ._image_xobject import _xobj_to_image  # noqa: PLC0415

        if self.indirect_reference is None:
            raise TypeError("Cannot replace an inline image.")
        if not hasattr(self.indirect_reference.pdf, "_id_translated"):
            raise TypeError("Cannot replace an image not belonging to a PdfWriter.")
        if not isinstance(new_image, Image):
            raise TypeError("new_image shall be a PIL Image")
        b = BytesIO()
        new_image.save(b, "PDF", **kwargs)
        reader = PdfReader(b)
        page_image = reader.pages[0].images[0]
        assert page_image.indirect_reference is not None
        self.indirect_reference.pdf._objects[self.indirect_reference.idnum - 1] = (
            page_image.indirect_reference.get_object()
        )
        self.indirect_reference.get_object().indirect_reference = self.indirect_reference
        extension, byte_stream, img = _xobj_to_image(
            self.indirect_reference.get_object(), pillow_parameters=kwargs
        )
        assert extension is not None
        self._image_data = _ImageData(extension=extension, data=byte_stream, image=img)

    def __str__(self) -> str:
        image_data = self._load()
        if image_data.data is None:
            return f"{self.__class__.__name__}(name={self.name}, data: unavailable)"
        return (
            f"{self.__class__.__name__}("
            f"name={self.name}, "
            f"data: {_human_readable_bytes(len(image_data.data))})"
        )

    def __repr__(self) -> str:
        if self._image_data is None:
            return (
                f"{self.__class__.__name__}("
                f"is_inline={self.is_inline}, "
                f"is_displayed={self.is_displayed}, "
                f"loaded=False)"
            )
        return self.__str__()[:-1] + f", hash: {hash(self._image_data.data)})"


class VirtualListImages(Sequence[ImageFile]):
    def __init__(
        self, ids_function: Callable[[], list[Any]], get_function: Callable[[Any], ImageFile]
    ) -> None:
        self.ids_function = ids_function
        self.get_function = get_function
        self.current = -1

    def __len__(self) -> int:
        return len(self.ids_function())

    def keys(self) -> list[Any]:
        return self.ids_function()

    def items(self) -> list[tuple[str | list[str], ImageFile]]:
        return [(x, self.get_function(x)) for x in self.ids_function()]

    def __getitem__(self, index: Any) -> Any:
        lst = self.ids_function()
        if isinstance(index, slice):
            indices = range(*index.indices(len(self)))
            lst = [lst[x] for x in indices]
            cls = type(self)
            return cls(lambda: lst, self.get_function)
        if isinstance(index, (str, list, tuple)):
            return self.get_function(index)
        if not isinstance(index, int):
            raise TypeError("Invalid sequence indices type")
        len_self = len(lst)
        if index < 0:
            index += len_self
        if not 0 <= index < len_self:
            raise IndexError("Sequence index out of range")
        return self.get_function(lst[index])

    def __iter__(self) -> Iterator[ImageFile]:
        for image_id in self.ids_function():
            yield self.get_function(image_id)

    def __str__(self) -> str:
        p = [f"Image_{i}={n}" for i, n in enumerate(self.ids_function())]
        return f"[{', '.join(p)}]"


def _inline_value(page: Any, key: str, value: Any) -> Any:
    try:
        return NameObject(_INLINE_IMAGE_VALUE_MAPPING[value])
    except TypeError, KeyError:
        pass
    if isinstance(value, NameObject):
        # A custom name: only a colour space can be one, and the resources hold it.
        resources = page.get("/Resources", NullObject()).get_object()
        if not isinstance(resources, DictionaryObject):
            if not is_null_or_none(resources):
                logger.warning("Resources are not a dictionary: %s", resources)
            resources = DictionaryObject()
        if "/ColorSpace" in resources and value in (spaces := resources["/ColorSpace"]):
            return spaces[value]
        raise PdfReadError(f"Cannot find resource entry {value} for {key}")
    return value


def _inline_object(page: Any, operand: dict[str, Any]) -> StreamObject:
    fields: dict[str, Any] = {"__streamdata__": operand["data"], "/Length": len(operand["data"])}
    for key, value in operand["settings"].items():
        if key in {"/Length", "/L"}:
            continue
        if isinstance(value, list):
            translated: Any = ArrayObject(_inline_value(page, key, item) for item in value)
        else:
            translated = _inline_value(page, key, value)
        if key not in _INLINE_IMAGE_KEY_MAPPING:
            logger.warning("Unknown inline image key %s, keeping it as-is.", key)
        fields.setdefault(NameObject(_INLINE_IMAGE_KEY_MAPPING.get(key, key)), translated)
    return StreamObject.initialize_from_dictionary(fields)


def content_stream_images(page: Any) -> dict[str, ImageFile | None]:
    """Names drawn by ``Do`` map to None, and inline images to their files."""
    content = page.get_contents()
    if is_null_or_none(content):
        return {}
    inline: list[dict[str, Any]] = []
    files: dict[str, ImageFile | None] = {}
    for operands, operator in image_operations(content):
        if operator == b"INLINE IMAGE":
            inline.append(operands)
        elif operator == b"Do" and operands:
            files[str(operands[0])] = None
        elif operator in (b"BI", b"EI", b"ID"):
            raise PdfReadError(
                f"{operator!r} operator met whereas not expected, "
                "please share use case with pypdf dev team"
            )
    for number, operand in enumerate(inline):
        file = ImageFile(_indirect_reference=None, _is_inline=True, _is_displayed=True)
        file._inline_image_data = _inline_object(page, operand)
        file._name_stem = f"~{number}~"
        files[f"~{number}~"] = file
    return files


def image_ids(
    page: Any,
    node: DictionaryObject | None = None,
    ancestors: list[str] | None = None,
    call_stack: list[Any] | None = None,
) -> list[Any]:
    """Each image's name, or the path to it through nested forms."""
    call_stack = [] if call_stack is None else call_stack
    reference = getattr(node, "indirect_reference", None)
    if reference in call_stack:
        return []
    call_stack.append(reference)
    if page._content_stream_images is None:
        page._content_stream_images = page._parse_images_from_content_stream()
    holder = page if node is None else node
    ancestors = [] if ancestors is None else ancestors
    inline = [name for name, image in page._content_stream_images.items() if image]
    resources = holder.get("/Resources", NullObject()).get_object()
    if not isinstance(resources, DictionaryObject):
        if not is_null_or_none(resources):
            logger.warning("Resources are not a dictionary: %s", resources)
        resources = DictionaryObject()
    if "/XObject" not in resources:
        return [] if ancestors else inline
    ids: list[Any] = []
    x_objects = resources["/XObject"].get_object()
    if not isinstance(x_objects, DictionaryObject):
        logger.warning("XObject resources are not a dictionary: %s", x_objects)
        return []
    for name in x_objects:
        x_object = x_objects[name]
        if not isinstance(x_object, StreamObject):
            continue
        if x_object.get("/Subtype", "") == "/Image":
            ids.append(name if not ancestors else [*ancestors, name])
        else:
            ids.extend(image_ids(page, x_object, [*ancestors, name], call_stack))
    # A form with its own XObject resources returned the inline names already.
    known = {name for name in ids if isinstance(name, str)}
    for name in inline:
        if name not in known:
            ids.append(name)
            known.add(name)
    return ids


def page_image(page: Any, key: Any, node: DictionaryObject | None = None) -> ImageFile:
    holder = page if node is None else node
    key = list(key) if isinstance(key, tuple) else key
    if isinstance(key, list) and len(key) == 1:
        key = key[0]
    is_inline = isinstance(key, str) and key[0] == "~" and key[-1] == "~"
    x_objects: Any = None
    resources = holder.get("/Resources", NullObject()).get_object()
    if isinstance(resources, DictionaryObject) and "/XObject" in resources:
        x_objects = resources["/XObject"]
    elif not is_inline:
        raise KeyError(f"Cannot access image object {key} without XObject resources")
    if not isinstance(key, str):
        return page_image(page, key[1:], x_objects[key[0]])
    if is_inline:
        if page._content_stream_images is None:
            page._content_stream_images = page._parse_images_from_content_stream()
        if key not in page._content_stream_images:
            raise KeyError(f"Image {key} not found")
        return page._content_stream_images[key]
    if key not in x_objects:
        raise KeyError(f"Image {key} not found")
    x_object = x_objects[key]
    if x_object.get("/Subtype", "") != "/Image":
        raise KeyError(f"XObject {key} is not an image")
    displayed = page._content_stream_images is not None and key in page._content_stream_images
    file = ImageFile(
        _indirect_reference=x_object.indirect_reference, _is_inline=False, _is_displayed=displayed
    )
    file._name_stem = key[1:]
    return file
