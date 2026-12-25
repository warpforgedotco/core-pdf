# SPDX-License-Identifier: AGPL-3.0-only

from collections.abc import Callable, Iterable
from typing import Any

def irregular_strings(data: bytes) -> bool: ...

class PypdfGlyphs:
    def __init__(
        self,
        byte_table: Iterable[tuple[tuple[str, ...], float]] | None,
        direction: Callable[[str], int],
    ) -> None: ...

class PypdfTextWalker:
    def __init__(
        self,
        state: Any,
        orientations: Iterable[int],
        find_font: Callable[[str], Any],
        direction: Callable[[str], int],
    ) -> None: ...
    def walk(
        self,
        data: bytes,
        read: Callable[[int], tuple[str, tuple[Any, ...], int] | None],
        apply: Callable[[str, tuple[Any, ...]], None],
    ) -> int | None: ...
