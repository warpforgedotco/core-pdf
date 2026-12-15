# SPDX-License-Identifier: AGPL-3.0-only

from typing import Any

def xref_table_entries[Entry](
    data: Any, position: int, start: int, count: int, entry_type: type[Entry]
) -> dict[int, Entry] | None: ...
def xref_stream_entries[Entry](
    data: Any, sizes: list[int], subsections: list[int], size: int, entry_type: type[Entry]
) -> dict[int, Entry]: ...
def pypdf_table_entries(
    rows: bytes, start: int, offsets: dict[int, dict[int, int]], free: dict[int, dict[int, bool]]
) -> bool: ...
def pypdf_stream_entries(
    data: Any,
    sizes: list[int],
    subsections: list[int],
    offsets: dict[int, dict[int, int]],
    compressed: dict[int, tuple[int, int]],
    strict: bool,
) -> int | None: ...
