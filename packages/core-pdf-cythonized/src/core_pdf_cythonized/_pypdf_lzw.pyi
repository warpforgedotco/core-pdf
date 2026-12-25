# SPDX-License-Identifier: AGPL-3.0-only

LZW_READ: int
LZW_FAILED: int
LZW_LIMIT: int

def pypdf_lzw_decode(data: bytes, limit: int) -> tuple[int, bytes, int, int, int]: ...
