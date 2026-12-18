# SPDX-License-Identifier: AGPL-3.0-only

class PdfString:
    data: bytes
    is_literal: bool | None
    def __init__(self, data: bytes, *, is_literal: bool | None = None) -> None: ...
