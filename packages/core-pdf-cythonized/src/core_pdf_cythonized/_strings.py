# SPDX-License-Identifier: AGPL-3.0-only

import cython


@cython.cclass
class PdfString:
    """A PDF string's bytes, and whether it was written literal (True) or hex (False).

    Compiled so that the scanners, which cimport it, make one without calling it.
    """

    def __init__(self, data, *, is_literal=None):
        if not isinstance(data, bytes):
            raise ValueError("invalid PDF string")
        self.data = data
        self.is_literal = is_literal

    def __eq__(self, other):
        if type(other) is PdfString:
            return self.data == cython.cast(PdfString, other).data
        return False

    def __hash__(self):
        return hash(self.data)

    def __repr__(self):
        return f"PdfString({self.data!r})"
