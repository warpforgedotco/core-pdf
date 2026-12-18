# SPDX-License-Identifier: AGPL-3.0-only

cdef extern from *:
    """
    /* The offset of a __slots__ member that holds any object, or -1 for any other
       descriptor: what a plain class's slot is, read so as to read or fill it directly. */
    static Py_ssize_t core_pdf_slot_offset(PyObject *descriptor) {
        PyMemberDef *member;
        if (Py_TYPE(descriptor) != &PyMemberDescr_Type) {
            return -1;
        }
        member = ((PyMemberDescrObject *) descriptor)->d_member;
        if (member->type != Py_T_OBJECT_EX || (member->flags & (Py_READONLY | Py_RELATIVE_OFFSET))) {
            return -1;
        }
        return member->offset;
    }
    """
    Py_ssize_t member_offset "core_pdf_slot_offset"(object descriptor)
