# SPDX-License-Identifier: AGPL-3.0-only

from cpython.object cimport PyTypeObject


cdef extern from *:
    """
    /* A tuple subclass's new instance, to fill with PyTuple_SET_ITEM: what tuple.__new__
       allocates, without the tuple it would copy. -1 is a hash not yet computed. */
    static CYTHON_INLINE PyObject *core_pdf_new_record(PyTypeObject *type, Py_ssize_t size) {
        PyObject *record = type->tp_alloc(type, size);
        if (record != NULL) {
            ((PyTupleObject *) record)->ob_hash = -1;
        }
        return record;
    }
    """
    object new_record "core_pdf_new_record"(PyTypeObject *type, Py_ssize_t size)
