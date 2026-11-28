/* Native sys.monitoring callback for counting generated Python opcodes.
 * Mapping and source-region selection are prepared in Python before execution.
 * This does not change, instrument, or recompile the generated program.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    PyObject *code;
    PyObject *mapping;
    PyObject *mask;
    Py_ssize_t length;
} Entry;
static Entry *entries = NULL;
static Py_ssize_t entry_count = 0, last_index = -1;
static uint64_t counts[256];

static void clear_entries(void) {
    for (Py_ssize_t i = 0; i < entry_count; i++) {
        Py_XDECREF(entries[i].code);
        Py_XDECREF(entries[i].mapping);
        Py_XDECREF(entries[i].mask);
    }
    PyMem_Free(entries); entries = NULL; entry_count = 0; last_index = -1;
}

static PyObject *configure(PyObject *self, PyObject *arg) {
    PyObject *seq = PySequence_Fast(arg, "expected list of code/mapping/mask tuples");
    if (!seq) return NULL;
    clear_entries();
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    entries = PyMem_Calloc((size_t)n, sizeof(Entry));
    if (!entries && n) { Py_DECREF(seq); return PyErr_NoMemory(); }
    entry_count = n;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *code, *mapping, *mask;
        if (!PyArg_ParseTuple(PySequence_Fast_GET_ITEM(seq, i), "OOO", &code, &mapping, &mask)) goto error;
        if (!PyCode_Check(code) || !PyBytes_Check(mapping) || !PyBytes_Check(mask)
                || PyBytes_GET_SIZE(mapping) != PyBytes_GET_SIZE(mask)) {
            PyErr_SetString(PyExc_TypeError, "invalid code/mapping/mask"); goto error;
        }
        entries[i].code = Py_NewRef(code);
        entries[i].mapping = Py_NewRef(mapping);
        entries[i].mask = Py_NewRef(mask);
        entries[i].length = PyBytes_GET_SIZE(mapping);
    }
    memset(counts, 0, sizeof(counts));
    Py_DECREF(seq); Py_RETURN_NONE;
error:
    Py_DECREF(seq); clear_entries(); return NULL;
}

static PyObject *instruction(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2) { PyErr_SetString(PyExc_TypeError, "expected code and offset"); return NULL; }
    PyObject *code = args[0];
    Py_ssize_t offset = PyLong_AsSsize_t(args[1]);
    if (offset == -1 && PyErr_Occurred()) return NULL;
    Py_ssize_t index = last_index;
    if (index < 0 || entries[index].code != code) {
        for (index = 0; index < entry_count; index++) if (entries[index].code == code) break;
        if (index == entry_count) Py_RETURN_NONE;
        last_index = index;
    }
    Entry *entry = &entries[index];
    if (offset >= 0 && offset < entry->length && PyBytes_AS_STRING(entry->mask)[offset]) {
        unsigned char opcode = ((unsigned char *)PyBytes_AS_STRING(entry->mapping))[offset];
        counts[opcode]++;
    }
    Py_RETURN_NONE;
}

static PyObject *reset(PyObject *self, PyObject *ignored) {
    memset(counts, 0, sizeof(counts)); last_index = -1; Py_RETURN_NONE;
}

static PyObject *get_counts(PyObject *self, PyObject *ignored) {
    PyObject *out = PyList_New(256);
    if (!out) return NULL;
    for (int i = 0; i < 256; i++) {
        PyObject *value = PyLong_FromUnsignedLongLong(counts[i]);
        if (!value) { Py_DECREF(out); return NULL; }
        PyList_SET_ITEM(out, i, value);
    }
    return out;
}

static PyMethodDef methods[] = {
    {"configure", configure, METH_O, "Set generated-code instruction maps."},
    {"instruction", (PyCFunction)instruction, METH_FASTCALL, "Count one executed instruction."},
    {"reset", reset, METH_NOARGS, "Clear counts between test cases."},
    {"counts", get_counts, METH_NOARGS, "Return opcode counts."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "dynamic_native", NULL, -1, methods};
PyMODINIT_FUNC PyInit_dynamic_native(void) { return PyModule_Create(&module); }
