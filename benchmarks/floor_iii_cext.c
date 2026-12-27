#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>

/* A minimal hand-written CPython extension over parsanol_parg_parse_prepared,
   only to measure lever (iii)'s per-call floor on this host: METH_FASTCALL,
   no ctypes marshalling, the wire decoded straight from the C pointer. */

typedef char *(*parse_fn)(void *handle, const char *input);
typedef void (*free_fn)(void *ptr);

static parse_fn g_parse = NULL;
static free_fn g_free = NULL;
static void *g_handle = NULL;
static PyObject *g_loads = NULL;

static PyObject *
py_bind(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 3) { PyErr_SetString(PyExc_TypeError, "bind(parse, free, handle)"); return NULL; }
    g_parse = (parse_fn)PyLong_AsVoidPtr(args[0]);
    g_free = (free_fn)PyLong_AsVoidPtr(args[1]);
    g_handle = PyLong_AsVoidPtr(args[2]);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

static PyObject *
py_bind_loads(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 1) { PyErr_SetString(PyExc_TypeError, "bind_loads(fn)"); return NULL; }
    Py_XDECREF(g_loads);
    g_loads = args[0];
    Py_INCREF(g_loads);
    Py_RETURN_NONE;
}

/* call + free, returning the wire length: the call floor without any
   Python-object building (strlen included) */
static PyObject *
py_call_len(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 1 || !PyBytes_Check(args[0])) {
        PyErr_SetString(PyExc_TypeError, "call_len(bytes)"); return NULL;
    }
    const char *input = PyBytes_AS_STRING(args[0]);
    char *p = g_parse(g_handle, input);
    if (p == NULL) Py_RETURN_NONE;
    Py_ssize_t n = (Py_ssize_t)strlen(p);
    g_free(p);
    return PyLong_FromSsize_t(n);
}

/* NULL handle: the call-mechanism floor alone */
static PyObject *
py_call_null(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 1 || !PyBytes_Check(args[0])) {
        PyErr_SetString(PyExc_TypeError, "call_null(bytes)"); return NULL;
    }
    char *p = g_parse(NULL, PyBytes_AS_STRING(args[0]));
    if (p == NULL) Py_RETURN_NONE;
    g_free(p);
    Py_RETURN_NONE;
}

/* call + PyUnicode_FromString (the wire str) + free: the compiled-binding
   floor over the existing JSON-text ABI */
static PyObject *
py_shape_str(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 1 || !PyBytes_Check(args[0])) {
        PyErr_SetString(PyExc_TypeError, "shape_str(bytes)"); return NULL;
    }
    char *p = g_parse(g_handle, PyBytes_AS_STRING(args[0]));
    if (p == NULL) Py_RETURN_NONE;
    PyObject *s = PyUnicode_DecodeUTF8(p, (Py_ssize_t)strlen(p), "replace");
    g_free(p);
    return s;
}

/* call + str + the _json_lite.loads call: a compiled binding over the
   existing JSON-text ABI, complete */
static PyObject *
py_shape_loaded(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 1 || !PyBytes_Check(args[0])) {
        PyErr_SetString(PyExc_TypeError, "shape_loaded(bytes)"); return NULL;
    }
    char *p = g_parse(g_handle, PyBytes_AS_STRING(args[0]));
    if (p == NULL) Py_RETURN_NONE;
    PyObject *s = PyUnicode_DecodeUTF8(p, (Py_ssize_t)strlen(p), "replace");
    g_free(p);
    if (s == NULL) return NULL;
    PyObject *res = PyObject_CallOneArg(g_loads, s);
    Py_DECREF(s);
    return res;
}

static PyMethodDef methods[] = {
    {"bind", (PyCFunction)(void(*)(void))py_bind, METH_FASTCALL, "bind"},
    {"bind_loads", (PyCFunction)(void(*)(void))py_bind_loads, METH_FASTCALL, "bind_loads"},
    {"call_len", (PyCFunction)(void(*)(void))py_call_len, METH_FASTCALL, "call_len"},
    {"call_null", (PyCFunction)(void(*)(void))py_call_null, METH_FASTCALL, "call_null"},
    {"shape_str", (PyCFunction)(void(*)(void))py_shape_str, METH_FASTCALL, "shape_str"},
    {"shape_loaded", (PyCFunction)(void(*)(void))py_shape_loaded, METH_FASTCALL, "shape_loaded"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef mod = {
    PyModuleDef_HEAD_INIT, "_parsefast", NULL, -1, methods
};

PyMODINIT_FUNC
PyInit__parsefast(void)
{
    return PyModule_Create(&mod);
}
