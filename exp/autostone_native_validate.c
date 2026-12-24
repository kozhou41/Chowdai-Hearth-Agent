#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <stdint.h>
#include <string.h>

#if !defined(_WIN64) || !(defined(__x86_64__) || defined(_M_X64))
#error This extension expects little-endian Windows x64.
#endif

#define MAX_FRAME (64 * 1024 * 1024)
#define MAX_PACK_ROWS 512

enum Field {
    DENSE, DECK, DECK_COUNTS, PLAYED, PLAYED_COUNTS,
    TOK_IDS, TOK_ZONE, TOK_SLOT, TOK_ATTRS, TOK_COMP_IDS, TOK_COMP_ROLES,
    EV_SRC, EV_TGT, EV_META, EV_DELTA, ACT_INFO, ACT_IDS, ACT_FLAGS,
    FIELD_COUNT
};

static const char *const field_names[FIELD_COUNT] = {
    "dense", "deck", "deck_counts", "played", "played_counts",
    "tok_ids", "tok_zone", "tok_slot", "tok_attrs", "tok_comp_ids", "tok_comp_roles",
    "ev_src", "ev_tgt", "ev_meta", "ev_delta", "act_info", "act_ids", "act_flags",
};

typedef struct {
    const unsigned char *data;
    npy_intp len;
} WireArray;

typedef struct {
    uintptr_t start;
    uintptr_t size;
} ByteSpan;

// Rows hold verified offsets into a single immutable frame snapshot. The fast
// path uses these spans directly. NumPy views are only needed for eager input
// packing and for comparing the action features of equal-scoring actions.
typedef struct {
    PyObject_HEAD
    PyObject *payload;
    WireArray fields[FIELD_COUNT];
    int attrs, comp, policy, flags, vocab, slots;
} SlimRow;

static void slim_free(SlimRow *row)
{
    Py_DECREF(row->payload);
    PyObject_Del(row);
}

static PyObject *slim_widths(SlimRow *row, void *closure)
{
    (void)closure;
    return Py_BuildValue("(nnnn)", row->fields[DECK].len, row->fields[PLAYED].len,
                         row->fields[TOK_IDS].len, row->fields[ACT_INFO].len);
}

static PyObject *slim_policy_key(SlimRow *row, void *closure)
{
    (void)closure;
    if (!row->policy)
        Py_RETURN_NONE;
    const unsigned char *state = row->fields[DENSE].data;
    const unsigned char *actions = row->fields[ACT_INFO].data - 4;
    const unsigned char *end = row->fields[ACT_FLAGS].data + 16 * row->fields[ACT_FLAGS].len;
    return Py_BuildValue("(y#y#y)", state, actions - state, actions, end - actions, "slim");
}

static PyObject *slim_lookup(SlimRow *row, PyObject *key, PyObject *fallback)
{
    if (PyUnicode_CheckExact(key)) {
        if (PyUnicode_CompareWithASCIIString(key, "_premasked") == 0)
            Py_RETURN_TRUE;
        if (PyUnicode_CompareWithASCIIString(key, "_is_own_eot") == 0)
            return PyBool_FromLong(row->flags & 2);
        for (int i = 0; i < FIELD_COUNT; ++i) {
            if (PyUnicode_CompareWithASCIIString(key, field_names[i]) != 0)
                continue;
            if ((!row->policy && i >= ACT_INFO) || (!row->comp && (i == TOK_COMP_IDS || i == TOK_COMP_ROLES)))
                break;
            static const int types[FIELD_COUNT] = {
                NPY_FLOAT32, NPY_INT32, NPY_FLOAT32, NPY_INT32, NPY_FLOAT32,
                NPY_INT32, NPY_UINT8, NPY_UINT8, NPY_FLOAT32, NPY_INT32, NPY_UINT8,
                NPY_INT32, NPY_INT32, NPY_UINT8, NPY_FLOAT32, NPY_INT16, NPY_INT32, NPY_FLOAT32
            };
            const int widths[] = {-1, -1, -1, -1, -1, -1, -1, -1, row->attrs, row->comp, row->comp,
                                  -1, -1, 5, 6, 5, 2, 4};
            npy_intp shape[] = {row->fields[i].len, widths[i]};
            PyArrayObject *view = (PyArrayObject *)PyArray_SimpleNewFromData(
                widths[i] < 0 ? 1 : 2, shape, types[i], (void *)row->fields[i].data);
            if (!view)
                return NULL;
            PyArray_CLEARFLAGS(view, NPY_ARRAY_WRITEABLE);
            PyArray_UpdateFlags(view, NPY_ARRAY_ALIGNED);
            if (PyArray_SetBaseObject(view, Py_NewRef(row->payload)) < 0) {
                Py_DECREF(view);
                return NULL;
            }
            return (PyObject *)view;
        }
    }
    if (fallback)
        return Py_NewRef(fallback);
    PyErr_SetObject(PyExc_KeyError, key);
    return NULL;
}

static PyObject *slim_get(SlimRow *row, PyObject *args)
{
    PyObject *key, *fallback = Py_None;
    if (!PyArg_UnpackTuple(args, "get", 1, 2, &key, &fallback))
        return NULL;
    return slim_lookup(row, key, fallback);
}

static PyObject *slim_item(SlimRow *row, PyObject *key)
{
    return slim_lookup(row, key, NULL);
}

static PyMappingMethods slim_mapping = {NULL, (binaryfunc)slim_item, NULL};
static PyMethodDef slim_methods[] = {
    {"get", (PyCFunction)slim_get, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL},
};
static PyGetSetDef slim_properties[] = {
    {"widths", (getter)slim_widths, NULL, NULL, NULL},
    {"policy_key", (getter)slim_policy_key, NULL, NULL, NULL},
    {NULL, NULL, NULL, NULL, NULL},
};
static PyTypeObject SlimType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "autostone_native_validate.SlimRow",
    .tp_basicsize = sizeof(SlimRow),
    .tp_dealloc = (destructor)slim_free,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .tp_as_mapping = &slim_mapping,
    .tp_methods = slim_methods,
    .tp_getset = slim_properties,
};

static int wire_array(PyObject *value, int type, npy_intp length, npy_intp width,
                      npy_intp limit, WireArray *out, const ByteSpan *host)
{
    if (value == NULL || !PyArray_CheckExact(value))
        return 0;
    PyArrayObject *array = (PyArrayObject *)value;
    if (PyArray_TYPE(array) != type || !PyArray_ISNOTSWAPPED(array) ||
        !PyArray_IS_C_CONTIGUOUS(array) || PyArray_ISWRITEABLE(array) ||
        PyArray_NDIM(array) != (width < 0 ? 1 : 2) ||
        (width >= 0 && PyArray_DIM(array, 1) != width))
        return 0;

    npy_intp len = PyArray_DIM(array, 0);
    if (len < 0 || len > limit || (length >= 0 && len != length))
        return 0;
    npy_intp size = len * (width < 0 ? 1 : width) * PyArray_ITEMSIZE(array);
    if (size > MAX_FRAME)
        return 0;

    // The GIL and exact bytes ownership keep the verified span alive and immutable.
    PyObject *base = PyArray_BASE(array);
    while (base != NULL && PyArray_CheckExact(base))
        base = PyArray_BASE((PyArrayObject *)base);
    if (base == NULL || !PyBytes_CheckExact(base))
        return 0;
    uintptr_t start = (uintptr_t)PyBytes_AS_STRING(base);
    uintptr_t data = (uintptr_t)PyArray_DATA(array);
    uintptr_t capacity = (uintptr_t)PyBytes_GET_SIZE(base);
    if (capacity > MAX_FRAME || data < start || data - start > capacity ||
        (uintptr_t)size > capacity - (data - start))
        return 0;
    if (host != NULL && capacity &&
        (start <= host->start ? host->start - start < capacity
                             : start - host->start < host->size))
        return 0;
    out->data = (const unsigned char *)PyArray_DATA(array);
    out->len = len;
    return 1;
}

static int wire_row(PyObject *row, npy_intp dense, npy_intp attrs, npy_intp comp,
                    int policy, WireArray fields[FIELD_COUNT], const ByteSpan *host)
{
    if (Py_IS_TYPE(row, &SlimType)) {
        SlimRow *slim = (SlimRow *)row;
        uintptr_t start = (uintptr_t)PyBytes_AS_STRING(slim->payload);
        uintptr_t size = (uintptr_t)PyBytes_GET_SIZE(slim->payload);
        if (slim->fields[DENSE].len != dense || slim->attrs != attrs ||
            slim->comp != comp || slim->policy != policy ||
            (host && (start <= host->start ? host->start - start < size : start - host->start < host->size)))
            return 0;
        memcpy(fields, slim->fields, sizeof(slim->fields));
        return 1;
    }
    if (!PyDict_CheckExact(row))
        return 0;

    // Exact string keys avoid invoking Python equality during dictionary lookup.
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    while (PyDict_Next(row, &pos, &key, &value))
        if (!PyUnicode_CheckExact(key))
            return 0;
    int slim = PyDict_GetItemString(row, "_premasked") == Py_True;
    if (PyDict_Size(row) != 13 + (comp ? 2 : 0) + (policy ? 3 : 0) + (slim ? 2 : 0))
        return 0;
    if (slim) {
        PyObject *eot = PyDict_GetItemString(row, "_is_own_eot");
        if (!eot || !PyBool_Check(eot))
            return 0;
    }

#define FIELD(name, type, len, width, limit) \
    wire_array(PyDict_GetItemString(row, field_names[name]), NPY_##type, \
               len, width, limit, &fields[name], host)
    if (!FIELD(DENSE, FLOAT32, dense, -1, MAX_FRAME / 4) ||
        !FIELD(DECK, INT32, -1, -1, MAX_FRAME / 8) ||
        !FIELD(DECK_COUNTS, FLOAT32, fields[DECK].len, -1, MAX_FRAME / 8) ||
        !FIELD(PLAYED, INT32, -1, -1, MAX_FRAME / 8) ||
        !FIELD(PLAYED_COUNTS, FLOAT32, fields[PLAYED].len, -1, MAX_FRAME / 8) ||
        !FIELD(TOK_IDS, INT32, -1, -1, 32767))
        return 0;

    npy_intp tokens = fields[TOK_IDS].len;
    if (!FIELD(TOK_ZONE, UINT8, tokens, -1, 32767) ||
        !FIELD(TOK_SLOT, UINT8, tokens, -1, 32767) ||
        !FIELD(TOK_ATTRS, FLOAT32, tokens, attrs, 32767) ||
        (comp && (!FIELD(TOK_COMP_IDS, INT32, tokens, comp, 32767) ||
                  !FIELD(TOK_COMP_ROLES, UINT8, tokens, comp, 32767))))
        return 0;

    if (!FIELD(EV_SRC, INT32, slim ? 0 : -1, -1, 256) ||
        !FIELD(EV_TGT, INT32, fields[EV_SRC].len, -1, 256) ||
        !FIELD(EV_META, UINT8, fields[EV_SRC].len, 5, 256) ||
        !FIELD(EV_DELTA, FLOAT32, fields[EV_SRC].len, 6, 256))
        return 0;

    return !policy ||
        (FIELD(ACT_INFO, INT16, -1, 5, MAX_FRAME / 34) &&
         FIELD(ACT_IDS, INT32, fields[ACT_INFO].len, 2, MAX_FRAME / 34) &&
         FIELD(ACT_FLAGS, FLOAT32, fields[ACT_INFO].len, 4, MAX_FRAME / 34));
#undef FIELD
}

static int cards_in_range(WireArray field, npy_intp width, uint32_t vocab)
{
    for (npy_intp i = 0; i < field.len * width; ++i) {
        uint32_t id;
        // Wire fields often start at unaligned byte offsets.
        memcpy(&id, field.data + i * sizeof(id), sizeof(id));
        if (id > vocab)  // Negative int32 values are also above this bound.
            return 0;
    }
    return 1;
}

static int finite_features(WireArray field, npy_intp width)
{
    for (npy_intp i = 0; i < field.len * width; ++i) {
        uint32_t bits;
        memcpy(&bits, field.data + i * sizeof(bits), sizeof(bits));
        if ((bits & 0x7f800000u) == 0x7f800000u)
            return 0;
    }
    return 1;
}

static const char *validate_row(const WireArray *fields, uint32_t vocab, int policy,
                                npy_intp comp, int event_types, int slots)
{
    npy_intp tokens = fields[TOK_IDS].len;
    if (comp) {
        for (npy_intp i = 0; i < tokens * comp; ++i)
            if (fields[TOK_COMP_ROLES].data[i] >= 8)
                return "Invalid token component role";
    }
    if (policy) {
        for (npy_intp i = 0; i < fields[ACT_INFO].len; ++i) {
            int16_t info[3];
            memcpy(info, fields[ACT_INFO].data + i * 5 * sizeof(int16_t), sizeof(info));
            // Match the signed upper bound on pointers in _validate.
            if (info[0] < 0 || info[0] >= 12 || info[1] > tokens || info[2] > tokens)
                return "Invalid action type or entity pointer";
        }
    }

    if (!cards_in_range(fields[DECK], 1, vocab) ||
        !cards_in_range(fields[PLAYED], 1, vocab) ||
        !cards_in_range(fields[TOK_IDS], 1, vocab) ||
        !cards_in_range(fields[EV_SRC], 1, vocab) ||
        !cards_in_range(fields[EV_TGT], 1, vocab) ||
        (comp && !cards_in_range(fields[TOK_COMP_IDS], comp, vocab)) ||
        (policy && !cards_in_range(fields[ACT_IDS], 2, vocab)))
        return "Card ID outside the checkpoint vocabulary";

    for (npy_intp i = 0; i < tokens; ++i)
        if (fields[TOK_ZONE].data[i] >= 9)
            return "Invalid entity zone";
    for (npy_intp i = 0; i < fields[EV_META].len; ++i) {
        const unsigned char *meta = fields[EV_META].data + i * 5;
        if (meta[0] >= event_types || meta[1] >= 2 || meta[2] >= 7 ||
            meta[3] >= 16 || meta[4] >= 64)
            return "Invalid event metadata";
    }
    if (slots < 256) {
        for (npy_intp i = 0; i < tokens; ++i)
            if (fields[TOK_SLOT].data[i] >= slots)
                return "Invalid entity slot";
    }
    return NULL;
}

static int bounded_int(PyObject *value, int min, int max, int *out)
{
    if (!PyLong_CheckExact(value))
        return 0;
    int overflow;
    long number = PyLong_AsLongAndOverflow(value, &overflow);
    if (overflow || number < min || number > max)
        return 0;
    *out = (int)number;
    return 1;
}

static int slim_count(const unsigned char **pos, const unsigned char *end, uint32_t max, uint32_t *count)
{
    if (end - *pos < 4)
        return 0;
    memcpy(count, *pos, 4);
    *pos += 4;
    return *count <= max;
}

static int slim_fields(SlimRow *row, const unsigned char **pos, const unsigned char *end, int dense)
{
    const unsigned char *p = *pos;
    if (p == end || (*p != 1 && *p != 3))
        return 0;
    row->flags = *p++;
    for (int i = 0; i < FIELD_COUNT; ++i)
        row->fields[i] = (WireArray){p, 0};
    // Bytes per field element is promoted before multiplication. All counts
    // and dimensions have already been bounded, so products fit in 64 bits.
#define TAKE(field, length, width) do { \
        npy_intp size = (npy_intp)(length) * (width); \
        if (size > end - p) return 0; \
        row->fields[field] = (WireArray){p, length}; \
        p += size; \
    } while (0)
    TAKE(DENSE, dense, 4);
    uint32_t n;
    if (!slim_count(&p, end, 65535, &n))
        return 0;
    TAKE(DECK, n, 4);
    TAKE(DECK_COUNTS, n, 4);
    if (!slim_count(&p, end, 65535, &n))
        return 0;
    TAKE(PLAYED, n, 4);
    TAKE(PLAYED_COUNTS, n, 4);
    if (!slim_count(&p, end, 32767, &n))
        return 0;
    TAKE(TOK_IDS, n, 4);
    TAKE(TOK_ZONE, n, 1);
    TAKE(TOK_SLOT, n, 1);
    TAKE(TOK_ATTRS, n, row->attrs * 4);
    TAKE(TOK_COMP_IDS, n, row->comp * 4);
    TAKE(TOK_COMP_ROLES, n, row->comp);
    if (row->policy) {
        if (!slim_count(&p, end, 65535, &n))
            return 0;
        TAKE(ACT_INFO, n, 10);
        TAKE(ACT_IDS, n, 8);
        TAKE(ACT_FLAGS, n, 16);
    }
#undef TAKE
    *pos = p;
    return 1;
}

static int finite_slim(const WireArray *fields, int attrs, int policy)
{
    return finite_features(fields[DENSE], 1) && finite_features(fields[DECK_COUNTS], 1) &&
           finite_features(fields[PLAYED_COUNTS], 1) && finite_features(fields[TOK_ATTRS], attrs) &&
           (!policy || finite_features(fields[ACT_FLAGS], 4));
}

static PyObject *decode_slim(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    int offset, count, dense, attrs, comp, vocab, slots;
    if (nargs != 9 || !PyBytes_CheckExact(args[0]) || PyBytes_GET_SIZE(args[0]) > MAX_FRAME ||
        !bounded_int(args[1], 0, (int)PyBytes_GET_SIZE(args[0]), &offset) ||
        !bounded_int(args[2], 1, 65535, &count) || !PyBool_Check(args[3]) ||
        !bounded_int(args[4], 0, MAX_FRAME / 4, &dense) ||
        !bounded_int(args[5], 0, MAX_FRAME / 4, &attrs) ||
        !bounded_int(args[6], 0, MAX_FRAME / 4, &comp) ||
        !bounded_int(args[7], 0, INT32_MAX, &vocab) ||
        !bounded_int(args[8], 1, INT32_MAX, &slots)) {
        PyErr_SetString(PyExc_ValueError, "Invalid slim frame or dimensions");
        return NULL;
    }
    const unsigned char *data = (unsigned char *)PyBytes_AS_STRING(args[0]);
    const unsigned char *end = data + PyBytes_GET_SIZE(args[0]);
    const unsigned char *pos = data + offset;
    int policy = args[3] == Py_True;
    if (count > (end - pos) / (13 + 4 * dense + 4 * policy)) {
        PyErr_SetString(PyExc_ValueError, "Incomplete slim request");
        return NULL;
    }
    PyObject *rows = PyList_New(count);
    if (!rows)
        return NULL;
    for (int i = 0; i < count; ++i) {
        SlimRow *row = PyObject_New(SlimRow, &SlimType);
        if (!row) {
            Py_DECREF(rows);
            return NULL;
        }
        row->payload = Py_NewRef(args[0]);
        row->attrs = attrs;
        row->comp = comp;
        row->policy = policy;
        row->vocab = vocab;
        row->slots = slots;
        PyList_SET_ITEM(rows, i, (PyObject *)row);
        const char *error = "Invalid slim row flags or array length";
        if (slim_fields(row, &pos, end, dense)) {
            error = validate_row(row->fields, (uint32_t)vocab, policy, comp, 1, slots);
            if (!error && !finite_slim(row->fields, attrs, policy))
                error = "Nonfinite slim wire feature";
        }
        if (error) {
            Py_DECREF(rows);
            PyErr_SetString(PyExc_ValueError, error);
            return NULL;
        }
    }
    if (pos != end) {
        Py_DECREF(rows);
        PyErr_SetString(PyExc_ValueError, "Trailing bytes in AutoStone request");
        return NULL;
    }
    return rows;
}

static PyObject *try_validate(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    if (nargs != 8)
        Py_RETURN_NOTIMPLEMENTED;
    PyObject *rows = args[0];
    int is_list = PyList_CheckExact(rows);
    if ((!is_list && !PyTuple_CheckExact(rows)) || !PyBool_Check(args[2]))
        Py_RETURN_NOTIMPLEMENTED;
    int vocab, slots, dense, attrs, comp, event_types;
    if (!bounded_int(args[1], 0, INT32_MAX, &vocab) ||
        !bounded_int(args[3], 1, INT32_MAX, &slots) ||
        !bounded_int(args[4], 0, MAX_FRAME / 4, &dense) ||
        !bounded_int(args[5], 0, MAX_FRAME / 4, &attrs) ||
        !bounded_int(args[6], 0, MAX_FRAME / 4, &comp) ||
        !bounded_int(args[7], 1, INT32_MAX, &event_types))
        Py_RETURN_NOTIMPLEMENTED;

    int policy = args[2] == Py_True;
    Py_ssize_t count = is_list ? PyList_GET_SIZE(rows) : PyTuple_GET_SIZE(rows);
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject *row = is_list ? PyList_GET_ITEM(rows, i) : PyTuple_GET_ITEM(rows, i);
        WireArray fields[FIELD_COUNT];
        if (!wire_row(row, dense, attrs, comp, policy, fields, NULL)) {
            if (PyErr_Occurred())
                return NULL;
            Py_RETURN_NOTIMPLEMENTED;
        }
        int packed = Py_IS_TYPE(row, &SlimType);
        if (packed && ((SlimRow *)row)->vocab <= vocab && ((SlimRow *)row)->slots <= slots)
            continue;  // The immutable snapshot was checked during decode.
        const char *error = validate_row(fields, (uint32_t)vocab, policy, comp, event_types, slots);
        if (!error && !packed && PyDict_GetItemString(row, "_premasked") == Py_True &&
            !finite_slim(fields, attrs, policy))
            error = "Nonfinite slim wire feature";
        if (error != NULL) {
            PyErr_SetString(PyExc_ValueError, error);
            return NULL;
        }
    }
    Py_RETURN_TRUE;
}

enum CopyKind { COPY_F32, COPY_I32, COPY_I16, COPY_U8, COPY_MASK };
enum PackWidth { PACK_DENSE, PACK_CARDS, PACK_TOKENS, PACK_ACTIONS };

typedef struct {
    unsigned char *data;
    npy_intp stride;
    npy_intp tail;
    int source;
    enum CopyKind kind;
} PackField;

static int pack_array(PyObject *value, int type, int item_size, int ndim,
                      npy_intp count, npy_intp width, npy_intp tail)
{
    if (value == NULL || !PyArray_CheckExact(value))
        return 0;
    PyArrayObject *array = (PyArrayObject *)value;
    return PyArray_TYPE(array) == type && PyArray_ITEMSIZE(array) == item_size &&
           PyArray_ISNOTSWAPPED(array) && PyArray_IS_C_CONTIGUOUS(array) &&
           PyArray_ISWRITEABLE(array) && PyArray_ISALIGNED(array) &&
           PyArray_NDIM(array) == ndim && PyArray_DIM(array, 0) == count &&
           (ndim < 2 || PyArray_DIM(array, 1) == width) &&
           (ndim < 3 || PyArray_DIM(array, 2) == tail);
}

static int pack_storage(PyArrayObject *host)
{
    // The graph uses a direct Tensor.numpy() export. Also accept owned NumPy
    // storage for CPU use, but reject synthesized spans such as as_strided.
    if (PyArray_CHKFLAGS(host, NPY_ARRAY_OWNDATA))
        return PyArray_BASE(host) == NULL;
    PyObject *torch = PyDict_GetItemString(PyImport_GetModuleDict(), "torch");
    if (torch == NULL || !PyModule_CheckExact(torch) || PyArray_BASE(host) == NULL)
        return 0;
    PyObject *tensor = PyDict_GetItemString(PyModule_GetDict(torch), "Tensor");
    return tensor == (PyObject *)Py_TYPE(PyArray_BASE(host));
}

static int pack_layout(PyObject *views, unsigned char *host, npy_intp capacity,
                       int count, const int widths[4], int attrs, int comp,
                       PackField fields[16], int *field_count)
{
    // Order and eight-byte alignment match the persistent _Graph host layout.
    const struct {
        const char *key;
        int source;
        enum PackWidth width;
        int tail;
        enum CopyKind kind;
    } schema[] = {
        {"deck", DECK, PACK_CARDS, -1, COPY_I32},
        {"deck_counts", DECK_COUNTS, PACK_CARDS, -1, COPY_F32},
        {"played", PLAYED, PACK_CARDS, -1, COPY_I32},
        {"played_counts", PLAYED_COUNTS, PACK_CARDS, -1, COPY_F32},
        {"tok_ids", TOK_IDS, PACK_TOKENS, -1, COPY_I32},
        {"tok_zone", TOK_ZONE, PACK_TOKENS, -1, COPY_U8},
        {"tok_slot", TOK_SLOT, PACK_TOKENS, -1, COPY_U8},
        {"act_info", ACT_INFO, PACK_ACTIONS, 5, COPY_I16},
        {"act_ids", ACT_IDS, PACK_ACTIONS, 2, COPY_I32},
        {"act_flags", ACT_FLAGS, PACK_ACTIONS, 4, COPY_F32},
        {"tok_attrs", TOK_ATTRS, PACK_TOKENS, attrs, COPY_F32},
        {"tok_comp_ids", TOK_COMP_IDS, PACK_TOKENS, comp, COPY_I32},
        {"tok_comp_roles", TOK_COMP_ROLES, PACK_TOKENS, comp, COPY_U8},
        {"dense", DENSE, PACK_DENSE, -1, COPY_F32},
        {"tok_mask", TOK_IDS, PACK_TOKENS, -1, COPY_MASK},
        {"act_mask", ACT_INFO, PACK_ACTIONS, -1, COPY_MASK},
    };
    int n = (int)(sizeof(schema) / sizeof(schema[0]));
    if (!PyDict_CheckExact(views) || PyDict_Size(views) != n - (comp ? 0 : 2))
        return 0;
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    while (PyDict_Next(views, &pos, &key, &value))
        if (!PyUnicode_CheckExact(key))
            return 0;

    npy_intp end = 0;
    *field_count = 0;
    for (int i = 0; i < n; ++i) {
        if (!comp && (schema[i].source == TOK_COMP_IDS || schema[i].source == TOK_COMP_ROLES))
            continue;
        int width = widths[schema[i].width];
        int tail = schema[i].tail;
        enum CopyKind kind = schema[i].kind;
        int type = kind == COPY_F32 ? NPY_FLOAT32 : kind == COPY_MASK ? NPY_BOOL : NPY_INT64;
        int item_size = kind == COPY_F32 ? 4 : kind == COPY_MASK ? 1 : 8;
        npy_intp stride = (npy_intp)width * (tail < 0 ? 1 : tail) * item_size;
        npy_intp offset = (end + 7) & ~(npy_intp)7;
        npy_intp size = count * stride;
        if (offset > capacity || size > capacity - offset)
            return 0;
        end = offset + size;
        value = PyDict_GetItemString(views, schema[i].key);
        if (!pack_array(value, type, item_size, tail < 0 ? 2 : 3, count, width, tail))
            return 0;
        // Empty Tensor.numpy() arrays may have a sentinel data address.
        if (size && PyArray_DATA((PyArrayObject *)value) != host + offset)
            return 0;
        if (size)
            fields[(*field_count)++] = (PackField){host + offset, stride, tail < 0 ? 1 : tail,
                                                  schema[i].source, kind};
    }
    return end == capacity;
}

static void pack_field(PackField field, WireArray source, Py_ssize_t row)
{
    npy_intp size = source.len * field.tail;
    if (!size)
        return;
    unsigned char *out = field.data + row * field.stride;
    switch (field.kind) {
    case COPY_F32:
        memcpy(out, source.data, (size_t)size * 4);
        break;
    case COPY_MASK:
        memset(out, 1, (size_t)size);
        break;
    case COPY_I32:
        for (npy_intp i = 0; i < size; ++i) {
            int32_t item;
            memcpy(&item, source.data + i * sizeof(item), sizeof(item));
            ((npy_int64 *)out)[i] = item;
        }
        break;
    case COPY_I16:
        for (npy_intp i = 0; i < size; ++i) {
            int16_t item;
            memcpy(&item, source.data + i * sizeof(item), sizeof(item));
            ((npy_int64 *)out)[i] = item;
        }
        break;
    case COPY_U8:
        for (npy_intp i = 0; i < size; ++i)
            ((npy_int64 *)out)[i] = source.data[i];
        break;
    }
}

static PyObject *try_pack(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    if (nargs != 7)
        Py_RETURN_NOTIMPLEMENTED;
    PyObject *rows = args[0], *shape = args[1], *host = args[2], *views = args[3];
    int is_list = PyList_CheckExact(rows);
    int count, cards, tokens, actions, dense, attrs, comp;
    if ((!is_list && !PyTuple_CheckExact(rows)) ||
        !PyTuple_CheckExact(shape) || PyTuple_GET_SIZE(shape) != 4 ||
        !bounded_int(PyTuple_GET_ITEM(shape, 0), 1, MAX_PACK_ROWS, &count) ||
        !bounded_int(PyTuple_GET_ITEM(shape, 1), 0, 64, &cards) ||
        !bounded_int(PyTuple_GET_ITEM(shape, 2), 0, 64, &tokens) ||
        !bounded_int(PyTuple_GET_ITEM(shape, 3), 0, 64, &actions) ||
        !bounded_int(args[4], 0, MAX_FRAME / 4, &dense) ||
        !bounded_int(args[5], 0, MAX_FRAME / 4, &attrs) ||
        !bounded_int(args[6], 0, MAX_FRAME / 4, &comp) ||
        !PyArray_CheckExact(host))
        Py_RETURN_NOTIMPLEMENTED;

    Py_ssize_t length = is_list ? PyList_GET_SIZE(rows) : PyTuple_GET_SIZE(rows);
    PyArrayObject *host_array = (PyArrayObject *)host;
    if (length > count || PyArray_NDIM(host_array) != 1)
        Py_RETURN_NOTIMPLEMENTED;
    npy_intp capacity = PyArray_DIM(host_array, 0);
    unsigned char *data = (unsigned char *)PyArray_DATA(host_array);
    if (capacity <= 0 || capacity > MAX_FRAME || data == NULL || (uintptr_t)data % 8 ||
        !pack_array(host, NPY_UINT8, 1, 1, capacity, 0, 0) || !pack_storage(host_array))
        Py_RETURN_NOTIMPLEMENTED;

    const int widths[] = {dense, cards, tokens, actions};
    PackField targets[16];
    int field_count;
    if (!pack_layout(views, data, capacity, count, widths, attrs, comp, targets, &field_count))
        Py_RETURN_NOTIMPLEMENTED;

    // Hold the GIL and stage every verified span before touching the host.
    WireArray sources[MAX_PACK_ROWS][FIELD_COUNT];
    const ByteSpan host_span = {(uintptr_t)data, (uintptr_t)capacity};
    for (Py_ssize_t i = 0; i < length; ++i) {
        PyObject *row = is_list ? PyList_GET_ITEM(rows, i) : PyTuple_GET_ITEM(rows, i);
        WireArray *fields = sources[i];
        if (!wire_row(row, dense, attrs, comp, actions != 0, fields, &host_span)) {
            if (PyErr_Occurred())
                return NULL;
            Py_RETURN_NOTIMPLEMENTED;
        }
        if (fields[DECK].len > cards || fields[PLAYED].len > cards ||
            fields[TOK_IDS].len > tokens || (actions && fields[ACT_INFO].len > actions))
            Py_RETURN_NOTIMPLEMENTED;
    }

    memset(data, 0, (size_t)capacity);
    for (Py_ssize_t i = 0; i < length; ++i)
        for (int field = 0; field < field_count; ++field)
            pack_field(targets[field], sources[i][targets[field].source], i);
    Py_RETURN_TRUE;
}

/* HPT1 snapshots are either immutable bytes or a listener-owned uint8
 * allocation. Never trust strides or a synthesized ndarray span. */
static int snapshot_span(PyArrayObject *array, uintptr_t size, uintptr_t target, uintptr_t capacity)
{
    PyObject *base = PyArray_BASE(array);
    while (base && PyArray_CheckExact(base))
        base = PyArray_BASE((PyArrayObject *)base);
    if (base && PyMemoryView_Check(base))
        base = PyMemoryView_GET_BASE(base);
    uintptr_t start, bytes;
    if (base && PyBytes_CheckExact(base)) {
        start = (uintptr_t)PyBytes_AS_STRING(base);
        bytes = (uintptr_t)PyBytes_GET_SIZE(base);
    } else {
        while (base && PyArray_CheckExact(base) && PyArray_BASE((PyArrayObject *)base))
            base = PyArray_BASE((PyArrayObject *)base);
        if (!base || !PyArray_CheckExact(base))
            return 0;
        PyArrayObject *root = (PyArrayObject *)base;
        if (PyArray_TYPE(root) != NPY_UINT8 || PyArray_NDIM(root) != 1 ||
            !PyArray_CHKFLAGS(root, NPY_ARRAY_OWNDATA | NPY_ARRAY_C_CONTIGUOUS))
            return 0;
        start = (uintptr_t)PyArray_DATA(root);
        bytes = (uintptr_t)PyArray_DIM(root, 0);
    }
    uintptr_t data = (uintptr_t)PyArray_DATA(array);
    return bytes <= MAX_FRAME && data >= start && data - start <= bytes && size <= bytes - (data - start)
           && (data < target ? target - data >= size : data - target >= capacity);
}

/* Gather one tier from the validated wire snapshot. Read each source
 * column once, widening integers directly into the pinned output. */
static PyObject *try_gather(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    (void)module;
    if (nargs != 5)
        Py_RETURN_NOTIMPLEMENTED;
    PyObject *columns = args[0], *shape = args[1], *host = args[2], *views = args[3], *indices = args[4];
    int count, widths[4] = {128, 0, 0, 0};
    if (!PyDict_CheckExact(columns) || !PyTuple_CheckExact(shape) || PyTuple_GET_SIZE(shape) != 4 ||
        !bounded_int(PyTuple_GET_ITEM(shape, 0), 1, 1024, &count) ||
        !PyArray_CheckExact(host) || !PyList_CheckExact(indices))
        Py_RETURN_NOTIMPLEMENTED;
    for (int i = 1; i < 4; ++i)
        if (!bounded_int(PyTuple_GET_ITEM(shape, i), 0, 64, &widths[i]))
            Py_RETURN_NOTIMPLEMENTED;
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    while (PyDict_Next(columns, &pos, &key, &value))
        if (!PyUnicode_CheckExact(key))
            Py_RETURN_NOTIMPLEMENTED;
    PyArrayObject *storage = (PyArrayObject *)host;
    if (PyArray_NDIM(storage) != 1)
        Py_RETURN_NOTIMPLEMENTED;
    npy_intp capacity = PyArray_DIM(storage, 0);
    unsigned char *data = (unsigned char *)PyArray_DATA(storage);
    PackField targets[16];
    int nf;
    if (capacity <= 0 || capacity > MAX_FRAME || !data || (uintptr_t)data % 8 ||
        !pack_array(host, NPY_UINT8, 1, 1, capacity, 0, 0) || !pack_storage(storage) ||
        !pack_layout(views, data, capacity, count, widths, 44, 6, targets, &nf))
        Py_RETURN_NOTIMPLEMENTED;

    const unsigned char *sources[16];
    npy_intp strides[16], lengths[16];
    const int types[] = {NPY_FLOAT32, NPY_INT32, NPY_INT16, NPY_UINT8, NPY_UINT8};
    const int sizes[] = {4, 4, 2, 1, 1};
    int rows = 0;
    for (int i = 0; i < nf; ++i) {
        PackField f = targets[i];
        const char *name = f.kind != COPY_MASK ? field_names[f.source] :
                           f.source == TOK_IDS ? "tok_mask" : "act_mask";
        value = PyDict_GetItemString(columns, name);
        if (!value || !PyArray_CheckExact(value))
            Py_RETURN_NOTIMPLEMENTED;
        PyArrayObject *src = (PyArrayObject *)value;
        if (PyArray_TYPE(src) != types[f.kind] || PyArray_ITEMSIZE(src) != sizes[f.kind] ||
            !PyArray_ISNOTSWAPPED(src) || PyArray_ISWRITEABLE(src) || !PyArray_IS_C_CONTIGUOUS(src) ||
            PyArray_NDIM(src) != (f.tail == 1 ? 2 : 3) ||
            (f.tail != 1 && PyArray_DIM(src, 2) != f.tail) ||
            PyArray_DIM(src, 0) < 1 || PyArray_DIM(src, 0) > 1024 ||
            (rows && PyArray_DIM(src, 0) != rows))
            Py_RETURN_NOTIMPLEMENTED;
        rows = (int)PyArray_DIM(src, 0);
        npy_intp width = PyArray_DIM(src, 1);
        if (f.source == DENSE ? width != 128 : width < 0 || width > 64)
            Py_RETURN_NOTIMPLEMENTED;
        strides[i] = width * f.tail * sizes[f.kind];
        if (!snapshot_span(src, (uintptr_t)(rows * strides[i]), (uintptr_t)data, (uintptr_t)capacity))
            Py_RETURN_NOTIMPLEMENTED;
        sources[i] = (const unsigned char *)PyArray_DATA(src);
        npy_intp max_width = f.stride / f.tail / (f.kind == COPY_F32 ? 4 : f.kind == COPY_MASK ? 1 : 8);
        lengths[i] = width < max_width ? width : max_width;
    }
    Py_ssize_t n = PyList_GET_SIZE(indices);
    int ids[1024];
    if (n > count)
        Py_RETURN_NOTIMPLEMENTED;
    for (Py_ssize_t i = 0; i < n; ++i)
        if (!bounded_int(PyList_GET_ITEM(indices, i), 0, rows - 1, &ids[i]))
            Py_RETURN_NOTIMPLEMENTED;

    for (int i = 0; i < nf; ++i) {
        PackField f = targets[i];
        npy_intp used = lengths[i] * f.tail * (f.kind == COPY_F32 ? 4 : f.kind == COPY_MASK ? 1 : 8);
        for (Py_ssize_t j = 0; j < n; ++j) {
            const unsigned char *src = sources[i] + ids[j] * strides[i];
            unsigned char *dst = f.data + j * f.stride;
            if (f.kind == COPY_MASK)
                memcpy(dst, src, (size_t)used);
            else
                pack_field(f, (WireArray){src, lengths[i]}, j);
            if (used < f.stride)
                memset(dst + used, 0, (size_t)(f.stride - used));
        }
        memset(f.data + n * f.stride, 0, (size_t)((count - n) * f.stride));
    }
    Py_RETURN_TRUE;
}

static PyMethodDef methods[] = {
    {"try_gather", (PyCFunction)(void (*)(void))try_gather, METH_FASTCALL, NULL},
    {"decode_slim", (PyCFunction)(void (*)(void))decode_slim, METH_FASTCALL, NULL},
    {"try_validate", (PyCFunction)(void (*)(void))try_validate, METH_FASTCALL, NULL},
    {"try_pack", (PyCFunction)(void (*)(void))try_pack, METH_FASTCALL, NULL},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "_autostone_native_validate_v6", NULL, -1, methods,
    NULL, NULL, NULL, NULL,
};

PyMODINIT_FUNC PyInit__autostone_native_validate_v6(void)
{
    if (_import_array() < 0 || PyType_Ready(&SlimType) < 0)
        return NULL;
    return PyModule_Create(&definition);
}
