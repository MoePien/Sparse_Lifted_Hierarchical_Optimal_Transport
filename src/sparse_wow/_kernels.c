#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
#include <intrin.h>
#endif


static int get_array(
    PyObject *object, Py_buffer *view, int dimensions, char format,
    size_t item_size, int writable
) {
    int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (writable) {
        flags |= PyBUF_WRITABLE;
    }
    if (PyObject_GetBuffer(object, view, flags) < 0) {
        return -1;
    }
    if (view->ndim != dimensions || view->itemsize != (Py_ssize_t)item_size ||
        view->format == NULL || view->format[0] != format ||
        view->format[1] != '\0' || (uintptr_t)view->buf % item_size != 0) {
        PyErr_SetString(PyExc_ValueError, "expected aligned, contiguous native arrays");
        return -1;
    }
    return 0;
}


static void release_arrays(Py_buffer *views, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (views[i].obj != NULL) {
            PyBuffer_Release(&views[i]);
        }
    }
}


/* The caller passes a nonzero word. */
static unsigned int first_set_bit(uint64_t word) {
#if defined(__clang__) || defined(__GNUC__)
    return (unsigned int)__builtin_ctzll(word);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long bit;
    _BitScanForward64(&bit, word);
    return (unsigned int)bit;
#else
    unsigned int bit = 0;
    while ((word & 1) == 0) {
        word >>= 1;
        ++bit;
    }
    return bit;
#endif
}


/*
 * Each projection proposes one target per source point. Build the sorted CSR
 * union a row at a time with a reusable bitmap, and score each distinct edge.
 */
static Py_ssize_t build_graph(
    Py_ssize_t points, Py_ssize_t dimension, Py_ssize_t slices,
    const double *source, const double *target,
    const int32_t *ranks, const int32_t *order,
    int32_t *pointers, int32_t *columns, double *costs, double *weights,
    uint64_t *bits, Py_ssize_t words
) {
    Py_ssize_t count = 0;
    double maximum = 0.0;
    pointers[0] = 0;
    for (Py_ssize_t row = 0; row < points; ++row) {
        Py_ssize_t first_word = words - 1;
        Py_ssize_t last_word = 0;
        for (Py_ssize_t slice = 0; slice < slices; ++slice) {
            const Py_ssize_t start = slice * points;
            const int32_t rank = ranks[start + row];
            if (rank < 0 || rank >= points) {
                return -1;
            }
            const int32_t column = order[start + rank];
            if (column < 0 || column >= points) {
                return -1;
            }
            const Py_ssize_t word = column / 64;
            bits[word] |= UINT64_C(1) << (column % 64);
            first_word = word < first_word ? word : first_word;
            last_word = word > last_word ? word : last_word;
        }

        const double *x = source + row * dimension;
        for (Py_ssize_t word = first_word; word <= last_word; ++word) {
            uint64_t candidates = bits[word];
            bits[word] = 0;
            while (candidates != 0) {
                const int32_t column = (int32_t)(word * 64 + first_set_bit(candidates));
                const double *y = target + (Py_ssize_t)column * dimension;
                double cost = 0.0;
                for (Py_ssize_t axis = 0; axis < dimension; ++axis) {
                    const double delta = x[axis] - y[axis];
                    cost += delta * delta;
                }
                if (!isfinite(cost)) {
                    return -2;
                }
                columns[count] = column;
                costs[count] = cost;
                maximum = cost > maximum ? cost : maximum;
                ++count;
                candidates &= candidates - 1;
            }
        }
        pointers[row + 1] = (int32_t)count;
    }

    if (count != points && (uint64_t)count != (uint64_t)points * (uint64_t)points) {
        /* Match the integer-valued weights used by the Python/SciPy path. */
        const double bins = (double)((UINT64_C(1) << 48) / (uint64_t)points);
        for (Py_ssize_t edge = 0; edge < count; ++edge) {
            weights[edge] = maximum == 0.0 ? 1.0 : nearbyint((costs[edge] / maximum) * bins) + 1.0;
        }
    }
    return count;
}


static PyObject *inner_graph(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *arrays[8];
    Py_buffer views[8] = {{0}};
    PyObject *result = NULL;
    if (!PyArg_UnpackTuple(args, "inner_graph", 8, 8, &arrays[0], &arrays[1], &arrays[2],
                          &arrays[3], &arrays[4], &arrays[5], &arrays[6], &arrays[7])) {
        return NULL;
    }
    for (size_t i = 0; i < 8; ++i) {
        const int integers = i >= 2 && i <= 5;
        if (get_array(arrays[i], &views[i], i < 4 ? 2 : 1,
                      integers ? 'i' : 'd', integers ? sizeof(int32_t) : sizeof(double),
                      i >= 4) < 0) {
            goto done;
        }
    }

    const Py_ssize_t points = views[0].shape[0];
    const Py_ssize_t dimension = views[0].shape[1];
    const Py_ssize_t slices = views[2].shape[0];
    const Py_ssize_t degree = points < slices ? points : slices;
    if (points <= 0 || dimension <= 0 || slices <= 0 ||
        points > INT32_MAX / degree || points == PY_SSIZE_T_MAX ||
        views[1].shape[0] != points || views[1].shape[1] != dimension ||
        views[2].shape[1] != points ||
        views[3].shape[0] != slices || views[3].shape[1] != points ||
        views[4].shape[0] != points + 1 || views[5].shape[0] < points * degree ||
        views[6].shape[0] < points * degree || views[7].shape[0] < points * degree) {
        PyErr_SetString(PyExc_ValueError, "incompatible point, rank, or CSR array sizes");
        goto done;
    }

    const Py_ssize_t words = (points - 1) / 64 + 1;
    uint64_t *bits = PyMem_Calloc((size_t)words, sizeof(*bits));
    if (bits == NULL) {
        PyErr_NoMemory();
        goto done;
    }
    Py_ssize_t count;
    Py_BEGIN_ALLOW_THREADS
    count = build_graph(points, dimension, slices, views[0].buf, views[1].buf,
                        views[2].buf, views[3].buf, views[4].buf, views[5].buf,
                        views[6].buf, views[7].buf, bits, words);
    Py_END_ALLOW_THREADS
    PyMem_Free(bits);
    if (count == -1) {
        PyErr_SetString(PyExc_ValueError, "rank or target index out of bounds");
    } else if (count == -2) {
        PyErr_SetString(PyExc_ValueError, "squared distances overflowed; rescale point coordinates");
    } else {
        result = PyLong_FromSsize_t(count);
    }

done:
    release_arrays(views, 8);
    return result;
}


static PyObject *selected_costs(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *arrays[5];
    Py_buffer views[5] = {{0}};
    PyObject *result = NULL;
    if (!PyArg_UnpackTuple(args, "selected_costs", 5, 5, &arrays[0], &arrays[1],
                          &arrays[2], &arrays[3], &arrays[4])) {
        return NULL;
    }
    for (size_t i = 0; i < 5; ++i) {
        const int integers = i != 2 && i != 4;
        if (get_array(arrays[i], &views[i], 1, integers ? 'i' : 'd',
                      integers ? sizeof(int32_t) : sizeof(double), i == 4) < 0) {
            goto done;
        }
    }
    const Py_ssize_t points = views[3].shape[0];
    const Py_ssize_t edges = views[1].shape[0];
    if (points == PY_SSIZE_T_MAX || views[0].shape[0] != points + 1 ||
        views[2].shape[0] != edges || views[4].shape[0] != points) {
        PyErr_SetString(PyExc_ValueError, "incompatible assignment or CSR array sizes");
        goto done;
    }

    const int32_t *pointers = views[0].buf;
    const int32_t *columns = views[1].buf;
    const double *costs = views[2].buf;
    const int32_t *assignment = views[3].buf;
    double *selected = views[4].buf;
    for (Py_ssize_t row = 0; row < points; ++row) {
        Py_ssize_t start = pointers[row];
        Py_ssize_t end = pointers[row + 1];
        if (start < 0 || start >= end || end > edges) {
            PyErr_SetString(PyExc_ValueError, "invalid CSR row pointers");
            goto done;
        }
        const int32_t column = assignment[row];
        while (start < end) {
            const Py_ssize_t middle = start + (end - start) / 2;
            if (columns[middle] < column) {
                start = middle + 1;
            } else {
                end = middle;
            }
        }
        if (start == pointers[row + 1] || columns[start] != column) {
            PyErr_SetString(PyExc_ValueError, "assignment uses an edge outside the support");
            goto done;
        }
        selected[row] = costs[start];
    }
    result = Py_NewRef(Py_None);

done:
    release_arrays(views, 5);
    return result;
}


static PyMethodDef methods[] = {
    {"inner_graph", inner_graph, METH_VARARGS, "Build and score a union of sliced point matchings."},
    {"selected_costs", selected_costs, METH_VARARGS, "Look up the original costs of selected edges."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "_kernels",
    "Native kernels for sliced-support WoW.",
    -1,
    methods,
    NULL,
    NULL,
    NULL,
    NULL,
};

PyMODINIT_FUNC PyInit__kernels(void) {
    return PyModule_Create(&module);
}
