/* SPDX-License-Identifier: MIT
 * CPython stable ABI bridge. Python handles NumPy shapes and dtypes. Only
 * immutable bytes cross this boundary, in native binary64 or int32 order.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>

#include "slatetide.h"

enum operation { EXPOSE, PULLBACK, SAMPLE, RATIO };
enum { REPORT = 5 };

static int queries(const char *input, Py_ssize_t bytes, Py_ssize_t batch,
                   int op, Py_ssize_t stride, Py_ssize_t *count,
                   Py_ssize_t *output_bytes) {
    if (op == EXPOSE && bytes == 0) {
        Py_ssize_t row = stride + REPORT * (Py_ssize_t)sizeof(double);
        if (batch > PY_SSIZE_T_MAX / row) return 0;
        *output_bytes = batch * row;
        return 1;
    }
    if (op == PULLBACK && bytes == batch * stride) {
        *output_bytes = bytes;
        return 1;
    }
    if (op == SAMPLE && bytes % (3 * sizeof(double)) == 0) {
        Py_ssize_t samples = bytes / (3 * sizeof(double));
        if (samples % batch != 0) return 0;
        *count = samples / batch;
        *output_bytes = samples * (3 * sizeof(int32_t));
        return 1;
    }
    if (op == RATIO && bytes % (4 * sizeof(int32_t)) == 0) {
        *count = bytes / (4 * sizeof(int32_t));
        *output_bytes = *count * sizeof(double);
        int32_t last = 0;
        for (Py_ssize_t i = 0; i < *count; ++i) {
            int32_t index;
            memcpy(&index, input + i * 4 * sizeof(index), sizeof(index));
            if (index < last || index >= batch) return 0;
            last = index;
        }
        return 1;
    }
    return 0;
}

static int compute(int op, int n, double budget, double base, const char *scores,
                   const char *input, char *output, Py_ssize_t batch, Py_ssize_t count,
                   st_column *work, double *x, double *y) {
    Py_ssize_t position = 0;
    size_t stride = (size_t)3 * n * sizeof(double);
    for (Py_ssize_t i = 0; i < batch; ++i) {
        st_plan plan;
        st_policy p;
        memcpy(x, scores, stride);
        scores += stride;
        int code = st_prepare(&plan, n, x, work);
        if (code != ST_OK) return code;
        code = st_solve(&plan, budget, base, &p);
        if (code != ST_OK) return code;
        if (op == RATIO) {
            while (position < count) {
                int32_t q[4];
                memcpy(q, input, sizeof(q));
                if (q[0] != i) break;
                double value = st_ratio(&plan, &p, q[1], q[2], q[3]);
                memcpy(output, &value, sizeof(value));
                output += sizeof(value);
                input += sizeof(q);
                ++position;
            }
            continue;
        }
        if (op == PULLBACK) {
            memcpy(x, input, stride);
            input += stride;
            code = st_pullback(&plan, &p, x, y);
        } else {
            code = st_exposure(&plan, &p, y);
        }
        if (code != ST_OK) return code;
        if (op == SAMPLE) {
            for (Py_ssize_t j = 0; j < count; ++j) {
                double u[3];
                int indices[3];
                memcpy(u, input, sizeof(u));
                input += sizeof(u);
                code = st_sample(&plan, &p, y, u, indices);
                if (code != ST_OK) return code;
                int32_t out[3] = {indices[0], indices[1], indices[2]};
                memcpy(output, out, sizeof(out));
                output += sizeof(out);
            }
        } else {
            memcpy(output, y, stride);
            output += stride;
            if (op == EXPOSE) {
                double info[REPORT] = {p.mode, p.passes, p.active, st_divergence(&plan, &p),
                                       st_peak(&plan, &p)};
                memcpy(output, info, sizeof(info));
                output += sizeof(info);
            }
        }
    }
    return ST_OK;
}

static PyObject *run(PyObject *self, PyObject *args) {
    (void)self;
    int op, n;
    double budget, base;
    PyObject *sx, *sq;
    if (!PyArg_ParseTuple(args, "iiddSS:run", &op, &n, &budget, &base, &sx, &sq)) return NULL;
    char *scores, *input;
    Py_ssize_t size, bytes;
    if (PyBytes_AsStringAndSize(sx, &scores, &size) < 0 ||
        PyBytes_AsStringAndSize(sq, &input, &bytes) < 0) return NULL;

    if (n < 3 || n > ST_MAX_ITEMS) {
        PyErr_SetString(PyExc_ValueError, st_error(ST_SHAPE));
        return NULL;
    }
    Py_ssize_t stride = 3 * n * sizeof(double);
    Py_ssize_t batch = size / stride;
    Py_ssize_t count = 0, output_bytes = 0;
    if (batch <= 0 || size % stride != 0 ||
        !queries(input, bytes, batch, op, stride, &count, &output_bytes)) {
        PyErr_SetString(PyExc_ValueError, "inconsistent native buffers or operation");
        return NULL;
    }

    PyObject *result = PyBytes_FromStringAndSize(NULL, output_bytes);
    if (!result) return NULL;
    char *output = PyBytes_AsString(result);
    st_column *work = PyMem_Malloc((size_t)n * sizeof(*work));
    double *data = PyMem_Malloc(2 * (size_t)stride);
    if (!work || !data) {
        PyMem_Free(work);
        PyMem_Free(data);
        Py_DECREF(result);
        return PyErr_NoMemory();
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = compute(op, n, budget, base, scores, input, output, batch, count, work,
                 data, data + 3 * n);
    Py_END_ALLOW_THREADS
    PyMem_Free(work);
    PyMem_Free(data);
    if (rc != ST_OK) {
        Py_DECREF(result);
        PyErr_SetString(rc == ST_NUMERICS ? PyExc_ArithmeticError : PyExc_ValueError,
                        st_error(rc));
        return NULL;
    }
    return result;
}

static PyObject *dist2(PyObject *self, PyObject *args) {
    (void)self;
    int n;
    double budgets[2], bases[2];
    PyObject *sx[2];
    if (!PyArg_ParseTuple(args, "iddSddS:dist2", &n, &budgets[0], &bases[0], &sx[0],
                          &budgets[1], &bases[1], &sx[1])) return NULL;
    if (n < 3 || n > ST_MAX_ITEMS) {
        PyErr_SetString(PyExc_ValueError, st_error(ST_SHAPE));
        return NULL;
    }
    Py_ssize_t stride = 3 * n * sizeof(double);
    Py_ssize_t size[2];
    char *input[2];
    for (int side = 0; side < 2; ++side) {
        if (PyBytes_AsStringAndSize(sx[side], &input[side], &size[side]) < 0) return NULL;
    }
    if (size[0] == 0 || size[0] != size[1] || size[0] % stride != 0) {
        PyErr_SetString(PyExc_ValueError, "inconsistent native score buffers");
        return NULL;
    }
    Py_ssize_t batch = size[0] / stride;
    PyObject *result = PyBytes_FromStringAndSize(NULL, batch * sizeof(double));
    if (!result) return NULL;
    char *output = PyBytes_AsString(result);
    st_column *w = PyMem_Malloc(2 * (size_t)n * sizeof(*w));
    st_node *tree = PyMem_Malloc(2 * (size_t)n * sizeof(*tree));
    double *x = PyMem_Malloc((size_t)stride);
    if (!w || !tree || !x) {
        PyMem_Free(w);
        PyMem_Free(tree);
        PyMem_Free(x);
        Py_DECREF(result);
        return PyErr_NoMemory();
    }
    int rc = ST_OK;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < batch; ++i) {
        st_plan plan[2];
        st_policy p[2];
        for (int side = 0; side < 2; ++side) {
            memcpy(x, input[side], (size_t)stride);
            input[side] += stride;
            rc = st_prepare(&plan[side], n, x, w + side * n);
            if (rc != ST_OK) break;
            rc = st_solve(&plan[side], budgets[side], bases[side], &p[side]);
            if (rc != ST_OK) break;
        }
        if (rc != ST_OK) break;
        double d;
        rc = st_dist2(&plan[0], &p[0], &plan[1], &p[1], tree, &d);
        if (rc != ST_OK) break;
        memcpy(output, &d, sizeof(d));
        output += sizeof(d);
    }
    Py_END_ALLOW_THREADS
    PyMem_Free(w);
    PyMem_Free(tree);
    PyMem_Free(x);
    if (rc != ST_OK) {
        Py_DECREF(result);
        PyErr_SetString(rc == ST_NUMERICS ? PyExc_ArithmeticError : PyExc_ValueError,
                        st_error(rc));
        return NULL;
    }
    return result;
}

static PyMethodDef methods[] = {
    {"dist2", dist2, METH_VARARGS, "Integrate a squared joint policy contrast."},
    {"run", run, METH_VARARGS, "Apply the policy kernel to a batch of score matrices."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_core", NULL, -1, methods, NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__core(void) {
    return PyModule_Create(&module);
}
