import ctypes
import os
import platform
from pathlib import Path
import numpy as np

def _get_lib_name(base: str = "zigtorch") -> str:
    system = platform.system()
    if system == "Windows":
        return f"{base}.dll"
    if system == "Darwin":
        return f"lib{base}.dylib"
    return f"lib{base}.so"

def _get_lib_path() -> str:
    lib_name = _get_lib_name()
    here = Path(__file__).resolve().parent
    candidates = [
        here / lib_name,
        here.parent.parent / "zig-out" / "lib" / lib_name,
        Path.cwd() / "zig-out" / "lib" / lib_name,
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    raise FileNotFoundError(f"Could not find {lib_name} in {candidates}")

_lib = ctypes.CDLL(_get_lib_path())

_lib.zigtorch_matrix_multiply.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
]
_lib.zigtorch_matrix_multiply.restype = None

_lib.zigtorch_tensor_add.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t,
]
_lib.zigtorch_tensor_add.restype = None

_lib.zigtorch_tensor_add_strided.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_ssize_t),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_ssize_t),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_ssize_t),
]
_lib.zigtorch_tensor_add_strided.restype = ctypes.c_int32

_lib.zigtorch_tensor_matmul_strided.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_ssize_t),
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_ssize_t),
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_ssize_t),
]
_lib.zigtorch_tensor_matmul_strided.restype = ctypes.c_int32

_lib.zigtorch_tensor_mul.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t,
]
_lib.zigtorch_tensor_mul.restype = None

_lib.zigtorch_relu.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t,
]
_lib.zigtorch_relu.restype = None

_lib.zigtorch_version.argtypes = []
_lib.zigtorch_version.restype = ctypes.c_char_p

def version() -> str:
    return _lib.zigtorch_version().decode("utf-8")

def _to_ctypes_array(seq, ctype):
    return (ctype * len(seq))(*seq)

def matrix_multiply(a, b):
    a_arr = np.asarray(a, dtype=np.float32)
    b_arr = np.asarray(b, dtype=np.float32)

    if a_arr.ndim != 2 or b_arr.ndim != 2:
        raise ValueError("Inputs must be 2D matrices")
    if a_arr.shape[1] != b_arr.shape[0]:
        raise ValueError(f"Matrix dimensions do not match: {a_arr.shape} vs {b_arr.shape}")

    m, k = a_arr.shape
    _, n = b_arr.shape
    c_arr = np.empty((m, n), dtype=np.float32)

    a_strides_elem = [s // 4 for s in a_arr.strides]
    b_strides_elem = [s // 4 for s in b_arr.strides]
    c_strides_elem = [s // 4 for s in c_arr.strides]

    a_shape_c = _to_ctypes_array(a_arr.shape, ctypes.c_size_t)
    a_strides_c = _to_ctypes_array(a_strides_elem, ctypes.c_ssize_t)
    b_shape_c = _to_ctypes_array(b_arr.shape, ctypes.c_size_t)
    b_strides_c = _to_ctypes_array(b_strides_elem, ctypes.c_ssize_t)
    c_shape_c = _to_ctypes_array(c_arr.shape, ctypes.c_size_t)
    c_strides_c = _to_ctypes_array(c_strides_elem, ctypes.c_ssize_t)

    res = _lib.zigtorch_tensor_matmul_strided(
        a_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        a_shape_c,
        a_strides_c,
        b_shape_c,
        b_strides_c,
        c_shape_c,
        c_strides_c,
    )
    if res != 0:
        raise ValueError(f"Error in zigtorch_tensor_matmul_strided: {res}")
    return c_arr

def tensor_add(a, b):
    a_arr = np.asarray(a, dtype=np.float32)
    b_arr = np.asarray(b, dtype=np.float32)

    try:
        out_shape = np.broadcast(a_arr, b_arr).shape
    except ValueError as e:
        raise ValueError(f"Tensors cannot be broadcasted together: {e}")

    out = np.empty(out_shape, dtype=np.float32)

    a_strides_elem = [s // 4 for s in a_arr.strides]
    b_strides_elem = [s // 4 for s in b_arr.strides]
    out_strides_elem = [s // 4 for s in out.strides]

    a_shape_c = _to_ctypes_array(a_arr.shape, ctypes.c_size_t)
    a_strides_c = _to_ctypes_array(a_strides_elem, ctypes.c_ssize_t)
    b_shape_c = _to_ctypes_array(b_arr.shape, ctypes.c_size_t)
    b_strides_c = _to_ctypes_array(b_strides_elem, ctypes.c_ssize_t)
    out_shape_c = _to_ctypes_array(out.shape, ctypes.c_size_t)
    out_strides_c = _to_ctypes_array(out_strides_elem, ctypes.c_ssize_t)

    res = _lib.zigtorch_tensor_add_strided(
        a_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        a_arr.ndim,
        a_shape_c,
        a_strides_c,
        b_arr.ndim,
        b_shape_c,
        b_strides_c,
        out.ndim,
        out_shape_c,
        out_strides_c,
    )
    if res != 0:
        raise ValueError(f"Error in zigtorch_tensor_add_strided: {res}")
    return out

def tensor_mul(a, b):
    a_arr = np.asarray(a, dtype=np.float32)
    b_arr = np.asarray(b, dtype=np.float32)
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"Shapes must match for tensor_mul: {a_arr.shape} vs {b_arr.shape}")
    out = np.empty_like(a_arr)
    _lib.zigtorch_tensor_mul(
        a_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        a_arr.size,
    )
    return out

def relu(x):
    x_arr = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x_arr)
    _lib.zigtorch_relu(
        x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_arr.size,
    )
    return out