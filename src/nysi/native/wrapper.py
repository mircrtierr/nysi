"""
Native C/C++ SIMD Kernel Wrapper using ctypes with transparent Python/NumPy fallback.
"""

import ctypes
import os
import sys
from typing import Any
import numpy as np


class NativeEngine:
    """
    Native C/C++ Acceleration Wrapper.
    Attempts to load compiled SIMD C++ shared library via ctypes;
    falls back cleanly to NumPy reference functions if unavailable.
    """

    _lib: Any = None
    _is_available: bool = False

    @classmethod
    def _initialize_library(cls) -> None:
        if cls._is_available:
            return

        # Attempt locating compiled shared library
        lib_dir = os.path.dirname(os.path.abspath(__file__))
        possible_paths = [
            os.path.join(lib_dir, "libnysi_native.dll"),
            os.path.join(lib_dir, "libnysi_native.so"),
            os.path.join(lib_dir, "libnysi_native.dylib"),
            os.path.join(lib_dir, "cpp", "libnysi_native.dll"),
        ]

        for path in possible_paths:
            if os.path.exists(path):
                try:
                    cls._lib = ctypes.CDLL(path)
                    cls._setup_ctypes_signatures()
                    cls._is_available = True
                    break
                except Exception:
                    continue

    @classmethod
    def _setup_ctypes_signatures(cls) -> None:
        if cls._lib is None:
            return

        # nysi_native_matmul_f64(const double* A, const double* B, double* C, int M, int K, int N)
        cls._lib.nysi_native_matmul_f64.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        cls._lib.nysi_native_matmul_f64.restype = None

        # nysi_native_softmax_f64(const double* X, double* Y, int M, int N)
        cls._lib.nysi_native_softmax_f64.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_int,
        ]
        cls._lib.nysi_native_softmax_f64.restype = None

    @classmethod
    def is_available(cls) -> bool:
        """Returns True if C++ native SIMD shared library is compiled and loaded."""
        cls._initialize_library()
        return cls._is_available

    @classmethod
    def matmul(cls, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """
        Performs matrix multiplication A * B.
        Uses C++ SIMD kernel if available, otherwise falls back to np.matmul.
        """
        a_arr = np.asarray(A, dtype=np.float64)
        b_arr = np.asarray(B, dtype=np.float64)

        if cls.is_available() and cls._lib is not None and a_arr.ndim == 2 and b_arr.ndim == 2:
            M, K = a_arr.shape
            K_b, N = b_arr.shape
            if K != K_b:
                raise ValueError(f"Incompatible shapes for matmul: {a_arr.shape} and {b_arr.shape}")

            C = np.zeros((M, N), dtype=np.float64)
            a_ptr = a_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            b_ptr = b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            c_ptr = C.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

            cls._lib.nysi_native_matmul_f64(a_ptr, b_ptr, c_ptr, M, K, N)
            return C

        # Fallback to NumPy reference implementation
        return np.matmul(a_arr, b_arr)

    @classmethod
    def softmax(cls, X: np.ndarray) -> np.ndarray:
        """
        Performs row-wise Softmax over 2D input matrix X.
        Uses C++ SIMD kernel if available, otherwise falls back to NumPy reference.
        """
        x_arr = np.asarray(X, dtype=np.float64)

        if cls.is_available() and cls._lib is not None and x_arr.ndim == 2:
            M, N = x_arr.shape
            Y = np.zeros((M, N), dtype=np.float64)
            x_ptr = x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            y_ptr = Y.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

            cls._lib.nysi_native_softmax_f64(x_ptr, y_ptr, M, N)
            return Y

        # Fallback to NumPy reference implementation
        max_vals = np.max(x_arr, axis=-1, keepdims=True)
        e_x = np.exp(x_arr - max_vals)
        return e_x / np.sum(e_x, axis=-1, keepdims=True)
