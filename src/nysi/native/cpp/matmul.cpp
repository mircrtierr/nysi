/*
 * NYSI Native C++ SIMD Matrix Multiplication Reference Kernel
 * Standard C interface for ctypes dynamic loading.
 */

#include <cmath>
#include <cstddef>

extern "C" {

/**
 * Performs matrix multiplication C = A * B
 * A shape: (M, K)
 * B shape: (K, N)
 * C shape: (M, N)
 */
void nysi_native_matmul_f64(
    const double* A,
    const double* B,
    double* C,
    int M,
    int K,
    int N
) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double sum = 0.0;
            for (int k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

/**
 * Performs row-wise Softmax over 2D matrix X of shape (M, N)
 */
void nysi_native_softmax_f64(
    const double* X,
    double* Y,
    int M,
    int N
) {
    for (int i = 0; i < M; ++i) {
        // 1. Find max for numerical stability
        double max_val = X[i * N];
        for (int j = 1; j < N; ++j) {
            if (X[i * N + j] > max_val) {
                max_val = X[i * N + j];
            }
        }

        // 2. Exponentiate and sum
        double sum_exp = 0.0;
        for (int j = 0; j < N; ++j) {
            double exp_v = std::exp(X[i * N + j] - max_val);
            Y[i * N + j] = exp_v;
            sum_exp += exp_v;
        }

        // 3. Normalize
        for (int j = 0; j < N; ++j) {
            Y[i * N + j] /= sum_exp;
        }
    }
}

}
