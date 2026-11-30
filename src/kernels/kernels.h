#pragma once

#include <cstddef>

#include "kernels/quantize.h"
#include "llmserve/config.h"
#include "util/thread_pool.h"

namespace llmserve::kernels {

// Returns the concrete SIMD backend selected when BackendKind::kAuto is requested.
BackendKind ResolveBackend(BackendKind requested, bool has_int8_weights);

// Returns a human-readable ISA tag, e.g. "AVX2+FMA", "ARM64-NEON", or "Scalar".
const char* HostSimdArch();

// Root-Mean-Square Layer Normalization: out[i] = x[i] * weight[i] / sqrt(mean(x^2) + eps)
void RmsNorm(float* out, const float* x, const float* weight, int size, float eps, BackendKind backend);

// Rotary Positional Embedding (RoPE) applied in-place to query `q` [dim] and key `k` [kv_dim].
void ApplyRoPE(float* q, float* k, int dim, int kv_dim, int head_dim, int pos, float rope_theta);

// Numerically stable in-place softmax over `x[0..size)`.
void Softmax(float* x, int size);

// SwiGLU activation: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
void SwiGLU(float* out, const float* gate, const float* up, int size);

// Elementwise residual accumulate: y[i] += x[i]
void Accumulate(float* y, const float* x, int size);

// Dot product between two FP32 vectors of length `n`.
float DotFp32(const float* a, const float* b, int n, BackendKind backend);

// Matrix-vector multiply: out[rows] = W[rows, cols] * x[cols] (FP32 weights).
void MatVecFp32(float* out, const float* w, const float* x, int rows, int cols,
                BackendKind backend, ThreadPool* pool = nullptr);

// Matrix-vector multiply: out[rows] = W_q8[rows, cols] * x_q8[cols] (Q8_0 INT8 weights).
void MatVecInt8(float* out, const QuantizedTensor& w, const QuantizedVector& x_q8,
                BackendKind backend, ThreadPool* pool = nullptr);

}  // namespace llmserve::kernels
