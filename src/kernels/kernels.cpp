#include "kernels/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace llmserve::kernels {

namespace {

#if defined(__AVX2__)
inline float HorizontalSumAvx2(__m256 v) {
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 sum = _mm_add_ps(lo, hi);
  sum = _mm_hadd_ps(sum, sum);
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(sum);
}

inline float DotAvx2(const float* a, const float* b, int n) {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
  }
  acc0 = _mm256_add_ps(acc0, acc1);
  for (; i + 8 <= n; i += 8) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
  }
  float sum = HorizontalSumAvx2(acc0);
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

// Computes 4 row dot-products simultaneously to reuse `x` in YMM registers.
inline void MatVec4RowsAvx2Fp32(float* out, const float* r0, const float* r1,
                                const float* r2, const float* r3, const float* x, int cols) {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  int j = 0;
  for (; j + 8 <= cols; j += 8) {
    __m256 vx = _mm256_loadu_ps(x + j);
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + j), vx, acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + j), vx, acc1);
    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + j), vx, acc2);
    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + j), vx, acc3);
  }
  float s0 = HorizontalSumAvx2(acc0);
  float s1 = HorizontalSumAvx2(acc1);
  float s2 = HorizontalSumAvx2(acc2);
  float s3 = HorizontalSumAvx2(acc3);
  for (; j < cols; ++j) {
    float xv = x[j];
    s0 += r0[j] * xv;
    s1 += r1[j] * xv;
    s2 += r2[j] * xv;
    s3 += r3[j] * xv;
  }
  out[0] = s0;
  out[1] = s1;
  out[2] = s2;
  out[3] = s3;
}

// Computes 4 Q8_0 rows simultaneously with zero inner-loop horizontal reductions.
inline void MatVec4RowsAvx2Int8(float* out, const QuantizedTensor& w, int row_base,
                                const QuantizedVector& x) {
  const int blocks = w.blocks_per_row;
  const float* ws0 = w.RowScales(row_base + 0);
  const float* ws1 = w.RowScales(row_base + 1);
  const float* ws2 = w.RowScales(row_base + 2);
  const float* ws3 = w.RowScales(row_base + 3);

  const int8_t* wq0 = w.RowQuants(row_base + 0);
  const int8_t* wq1 = w.RowQuants(row_base + 1);
  const int8_t* wq2 = w.RowQuants(row_base + 2);
  const int8_t* wq3 = w.RowQuants(row_base + 3);

  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();

  for (int b = 0; b < blocks; ++b) {
    const int offset = b * kQuantGroupSize;
    const float xs = x.scales[static_cast<size_t>(b)];
    if (xs == 0.0f) continue;

    __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.quants.data() + offset));
    __m256i vx_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vx));
    __m256i vx_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vx, 1));

    auto accum_row = [&](const int8_t* wq, float ws, __m256& acc) {
      __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + offset));
      __m256i vw_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vw));
      __m256i vw_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vw, 1));
      __m256i sum32 = _mm256_add_epi32(_mm256_madd_epi16(vw_lo, vx_lo),
                                       _mm256_madd_epi16(vw_hi, vx_hi));
      acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum32), _mm256_set1_ps(ws * xs), acc);
    };

    accum_row(wq0, ws0[b], acc0);
    accum_row(wq1, ws1[b], acc1);
    accum_row(wq2, ws2[b], acc2);
    accum_row(wq3, ws3[b], acc3);
  }

  out[0] = HorizontalSumAvx2(acc0);
  out[1] = HorizontalSumAvx2(acc1);
  out[2] = HorizontalSumAvx2(acc2);
  out[3] = HorizontalSumAvx2(acc3);
}

inline float DotRowAvx2Int8(const QuantizedTensor& w, int r, const QuantizedVector& x) {
  const int blocks = w.blocks_per_row;
  const float* ws = w.RowScales(r);
  const int8_t* wq = w.RowQuants(r);
  __m256 acc = _mm256_setzero_ps();
  for (int b = 0; b < blocks; ++b) {
    const int offset = b * kQuantGroupSize;
    const float xs = x.scales[static_cast<size_t>(b)];
    if (xs == 0.0f) continue;
    __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.quants.data() + offset));
    __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + offset));
    __m256i sum32 = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(vw)),
                          _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vx))),
        _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(vw, 1)),
                          _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vx, 1))));
    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum32), _mm256_set1_ps(ws[b] * xs), acc);
  }
  return HorizontalSumAvx2(acc);
}

#elif defined(__ARM_NEON) || defined(__ARM_NEON__)

inline float DotNeon(const float* a, const float* b, int n) {
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
  }
  acc0 = vaddq_f32(acc0, acc1);
  float sum = vaddvq_f32(acc0);
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

inline float DotRowNeonInt8(const QuantizedTensor& w, int r, const QuantizedVector& x) {
  const int blocks = w.blocks_per_row;
  const float* ws = w.RowScales(r);
  const int8_t* wq = w.RowQuants(r);
  float total = 0.0f;
  for (int b = 0; b < blocks; ++b) {
    const int offset = b * kQuantGroupSize;
    int32x4_t isum = vdupq_n_s32(0);
    for (int lane = 0; lane < 32; lane += 8) {
      int8x8_t vw = vld1_s8(wq + offset + lane);
      int8x8_t vx = vld1_s8(x.quants.data() + offset + lane);
      int16x8_t prod = vmull_s8(vw, vx);
      isum = vpadalq_s16(isum, prod);
    }
    total += static_cast<float>(vaddvq_s32(isum)) * (ws[b] * x.scales[static_cast<size_t>(b)]);
  }
  return total;
}

#endif

inline float DotScalar(const float* a, const float* b, int n) {
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

inline float DotRowScalarInt8(const QuantizedTensor& w, int r, const QuantizedVector& x) {
  const int blocks = w.blocks_per_row;
  const float* ws = w.RowScales(r);
  const int8_t* wq = w.RowQuants(r);
  float sum = 0.0f;
  for (int b = 0; b < blocks; ++b) {
    int32_t block_dot = 0;
    const int offset = b * kQuantGroupSize;
    for (int i = 0; i < kQuantGroupSize; ++i) {
      block_dot += static_cast<int32_t>(wq[offset + i]) *
                   static_cast<int32_t>(x.quants[static_cast<size_t>(offset + i)]);
    }
    sum += static_cast<float>(block_dot) * (ws[b] * x.scales[static_cast<size_t>(b)]);
  }
  return sum;
}

}  // namespace

const char* HostSimdArch() {
#if defined(__AVX2__)
  return "AVX2+FMA";
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
  return "ARM64-NEON";
#else
  return "Scalar";
#endif
}

BackendKind ResolveBackend(BackendKind requested, bool has_int8_weights) {
  if (requested == BackendKind::kScalar) return BackendKind::kScalar;
  if (requested == BackendKind::kSimdInt8) {
    return has_int8_weights ? BackendKind::kSimdInt8 : BackendKind::kSimdFp32;
  }
  if (requested == BackendKind::kAuto) {
    return has_int8_weights ? BackendKind::kSimdInt8 : BackendKind::kSimdFp32;
  }
  return BackendKind::kSimdFp32;
}

float DotFp32(const float* a, const float* b, int n, BackendKind backend) {
  if (backend == BackendKind::kScalar) return DotScalar(a, b, n);
#if defined(__AVX2__)
  return DotAvx2(a, b, n);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
  return DotNeon(a, b, n);
#else
  return DotScalar(a, b, n);
#endif
}

void RmsNorm(float* out, const float* x, const float* weight, int size, float eps, BackendKind backend) {
  float ss = DotFp32(x, x, size, backend);
  float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(size) + eps);
#if defined(__AVX2__)
  if (backend != BackendKind::kScalar) {
    __m256 vscale = _mm256_set1_ps(inv_rms);
    int i = 0;
    for (; i + 8 <= size; i += 8) {
      __m256 vx = _mm256_loadu_ps(x + i);
      __m256 vw = _mm256_loadu_ps(weight + i);
      _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vscale), vw));
    }
    for (; i < size; ++i) out[i] = x[i] * inv_rms * weight[i];
    return;
  }
#endif
  for (int i = 0; i < size; ++i) {
    out[i] = x[i] * inv_rms * weight[i];
  }
}

void ApplyRoPE(float* q, float* k, int dim, int kv_dim, int head_dim, int pos, float rope_theta) {
  for (int i = 0; i < dim; i += 2) {
    int head_offset = i % head_dim;
    float freq = 1.0f / std::pow(rope_theta, static_cast<float>(head_offset) / static_cast<float>(head_dim));
    float angle = static_cast<float>(pos) * freq;
    float fcr = std::cos(angle);
    float fci = std::sin(angle);

    float q0 = q[i];
    float q1 = q[i + 1];
    q[i] = q0 * fcr - q1 * fci;
    q[i + 1] = q0 * fci + q1 * fcr;

    if (i < kv_dim) {
      float k0 = k[i];
      float k1 = k[i + 1];
      k[i] = k0 * fcr - k1 * fci;
      k[i + 1] = k0 * fci + k1 * fcr;
    }
  }
}

void Softmax(float* x, int size) {
  if (size <= 0) return;
  float max_val = x[0];
  for (int i = 1; i < size; ++i) {
    if (x[i] > max_val) max_val = x[i];
  }
  float sum = 0.0f;
  for (int i = 0; i < size; ++i) {
    x[i] = std::exp(x[i] - max_val);
    sum += x[i];
  }
  float inv_sum = sum > 0.0f ? (1.0f / sum) : 0.0f;
  for (int i = 0; i < size; ++i) {
    x[i] *= inv_sum;
  }
}

void SwiGLU(float* out, const float* gate, const float* up, int size) {
  for (int i = 0; i < size; ++i) {
    float g = gate[i];
    float silu = g / (1.0f + std::exp(-g));
    out[i] = silu * up[i];
  }
}

void Accumulate(float* y, const float* x, int size) {
#if defined(__AVX2__)
  int i = 0;
  for (; i + 8 <= size; i += 8) {
    _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(y + i), _mm256_loadu_ps(x + i)));
  }
  for (; i < size; ++i) y[i] += x[i];
#else
  for (int i = 0; i < size; ++i) y[i] += x[i];
#endif
}

void MatVecFp32(float* out, const float* w, const float* x, int rows, int cols,
                BackendKind backend, ThreadPool* pool) {
  auto compute_range = [&](int r_begin, int r_end) {
#if defined(__AVX2__)
    if (backend != BackendKind::kScalar) {
      int r = r_begin;
      for (; r + 4 <= r_end; r += 4) {
        MatVec4RowsAvx2Fp32(out + r,
                            w + static_cast<size_t>(r + 0) * cols,
                            w + static_cast<size_t>(r + 1) * cols,
                            w + static_cast<size_t>(r + 2) * cols,
                            w + static_cast<size_t>(r + 3) * cols,
                            x, cols);
      }
      for (; r < r_end; ++r) {
        out[r] = DotAvx2(w + static_cast<size_t>(r) * cols, x, cols);
      }
      return;
    }
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    if (backend != BackendKind::kScalar) {
      for (int r = r_begin; r < r_end; ++r) {
        out[r] = DotNeon(w + static_cast<size_t>(r) * cols, x, cols);
      }
      return;
    }
#endif
    for (int r = r_begin; r < r_end; ++r) {
      out[r] = DotScalar(w + static_cast<size_t>(r) * cols, x, cols);
    }
  };

  // Dispatch across worker threads when matrix footprint exceeds single-core L1/L2 sweet spot.
  if (pool != nullptr && pool->num_threads() > 1 && static_cast<int64_t>(rows) * cols >= 131072) {
    int grain = std::max(16, (rows + pool->num_threads() * 2 - 1) / (pool->num_threads() * 2));
    grain = (grain + 3) & ~3;
    pool->ParallelFor(rows, grain, compute_range);
  } else {
    compute_range(0, rows);
  }
}

void MatVecInt8(float* out, const QuantizedTensor& w, const QuantizedVector& x_q8,
                BackendKind backend, ThreadPool* pool) {
  auto compute_range = [&](int r_begin, int r_end) {
#if defined(__AVX2__)
    if (backend != BackendKind::kScalar) {
      int r = r_begin;
      for (; r + 4 <= r_end; r += 4) {
        MatVec4RowsAvx2Int8(out + r, w, r, x_q8);
      }
      for (; r < r_end; ++r) {
        out[r] = DotRowAvx2Int8(w, r, x_q8);
      }
      return;
    }
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    if (backend != BackendKind::kScalar) {
      for (int r = r_begin; r < r_end; ++r) {
        out[r] = DotRowNeonInt8(w, r, x_q8);
      }
      return;
    }
#endif
    for (int r = r_begin; r < r_end; ++r) {
      out[r] = DotRowScalarInt8(w, r, x_q8);
    }
  };

  if (pool != nullptr && pool->num_threads() > 1 &&
      static_cast<int64_t>(w.rows) * w.cols >= 524288) {
    int grain = std::max(32, (w.rows + pool->num_threads() * 2 - 1) / (pool->num_threads() * 2));
    grain = (grain + 3) & ~3;
    pool->ParallelFor(w.rows, grain, compute_range);
  } else {
    compute_range(0, w.rows);
  }
}

}  // namespace llmserve::kernels
