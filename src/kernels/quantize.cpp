#include "kernels/quantize.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace llmserve {

namespace {

inline void QuantizeBlock32(const float* src, int valid_len, float* out_scale, int8_t* out_q) {
#if defined(__AVX2__)
  if (valid_len == kQuantGroupSize) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 v0 = _mm256_loadu_ps(src);
    __m256 v1 = _mm256_loadu_ps(src + 8);
    __m256 v2 = _mm256_loadu_ps(src + 16);
    __m256 v3 = _mm256_loadu_ps(src + 24);

    __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
    __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
    __m256 m = _mm256_max_ps(m01, m23);

    __m128 hi = _mm256_extractf128_ps(m, 1);
    __m128 lo = _mm256_castps256_ps128(m);
    __m128 m128 = _mm_max_ps(lo, hi);
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    float amax = _mm_cvtss_f32(m128);

    if (amax == 0.0f) {
      *out_scale = 0.0f;
      std::memset(out_q, 0, kQuantGroupSize);
      return;
    }

    float scale = amax / 127.0f;
    float inv_scale = 127.0f / amax;
    *out_scale = scale;

    __m256 vinv = _mm256_set1_ps(inv_scale);
    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv));
    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv));
    __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv));
    __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv));

    // Pack int32 -> int16 -> int8 while preserving lane order across 128-bit lanes.
    __m256i s01 = _mm256_packs_epi32(i0, i1);
    s01 = _mm256_permute4x64_epi64(s01, 0xD8);
    __m256i s23 = _mm256_packs_epi32(i2, i3);
    s23 = _mm256_permute4x64_epi64(s23, 0xD8);

    __m256i b0123 = _mm256_packs_epi16(s01, s23);
    b0123 = _mm256_permute4x64_epi64(b0123, 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_q), b0123);
    return;
  }
#endif

  float amax = 0.0f;
  for (int i = 0; i < valid_len; ++i) {
    amax = std::max(amax, std::fabs(src[i]));
  }
  if (amax == 0.0f) {
    *out_scale = 0.0f;
    std::memset(out_q, 0, kQuantGroupSize);
    return;
  }
  float scale = amax / 127.0f;
  float inv_scale = 127.0f / amax;
  *out_scale = scale;
  for (int i = 0; i < valid_len; ++i) {
    int v = static_cast<int>(std::nearbyint(src[i] * inv_scale));
    v = std::clamp(v, -127, 127);
    out_q[i] = static_cast<int8_t>(v);
  }
  for (int i = valid_len; i < kQuantGroupSize; ++i) {
    out_q[i] = 0;
  }
}

}  // namespace

QuantizedTensor QuantizeMatrixQ8(const float* src, int rows, int cols) {
  QuantizedTensor out;
  out.rows = rows;
  out.cols = cols;
  out.blocks_per_row = (cols + kQuantGroupSize - 1) / kQuantGroupSize;
  out.scales.resize(static_cast<size_t>(rows) * out.blocks_per_row);
  out.quants.resize(static_cast<size_t>(rows) * out.blocks_per_row * kQuantGroupSize);

  for (int r = 0; r < rows; ++r) {
    const float* row_src = src + static_cast<size_t>(r) * cols;
    float* row_scales = out.scales.data() + static_cast<size_t>(r) * out.blocks_per_row;
    int8_t* row_quants = out.quants.data() + static_cast<size_t>(r) * out.blocks_per_row * kQuantGroupSize;

    for (int b = 0; b < out.blocks_per_row; ++b) {
      int offset = b * kQuantGroupSize;
      int valid = std::min(kQuantGroupSize, cols - offset);
      QuantizeBlock32(row_src + offset, valid, &row_scales[b], row_quants + b * kQuantGroupSize);
    }
  }
  return out;
}

void QuantizeVectorQ8(const float* x, int cols, QuantizedVector* out) {
  out->ResizeFor(cols);
  for (int b = 0; b < out->num_blocks; ++b) {
    int offset = b * kQuantGroupSize;
    int valid = std::min(kQuantGroupSize, cols - offset);
    QuantizeBlock32(x + offset, valid, &out->scales[static_cast<size_t>(b)],
                    out->quants.data() + static_cast<size_t>(b) * kQuantGroupSize);
  }
}

void DequantizeMatrixQ8(const QuantizedTensor& q, float* dst) {
  for (int r = 0; r < q.rows; ++r) {
    const float* scales = q.RowScales(r);
    const int8_t* quants = q.RowQuants(r);
    float* row_dst = dst + static_cast<size_t>(r) * q.cols;
    for (int b = 0; b < q.blocks_per_row; ++b) {
      float s = scales[b];
      int offset = b * kQuantGroupSize;
      int valid = std::min(kQuantGroupSize, q.cols - offset);
      for (int i = 0; i < valid; ++i) {
        row_dst[offset + i] = static_cast<float>(quants[b * kQuantGroupSize + i]) * s;
      }
    }
  }
}

}  // namespace llmserve
