#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace llmserve {

// Group-wise symmetric INT8 quantization (Q8_0): 32 weights share one FP32 scale.
// Storage per 32 weights = 4B scale + 32B int8 = 36B (vs 128B in FP32 -> 3.56x compression).
constexpr int kQuantGroupSize = 32;

struct QuantizedTensor {
  int rows = 0;
  int cols = 0;
  int blocks_per_row = 0;
  std::vector<float> scales;   // [rows * blocks_per_row]
  std::vector<int8_t> quants;  // [rows * blocks_per_row * kQuantGroupSize]

  bool empty() const { return quants.empty(); }

  size_t MemoryBytes() const {
    return scales.size() * sizeof(float) + quants.size() * sizeof(int8_t);
  }

  const float* RowScales(int r) const {
    return scales.data() + static_cast<size_t>(r) * blocks_per_row;
  }

  const int8_t* RowQuants(int r) const {
    return quants.data() + static_cast<size_t>(r) * blocks_per_row * kQuantGroupSize;
  }
};

// Dynamic activation buffer quantized once per MatVec call and reused across all rows.
struct QuantizedVector {
  int size = 0;
  int num_blocks = 0;
  std::vector<float> scales;   // [num_blocks]
  std::vector<int8_t> quants;  // [num_blocks * kQuantGroupSize]

  void ResizeFor(int cols) {
    size = cols;
    num_blocks = (cols + kQuantGroupSize - 1) / kQuantGroupSize;
    if (static_cast<int>(scales.size()) < num_blocks) {
      scales.resize(static_cast<size_t>(num_blocks));
      quants.resize(static_cast<size_t>(num_blocks) * kQuantGroupSize);
    }
  }
};

// Quantizes a row-major [rows, cols] FP32 matrix into Q8_0 format.
QuantizedTensor QuantizeMatrixQ8(const float* src, int rows, int cols);

// Quantizes a single 1D FP32 activation vector into `out` (zero-alloc after warmup).
void QuantizeVectorQ8(const float* x, int cols, QuantizedVector* out);

// Dequantizes a Q8_0 matrix back to FP32 (used by numerical accuracy tests).
void DequantizeMatrixQ8(const QuantizedTensor& q, float* dst);

}  // namespace llmserve
