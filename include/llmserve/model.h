#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "kernels/quantize.h"
#include "llmserve/config.h"
#include "llmserve/kv_cache.h"
#include "llmserve/status.h"
#include "util/mmap.h"
#include "util/thread_pool.h"

namespace llmserve {

// Per-worker reusable activation scratchpad so LlamaModel remains immutable and thread-safe.
struct ForwardScratch {
  std::vector<float> x;
  std::vector<float> xb;
  std::vector<float> xb2;
  std::vector<float> hb;
  std::vector<float> hb2;
  std::vector<float> q;
  std::vector<float> att;
  std::vector<float> rope_cos;
  std::vector<float> rope_sin;
  std::vector<int> block_ids;
  QuantizedVector q8_act;

  void EnsureCapacity(const ModelConfig& cfg);
};

// Zero-dependency Llama-2 family Transformer supporting both memory-mapped FP32 weights
// and group-wise symmetric INT8 (Q8_0) quantized weights over a PagedKVCache.
class LlamaModel {
 public:
  LlamaModel() = default;

  // Loads a llama2.c-format binary checkpoint via zero-copy mmap, optionally building Q8_0 weights.
  Status LoadCheckpoint(const std::string& path, bool build_int8_weights = true, ThreadPool* pool = nullptr);

  // Builds a small deterministic synthetic model in RAM for unit and integration tests.
  static std::unique_ptr<LlamaModel> BuildSyntheticForTesting(const ModelConfig& cfg,
                                                              bool build_int8_weights = true,
                                                              uint64_t seed = 12345);

  // Builds Q8_0 quantized weight matrices if not already built.
  void EnsureInt8Weights(ThreadPool* pool = nullptr);

  const ModelConfig& config() const { return cfg_; }
  bool has_int8_weights() const { return has_int8_; }
  size_t fp32_weight_bytes() const { return fp32_bytes_; }
  size_t int8_weight_bytes() const { return int8_bytes_; }

  // Executes one transformer token step at sequence position `pos`, writing K/V into `kv_cache`.
  // If `logits_out` is nullptr (e.g. intermediate prefill tokens), skips the final vocab head.
  Status Forward(int seq_id, int token, int pos, const std::vector<int>& seq_tokens_so_far,
                 PagedKVCache* kv_cache, ForwardScratch* scratch, BackendKind backend,
                 ThreadPool* pool, float* logits_out) const;

 private:
  struct LayerFp32 {
    const float* rms_att = nullptr;  // [dim]
    const float* wq = nullptr;       // [dim, dim]
    const float* wk = nullptr;       // [kv_dim, dim]
    const float* wv = nullptr;       // [kv_dim, dim]
    const float* wo = nullptr;       // [dim, dim]
    const float* rms_ffn = nullptr;  // [dim]
    const float* w1 = nullptr;       // [hidden_dim, dim]
    const float* w2 = nullptr;       // [dim, hidden_dim]
    const float* w3 = nullptr;       // [hidden_dim, dim]
  };

  struct LayerInt8 {
    QuantizedTensor wq;
    QuantizedTensor wk;
    QuantizedTensor wv;
    QuantizedTensor wo;
    QuantizedTensor w1;
    QuantizedTensor w2;
    QuantizedTensor w3;
  };

  Status BindRawWeights(const float* weights_base, size_t num_floats);

  ModelConfig cfg_;
  MappedFile mapped_;
  std::vector<float> owned_fp32_;  // Non-empty only for synthetic test models

  const float* token_embedding_table_ = nullptr;  // [vocab_size, dim]
  const float* rms_final_weight_ = nullptr;       // [dim]
  const float* wcls_fp32_ = nullptr;              // [vocab_size, dim]
  std::vector<LayerFp32> layers_fp32_;

  bool has_int8_ = false;
  std::vector<LayerInt8> layers_int8_;
  QuantizedTensor wcls_int8_;

  size_t fp32_bytes_ = 0;
  size_t int8_bytes_ = 0;
};

}  // namespace llmserve
