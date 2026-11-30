#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace llmserve {

// Compute backend for matrix-vector / matrix-matrix projections.
enum class BackendKind {
  kAuto = 0,     // Best SIMD kernel available on host CPU (AVX2/NEON)
  kScalar,       // Portable scalar FP32 baseline (also test oracle)
  kSimdFp32,     // AVX2+FMA (x86_64) or NEON (ARM64) FP32
  kSimdInt8,     // Symmetric group-wise Q8_0 INT8 weights + dynamic INT8 activations
};

inline const char* BackendName(BackendKind kind) {
  switch (kind) {
    case BackendKind::kAuto: return "auto";
    case BackendKind::kScalar: return "scalar_fp32";
    case BackendKind::kSimdFp32: return "simd_fp32";
    case BackendKind::kSimdInt8: return "simd_int8_q8";
  }
  return "unknown";
}

// Llama-family transformer architecture hyper-parameters.
struct ModelConfig {
  int dim = 288;          // Transformer embedding dimension
  int hidden_dim = 768;   // SwiGLU FFN intermediate dimension
  int n_layers = 6;       // Number of transformer decoder blocks
  int n_heads = 6;        // Number of query attention heads
  int n_kv_heads = 6;     // Number of key/value heads (< n_heads for GQA)
  int vocab_size = 32000; // Vocabulary size
  int max_seq_len = 256;  // Maximum context length
  bool shared_classifier = true;  // True when lm_head shares token_embedding_table
  float rms_norm_eps = 1e-5f;
  float rope_theta = 10000.0f;

  int head_dim() const { return dim / n_heads; }
  int kv_dim() const { return (dim * n_kv_heads) / n_heads; }
  int kv_mul() const { return n_heads / n_kv_heads; }  // Queries sharing each KV head
};

// Per-request generation & sampling configuration.
struct SamplingParams {
  int max_new_tokens = 128;
  float temperature = 0.8f;       // <= 0 selects greedy argmax
  int top_k = 40;                 // <= 0 disables top-k filtering
  float top_p = 0.9f;             // >= 1.0 disables nucleus filtering
  float repetition_penalty = 1.05f;
  uint64_t seed = 42;
  bool stop_on_eos = true;
  bool include_top_logprobs = true;
};

struct TokenProb {
  int token_id = 0;
  std::string piece;
  float prob = 0.0f;
};

struct StepToken {
  int token_id = 0;
  std::string text;
  float selected_prob = 1.0f;
  float entropy_bits = 0.0f;
  bool is_eos = false;
  std::vector<TokenProb> top_candidates;  // Top-5 candidates for observability UI
};

}  // namespace llmserve
