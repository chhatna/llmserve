#include "llmserve/model.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "kernels/kernels.h"

namespace llmserve {

void ForwardScratch::EnsureCapacity(const ModelConfig& cfg) {
  if (static_cast<int>(x.size()) < cfg.dim) {
    x.resize(static_cast<size_t>(cfg.dim));
    xb.resize(static_cast<size_t>(cfg.dim));
    xb2.resize(static_cast<size_t>(cfg.dim));
    q.resize(static_cast<size_t>(cfg.dim));
  }
  if (static_cast<int>(hb.size()) < cfg.hidden_dim) {
    hb.resize(static_cast<size_t>(cfg.hidden_dim));
    hb2.resize(static_cast<size_t>(cfg.hidden_dim));
  }
  if (static_cast<int>(att.size()) < cfg.max_seq_len) {
    att.resize(static_cast<size_t>(cfg.max_seq_len));
  }
  int half_head = cfg.head_dim() / 2;
  if (static_cast<int>(rope_cos.size()) < half_head) {
    rope_cos.resize(static_cast<size_t>(half_head));
    rope_sin.resize(static_cast<size_t>(half_head));
  }
}

Status LlamaModel::LoadCheckpoint(const std::string& path, bool build_int8_weights, ThreadPool* pool) {
  Status s = mapped_.Open(path);
  if (!s.ok()) return s;
  if (mapped_.size() < 28) {
    return Status::Corruption("checkpoint header smaller than 28 bytes: " + path);
  }

  int32_t hdr[7];
  std::memcpy(hdr, mapped_.data(), sizeof(hdr));
  if (hdr[0] <= 0 || hdr[1] <= 0 || hdr[2] <= 0 || hdr[3] <= 0 || hdr[4] <= 0 ||
      hdr[5] == 0 || hdr[6] <= 0 || (hdr[0] % hdr[3]) != 0 || (hdr[3] % hdr[4]) != 0) {
    return Status::Corruption("invalid model configuration in checkpoint header: " + path);
  }

  cfg_.dim = hdr[0];
  cfg_.hidden_dim = hdr[1];
  cfg_.n_layers = hdr[2];
  cfg_.n_heads = hdr[3];
  cfg_.n_kv_heads = hdr[4];
  cfg_.shared_classifier = hdr[5] > 0;
  cfg_.vocab_size = std::abs(hdr[5]);
  cfg_.max_seq_len = hdr[6];

  size_t payload_bytes = mapped_.size() - 28;
  if (payload_bytes % sizeof(float) != 0) {
    return Status::Corruption("checkpoint weight payload is not 4-byte float aligned");
  }
  const float* base = reinterpret_cast<const float*>(mapped_.data() + 28);
  s = BindRawWeights(base, payload_bytes / sizeof(float));
  if (!s.ok()) return s;

  if (build_int8_weights) {
    EnsureInt8Weights(pool);
  }
  return Status::OK();
}

Status LlamaModel::BindRawWeights(const float* base, size_t num_floats) {
  const size_t L = static_cast<size_t>(cfg_.n_layers);
  const size_t dim = static_cast<size_t>(cfg_.dim);
  const size_t kv_dim = static_cast<size_t>(cfg_.kv_dim());
  const size_t hidden = static_cast<size_t>(cfg_.hidden_dim);
  const size_t vocab = static_cast<size_t>(cfg_.vocab_size);
  const size_t head_dim = static_cast<size_t>(cfg_.head_dim());

  size_t core_floats = vocab * dim +               // token_embedding_table
                       L * dim +                   // rms_att_weight
                       L * dim * dim +             // wq
                       L * kv_dim * dim +          // wk
                       L * kv_dim * dim +          // wv
                       L * dim * dim +             // wo
                       L * dim +                   // rms_ffn_weight
                       L * hidden * dim +          // w1
                       L * dim * hidden +          // w2
                       L * hidden * dim +          // w3
                       dim;                        // rms_final_weight
  size_t extra_cls = cfg_.shared_classifier ? 0 : vocab * dim;
  if (num_floats < core_floats + extra_cls) {
    return Status::Corruption("checkpoint file truncated: expected at least " +
                              std::to_string(core_floats + extra_cls) + " floats, got " +
                              std::to_string(num_floats));
  }

  const float* ptr = base;
  token_embedding_table_ = ptr;
  ptr += vocab * dim;

  layers_fp32_.resize(L);
  for (size_t l = 0; l < L; ++l) { layers_fp32_[l].rms_att = ptr; ptr += dim; }
  for (size_t l = 0; l < L; ++l) { layers_fp32_[l].wq = ptr; ptr += dim * dim; }
  for (size_t l = 0; l < L; ++l) { layers_fp32_[l].wk = ptr; ptr += kv_dim * dim; }
  for (size_t l = 0; l < L; ++l) { layers_fp32_[l].wv = ptr; ptr += kv_dim * dim; }
  for (size_t l = 0; l < L; ++l) { layers_fp32_[l].wo = ptr; ptr += dim * dim; }
  for (size_t l = 0; l < L; ++l) { layers_fp32_[l].rms_ffn = ptr; ptr += dim; }
  for (size_t l = 0; l < L; ++l) { layers_fp32_[l].w1 = ptr; ptr += hidden * dim; }
  for (size_t l = 0; l < L; ++l) { layers_fp32_[l].w2 = ptr; ptr += dim * hidden; }
  for (size_t l = 0; l < L; ++l) { layers_fp32_[l].w3 = ptr; ptr += hidden * dim; }

  rms_final_weight_ = ptr;
  ptr += dim;

  if (cfg_.shared_classifier) {
    wcls_fp32_ = token_embedding_table_;
  } else {
    size_t rem = num_floats - core_floats;
    size_t legacy_rope = static_cast<size_t>(cfg_.max_seq_len) * head_dim;
    if (rem >= legacy_rope + vocab * dim) {
      ptr += legacy_rope;  // Skip legacy precomputed freq_cis_real/imag tables
    }
    wcls_fp32_ = ptr;
  }

  fp32_bytes_ = (core_floats + extra_cls) * sizeof(float);
  has_int8_ = false;
  layers_int8_.clear();
  int8_bytes_ = 0;
  return Status::OK();
}

std::unique_ptr<LlamaModel> LlamaModel::BuildSyntheticForTesting(const ModelConfig& cfg,
                                                                 bool build_int8_weights,
                                                                 uint64_t seed) {
  auto model = std::make_unique<LlamaModel>();
  model->cfg_ = cfg;

  const size_t L = static_cast<size_t>(cfg.n_layers);
  const size_t dim = static_cast<size_t>(cfg.dim);
  const size_t kv_dim = static_cast<size_t>(cfg.kv_dim());
  const size_t hidden = static_cast<size_t>(cfg.hidden_dim);
  const size_t vocab = static_cast<size_t>(cfg.vocab_size);
  size_t total = vocab * dim + L * dim + L * dim * dim + 2 * L * kv_dim * dim +
                 L * dim * dim + L * dim + 3 * L * hidden * dim + dim +
                 (cfg.shared_classifier ? 0 : vocab * dim);

  model->owned_fp32_.resize(total);
  uint64_t s = seed ? seed : 1ULL;
  float scale = 1.0f / std::sqrt(static_cast<float>(cfg.dim));
  for (size_t i = 0; i < total; ++i) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    uint64_t r = s * 0x2545f4914f6cdd1dULL;
    float u = (static_cast<float>((r >> 40) & 0xFFFFFF) / 8388608.0f) - 1.0f;  // [-1, 1)
    model->owned_fp32_[i] = u * scale;
  }

  Status st = model->BindRawWeights(model->owned_fp32_.data(), total);
  (void)st;
  // Set RMSNorm weights close to 1.0 for clean activation magnitudes in tests.
  float* base = model->owned_fp32_.data();
  size_t rms_att_off = vocab * dim;
  for (size_t i = 0; i < L * dim; ++i) base[rms_att_off + i] = 1.0f;
  size_t rms_ffn_off = rms_att_off + L * dim + L * dim * dim + 2 * L * kv_dim * dim + L * dim * dim;
  for (size_t i = 0; i < L * dim; ++i) base[rms_ffn_off + i] = 1.0f;
  size_t rms_fin_off = rms_ffn_off + L * dim + 3 * L * hidden * dim;
  for (size_t i = 0; i < dim; ++i) base[rms_fin_off + i] = 1.0f;

  if (build_int8_weights) {
    model->EnsureInt8Weights(nullptr);
  }
  return model;
}

void LlamaModel::EnsureInt8Weights(ThreadPool* pool) {
  if (has_int8_) return;
  const int L = cfg_.n_layers;
  layers_int8_.resize(static_cast<size_t>(L));

  auto quantize_layers = [&](int l_begin, int l_end) {
    for (int l = l_begin; l < l_end; ++l) {
      const LayerFp32& src = layers_fp32_[static_cast<size_t>(l)];
      LayerInt8& dst = layers_int8_[static_cast<size_t>(l)];
      dst.wq = QuantizeMatrixQ8(src.wq, cfg_.dim, cfg_.dim);
      dst.wk = QuantizeMatrixQ8(src.wk, cfg_.kv_dim(), cfg_.dim);
      dst.wv = QuantizeMatrixQ8(src.wv, cfg_.kv_dim(), cfg_.dim);
      dst.wo = QuantizeMatrixQ8(src.wo, cfg_.dim, cfg_.dim);
      dst.w1 = QuantizeMatrixQ8(src.w1, cfg_.hidden_dim, cfg_.dim);
      dst.w2 = QuantizeMatrixQ8(src.w2, cfg_.dim, cfg_.hidden_dim);
      dst.w3 = QuantizeMatrixQ8(src.w3, cfg_.hidden_dim, cfg_.dim);
    }
  };

  if (pool != nullptr && pool->num_threads() > 1 && L > 1) {
    pool->ParallelFor(L, 1, quantize_layers);
  } else {
    quantize_layers(0, L);
  }
  wcls_int8_ = QuantizeMatrixQ8(wcls_fp32_, cfg_.vocab_size, cfg_.dim);

  // Compute resident footprint when running in Q8_0 mode (token embeddings + norms + Q8_0 matrices).
  size_t bytes = (static_cast<size_t>(cfg_.vocab_size) * cfg_.dim +
                  static_cast<size_t>(2 * L + 1) * cfg_.dim) * sizeof(float);
  for (const auto& l : layers_int8_) {
    bytes += l.wq.MemoryBytes() + l.wk.MemoryBytes() + l.wv.MemoryBytes() +
             l.wo.MemoryBytes() + l.w1.MemoryBytes() + l.w2.MemoryBytes() + l.w3.MemoryBytes();
  }
  if (!cfg_.shared_classifier) {
    bytes += wcls_int8_.MemoryBytes();
  } else {
    // When shared_classifier is true, serving in pure INT8 mode needs only row lookup on Q8_0 or
    // keeps embeddings + quantized projections; report quantized projection footprint accurately:
    bytes = static_cast<size_t>(2 * L + 1) * cfg_.dim * sizeof(float) + wcls_int8_.MemoryBytes();
    for (const auto& l : layers_int8_) {
      bytes += l.wq.MemoryBytes() + l.wk.MemoryBytes() + l.wv.MemoryBytes() +
               l.wo.MemoryBytes() + l.w1.MemoryBytes() + l.w2.MemoryBytes() + l.w3.MemoryBytes();
    }
  }
  int8_bytes_ = bytes;
  has_int8_ = true;
}

Status LlamaModel::Forward(int seq_id, int token, int pos, const std::vector<int>& seq_tokens_so_far,
                           PagedKVCache* kv_cache, ForwardScratch* scratch, BackendKind requested_backend,
                           ThreadPool* pool, float* logits_out) const {
  if (token < 0 || token >= cfg_.vocab_size) {
    return Status::InvalidArgument("token ID out of vocabulary range");
  }
  if (pos < 0 || pos >= cfg_.max_seq_len) {
    return Status::InvalidArgument("sequence position exceeds model max_seq_len");
  }

  scratch->EnsureCapacity(cfg_);
  const BackendKind backend = kernels::ResolveBackend(requested_backend, has_int8_);
  const bool use_int8 = (backend == BackendKind::kSimdInt8) && has_int8_;

  const int dim = cfg_.dim;
  const int kv_dim = cfg_.kv_dim();
  const int hidden_dim = cfg_.hidden_dim;
  const int head_dim = cfg_.head_dim();
  const int kv_mul = cfg_.kv_mul();
  const int block_tokens = kv_cache->block_tokens();
  const float inv_sqrt_head = 1.0f / std::sqrt(static_cast<float>(head_dim));

  // 1. Token embedding lookup into residual stream `x`.
  std::memcpy(scratch->x.data(),
              token_embedding_table_ + static_cast<size_t>(token) * dim,
              static_cast<size_t>(dim) * sizeof(float));

  // 2. Precompute RoPE sin/cos frequencies once for all layers at `pos`.
  const int half_head = head_dim / 2;
  for (int j = 0; j < half_head; ++j) {
    float freq = 1.0f / std::pow(cfg_.rope_theta, static_cast<float>(2 * j) / static_cast<float>(head_dim));
    float angle = static_cast<float>(pos) * freq;
    scratch->rope_cos[static_cast<size_t>(j)] = std::cos(angle);
    scratch->rope_sin[static_cast<size_t>(j)] = std::sin(angle);
  }

  // 3. Transformer decoder blocks.
  for (int l = 0; l < cfg_.n_layers; ++l) {
    const LayerFp32& wf = layers_fp32_[static_cast<size_t>(l)];
    kernels::RmsNorm(scratch->xb.data(), scratch->x.data(), wf.rms_att, dim, cfg_.rms_norm_eps, backend);

    float* k_slot = nullptr;
    float* v_slot = nullptr;
    Status st = kv_cache->AcquireWriteSlot(seq_id, l, pos, &k_slot, &v_slot);
    if (!st.ok()) return st;
    if (l == 0) {
      kv_cache->GetSequenceBlocks(seq_id, &scratch->block_ids);
    }

    // Q, K, V projections (sharing one activation quantization in INT8 mode).
    if (use_int8) {
      const LayerInt8& wi = layers_int8_[static_cast<size_t>(l)];
      QuantizeVectorQ8(scratch->xb.data(), dim, &scratch->q8_act);
      kernels::MatVecInt8(scratch->q.data(), wi.wq, scratch->q8_act, backend, pool);
      kernels::MatVecInt8(k_slot, wi.wk, scratch->q8_act, backend, pool);
      kernels::MatVecInt8(v_slot, wi.wv, scratch->q8_act, backend, pool);
    } else {
      kernels::MatVecFp32(scratch->q.data(), wf.wq, scratch->xb.data(), dim, dim, backend, pool);
      kernels::MatVecFp32(k_slot, wf.wk, scratch->xb.data(), kv_dim, dim, backend, pool);
      kernels::MatVecFp32(v_slot, wf.wv, scratch->xb.data(), kv_dim, dim, backend, pool);
    }

    // Apply precomputed RoPE to Q and newly written K_slot.
    for (int i = 0; i < dim; i += 2) {
      int j = (i % head_dim) >> 1;
      float fcr = scratch->rope_cos[static_cast<size_t>(j)];
      float fci = scratch->rope_sin[static_cast<size_t>(j)];
      float q0 = scratch->q[static_cast<size_t>(i)];
      float q1 = scratch->q[static_cast<size_t>(i + 1)];
      scratch->q[static_cast<size_t>(i)] = q0 * fcr - q1 * fci;
      scratch->q[static_cast<size_t>(i + 1)] = q0 * fci + q1 * fcr;
      if (i < kv_dim) {
        float k0 = k_slot[i];
        float k1 = k_slot[i + 1];
        k_slot[i] = k0 * fcr - k1 * fci;
        k_slot[i + 1] = k0 * fci + k1 * fcr;
      }
    }

    // Paged Multi-Head / Grouped-Query Attention over non-contiguous physical KV blocks.
    const int num_logical_blocks = (pos / block_tokens) + 1;
    const int last_block_slots = (pos % block_tokens) + 1;

    for (int h = 0; h < cfg_.n_heads; ++h) {
      const float* q_h = scratch->q.data() + static_cast<size_t>(h) * head_dim;
      const int kv_head_offset = (h / kv_mul) * head_dim;
      float* att_h = scratch->att.data();

      for (int lb = 0; lb < num_logical_blocks; ++lb) {
        int phys = scratch->block_ids[static_cast<size_t>(lb)];
        const float* k_page = kv_cache->BlockKeyLayerPtr(phys, l);
        int slots = (lb + 1 == num_logical_blocks) ? last_block_slots : block_tokens;
        int base_t = lb * block_tokens;
        for (int s = 0; s < slots; ++s) {
          const float* k_t = k_page + static_cast<size_t>(s) * kv_dim + kv_head_offset;
          att_h[base_t + s] = kernels::DotFp32(q_h, k_t, head_dim, backend) * inv_sqrt_head;
        }
      }

      kernels::Softmax(att_h, pos + 1);

      float* xb_h = scratch->xb.data() + static_cast<size_t>(h) * head_dim;
      std::memset(xb_h, 0, static_cast<size_t>(head_dim) * sizeof(float));
      for (int lb = 0; lb < num_logical_blocks; ++lb) {
        int phys = scratch->block_ids[static_cast<size_t>(lb)];
        const float* v_page = kv_cache->BlockValLayerPtr(phys, l);
        int slots = (lb + 1 == num_logical_blocks) ? last_block_slots : block_tokens;
        int base_t = lb * block_tokens;
        for (int s = 0; s < slots; ++s) {
          const float a = att_h[base_t + s];
          const float* v_t = v_page + static_cast<size_t>(s) * kv_dim + kv_head_offset;
          for (int d = 0; d < head_dim; ++d) {
            xb_h[d] += a * v_t[d];
          }
        }
      }
    }

    // Attention output projection + residual connection.
    if (use_int8) {
      const LayerInt8& wi = layers_int8_[static_cast<size_t>(l)];
      QuantizeVectorQ8(scratch->xb.data(), dim, &scratch->q8_act);
      kernels::MatVecInt8(scratch->xb2.data(), wi.wo, scratch->q8_act, backend, pool);
    } else {
      kernels::MatVecFp32(scratch->xb2.data(), wf.wo, scratch->xb.data(), dim, dim, backend, pool);
    }
    kernels::Accumulate(scratch->x.data(), scratch->xb2.data(), dim);

    // Feed-Forward SwiGLU block + residual connection.
    kernels::RmsNorm(scratch->xb.data(), scratch->x.data(), wf.rms_ffn, dim, cfg_.rms_norm_eps, backend);
    if (use_int8) {
      const LayerInt8& wi = layers_int8_[static_cast<size_t>(l)];
      QuantizeVectorQ8(scratch->xb.data(), dim, &scratch->q8_act);
      kernels::MatVecInt8(scratch->hb.data(), wi.w1, scratch->q8_act, backend, pool);
      kernels::MatVecInt8(scratch->hb2.data(), wi.w3, scratch->q8_act, backend, pool);
      kernels::SwiGLU(scratch->hb.data(), scratch->hb.data(), scratch->hb2.data(), hidden_dim);
      QuantizeVectorQ8(scratch->hb.data(), hidden_dim, &scratch->q8_act);
      kernels::MatVecInt8(scratch->xb.data(), wi.w2, scratch->q8_act, backend, pool);
    } else {
      kernels::MatVecFp32(scratch->hb.data(), wf.w1, scratch->xb.data(), hidden_dim, dim, backend, pool);
      kernels::MatVecFp32(scratch->hb2.data(), wf.w3, scratch->xb.data(), hidden_dim, dim, backend, pool);
      kernels::SwiGLU(scratch->hb.data(), scratch->hb.data(), scratch->hb2.data(), hidden_dim);
      kernels::MatVecFp32(scratch->xb.data(), wf.w2, scratch->hb.data(), dim, hidden_dim, backend, pool);
    }
    kernels::Accumulate(scratch->x.data(), scratch->xb.data(), dim);
  }

  // Seal KV slot (publishes full 16-token blocks into the content-addressable prefix cache).
  kv_cache->CommitToken(seq_id, pos, seq_tokens_so_far);

  // Skip the 32K-row vocabulary classifier projection during intermediate prefill tokens.
  if (logits_out != nullptr) {
    kernels::RmsNorm(scratch->xb.data(), scratch->x.data(), rms_final_weight_, dim, cfg_.rms_norm_eps, backend);
    if (use_int8) {
      QuantizeVectorQ8(scratch->xb.data(), dim, &scratch->q8_act);
      kernels::MatVecInt8(logits_out, wcls_int8_, scratch->q8_act, backend, pool);
    } else {
      kernels::MatVecFp32(logits_out, wcls_fp32_, scratch->xb.data(), cfg_.vocab_size, dim, backend, pool);
    }
  }

  return Status::OK();
}

}  // namespace llmserve
