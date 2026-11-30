#include "llmserve/sampler.h"

#include <algorithm>
#include <cmath>

#include "kernels/kernels.h"

namespace llmserve {

Sampler::Sampler(uint64_t seed) { Reseed(seed); }

float Sampler::NextUniform01() {
  rng_state_ ^= rng_state_ >> 12;
  rng_state_ ^= rng_state_ << 25;
  rng_state_ ^= rng_state_ >> 27;
  uint64_t z = rng_state_ * 0x2545f4914f6cdd1dULL;
  return static_cast<float>((z >> 40) & 0xFFFFFF) / 16777216.0f;
}

StepToken Sampler::Sample(const float* logits, int vocab_size, const SamplingParams& params,
                          const std::vector<int>& history, int prev_token, const Tokenizer* tokenizer) {
  work_logits_.assign(logits, logits + vocab_size);

  // 1. Apply repetition penalty over unique recent tokens.
  if (params.repetition_penalty > 1.0f && !history.empty()) {
    const float pen = params.repetition_penalty;
    size_t start = history.size() > 128 ? history.size() - 128 : 0;
    for (size_t i = start; i < history.size(); ++i) {
      int tid = history[i];
      if (tid >= 0 && tid < vocab_size) {
        float& v = work_logits_[static_cast<size_t>(tid)];
        v = (v > 0.0f) ? (v / pen) : (v * pen);
      }
    }
  }

  StepToken result;

  // 2. Compute base probability distribution for entropy & top-5 candidate telemetry.
  const float inv_temp = (params.temperature > 1e-4f) ? (1.0f / params.temperature) : 1.0f;
  if (params.temperature > 1e-4f) {
    for (int i = 0; i < vocab_size; ++i) {
      work_logits_[static_cast<size_t>(i)] *= inv_temp;
    }
  }
  kernels::Softmax(work_logits_.data(), vocab_size);

  float entropy = 0.0f;
  for (int i = 0; i < vocab_size; ++i) {
    float p = work_logits_[static_cast<size_t>(i)];
    if (p > 1e-9f) {
      entropy -= p * std::log2(p);
    }
  }
  result.entropy_bits = entropy;

  // Gather top candidates using partial_sort when top_k is active (avoids O(V log V) full sort).
  candidates_.resize(static_cast<size_t>(vocab_size));
  for (int i = 0; i < vocab_size; ++i) {
    candidates_[static_cast<size_t>(i)] = Candidate{i, work_logits_[static_cast<size_t>(i)]};
  }

  int sort_limit = vocab_size;
  if (params.temperature <= 1e-4f) {
    sort_limit = std::min(vocab_size, 5);
  } else if (params.top_k > 0 && params.top_k < vocab_size) {
    sort_limit = std::min(vocab_size, std::max(params.top_k, 5));
  }

  auto cmp = [](const Candidate& a, const Candidate& b) {
    return a.prob != b.prob ? (a.prob > b.prob) : (a.id < b.id);
  };
  if (sort_limit < vocab_size) {
    std::partial_sort(candidates_.begin(), candidates_.begin() + sort_limit, candidates_.end(), cmp);
  } else {
    std::sort(candidates_.begin(), candidates_.end(), cmp);
  }

  if (params.include_top_logprobs) {
    int top_n = std::min(5, sort_limit);
    result.top_candidates.reserve(static_cast<size_t>(top_n));
    for (int i = 0; i < top_n; ++i) {
      const Candidate& c = candidates_[static_cast<size_t>(i)];
      result.top_candidates.push_back(TokenProb{
          .token_id = c.id,
          .piece = tokenizer ? tokenizer->PrettyPiece(c.id) : std::to_string(c.id),
          .prob = c.prob,
      });
    }
  }

  // 3. Greedy argmax when temperature <= 0.
  if (params.temperature <= 1e-4f) {
    result.token_id = candidates_[0].id;
    result.selected_prob = candidates_[0].prob;
  } else {
    // 4. Apply Top-K + Top-P (nucleus) cutoff.
    int active_n = (params.top_k > 0) ? std::min(params.top_k, vocab_size) : vocab_size;
    float cumulative = 0.0f;
    int nucleus_n = 0;
    for (int i = 0; i < active_n; ++i) {
      cumulative += candidates_[static_cast<size_t>(i)].prob;
      ++nucleus_n;
      if (params.top_p < 1.0f && cumulative >= params.top_p) {
        break;
      }
    }
    nucleus_n = std::max(1, nucleus_n);

    float r = NextUniform01() * cumulative;
    float cdf = 0.0f;
    int chosen_idx = nucleus_n - 1;
    for (int i = 0; i < nucleus_n; ++i) {
      cdf += candidates_[static_cast<size_t>(i)].prob;
      if (r <= cdf) {
        chosen_idx = i;
        break;
      }
    }
    result.token_id = candidates_[static_cast<size_t>(chosen_idx)].id;
    result.selected_prob = candidates_[static_cast<size_t>(chosen_idx)].prob;
  }

  if (tokenizer != nullptr) {
    result.is_eos = params.stop_on_eos && (result.token_id == tokenizer->eos_id());
    result.text = result.is_eos ? "" : tokenizer->DecodePiece(prev_token, result.token_id);
  }
  return result;
}

}  // namespace llmserve
