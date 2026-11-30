#pragma once

#include <cstdint>
#include <vector>

#include "llmserve/config.h"
#include "llmserve/tokenizer.h"

namespace llmserve {

// Composable token sampler supporting greedy argmax, temperature scaling, repetition penalty,
// top-k filtering, nucleus (top-p) sampling, Shannon entropy calculation, and top-5 logprobs.
class Sampler {
 public:
  explicit Sampler(uint64_t seed = 42);

  void Reseed(uint64_t seed) { rng_state_ = seed ? seed : 0x2545f4914f6cdd1dULL; }

  // Samples the next token from `logits[0..vocab_size)`. `history` holds previously seen tokens
  // in this sequence for repetition penalty.
  StepToken Sample(const float* logits, int vocab_size, const SamplingParams& params,
                   const std::vector<int>& history, int prev_token, const Tokenizer* tokenizer);

 private:
  float NextUniform01();

  uint64_t rng_state_ = 0x2545f4914f6cdd1dULL;
  struct Candidate {
    int id;
    float prob;
  };
  std::vector<float> work_logits_;
  std::vector<Candidate> candidates_;
};

}  // namespace llmserve
