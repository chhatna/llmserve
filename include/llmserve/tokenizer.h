#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "llmserve/status.h"

namespace llmserve {

// SentencePiece-compatible Byte-Pair Encoding (BPE) tokenizer with <0xXX> byte fallback.
class Tokenizer {
 public:
  Tokenizer() = default;

  // Loads a llama2.c-format binary vocabulary (scores + token pieces).
  Status LoadBinary(const std::string& path, int vocab_size);

  // Builds a self-contained deterministic byte-level BPE tokenizer (512 tokens) for unit tests.
  static Tokenizer BuildSyntheticForTesting(int vocab_size = 512);

  int vocab_size() const { return static_cast<int>(vocab_.size()); }
  int bos_id() const { return bos_id_; }
  int eos_id() const { return eos_id_; }

  // Encodes UTF-8 text into token IDs using greedy highest-score BPE merges.
  std::vector<int> Encode(std::string_view text, bool add_bos = true, bool add_eos = false) const;

  // Decodes a single token piece given the preceding token (handles BOS leading-space stripping
  // and <0xXX> raw byte tokens).
  std::string DecodePiece(int prev_token, int token) const;

  // Decodes a sequence of token IDs into a UTF-8 string.
  std::string Decode(const std::vector<int>& tokens) const;

  // Raw printable token piece for UI inspection (escapes control characters).
  std::string PrettyPiece(int token) const;

 private:
  void BuildIndex();

  std::vector<std::string> vocab_;
  std::vector<float> scores_;
  std::unordered_map<std::string, int> piece_to_id_;
  int max_token_length_ = 0;
  int bos_id_ = 1;
  int eos_id_ = 2;
};

}  // namespace llmserve
