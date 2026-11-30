#include "llmserve/tokenizer.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>

namespace llmserve {

Status Tokenizer::LoadBinary(const std::string& path, int vocab_size) {
  if (vocab_size <= 0) {
    return Status::InvalidArgument("vocab_size must be positive");
  }
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    return Status::IOError("cannot open tokenizer: " + path);
  }

  int32_t max_len = 0;
  in.read(reinterpret_cast<char*>(&max_len), sizeof(int32_t));
  if (!in.good() || max_len <= 0 || max_len > 4096) {
    return Status::Corruption("corrupt tokenizer header: " + path);
  }

  vocab_.assign(static_cast<size_t>(vocab_size), std::string{});
  scores_.assign(static_cast<size_t>(vocab_size), 0.0f);
  max_token_length_ = max_len;

  for (int i = 0; i < vocab_size; ++i) {
    float score = 0.0f;
    int32_t len = 0;
    in.read(reinterpret_cast<char*>(&score), sizeof(float));
    in.read(reinterpret_cast<char*>(&len), sizeof(int32_t));
    if (!in.good() || len < 0 || len > 4096) {
      return Status::Corruption("truncated tokenizer entry at id " + std::to_string(i));
    }
    std::string piece(static_cast<size_t>(len), '\0');
    if (len > 0) {
      in.read(piece.data(), len);
      if (!in.good()) {
        return Status::Corruption("truncated tokenizer string at id " + std::to_string(i));
      }
    }
    vocab_[static_cast<size_t>(i)] = std::move(piece);
    scores_[static_cast<size_t>(i)] = score;
  }

  BuildIndex();
  return Status::OK();
}

Tokenizer Tokenizer::BuildSyntheticForTesting(int vocab_size) {
  Tokenizer tok;
  if (vocab_size < 260) vocab_size = 260;
  tok.vocab_.resize(static_cast<size_t>(vocab_size));
  tok.scores_.assign(static_cast<size_t>(vocab_size), 0.0f);
  tok.vocab_[0] = "<unk>";
  tok.vocab_[1] = "<s>";
  tok.vocab_[2] = "</s>";
  for (int b = 0; b < 256; ++b) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
    tok.vocab_[static_cast<size_t>(3 + b)] = buf;
  }
  // Printable ASCII single-char pieces + common English merges for realistic BPE tests.
  int next = 259;
  for (int c = 32; c < 127 && next < vocab_size; ++c) {
    tok.vocab_[static_cast<size_t>(next)] = std::string(1, static_cast<char>(c));
    tok.scores_[static_cast<size_t>(next)] = 1.0f;
    ++next;
  }
  const char* merges[] = {
      " t", " a", " i", " s", " o", "th", "he", "in", "er", "an", "re", "on",
      " th", "the", " the", "ing", "and", " and", "ion", "Once", " upon", " time",
      "Once ", " upon ", " a ", "forest", "little",
  };
  float merge_score = 100.0f;
  for (const char* m : merges) {
    if (next >= vocab_size) break;
    tok.vocab_[static_cast<size_t>(next)] = m;
    tok.scores_[static_cast<size_t>(next)] = merge_score;
    merge_score -= 1.0f;
    ++next;
  }
  while (next < vocab_size) {
    tok.vocab_[static_cast<size_t>(next)] = "<pad_" + std::to_string(next) + ">";
    tok.scores_[static_cast<size_t>(next)] = -1000.0f;
    ++next;
  }
  tok.max_token_length_ = 16;
  tok.BuildIndex();
  return tok;
}

void Tokenizer::BuildIndex() {
  piece_to_id_.clear();
  piece_to_id_.reserve(vocab_.size() * 2);
  for (int i = 0; i < static_cast<int>(vocab_.size()); ++i) {
    piece_to_id_.emplace(vocab_[static_cast<size_t>(i)], i);
  }
}

std::vector<int> Tokenizer::Encode(std::string_view text, bool add_bos, bool add_eos) const {
  std::vector<int> tokens;
  tokens.reserve(text.size() + 4);
  if (add_bos) tokens.push_back(bos_id_);

  if (!text.empty()) {
    // SentencePiece convention: prepend dummy space if the first piece isn't already looked up,
    // only when single-space exists in vocabulary (true for Llama-2 SentencePiece).
    std::string normalized;
    auto sp_it = piece_to_id_.find(" ");
    bool prepend_dummy_space = (sp_it != piece_to_id_.end()) &&
                               (vocab_.size() > 1000);  // Llama-2 SentencePiece models
    if (prepend_dummy_space) {
      normalized.reserve(text.size() + 1);
      normalized.push_back(' ');
      normalized.append(text.data(), text.size());
      text = normalized;
    }

    // Step 1: Split into UTF-8 codepoints and map each codepoint to vocab or <0xXX> fallback.
    size_t i = 0;
    while (i < text.size()) {
      unsigned char c = static_cast<unsigned char>(text[i]);
      size_t cp_len = 1;
      if ((c & 0x80) == 0x00) {
        cp_len = 1;
      } else if ((c & 0xE0) == 0xC0) {
        cp_len = 2;
      } else if ((c & 0xF0) == 0xE0) {
        cp_len = 3;
      } else if ((c & 0xF8) == 0xF0) {
        cp_len = 4;
      }
      if (i + cp_len > text.size()) cp_len = 1;

      std::string sub(text.substr(i, cp_len));
      auto it = piece_to_id_.find(sub);
      if (it != piece_to_id_.end()) {
        tokens.push_back(it->second);
      } else {
        // Byte-level fallback: token IDs 3..258 correspond to <0x00>..<0xFF>.
        for (size_t b = 0; b < cp_len; ++b) {
          unsigned char byte_val = static_cast<unsigned char>(sub[b]);
          tokens.push_back(static_cast<int>(byte_val) + 3);
        }
      }
      i += cp_len;
    }

    // Step 2: Iteratively merge the highest-scoring adjacent pair.
    const size_t merge_start = add_bos ? 1 : 0;
    std::string candidate;
    candidate.reserve(64);
    while (tokens.size() - merge_start >= 2) {
      float best_score = -std::numeric_limits<float>::infinity();
      int best_id = -1;
      size_t best_idx = 0;

      for (size_t pos = merge_start; pos + 1 < tokens.size(); ++pos) {
        const std::string& left = vocab_[static_cast<size_t>(tokens[pos])];
        const std::string& right = vocab_[static_cast<size_t>(tokens[pos + 1])];
        candidate.assign(left);
        candidate.append(right);
        auto it = piece_to_id_.find(candidate);
        if (it != piece_to_id_.end()) {
          float s = scores_[static_cast<size_t>(it->second)];
          if (s > best_score) {
            best_score = s;
            best_id = it->second;
            best_idx = pos;
          }
        }
      }

      if (best_id < 0) break;
      tokens[best_idx] = best_id;
      tokens.erase(tokens.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }
  }

  if (add_eos) tokens.push_back(eos_id_);
  return tokens;
}

std::string Tokenizer::DecodePiece(int prev_token, int token) const {
  if (token < 0 || token >= static_cast<int>(vocab_.size())) return "";
  if (token == bos_id_ || token == eos_id_) return "";

  std::string_view piece = vocab_[static_cast<size_t>(token)];
  if (prev_token == bos_id_ && !piece.empty() && piece[0] == ' ' && vocab_.size() > 1000) {
    piece.remove_prefix(1);
  }

  // Check for SentencePiece raw byte token <0xXX>.
  unsigned int byte_val = 0;
  if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && piece[5] == '>') {
    char hex[3] = {piece[3], piece[4], '\0'};
    if (std::sscanf(hex, "%02X", &byte_val) == 1) {
      return std::string(1, static_cast<char>(static_cast<unsigned char>(byte_val)));
    }
  }
  return std::string(piece);
}

std::string Tokenizer::Decode(const std::vector<int>& tokens) const {
  std::string out;
  int prev = -1;
  for (int t : tokens) {
    out.append(DecodePiece(prev, t));
    prev = t;
  }
  return out;
}

std::string Tokenizer::PrettyPiece(int token) const {
  std::string raw = DecodePiece(-1, token);
  if (token == bos_id_) return "<s>";
  if (token == eos_id_) return "</s>";
  std::string pretty;
  pretty.reserve(raw.size() + 4);
  for (unsigned char c : raw) {
    if (c == '\n') {
      pretty += "\\n";
    } else if (c == '\t') {
      pretty += "\\t";
    } else if (c == '\r') {
      pretty += "\\r";
    } else if (c < 32 || c == 127) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\x%02X", c);
      pretty += buf;
    } else {
      pretty.push_back(static_cast<char>(c));
    }
  }
  return pretty;
}

}  // namespace llmserve
