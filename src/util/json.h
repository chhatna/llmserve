#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

namespace llmserve::json {

inline std::string Escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

// Minimal flat/nested JSON field extractors sufficient for OpenAI completion payloads.
inline bool FindKeyValuePos(std::string_view body, std::string_view key, size_t* val_pos) {
  std::string needle = "\"" + std::string(key) + "\"";
  size_t pos = 0;
  while (true) {
    pos = body.find(needle, pos);
    if (pos == std::string_view::npos) return false;
    size_t colon = pos + needle.size();
    while (colon < body.size() && (body[colon] == ' ' || body[colon] == '\t' ||
                                   body[colon] == '\r' || body[colon] == '\n')) {
      ++colon;
    }
    if (colon < body.size() && body[colon] == ':') {
      ++colon;
      while (colon < body.size() && (body[colon] == ' ' || body[colon] == '\t' ||
                                     body[colon] == '\r' || body[colon] == '\n')) {
        ++colon;
      }
      *val_pos = colon;
      return colon < body.size();
    }
    pos += needle.size();
  }
}

inline bool ParseJsonStringAt(std::string_view body, size_t pos, std::string* out, size_t* end_pos = nullptr) {
  if (pos >= body.size() || body[pos] != '"') return false;
  ++pos;
  std::string res;
  while (pos < body.size()) {
    char c = body[pos++];
    if (c == '"') {
      *out = std::move(res);
      if (end_pos) *end_pos = pos;
      return true;
    }
    if (c == '\\' && pos < body.size()) {
      char esc = body[pos++];
      switch (esc) {
        case '"': res.push_back('"'); break;
        case '\\': res.push_back('\\'); break;
        case '/': res.push_back('/'); break;
        case 'b': res.push_back('\b'); break;
        case 'f': res.push_back('\f'); break;
        case 'n': res.push_back('\n'); break;
        case 'r': res.push_back('\r'); break;
        case 't': res.push_back('\t'); break;
        case 'u':
          if (pos + 4 <= body.size()) {
            char hex[5] = {body[pos], body[pos + 1], body[pos + 2], body[pos + 3], '\0'};
            unsigned int code = 0;
            if (std::sscanf(hex, "%04x", &code) == 1 && code < 0x80) {
              res.push_back(static_cast<char>(code));
            }
            pos += 4;
          }
          break;
        default: res.push_back(esc); break;
      }
    } else {
      res.push_back(c);
    }
  }
  return false;
}

inline std::string GetString(std::string_view body, std::string_view key, std::string_view def = "") {
  size_t pos = 0;
  std::string out;
  if (FindKeyValuePos(body, key, &pos) && ParseJsonStringAt(body, pos, &out)) {
    return out;
  }
  return std::string(def);
}

inline double GetNumber(std::string_view body, std::string_view key, double def) {
  size_t pos = 0;
  if (!FindKeyValuePos(body, key, &pos)) return def;
  std::string sub(body.substr(pos, 64));
  char* endp = nullptr;
  double val = std::strtod(sub.c_str(), &endp);
  return (endp != sub.c_str()) ? val : def;
}

inline int GetInt(std::string_view body, std::string_view key, int def) {
  return static_cast<int>(GetNumber(body, key, static_cast<double>(def)));
}

inline bool GetBool(std::string_view body, std::string_view key, bool def) {
  size_t pos = 0;
  if (!FindKeyValuePos(body, key, &pos)) return def;
  if (body.substr(pos, 4) == "true") return true;
  if (body.substr(pos, 5) == "false") return false;
  return def;
}

// Extracts concatenated message contents for OpenAI /v1/chat/completions payloads.
inline std::string ExtractChatPrompt(std::string_view body) {
  size_t messages_pos = 0;
  if (!FindKeyValuePos(body, "messages", &messages_pos)) {
    return GetString(body, "prompt", "");
  }
  std::string combined;
  size_t cursor = messages_pos;
  while (cursor < body.size()) {
    size_t cpos = 0;
    std::string_view rem = body.substr(cursor);
    if (!FindKeyValuePos(rem, "content", &cpos)) break;
    std::string piece;
    size_t end_rel = 0;
    if (ParseJsonStringAt(rem, cpos, &piece, &end_rel)) {
      if (!combined.empty()) combined.push_back('\n');
      combined.append(piece);
      cursor += end_rel;
    } else {
      break;
    }
  }
  return combined;
}

}  // namespace llmserve::json
