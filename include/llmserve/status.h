#pragma once

#include <string>
#include <string_view>

namespace llmserve {

// Lightweight value-type error status (zero heap allocation on OK).
class Status {
 public:
  enum class Code {
    kOk = 0,
    kInvalidArgument,
    kIOError,
    kCorruption,
    kResourceExhausted,
    kNotFound,
  };

  Status() = default;

  static Status OK() { return Status(); }
  static Status InvalidArgument(std::string_view msg) { return Status(Code::kInvalidArgument, msg); }
  static Status IOError(std::string_view msg) { return Status(Code::kIOError, msg); }
  static Status Corruption(std::string_view msg) { return Status(Code::kCorruption, msg); }
  static Status ResourceExhausted(std::string_view msg) { return Status(Code::kResourceExhausted, msg); }
  static Status NotFound(std::string_view msg) { return Status(Code::kNotFound, msg); }

  bool ok() const { return code_ == Code::kOk; }
  Code code() const { return code_; }
  const std::string& message() const { return msg_; }

  std::string ToString() const {
    if (code_ == Code::kOk) return "OK";
    const char* prefix = "Error";
    switch (code_) {
      case Code::kOk: return "OK";
      case Code::kInvalidArgument: prefix = "InvalidArgument"; break;
      case Code::kIOError: prefix = "IOError"; break;
      case Code::kCorruption: prefix = "Corruption"; break;
      case Code::kResourceExhausted: prefix = "ResourceExhausted"; break;
      case Code::kNotFound: prefix = "NotFound"; break;
    }
    return msg_.empty() ? std::string(prefix) : std::string(prefix) + ": " + msg_;
  }

 private:
  Status(Code code, std::string_view msg) : code_(code), msg_(msg) {}

  Code code_ = Code::kOk;
  std::string msg_;
};

}  // namespace llmserve
