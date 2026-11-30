#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "llmserve/status.h"

namespace llmserve {

// Read-only memory-mapped file supporting zero-copy weight loading on both
// POSIX (mmap) and Windows (CreateFileMappingW / MapViewOfFile).
class MappedFile {
 public:
  MappedFile() = default;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;
  ~MappedFile();

  Status Open(const std::string& path);
  void Close();

  bool is_open() const { return data_ != nullptr; }
  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }

 private:
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
#ifdef _WIN32
  void* file_handle_ = nullptr;
  void* mapping_handle_ = nullptr;
#else
  int fd_ = -1;
#endif
};

}  // namespace llmserve
