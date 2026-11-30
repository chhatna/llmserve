#include "util/mmap.h"

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <system_error>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace llmserve {

MappedFile::MappedFile(MappedFile&& other) noexcept { *this = std::move(other); }

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  if (this == &other) return *this;
  Close();
  data_ = std::exchange(other.data_, nullptr);
  size_ = std::exchange(other.size_, 0);
#ifdef _WIN32
  file_handle_ = std::exchange(other.file_handle_, nullptr);
  mapping_handle_ = std::exchange(other.mapping_handle_, nullptr);
#else
  fd_ = std::exchange(other.fd_, -1);
#endif
  return *this;
}

MappedFile::~MappedFile() { Close(); }

Status MappedFile::Open(const std::string& path) {
  Close();
#ifdef _WIN32
  std::wstring wpath = std::filesystem::path(path).wstring();
  HANDLE fh = CreateFileW(wpath.c_str(), GENERIC_READ,
                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                          nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (fh == INVALID_HANDLE_VALUE) {
    return Status::IOError("open failed: " + path);
  }
  LARGE_INTEGER file_size{};
  if (!GetFileSizeEx(fh, &file_size) || file_size.QuadPart <= 0) {
    CloseHandle(fh);
    return Status::IOError("empty or unreadable file: " + path);
  }
  HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (mh == nullptr) {
    CloseHandle(fh);
    return Status::IOError("CreateFileMappingW failed: " + path);
  }
  const void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
  if (view == nullptr) {
    CloseHandle(mh);
    CloseHandle(fh);
    return Status::IOError("MapViewOfFile failed: " + path);
  }
  file_handle_ = fh;
  mapping_handle_ = mh;
  data_ = static_cast<const uint8_t*>(view);
  size_ = static_cast<size_t>(file_size.QuadPart);
  return Status::OK();
#else
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return Status::IOError("open " + path + ": " + std::strerror(errno));
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    return Status::IOError("fstat failed or empty file: " + path);
  }
  void* ptr = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  if (ptr == MAP_FAILED) {
    int err = errno;
    ::close(fd);
    return Status::IOError("mmap " + path + ": " + std::strerror(err));
  }
  fd_ = fd;
  data_ = static_cast<const uint8_t*>(ptr);
  size_ = static_cast<size_t>(st.st_size);
  return Status::OK();
#endif
}

void MappedFile::Close() {
#ifdef _WIN32
  if (data_ != nullptr) {
    UnmapViewOfFile(data_);
    data_ = nullptr;
  }
  if (mapping_handle_ != nullptr) {
    CloseHandle(static_cast<HANDLE>(mapping_handle_));
    mapping_handle_ = nullptr;
  }
  if (file_handle_ != nullptr) {
    CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
  }
#else
  if (data_ != nullptr && size_ > 0) {
    ::munmap(const_cast<uint8_t*>(data_), size_);
    data_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
#endif
  size_ = 0;
}

}  // namespace llmserve
