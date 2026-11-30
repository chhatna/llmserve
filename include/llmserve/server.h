#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "llmserve/scheduler.h"
#include "llmserve/status.h"

namespace llmserve {

// Embedded OpenAI-compatible HTTP/1.1 + Server-Sent Events (SSE) server with a built-in
// interactive Web Studio & real-time Paged KV-Cache block visualizer.
class HttpServer {
 public:
  explicit HttpServer(ContinuousBatchScheduler* scheduler, std::string model_name = "tinyllama-llmserve");
  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;
  ~HttpServer();

  // Starts listening on `host:port` (port=0 picks a random free port) on a background thread.
  Status Start(const std::string& host, uint16_t port);

  void Stop();

  uint16_t bound_port() const { return bound_port_; }
  bool is_running() const { return running_.load(std::memory_order_acquire); }

 private:
  void AcceptLoop();
  void HandleClient(uintptr_t raw_sock);

  std::string BuildMetricsJson() const;

  ContinuousBatchScheduler* scheduler_;
  std::string model_name_;
  uintptr_t listen_sock_ = ~static_cast<uintptr_t>(0);
  uint16_t bound_port_ = 0;
  std::atomic<bool> running_{false};
  std::thread accept_thread_;

  std::mutex workers_mu_;
  std::vector<std::thread> client_threads_;
};

}  // namespace llmserve
