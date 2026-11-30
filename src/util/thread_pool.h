#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace llmserve {

// Low-latency parallel-for thread pool for matrix-vector inference dispatches.
// Workers spin briefly on an atomic generation counter during active token steps (avoiding
// ~30us OS kernel futex wakeups between back-to-back transformer layers) and park on a
// condition variable when idle between requests.
class ThreadPool {
 public:
  explicit ThreadPool(int num_threads = 0);
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;
  ~ThreadPool();

  int num_threads() const { return total_threads_; }

  void ParallelFor(int n, int grain, const std::function<void(int, int)>& fn);

 private:
  void WorkerLoop();

  int total_threads_ = 1;
  std::vector<std::thread> workers_;

  std::mutex sleep_mu_;
  std::condition_variable sleep_cv_;

  const std::function<void(int, int)>* current_fn_ = nullptr;
  int total_items_ = 0;
  int grain_ = 1;

  alignas(64) std::atomic<uint64_t> generation_{0};
  alignas(64) std::atomic<int> next_index_{0};
  alignas(64) std::atomic<int> active_workers_{0};
  std::atomic<int> sleeping_workers_{0};
  std::atomic<bool> stop_{false};
};

}  // namespace llmserve
