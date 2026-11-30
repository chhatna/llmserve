#include "util/thread_pool.h"

#include <algorithm>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define LLMSERVE_CPU_RELAX() _mm_pause()
#elif defined(__aarch64__)
#define LLMSERVE_CPU_RELAX() asm volatile("yield" ::: "memory")
#else
#define LLMSERVE_CPU_RELAX() std::this_thread::yield()
#endif

namespace llmserve {

ThreadPool::ThreadPool(int num_threads) {
  if (num_threads <= 0) {
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    num_threads = hw > 0 ? std::min(hw, 8) : 4;
  }
  total_threads_ = std::max(1, num_threads);
  int worker_count = total_threads_ - 1;
  workers_.reserve(static_cast<size_t>(worker_count));
  for (int i = 0; i < worker_count; ++i) {
    workers_.emplace_back(&ThreadPool::WorkerLoop, this);
  }
}

ThreadPool::~ThreadPool() {
  stop_.store(true, std::memory_order_release);
  generation_.fetch_add(1, std::memory_order_acq_rel);
  {
    std::lock_guard<std::mutex> lock(sleep_mu_);
    sleep_cv_.notify_all();
  }
  for (auto& w : workers_) {
    if (w.joinable()) w.join();
  }
}

void ThreadPool::ParallelFor(int n, int grain, const std::function<void(int, int)>& fn) {
  if (n <= 0) return;
  grain = std::max(1, grain);
  if (total_threads_ <= 1 || n <= grain) {
    fn(0, n);
    return;
  }

  current_fn_ = &fn;
  total_items_ = n;
  grain_ = grain;
  next_index_.store(0, std::memory_order_relaxed);
  active_workers_.store(static_cast<int>(workers_.size()), std::memory_order_relaxed);

  // Sequentially-consistent fence ensures Dekker visibility with sleeping_workers_.
  generation_.fetch_add(1, std::memory_order_seq_cst);
  if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
    std::lock_guard<std::mutex> lock(sleep_mu_);
    sleep_cv_.notify_all();
  }

  while (true) {
    int start = next_index_.fetch_add(grain, std::memory_order_relaxed);
    if (start >= n) break;
    fn(start, std::min(n, start + grain));
  }

  while (active_workers_.load(std::memory_order_acquire) > 0) {
    LLMSERVE_CPU_RELAX();
  }
}

void ThreadPool::WorkerLoop() {
  uint64_t seen_gen = 0;
  constexpr int kSpinIters = 4000;

  while (true) {
    uint64_t cur_gen = generation_.load(std::memory_order_acquire);
    if (cur_gen == seen_gen) {
      int spins = 0;
      while (spins < kSpinIters) {
        LLMSERVE_CPU_RELAX();
        cur_gen = generation_.load(std::memory_order_acquire);
        if (cur_gen != seen_gen || stop_.load(std::memory_order_relaxed)) break;
        ++spins;
      }
      if (cur_gen == seen_gen && !stop_.load(std::memory_order_relaxed)) {
        std::unique_lock<std::mutex> lock(sleep_mu_);
        sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
        sleep_cv_.wait(lock, [&] {
          return stop_.load(std::memory_order_relaxed) ||
                 generation_.load(std::memory_order_seq_cst) != seen_gen;
        });
        sleeping_workers_.fetch_sub(1, std::memory_order_seq_cst);
        cur_gen = generation_.load(std::memory_order_acquire);
      }
    }

    if (stop_.load(std::memory_order_acquire)) return;
    seen_gen = cur_gen;

    const auto* fn = current_fn_;
    const int n = total_items_;
    const int grain = grain_;
    while (true) {
      int start = next_index_.fetch_add(grain, std::memory_order_relaxed);
      if (start >= n) break;
      (*fn)(start, std::min(n, start + grain));
    }

    active_workers_.fetch_sub(1, std::memory_order_release);
  }
}

}  // namespace llmserve
