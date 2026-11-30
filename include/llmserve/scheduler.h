#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "llmserve/config.h"
#include "llmserve/kv_cache.h"
#include "llmserve/model.h"
#include "llmserve/sampler.h"
#include "llmserve/status.h"
#include "llmserve/tokenizer.h"
#include "util/thread_pool.h"

namespace llmserve {

struct SchedulerOptions {
  int max_batch_size = 8;
  int prefill_chunk_size = 64;   // Chunked prefill bound to prevent decode head-of-line stalls
  int kv_num_blocks = 128;       // Physical KV blocks in pool
  int kv_block_tokens = 16;      // Tokens per physical KV block
  int worker_threads = 0;        // 0 = auto hardware threads for intra-op SIMD parallelism
  BackendKind backend = BackendKind::kAuto;
};

struct RequestResult {
  uint64_t request_id = 0;
  Status status;
  std::string prompt;
  std::string output_text;
  int prompt_tokens = 0;
  int prefix_cached_tokens = 0;
  int generated_tokens = 0;
  double ttft_ms = 0.0;
  double total_time_ms = 0.0;
  double prefill_tok_per_s = 0.0;
  double decode_tok_per_s = 0.0;
  std::vector<StepToken> steps;
};

struct EngineMetrics {
  std::string simd_arch;
  std::string active_backend;
  int worker_threads = 1;
  ModelConfig model_config;
  size_t fp32_weight_bytes = 0;
  size_t int8_weight_bytes = 0;

  uint64_t requests_completed = 0;
  int active_sequences = 0;
  int queued_sequences = 0;

  uint64_t total_prompt_tokens = 0;
  uint64_t total_prefix_cached_tokens = 0;
  uint64_t total_generated_tokens = 0;

  double last_ttft_ms = 0.0;
  double avg_ttft_ms = 0.0;
  double last_decode_tok_per_s = 0.0;
  double peak_decode_tok_per_s = 0.0;
  double last_prefill_tok_per_s = 0.0;

  KVCacheStats kv_stats;
};

// Iteration-level Continuous Batching Scheduler with Chunked Prefill and Paged KV-Cache
// admission backpressure.
class ContinuousBatchScheduler {
 public:
  ContinuousBatchScheduler(const LlamaModel* model, const Tokenizer* tokenizer,
                           const SchedulerOptions& options = {});
  ContinuousBatchScheduler(const ContinuousBatchScheduler&) = delete;
  ContinuousBatchScheduler& operator=(const ContinuousBatchScheduler&) = delete;
  ~ContinuousBatchScheduler();

  // Asynchronous submission. `on_token` is invoked per generated token; returning false cancels
  // generation immediately (e.g. when an SSE HTTP client disconnects).
  uint64_t Submit(std::string prompt, SamplingParams params,
                  std::function<bool(const StepToken&)> on_token,
                  std::function<void(RequestResult)> on_complete);

  // Synchronous helper built on Submit().
  Status Generate(const std::string& prompt, const SamplingParams& params, RequestResult* out,
                  std::function<bool(const StepToken&)> on_token = nullptr);

  void Cancel(uint64_t request_id);
  void SetBackend(BackendKind backend);
  BackendKind GetBackend() const;
  void ClearPrefixCache();

  EngineMetrics SnapshotMetrics() const;
  PagedKVCache* kv_cache() { return kv_cache_.get(); }

 private:
  struct PendingRequest {
    uint64_t request_id = 0;
    std::string prompt;
    std::vector<int> prompt_tokens;
    SamplingParams params;
    int64_t enqueue_us = 0;
    std::function<bool(const StepToken&)> on_token;
    std::function<void(RequestResult)> on_complete;
  };

  struct ActiveSequence {
    uint64_t request_id = 0;
    int seq_id = 0;
    std::string prompt;
    std::vector<int> all_tokens;
    int prompt_len = 0;
    int prefix_cached_tokens = 0;
    int prefill_cursor = 0;
    int generated_tokens = 0;
    SamplingParams params;
    Sampler sampler;
    std::vector<float> last_logits;
    std::string output_text;
    std::vector<StepToken> steps;

    int64_t enqueue_us = 0;
    int64_t admit_us = 0;
    int64_t first_token_us = 0;
    std::function<bool(const StepToken&)> on_token;
    std::function<void(RequestResult)> on_complete;

    explicit ActiveSequence(uint64_t seed) : sampler(seed) {}
  };

  void EngineLoop();
  void AdmitWaitingLocked(std::vector<std::unique_ptr<ActiveSequence>>* active);
  void FinishSequence(std::unique_ptr<ActiveSequence> seq, Status status, int64_t now_us);

  static int64_t NowMicros();

  const LlamaModel* model_;
  const Tokenizer* tokenizer_;
  SchedulerOptions opts_;

  std::unique_ptr<ThreadPool> pool_;
  std::unique_ptr<PagedKVCache> kv_cache_;
  ForwardScratch scratch_;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  uint64_t next_request_id_ = 1;
  int next_seq_id_ = 1;
  std::atomic<BackendKind> backend_;

  std::deque<PendingRequest> waiting_;
  std::unordered_set<uint64_t> cancelled_ids_;
  int active_count_ = 0;

  // Telemetry protected by mu_
  uint64_t requests_completed_ = 0;
  uint64_t total_prompt_tokens_ = 0;
  uint64_t total_prefix_cached_tokens_ = 0;
  uint64_t total_generated_tokens_ = 0;
  double sum_ttft_ms_ = 0.0;
  double last_ttft_ms_ = 0.0;
  double last_decode_tps_ = 0.0;
  double peak_decode_tps_ = 0.0;
  double last_prefill_tps_ = 0.0;

  std::thread engine_thread_;
};

}  // namespace llmserve
