#include "llmserve/scheduler.h"

#include <algorithm>
#include <chrono>
#include <future>

#include "kernels/kernels.h"

namespace llmserve {

int64_t ContinuousBatchScheduler::NowMicros() {
  using namespace std::chrono;
  return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

ContinuousBatchScheduler::ContinuousBatchScheduler(const LlamaModel* model,
                                                   const Tokenizer* tokenizer,
                                                   const SchedulerOptions& options)
    : model_(model),
      tokenizer_(tokenizer),
      opts_(options),
      pool_(std::make_unique<ThreadPool>(options.worker_threads)),
      kv_cache_(std::make_unique<PagedKVCache>(options.kv_num_blocks,
                                               options.kv_block_tokens,
                                               model->config().n_layers,
                                               model->config().kv_dim(),
                                               model->config().max_seq_len)),
      backend_(options.backend) {
  engine_thread_ = std::thread(&ContinuousBatchScheduler::EngineLoop, this);
}

ContinuousBatchScheduler::~ContinuousBatchScheduler() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (engine_thread_.joinable()) {
    engine_thread_.join();
  }
}

void ContinuousBatchScheduler::SetBackend(BackendKind backend) {
  backend_.store(backend, std::memory_order_relaxed);
}

BackendKind ContinuousBatchScheduler::GetBackend() const {
  return backend_.load(std::memory_order_relaxed);
}

void ContinuousBatchScheduler::ClearPrefixCache() {
  kv_cache_->ClearPrefixCache();
}

void ContinuousBatchScheduler::Cancel(uint64_t request_id) {
  std::lock_guard<std::mutex> lock(mu_);
  cancelled_ids_.insert(request_id);
  cv_.notify_all();
}

uint64_t ContinuousBatchScheduler::Submit(std::string prompt, SamplingParams params,
                                          std::function<bool(const StepToken&)> on_token,
                                          std::function<void(RequestResult)> on_complete) {
  std::vector<int> prompt_tokens = tokenizer_->Encode(prompt, /*add_bos=*/true, /*add_eos=*/false);
  if (prompt_tokens.empty()) {
    prompt_tokens.push_back(tokenizer_->bos_id());
  }

  // Clamp prompt + max_new_tokens safely to model context window.
  const int max_ctx = model_->config().max_seq_len;
  if (static_cast<int>(prompt_tokens.size()) >= max_ctx) {
    prompt_tokens.resize(static_cast<size_t>(std::max(1, max_ctx - 1)));
  }
  params.max_new_tokens = std::clamp(params.max_new_tokens, 1,
                                     max_ctx - static_cast<int>(prompt_tokens.size()));

  uint64_t req_id = 0;
  {
    std::lock_guard<std::mutex> lock(mu_);
    req_id = next_request_id_++;
    waiting_.push_back(PendingRequest{
        .request_id = req_id,
        .prompt = std::move(prompt),
        .prompt_tokens = std::move(prompt_tokens),
        .params = params,
        .enqueue_us = NowMicros(),
        .on_token = std::move(on_token),
        .on_complete = std::move(on_complete),
    });
  }
  cv_.notify_one();
  return req_id;
}

Status ContinuousBatchScheduler::Generate(const std::string& prompt,
                                          const SamplingParams& params,
                                          RequestResult* out,
                                          std::function<bool(const StepToken&)> on_token) {
  std::promise<RequestResult> done;
  std::future<RequestResult> fut = done.get_future();
  Submit(prompt, params, std::move(on_token),
         [&done](RequestResult res) { done.set_value(std::move(res)); });
  RequestResult res = fut.get();
  Status st = res.status;
  if (out != nullptr) *out = std::move(res);
  return st;
}

void ContinuousBatchScheduler::AdmitWaitingLocked(
    std::vector<std::unique_ptr<ActiveSequence>>* active) {
  while (!waiting_.empty() && static_cast<int>(active->size()) < opts_.max_batch_size) {
    PendingRequest& req = waiting_.front();
    if (cancelled_ids_.erase(req.request_id) > 0) {
      RequestResult cancelled;
      cancelled.request_id = req.request_id;
      cancelled.status = Status::OK();
      cancelled.prompt = std::move(req.prompt);
      auto cb = std::move(req.on_complete);
      waiting_.pop_front();
      if (cb) cb(std::move(cancelled));
      continue;
    }

    const int bt = kv_cache_->block_tokens();
    const int needed_prompt_blocks = (static_cast<int>(req.prompt_tokens.size()) + bt) / bt;
    if (kv_cache_->AvailableBlocks() < std::min(needed_prompt_blocks, kv_cache_->num_blocks())) {
      if (!active->empty()) {
        // Backpressure: wait for active sequences to finish and release physical KV blocks.
        break;
      }
      if (needed_prompt_blocks > kv_cache_->num_blocks()) {
        PendingRequest failed_req = std::move(req);
        waiting_.pop_front();
        RequestResult failed;
        failed.request_id = failed_req.request_id;
        failed.status = Status::ResourceExhausted("prompt requires more KV blocks than total pool size");
        failed.prompt = std::move(failed_req.prompt);
        if (failed_req.on_complete) failed_req.on_complete(std::move(failed));
        continue;
      }
    }

    int seq_id = next_seq_id_++;
    PrefixAllocation prefix_alloc{};
    Status s = kv_cache_->AllocateSequence(seq_id, req.prompt_tokens, &prefix_alloc);
    if (!s.ok()) break;

    auto seq = std::make_unique<ActiveSequence>(req.params.seed);
    seq->request_id = req.request_id;
    seq->seq_id = seq_id;
    seq->prompt = std::move(req.prompt);
    seq->prompt_len = static_cast<int>(req.prompt_tokens.size());
    seq->prefix_cached_tokens = prefix_alloc.reused_tokens;
    seq->prefill_cursor = prefix_alloc.reused_tokens;
    // Populate tokens already covered by cached prefix blocks.
    seq->all_tokens.assign(req.prompt_tokens.begin(),
                           req.prompt_tokens.begin() + prefix_alloc.reused_tokens);
    // Store remaining prompt tokens in a temporary tail by reserving full capacity:
    seq->all_tokens = std::move(req.prompt_tokens);
    seq->params = req.params;
    seq->last_logits.resize(static_cast<size_t>(model_->config().vocab_size));
    seq->enqueue_us = req.enqueue_us;
    seq->admit_us = NowMicros();
    seq->on_token = std::move(req.on_token);
    seq->on_complete = std::move(req.on_complete);

    waiting_.pop_front();
    active->push_back(std::move(seq));
  }
  active_count_ = static_cast<int>(active->size());
}

void ContinuousBatchScheduler::FinishSequence(std::unique_ptr<ActiveSequence> seq,
                                              Status status, int64_t now_us) {
  kv_cache_->FreeSequence(seq->seq_id);

  RequestResult res;
  res.request_id = seq->request_id;
  res.status = status;
  res.prompt = std::move(seq->prompt);
  res.output_text = std::move(seq->output_text);
  res.prompt_tokens = seq->prompt_len;
  res.prefix_cached_tokens = seq->prefix_cached_tokens;
  res.generated_tokens = seq->generated_tokens;
  res.steps = std::move(seq->steps);

  double total_ms = static_cast<double>(now_us - seq->enqueue_us) / 1000.0;
  double ttft_ms = seq->first_token_us > 0
                       ? static_cast<double>(seq->first_token_us - seq->admit_us) / 1000.0
                       : total_ms;
  res.total_time_ms = std::max(0.01, total_ms);
  res.ttft_ms = std::max(0.01, ttft_ms);

  int computed_prefill = std::max(1, seq->prompt_len - seq->prefix_cached_tokens);
  res.prefill_tok_per_s = (static_cast<double>(computed_prefill) * 1000.0) / res.ttft_ms;
  if (seq->generated_tokens > 1 && now_us > seq->first_token_us) {
    double decode_ms = static_cast<double>(now_us - seq->first_token_us) / 1000.0;
    res.decode_tok_per_s = (static_cast<double>(seq->generated_tokens - 1) * 1000.0) /
                           std::max(0.01, decode_ms);
  } else if (seq->generated_tokens == 1) {
    res.decode_tok_per_s = res.prefill_tok_per_s;
  }

  {
    std::lock_guard<std::mutex> lock(mu_);
    if (status.ok()) {
      ++requests_completed_;
      total_prompt_tokens_ += static_cast<uint64_t>(res.prompt_tokens);
      total_prefix_cached_tokens_ += static_cast<uint64_t>(res.prefix_cached_tokens);
      total_generated_tokens_ += static_cast<uint64_t>(res.generated_tokens);
      last_ttft_ms_ = res.ttft_ms;
      sum_ttft_ms_ += res.ttft_ms;
      last_prefill_tps_ = res.prefill_tok_per_s;
      if (res.decode_tok_per_s > 0.0) {
        last_decode_tps_ = res.decode_tok_per_s;
        peak_decode_tps_ = std::max(peak_decode_tps_, res.decode_tok_per_s);
      }
    }
  }

  if (seq->on_complete) {
    seq->on_complete(std::move(res));
  }
}

void ContinuousBatchScheduler::EngineLoop() {
  std::vector<std::unique_ptr<ActiveSequence>> active;
  active.reserve(static_cast<size_t>(opts_.max_batch_size));

  while (true) {
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [&] { return stop_ || !waiting_.empty() || !active.empty(); });
      if (stop_ && active.empty() && waiting_.empty()) break;
      AdmitWaitingLocked(&active);
    }

    const BackendKind backend = backend_.load(std::memory_order_relaxed);
    std::vector<std::unique_ptr<ActiveSequence>> next_active;
    next_active.reserve(active.size());

    for (auto& seq : active) {
      bool is_cancelled = false;
      {
        std::lock_guard<std::mutex> lock(mu_);
        if (cancelled_ids_.erase(seq->request_id) > 0) is_cancelled = true;
      }
      if (is_cancelled) {
        FinishSequence(std::move(seq), Status::OK(), NowMicros());
        continue;
      }

      Status step_status = Status::OK();
      bool sequence_finished = false;

      if (seq->prefill_cursor < seq->prompt_len) {
        // Chunked prefill: process up to `prefill_chunk_size` tokens so decode streams stay smooth.
        int chunk_end = std::min(seq->prompt_len,
                                 seq->prefill_cursor + std::max(1, opts_.prefill_chunk_size));
        for (int pos = seq->prefill_cursor; pos < chunk_end; ++pos) {
          bool is_last_prompt_token = (pos + 1 == seq->prompt_len);
          float* logits_dst = is_last_prompt_token ? seq->last_logits.data() : nullptr;
          step_status = model_->Forward(seq->seq_id, seq->all_tokens[static_cast<size_t>(pos)], pos,
                                        seq->all_tokens, kv_cache_.get(), &scratch_, backend,
                                        pool_.get(), logits_dst);
          if (!step_status.ok()) break;
        }
        seq->prefill_cursor = chunk_end;

        if (step_status.ok() && seq->prefill_cursor == seq->prompt_len) {
          int prev_tok = seq->all_tokens.back();
          StepToken sampled = seq->sampler.Sample(seq->last_logits.data(),
                                                  model_->config().vocab_size,
                                                  seq->params, seq->all_tokens,
                                                  prev_tok, tokenizer_);
          seq->first_token_us = NowMicros();
          if (sampled.is_eos) {
            sequence_finished = true;
          } else {
            seq->all_tokens.push_back(sampled.token_id);
            seq->output_text.append(sampled.text);
            ++seq->generated_tokens;
            seq->steps.push_back(sampled);
            if (seq->on_token && !seq->on_token(sampled)) {
              sequence_finished = true;
            }
            if (seq->generated_tokens >= seq->params.max_new_tokens ||
                static_cast<int>(seq->all_tokens.size()) >= model_->config().max_seq_len) {
              sequence_finished = true;
            }
          }
        }
      } else {
        // Autoregressive decode step: feed the most recently sampled token at its sequence index.
        int pos = static_cast<int>(seq->all_tokens.size()) - 1;
        int cur_tok = seq->all_tokens.back();
        step_status = model_->Forward(seq->seq_id, cur_tok, pos, seq->all_tokens,
                                      kv_cache_.get(), &scratch_, backend, pool_.get(),
                                      seq->last_logits.data());
        if (step_status.ok()) {
          StepToken sampled = seq->sampler.Sample(seq->last_logits.data(),
                                                  model_->config().vocab_size,
                                                  seq->params, seq->all_tokens,
                                                  cur_tok, tokenizer_);
          if (sampled.is_eos) {
            sequence_finished = true;
          } else {
            seq->all_tokens.push_back(sampled.token_id);
            seq->output_text.append(sampled.text);
            ++seq->generated_tokens;
            seq->steps.push_back(sampled);
            if (seq->on_token && !seq->on_token(sampled)) {
              sequence_finished = true;
            }
            if (seq->generated_tokens >= seq->params.max_new_tokens ||
                static_cast<int>(seq->all_tokens.size()) >= model_->config().max_seq_len) {
              sequence_finished = true;
            }
          }
        }
      }

      if (!step_status.ok() || sequence_finished) {
        FinishSequence(std::move(seq), step_status, NowMicros());
      } else {
        next_active.push_back(std::move(seq));
      }
    }

    active = std::move(next_active);
    {
      std::lock_guard<std::mutex> lock(mu_);
      active_count_ = static_cast<int>(active.size());
    }
  }
}

EngineMetrics ContinuousBatchScheduler::SnapshotMetrics() const {
  EngineMetrics m;
  m.simd_arch = kernels::HostSimdArch();
  BackendKind resolved = kernels::ResolveBackend(backend_.load(std::memory_order_relaxed),
                                                 model_->has_int8_weights());
  m.active_backend = BackendName(resolved);
  m.worker_threads = pool_->num_threads();
  m.model_config = model_->config();
  m.fp32_weight_bytes = model_->fp32_weight_bytes();
  m.int8_weight_bytes = model_->int8_weight_bytes();
  m.kv_stats = kv_cache_->SnapshotStats();

  std::lock_guard<std::mutex> lock(mu_);
  m.requests_completed = requests_completed_;
  m.active_sequences = active_count_;
  m.queued_sequences = static_cast<int>(waiting_.size());
  m.total_prompt_tokens = total_prompt_tokens_;
  m.total_prefix_cached_tokens = total_prefix_cached_tokens_;
  m.total_generated_tokens = total_generated_tokens_;
  m.last_ttft_ms = last_ttft_ms_;
  m.avg_ttft_ms = requests_completed_ > 0
                      ? (sum_ttft_ms_ / static_cast<double>(requests_completed_))
                      : 0.0;
  m.last_decode_tok_per_s = last_decode_tps_;
  m.peak_decode_tok_per_s = peak_decode_tps_;
  m.last_prefill_tok_per_s = last_prefill_tps_;
  return m;
}

}  // namespace llmserve
