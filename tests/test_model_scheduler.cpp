#include <cmath>
#include <future>
#include <thread>
#include <vector>

#include "llmserve/model.h"
#include "llmserve/scheduler.h"
#include "llmserve/tokenizer.h"
#include "test_framework.h"

LLMSERVE_TEST(Model_PrefixCachedLogitsMatchColdPrefill_MHA_And_GQA) {
  // Test both Multi-Head Attention (n_kv_heads = 4) and Grouped-Query Attention (n_kv_heads = 2).
  for (int kv_heads : {4, 2}) {
    llmserve::ModelConfig cfg;
    cfg.dim = 64;
    cfg.hidden_dim = 128;
    cfg.n_layers = 3;
    cfg.n_heads = 4;
    cfg.n_kv_heads = kv_heads;
    cfg.vocab_size = 320;
    cfg.max_seq_len = 64;

    auto model = llmserve::LlamaModel::BuildSyntheticForTesting(cfg, /*build_int8_weights=*/true, 9001);

    // Sequence A warms 2 full blocks (16 tokens, block_tokens=8) in shared_cache.
    llmserve::PagedKVCache shared_cache(16, /*block_tokens=*/8, cfg.n_layers, cfg.kv_dim(), cfg.max_seq_len);
    std::vector<int> prompt_a = {1, 5, 8, 13, 21, 34, 55, 89,   // block 0
                                 12, 24, 36, 48, 60, 72, 84, 96, // block 1
                                 101, 102, 103};
    ASSERT_TRUE(shared_cache.AllocateSequence(1, prompt_a, nullptr).ok());
    llmserve::ForwardScratch sc;
    std::vector<float> dummy_logits(static_cast<size_t>(cfg.vocab_size));
    for (size_t i = 0; i < prompt_a.size(); ++i) {
      float* out = (i + 1 == prompt_a.size()) ? dummy_logits.data() : nullptr;
      ASSERT_TRUE(model->Forward(1, prompt_a[i], static_cast<int>(i), prompt_a, &shared_cache, &sc,
                                 llmserve::BackendKind::kSimdFp32, nullptr, out).ok());
    }
    shared_cache.FreeSequence(1);

    // Sequence B shares the first 16 tokens (2 cached blocks) + 5 distinct tail tokens.
    std::vector<int> prompt_b = {1, 5, 8, 13, 21, 34, 55, 89,
                                 12, 24, 36, 48, 60, 72, 84, 96,
                                 200, 205, 210, 215, 220};
    llmserve::PrefixAllocation pa{};
    ASSERT_TRUE(shared_cache.AllocateSequence(2, prompt_b, &pa).ok());
    ASSERT_EQ(pa.reused_tokens, 16);

    std::vector<float> cached_logits(static_cast<size_t>(cfg.vocab_size));
    for (size_t pos = static_cast<size_t>(pa.reused_tokens); pos < prompt_b.size(); ++pos) {
      float* out = (pos + 1 == prompt_b.size()) ? cached_logits.data() : nullptr;
      ASSERT_TRUE(model->Forward(2, prompt_b[pos], static_cast<int>(pos), prompt_b, &shared_cache, &sc,
                                 llmserve::BackendKind::kSimdFp32, nullptr, out).ok());
    }

    // Cold reference run on a completely empty KV cache computing all 21 positions from scratch.
    llmserve::PagedKVCache cold_cache(16, 8, cfg.n_layers, cfg.kv_dim(), cfg.max_seq_len);
    ASSERT_TRUE(cold_cache.AllocateSequence(99, prompt_b, nullptr).ok());
    std::vector<float> cold_logits(static_cast<size_t>(cfg.vocab_size));
    for (size_t pos = 0; pos < prompt_b.size(); ++pos) {
      float* out = (pos + 1 == prompt_b.size()) ? cold_logits.data() : nullptr;
      ASSERT_TRUE(model->Forward(99, prompt_b[pos], static_cast<int>(pos), prompt_b, &cold_cache, &sc,
                                 llmserve::BackendKind::kSimdFp32, nullptr, out).ok());
    }

    for (int v = 0; v < cfg.vocab_size; ++v) {
      ASSERT_NEAR(cached_logits[static_cast<size_t>(v)], cold_logits[static_cast<size_t>(v)], 1e-5f);
    }
  }
}

LLMSERVE_TEST(Scheduler_ConcurrentBatchingPrefixReuseAndBackpressure) {
  llmserve::ModelConfig cfg;
  cfg.dim = 64;
  cfg.hidden_dim = 128;
  cfg.n_layers = 2;
  cfg.n_heads = 4;
  cfg.n_kv_heads = 4;
  cfg.vocab_size = 300;
  cfg.max_seq_len = 64;

  auto model = llmserve::LlamaModel::BuildSyntheticForTesting(cfg, /*build_int8_weights=*/true, 4242);
  auto tok = llmserve::Tokenizer::BuildSyntheticForTesting(cfg.vocab_size);

  llmserve::SchedulerOptions opts;
  opts.max_batch_size = 4;
  opts.prefill_chunk_size = 8;
  opts.kv_num_blocks = 12;      // Tight KV pool forces backpressure & LRU eviction
  opts.kv_block_tokens = 8;
  opts.worker_threads = 2;
  opts.backend = llmserve::BackendKind::kSimdInt8;

  llmserve::ContinuousBatchScheduler sched(model.get(), &tok, opts);

  const std::string shared_prefix = "Once upon a time in the forest ";
  constexpr int kThreads = 6;
  constexpr int kPerThread = 3;
  std::vector<std::thread> clients;
  for (int t = 0; t < kThreads; ++t) {
    clients.emplace_back([&, t] {
      for (int k = 0; k < kPerThread; ++k) {
        llmserve::SamplingParams sp;
        sp.max_new_tokens = 8;
        sp.temperature = 0.0f;
        sp.stop_on_eos = false;
        llmserve::RequestResult res;
        ASSERT_TRUE(sched.Generate(shared_prefix + std::to_string(t * 10 + k), sp, &res).ok());
        ASSERT_EQ(res.generated_tokens, 8);
      }
    });
  }
  for (auto& th : clients) th.join();

  auto m = sched.SnapshotMetrics();
  ASSERT_EQ(m.requests_completed, static_cast<uint64_t>(kThreads * kPerThread));
  ASSERT_EQ(m.active_sequences, 0);
  ASSERT_EQ(m.queued_sequences, 0);
  ASSERT_EQ(m.kv_stats.active_pinned_blocks, 0);
  ASSERT_TRUE(m.total_prefix_cached_tokens > 0);
}

LLMSERVE_TEST(Scheduler_StreamDisconnectCancelsAndFreesBlocks) {
  llmserve::ModelConfig cfg;
  cfg.dim = 64;
  cfg.hidden_dim = 128;
  cfg.n_layers = 2;
  cfg.n_heads = 4;
  cfg.n_kv_heads = 4;
  cfg.vocab_size = 300;
  cfg.max_seq_len = 64;

  auto model = llmserve::LlamaModel::BuildSyntheticForTesting(cfg, true, 5150);
  auto tok = llmserve::Tokenizer::BuildSyntheticForTesting(cfg.vocab_size);
  llmserve::SchedulerOptions opts;
  opts.kv_num_blocks = 16;
  opts.kv_block_tokens = 8;
  llmserve::ContinuousBatchScheduler sched(model.get(), &tok, opts);

  llmserve::SamplingParams sp;
  sp.max_new_tokens = 32;
  sp.temperature = 0.0f;
  sp.stop_on_eos = false;

  int streamed = 0;
  llmserve::RequestResult res;
  ASSERT_TRUE(sched.Generate("Hello world cancellation test", sp, &res,
                             [&](const llmserve::StepToken&) {
                               ++streamed;
                               return streamed < 3;  // Simulate client hangup after 3rd token
                             }).ok());
  ASSERT_EQ(streamed, 3);
  ASSERT_EQ(sched.SnapshotMetrics().kv_stats.active_pinned_blocks, 0);
}
