#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "kernels/kernels.h"
#include "llmserve/model.h"
#include "llmserve/scheduler.h"
#include "llmserve/tokenizer.h"

namespace {

double CosineSimilarity(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path = "models/stories42M.bin";
  std::string tok_path = "models/tokenizer.bin";
  bool synthetic = false;
  int gen_tokens = 64;
  int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
  int mt_threads = hw_threads > 0 ? std::min(hw_threads, 8) : 4;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--synthetic") synthetic = true;
    else if (a == "--model" && i + 1 < argc) model_path = argv[++i];
    else if (a == "--tokenizer" && i + 1 < argc) tok_path = argv[++i];
    else if (a == "--tokens" && i + 1 < argc) gen_tokens = std::stoi(argv[++i]);
    else if (a == "--threads" && i + 1 < argc) mt_threads = std::stoi(argv[++i]);
  }

  std::unique_ptr<llmserve::LlamaModel> model_ptr;
  llmserve::Tokenizer tokenizer;
  llmserve::ThreadPool init_pool(mt_threads);

  if (!synthetic) {
    auto m = std::make_unique<llmserve::LlamaModel>();
    llmserve::Status st = m->LoadCheckpoint(model_path, /*build_int8_weights=*/true, &init_pool);
    if (!st.ok()) {
      std::fprintf(stderr, "Note: '%s' not found (%s); falling back to --synthetic benchmark.\n",
                   model_path.c_str(), st.ToString().c_str());
      synthetic = true;
    } else {
      st = tokenizer.LoadBinary(tok_path, m->config().vocab_size);
      if (!st.ok()) {
        synthetic = true;
      } else {
        model_ptr = std::move(m);
      }
    }
  }

  if (synthetic) {
    llmserve::ModelConfig cfg;
    cfg.dim = 512;
    cfg.hidden_dim = 1376;
    cfg.n_layers = 6;
    cfg.n_heads = 8;
    cfg.n_kv_heads = 8;
    cfg.vocab_size = 8192;
    cfg.max_seq_len = 512;
    model_ptr = llmserve::LlamaModel::BuildSyntheticForTesting(cfg, /*build_int8_weights=*/true, 777);
    tokenizer = llmserve::Tokenizer::BuildSyntheticForTesting(cfg.vocab_size);
  }

  const auto& cfg = model_ptr->config();
  double fp32_mb = static_cast<double>(model_ptr->fp32_weight_bytes()) / 1048576.0;
  double int8_mb = static_cast<double>(model_ptr->int8_weight_bytes()) / 1048576.0;
  double compression = int8_mb > 0.0 ? (fp32_mb / int8_mb) : 1.0;

  std::printf("================================================================================\n");
  std::printf(" llmserve Benchmark Suite (%s)\n", synthetic ? "Synthetic Transformer" : model_path.c_str());
  std::printf(" Arch: dim=%d, hidden=%d, layers=%d, heads=%d/%d, vocab=%d, max_seq=%d\n",
              cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads,
              cfg.vocab_size, cfg.max_seq_len);
  std::printf(" Host SIMD ISA: %s | Weight Memory: %.2f MB (FP32) -> %.2f MB (Q8_0, %.2fx smaller)\n",
              llmserve::kernels::HostSimdArch(), fp32_mb, int8_mb, compression);
  std::printf("================================================================================\n\n");

  // 1. Verify single-step FP32 vs Q8_0 logit cosine similarity.
  {
    llmserve::PagedKVCache kv1(16, 16, cfg.n_layers, cfg.kv_dim(), cfg.max_seq_len);
    llmserve::PagedKVCache kv2(16, 16, cfg.n_layers, cfg.kv_dim(), cfg.max_seq_len);
    llmserve::ForwardScratch sc1, sc2;
    std::vector<int> toks = tokenizer.Encode("Once upon a time in a sunlit valley", true, false);
    if (toks.size() > 16) toks.resize(16);
    kv1.AllocateSequence(1, toks, nullptr);
    kv2.AllocateSequence(1, toks, nullptr);
    std::vector<float> logits_fp32(static_cast<size_t>(cfg.vocab_size));
    std::vector<float> logits_int8(static_cast<size_t>(cfg.vocab_size));
    for (size_t i = 0; i < toks.size(); ++i) {
      bool last = (i + 1 == toks.size());
      model_ptr->Forward(1, toks[i], static_cast<int>(i), toks, &kv1, &sc1,
                         llmserve::BackendKind::kSimdFp32, nullptr, last ? logits_fp32.data() : nullptr);
      model_ptr->Forward(1, toks[i], static_cast<int>(i), toks, &kv2, &sc2,
                         llmserve::BackendKind::kSimdInt8, nullptr, last ? logits_int8.data() : nullptr);
    }
    double cos_sim = CosineSimilarity(logits_fp32, logits_int8);
    int top_fp = static_cast<int>(std::max_element(logits_fp32.begin(), logits_fp32.end()) - logits_fp32.begin());
    int top_q8 = static_cast<int>(std::max_element(logits_int8.begin(), logits_int8.end()) - logits_int8.begin());
    std::printf("[1] Quantization Fidelity (Q8_0 vs FP32 across %d layers):\n", cfg.n_layers);
    std::printf("    Logit Cosine Similarity : %.6f  (Top-1 token match: %s, id=%d vs %d)\n\n",
                cos_sim, (top_fp == top_q8 ? "YES" : "NEAR"), top_fp, top_q8);
  }

  // 2. Kernel & Thread-Pool Throughput Matrix.
  struct ConfigRow {
    const char* label;
    llmserve::BackendKind backend;
    int threads;
  };
  std::vector<ConfigRow> configs = {
      {"Scalar FP32 (1T)", llmserve::BackendKind::kScalar, 1},
      {"SIMD FP32   (1T)", llmserve::BackendKind::kSimdFp32, 1},
      {"SIMD INT8   (1T)", llmserve::BackendKind::kSimdInt8, 1},
      {"SIMD FP32   (MT)", llmserve::BackendKind::kSimdFp32, mt_threads},
      {"SIMD INT8   (MT)", llmserve::BackendKind::kSimdInt8, mt_threads},
  };

  std::string bench_prompt =
      "Once upon a time in a quiet village beside a deep blue river, an old lantern maker named Thomas "
      "built a small brass clockwork bird that sang every morning when the sun rose over the hills.";

  std::printf("[2] Inference Throughput (%d generated tokens, greedy deterministic):\n", gen_tokens);
  std::printf("    %-20s | %7s | %12s | %12s | %9s\n",
              "Backend", "Threads", "Prefill t/s", "Decode t/s", "Speedup");
  std::printf("    ---------------------+---------+--------------+--------------+----------\n");

  double baseline_decode = 0.0;
  std::string sample_completion;
  for (const auto& row : configs) {
    llmserve::SchedulerOptions sopts;
    sopts.worker_threads = row.threads;
    sopts.backend = row.backend;
    sopts.kv_num_blocks = 64;
    llmserve::ContinuousBatchScheduler sched(model_ptr.get(), &tokenizer, sopts);

    llmserve::SamplingParams sp;
    sp.max_new_tokens = gen_tokens;
    sp.temperature = 0.0f;
    sp.stop_on_eos = false;
    sp.include_top_logprobs = false;

    // Warmup short pass + clear prefix cache so prefill is measured cold and fairly.
    {
      llmserve::SamplingParams warm = sp;
      warm.max_new_tokens = 4;
      llmserve::RequestResult wres;
      sched.Generate("Warmup run", warm, &wres);
      sched.ClearPrefixCache();
    }

    llmserve::RequestResult res;
    sched.Generate(bench_prompt, sp, &res);
    if (baseline_decode <= 0.0) baseline_decode = res.decode_tok_per_s;
    double speedup = res.decode_tok_per_s / baseline_decode;
    if (row.backend == llmserve::BackendKind::kSimdInt8 && row.threads == mt_threads) {
      sample_completion = res.output_text;
    }

    std::printf("    %-20s | %7d | %12.1f | %12.1f | %8.2fx\n",
                row.label, row.threads, res.prefill_tok_per_s, res.decode_tok_per_s, speedup);
  }
  std::printf("\n");

  // 3. Paged KV-Cache Prefix Reuse & Memory Efficiency Benchmark.
  {
    llmserve::SchedulerOptions sopts;
    sopts.worker_threads = mt_threads;
    sopts.backend = llmserve::BackendKind::kSimdInt8;
    sopts.kv_num_blocks = 128;
    sopts.kv_block_tokens = 16;
    llmserve::ContinuousBatchScheduler sched(model_ptr.get(), &tokenizer, sopts);

    // Construct a ~160-token shared system/context prefix + short user suffix.
    std::string shared_ctx;
    for (int r = 0; r < 5; ++r) {
      shared_ctx += "Once upon a time in a sunlit forest, the animals gathered near the ancient oak tree to listen to stories. ";
    }
    std::string cold_prompt = shared_ctx + "First, the little fox asked a question:";
    std::string warm_prompt = shared_ctx + "Next, the wise owl gave an answer:";

    llmserve::SamplingParams sp;
    sp.max_new_tokens = 16;
    sp.temperature = 0.0f;
    sp.stop_on_eos = false;
    sp.include_top_logprobs = false;

    llmserve::RequestResult cold_res, warm_res;
    sched.Generate(cold_prompt, sp, &cold_res);
    sched.Generate(warm_prompt, sp, &warm_res);

    double ttft_speedup = cold_res.ttft_ms / std::max(0.01, warm_res.ttft_ms);

    // Also measure 4 concurrent shared-prefix requests pinned simultaneously.
    std::vector<std::future<llmserve::RequestResult>> futs;
    for (int k = 0; k < 4; ++k) {
      std::promise<llmserve::RequestResult> prom;
      futs.push_back(prom.get_future());
      auto shared_prom = std::make_shared<std::promise<llmserve::RequestResult>>(std::move(prom));
      llmserve::SamplingParams bsp = sp;
      bsp.max_new_tokens = 24;
      sched.Submit(shared_ctx + " Concurrent branch #" + std::to_string(k) + ":", bsp, nullptr,
                   [shared_prom](llmserve::RequestResult r) { shared_prom->set_value(std::move(r)); });
    }
    size_t peak_pinned = 0, peak_contig = 0;
    for (int poll = 0; poll < 50; ++poll) {
      auto m = sched.SnapshotMetrics();
      if (m.kv_stats.pinned_memory_bytes > peak_pinned) {
        peak_pinned = m.kv_stats.pinned_memory_bytes;
        peak_contig = m.kv_stats.contiguous_equiv_bytes;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    for (auto& f : futs) f.get();

    double mem_saving_pct = peak_contig > 0
                                ? (100.0 * (1.0 - static_cast<double>(peak_pinned) / static_cast<double>(peak_contig)))
                                : 0.0;

    std::printf("[3] Paged KV-Cache & Content-Addressable Prefix Caching:\n");
    std::printf("    Cold-Cache TTFT (%d prompt tok) : %7.2f ms  (reused %d tok)\n",
                cold_res.prompt_tokens, cold_res.ttft_ms, cold_res.prefix_cached_tokens);
    std::printf("    Warm-Cache TTFT (%d prompt tok) : %7.2f ms  (reused %d tok -> %.2fx faster TTFT!)\n",
                warm_res.prompt_tokens, warm_res.ttft_ms, warm_res.prefix_cached_tokens, ttft_speedup);
    if (peak_contig > 0) {
      std::printf("    4x Shared-Prefix KV Memory      : %.2f MB paged vs %.2f MB contiguous (%.1f%% saved)\n\n",
                  static_cast<double>(peak_pinned) / 1048576.0,
                  static_cast<double>(peak_contig) / 1048576.0,
                  mem_saving_pct);
    }
  }

  if (!synthetic && !sample_completion.empty()) {
    std::string snippet = sample_completion.substr(0, 180);
    for (char& c : snippet) {
      if (c == '\n' || c == '\r') c = ' ';
    }
    std::printf("[Sample Generation] \"%s...\"\n", snippet.c_str());
  }
  return 0;
}
