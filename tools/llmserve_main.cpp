#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>

#include "kernels/kernels.h"
#include "llmserve/model.h"
#include "llmserve/scheduler.h"
#include "llmserve/server.h"
#include "llmserve/tokenizer.h"

namespace {
std::atomic<bool> g_shutdown{false};
void SignalHandler(int) { g_shutdown.store(true); }
}  // namespace

int main(int argc, char** argv) {
  std::string model_path = "models/stories42M.bin";
  std::string tok_path = "models/tokenizer.bin";
  std::string prompt = "Once upon a time";
  std::string host = "127.0.0.1";
  uint16_t port = 8080;
  bool serve_mode = false;
  int max_tokens = 128;
  float temperature = 0.75f;
  float top_p = 0.90f;
  int threads = 0;
  int kv_blocks = 128;
  uint64_t seed = 42;
  llmserve::BackendKind backend = llmserve::BackendKind::kSimdInt8;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << a << "\n";
        std::exit(1);
      }
      return argv[++i];
    };
    if (a == "--model") model_path = next();
    else if (a == "--tokenizer") tok_path = next();
    else if (a == "--prompt") prompt = next();
    else if (a == "--serve") serve_mode = true;
    else if (a == "--host") host = next();
    else if (a == "--port") port = static_cast<uint16_t>(std::stoi(next()));
    else if (a == "--tokens") max_tokens = std::stoi(next());
    else if (a == "--temp") temperature = std::stof(next());
    else if (a == "--top-p") top_p = std::stof(next());
    else if (a == "--threads") threads = std::stoi(next());
    else if (a == "--kv-blocks") kv_blocks = std::stoi(next());
    else if (a == "--seed") seed = static_cast<uint64_t>(std::stoull(next()));
    else if (a == "--backend") {
      std::string b = next();
      if (b == "int8" || b == "simd_int8_q8") backend = llmserve::BackendKind::kSimdInt8;
      else if (b == "fp32" || b == "simd_fp32") backend = llmserve::BackendKind::kSimdFp32;
      else if (b == "scalar") backend = llmserve::BackendKind::kScalar;
      else backend = llmserve::BackendKind::kAuto;
    } else if (a == "--help" || a == "-h") {
      std::cout << "Usage: llmserve [options]\n"
                << "  --model <path>       Model .bin checkpoint (default: models/stories42M.bin)\n"
                << "  --tokenizer <path>   Tokenizer .bin file (default: models/tokenizer.bin)\n"
                << "  --serve              Start HTTP/SSE server + Web Studio\n"
                << "  --host <ip>          Bind host (default: 127.0.0.1)\n"
                << "  --port <port>        Bind port (default: 8080)\n"
                << "  --prompt <text>      One-shot CLI completion prompt\n"
                << "  --tokens <n>         Max generated tokens (default: 128)\n"
                << "  --temp <f>           Sampling temperature (default: 0.75, 0 = greedy)\n"
                << "  --backend <mode>     int8 | fp32 | scalar (default: int8)\n"
                << "  --threads <n>        Worker threads (default: auto)\n"
                << "  --kv-blocks <n>      Physical KV blocks in pool (default: 128)\n";
      return 0;
    }
  }

  llmserve::ThreadPool init_pool(threads);
  llmserve::LlamaModel model;
  bool build_q8 = (backend == llmserve::BackendKind::kSimdInt8 || backend == llmserve::BackendKind::kAuto);
  llmserve::Status st = model.LoadCheckpoint(model_path, build_q8, &init_pool);
  if (!st.ok()) {
    std::cerr << "Failed to load model: " << st.ToString() << "\n";
    return 1;
  }
  // Always ensure INT8 weights in server mode so UI can toggle FP32 <-> INT8 live.
  if (serve_mode && !model.has_int8_weights()) {
    model.EnsureInt8Weights(&init_pool);
  }

  llmserve::Tokenizer tokenizer;
  st = tokenizer.LoadBinary(tok_path, model.config().vocab_size);
  if (!st.ok()) {
    std::cerr << "Failed to load tokenizer: " << st.ToString() << "\n";
    return 1;
  }

  llmserve::SchedulerOptions sched_opts;
  sched_opts.worker_threads = threads;
  sched_opts.kv_num_blocks = kv_blocks;
  sched_opts.backend = backend;
  llmserve::ContinuousBatchScheduler scheduler(&model, &tokenizer, sched_opts);

  const auto& cfg = model.config();
  std::fprintf(stderr,
               "[llmserve] Loaded dim=%d layers=%d heads=%d vocab=%d ctx=%d | ISA=%s | FP32=%.1f MB, Q8_0=%.1f MB\n",
               cfg.dim, cfg.n_layers, cfg.n_heads, cfg.vocab_size, cfg.max_seq_len,
               llmserve::kernels::HostSimdArch(),
               static_cast<double>(model.fp32_weight_bytes()) / 1048576.0,
               static_cast<double>(model.int8_weight_bytes()) / 1048576.0);

  if (!serve_mode) {
    llmserve::SamplingParams sp;
    sp.max_new_tokens = max_tokens;
    sp.temperature = temperature;
    sp.top_p = top_p;
    sp.seed = seed;

    std::cout << prompt << std::flush;
    llmserve::RequestResult res;
    st = scheduler.Generate(prompt, sp, &res, [](const llmserve::StepToken& step) {
      std::cout << step.text << std::flush;
      return true;
    });
    std::cout << "\n";
    if (!st.ok()) {
      std::cerr << "Generation error: " << st.ToString() << "\n";
      return 1;
    }
    std::fprintf(stderr,
                 "[llmserve] TTFT: %.2f ms | Prefill: %.1f tok/s | Decode: %.1f tok/s (%d tokens)\n",
                 res.ttft_ms, res.prefill_tok_per_s, res.decode_tok_per_s, res.generated_tokens);
    return 0;
  }

  llmserve::HttpServer server(&scheduler, model_path);
  st = server.Start(host, port);
  if (!st.ok()) {
    std::cerr << "Failed to start HTTP server: " << st.ToString() << "\n";
    return 1;
  }
  std::fprintf(stderr, "[llmserve] Studio & OpenAI SSE API listening at http://%s:%u\n",
               host.c_str(), server.bound_port());

  std::signal(SIGINT, SignalHandler);
  std::signal(SIGTERM, SignalHandler);
  while (!g_shutdown.load()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }
  server.Stop();
  return 0;
}
