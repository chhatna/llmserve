# llmserve

A pure C++20 **LLM inference and continuous-batching serving engine** built from scratch with
**zero external dependencies** (no PyTorch, ONNX Runtime, ggml, or third-party HTTP libraries).

`llmserve` implements the full Llama-2 / Grouped-Query Attention transformer stack, custom
**AVX2+FMA** and **ARM64 NEON** SIMD matrix-vector kernels, **symmetric group-wise INT8 (`Q8_0`)
weight and dynamic activation quantization**, a **vLLM-style Paged KV-Cache** with
reference-counted content-addressable prefix caching and Copy-on-Write, an iteration-level
**continuous batching scheduler** with chunked prefill, and an **OpenAI-compatible HTTP/1.1 +
Server-Sent Events (SSE) server** with a built-in real-time profiler UI.

![llmserve Studio — Token Probability X-Ray & Paged KV-Cache](docs/screenshots/studio_xray_kv.png)

![llmserve Studio — Live 4x Concurrent Batching with Shared Prefix KV Pages](docs/screenshots/studio_live_shared_kv.png)

---

## Highlights

- **14.6x decode speedup over scalar FP32** (`39.3` -> `574.1 tok/s`, and `1,053.4 tok/s` prefill
  on TinyLlama-42M) by combining 4-row register-blocked AVX2 INT8 (`Q8_0`) kernels with a
  Dekker-synchronized hybrid spin-park thread pool.
- **3.55x smaller model weight footprint** (`159.03 MB` FP32 -> `44.75 MB` `Q8_0`, 32 weights per
  FP32 scale) at **0.999993 logit cosine similarity** and exact Top-1 token agreement across 8
  transformer layers.
- **vLLM-style Paged KV-Cache + Content-Addressable Prefix Caching**:
  - Splits KV memory into non-contiguous 16-token physical pages with per-sequence block tables,
    saving **92.6% KV memory** on concurrent shared-prefix workloads versus contiguous
    `max_seq_len` slab pre-allocation (`9.50 MB` vs `128.00 MB`).
  - Chains 64-bit hashes over full 16-token blocks so requests sharing a system or context prefix
    reuse the exact same physical KV pages (`ref_count++`) and skip redundant prefill compute,
    cutting **Time-To-First-Token (TTFT) by 5.5x** (`140.1 ms` -> `25.6 ms`).
  - Supports O(blocks) `ForkSequence` sharing with **Copy-on-Write (CoW)** page splitting on
    divergent writes and **LRU eviction** of unreferenced cached prefix blocks under memory
    pressure.
- **Continuous Batching & Chunked Prefill**:
  - Iteration-level scheduling admits new requests and reclaims KV pages the instant any sequence
    finishes or an SSE client disconnects.
  - Bounds prefill work per iteration (`prefill_chunk_size = 64`) and skips the 32K-row classifier
    head on intermediate prompt positions so long prompts do not stall active decode streams.
- **OpenAI-Compatible HTTP/SSE Server + Embedded Web Studio**:
  - Supports `/v1/completions`, `/v1/chat/completions` (`"stream": true` SSE and JSON),
    `/v1/models`, `/v1/metrics`, and live backend hot-switching (`/v1/control`).
  - Zero-CDN single-page Studio (`GET /`) visualizes every physical KV block (`free`, `active`,
    `shared ref>=2`, `cached LRU`), live TTFT/decode telemetry, and per-token Top-5 candidate
    probabilities + Shannon entropy.

---

## Architecture

```
  HTTP / OpenAI Client (curl, SDK, Web Studio)
       |  POST /v1/completions  |  POST /v1/chat/completions (SSE stream: true)
       v
  +-------------------------------------------------------------------------+
  | ContinuousBatchScheduler                                                |
  |  - Admission backpressure against available PagedKVCache blocks         |
  |  - Chunked prefill (skips 32K vocab head on non-terminal prompt tokens) |
  |  - Iteration-level decode + immediate KV reclamation on EOS / disconnect|
  +-----------------------------------+-------------------------------------+
                                      |
          +---------------------------+---------------------------+
          v                                                       v
  +-------------------------------+             +-----------------------------------+
  | PagedKVCache                  |             | LlamaModel + SIMD Kernels         |
  |  - Physical 16-tok KV pages   |             |  - Zero-copy mmap / Win32 mapping |
  |  - Seq logical->phys tables   |             |  - BPE Tokenizer (<0xXX> fallback)|
  |  - Chained Mix64 prefix cache |             |  - RoPE, RMSNorm, GQA/MHA, SwiGLU |
  |  - Ref-counting, CoW & LRU    |             |  - 4-row AVX2+FMA & Q8_0 INT8     |
  +-------------------------------+             |  - Hybrid spin-park ThreadPool    |
                                                +-----------------------------------+
```

---

## Benchmarks

Measured on an AMD Ryzen AI 7 PRO 350 (`AVX2+FMA`, MSYS2 GCC 16.1 `-O3 -mavx2 -mfma`) running
pretrained **TinyLlama-42M** (`dim=512, hidden=1376, layers=8, heads=8, vocab=32,000, max_seq=1024`):

### 1. Compute Kernel & Quantization Scaling

| Backend | Threads | Weight Memory | Prefill (tok/s) | Decode (tok/s) | Decode Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `scalar_fp32` | 1 | 159.03 MB | 61.4 | 39.3 | 1.00x |
| `simd_fp32` (AVX2+FMA) | 1 | 159.03 MB | 293.7 | 158.0 | 4.02x |
| `simd_int8_q8` (AVX2 Q8_0) | 1 | 44.75 MB | 755.5 | 383.2 | 9.76x |
| `simd_fp32` (AVX2+FMA) | 6 | 159.03 MB | 494.0 | 274.0 | 6.98x |
| **`simd_int8_q8` (AVX2 Q8_0)** | **6** | **44.75 MB** | **1,053.4** | **574.1** | **14.62x** |

- **Quantization fidelity**: `Q8_0` (symmetric 32-element group INT8 weights + dynamic per-group
  INT8 activations) achieves **0.999993 cosine similarity** on final vocabulary logits against
  full FP32 across all 8 decoder layers.
- **Why a naive thread pool regressed on INT8 — and how fixing it gave 14.6x**:
  With `std::condition_variable` worker wakeups per matrix projection, 8-thread `Q8_0` decode
  initially *regressed* from `399 tok/s` (1T) to `353 tok/s` (8T). A quantized `512x512` weight
  matrix is only `288 KB` — it fits inside a single core's L2 cache and executes in ~4 us, while
  56 kernel futex wakeups per token added ~1.5 ms of scheduling overhead. Switching `ThreadPool`
  to spin briefly on a cache-line-aligned atomic generation counter (`_mm_pause` with Dekker
  `seq_cst` sleep handoff when idle) and gating multi-thread dispatch to L3/DRAM-sized matrices
  (`>= 512K` weights, such as FFN projections and the 32K-row classifier head) boosted decode to
  **574.1 tok/s** and prefill to **1,053.4 tok/s**.

### 2. Paged KV-Cache & Prefix Reuse

| Workload | TTFT (ms) | Prompt Tokens Reused | KV Memory Pinned |
| :--- | :---: | :---: | :---: |
| Cold Prefix Cache (131 prompt tokens) | 140.07 ms | 0 / 131 | — |
| **Warm Prefix Cache (131 prompt tokens)** | **25.64 ms (5.46x faster)** | **112 / 131 (7 pages)** | Shared zero-copy |
| **4x Concurrent Shared-Prefix Streams** | Batched SSE | 3x shared pages (`ref=4`) | **9.50 MB** (vs **128.00 MB** contiguous -> **92.6% saved**) |

---

## Quick Start

### 1. Build

With **CMake** (Linux, macOS Apple Silicon / Intel, Windows):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/llmserve_tests
```

Or directly on **Windows (MinGW-w64 / MSYS2 `g++`)** without CMake:

```powershell
.\build.ps1
.\build\llmserve_tests.exe
```

### 2. Download a Pretrained Checkpoint

```bash
python scripts/download_model.py --size 42m
```

### 3. Run Benchmarks, CLI, or Live Studio Server

```bash
# Full kernel + quantization + Paged KV-Cache benchmark suite
./build/llmbench --model models/stories42M.bin --tokenizer models/tokenizer.bin --threads 6

# Stream tokens directly in the terminal
./build/llmserve --model models/stories42M.bin --tokenizer models/tokenizer.bin \
  --prompt "Once upon a time in a sunlit mountain village," --tokens 120

# Start the OpenAI-compatible HTTP/SSE server + Web Studio on http://127.0.0.1:8080
./build/llmserve --model models/stories42M.bin --tokenizer models/tokenizer.bin --serve --port 8080
```

Query via standard OpenAI-compatible `curl` (streaming SSE):

```bash
curl -N http://127.0.0.1:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Once upon a time","max_tokens":64,"temperature":0.7,"stream":true}'
```

---

## Testing & Verification

`llmserve_tests` runs 13 deterministic unit and integration suites (also executed under
**AddressSanitizer + UndefinedBehaviorSanitizer** and **ThreadSanitizer** in GitHub Actions CI):

- **SIMD & Quantization Oracles**: `Q8_0` reconstruction error bounds, odd tail padding, 4-row
  AVX2/NEON `MatVecFp32` and `MatVecInt8` equivalence against scalar reference, RoPE Euclidean
  norm conservation, shift-invariant softmax.
- **Tokenizer**: highest-score BPE merge priority and arbitrary multi-byte UTF-8 round-trip via
  `<0xXX>` byte fallback.
- **Paged KV-Cache**: prefix-hash hit & deduplication, `ForkSequence` Copy-on-Write isolation
  across layers, LRU eviction of unreferenced cached pages under block exhaustion, zero block leaks.
- **Transformer & Scheduler**: bit-exact equivalence (`< 1e-5`) between prefix-cached prefill and
  cold prefill for both MHA and Grouped-Query Attention (GQA), 6-thread × 3-request concurrent
  batching under tight KV backpressure, and immediate KV block reclamation on SSE stream disconnect.
- **HTTP/SSE Server**: live loopback socket tests covering Studio UI, `/v1/completions`,
  streaming `/v1/chat/completions`, and `/v1/control` runtime backend switching.

---

## Related Systems Projects

- [**raftkv**](https://github.com/chhatna/raftkv) — Raft-replicated key-value store in C++20 with
  leader-side group commit, ReadIndex linearizable reads, and fault-injection testing. The
  optional persistent engine is the LSM-tree implementation vendored in that repository at
  `third_party/lsmkv`.

## License

MIT. See [`LICENSE`](LICENSE). Weights are not included. Download a checkpoint with
`scripts/download_model.py` and keep it under `models/`, which is gitignored.
