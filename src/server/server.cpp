#include "llmserve/server.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <sstream>

#include "server/net.h"
#include "server/studio_html.h"
#include "util/json.h"

namespace llmserve {

namespace {

struct HttpRequest {
  std::string method;
  std::string path;
  std::string body;
};

bool ReadHttpRequest(net::SocketHandle sock, HttpRequest* req) {
  std::string raw;
  raw.reserve(4096);
  char buf[4096];
  size_t header_end = std::string::npos;

  while (raw.size() < (1u << 20)) {
    int n = net::RecvSome(sock, buf, sizeof(buf));
    if (n <= 0) return false;
    raw.append(buf, static_cast<size_t>(n));
    header_end = raw.find("\r\n\r\n");
    if (header_end != std::string::npos) break;
  }
  if (header_end == std::string::npos) return false;

  size_t line_end = raw.find("\r\n");
  std::string req_line = raw.substr(0, line_end);
  size_t sp1 = req_line.find(' ');
  size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : req_line.find(' ', sp1 + 1);
  if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
  req->method = req_line.substr(0, sp1);
  req->path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);

  // Parse Content-Length (case-insensitive).
  size_t content_length = 0;
  std::string headers_lower = raw.substr(0, header_end);
  for (char& c : headers_lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  size_t cl_pos = headers_lower.find("content-length:");
  if (cl_pos != std::string::npos) {
    content_length = static_cast<size_t>(std::strtoul(headers_lower.c_str() + cl_pos + 15, nullptr, 10));
  }

  size_t body_start = header_end + 4;
  while (raw.size() < body_start + content_length && content_length <= (4u << 20)) {
    int n = net::RecvSome(sock, buf, sizeof(buf));
    if (n <= 0) break;
    raw.append(buf, static_cast<size_t>(n));
  }
  req->body = raw.substr(body_start, content_length);
  return true;
}

void SendHttpResponse(net::SocketHandle sock, int status_code, const char* status_text,
                      const char* content_type, std::string_view body) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
      << "Content-Type: " << content_type << "\r\n"
      << "Access-Control-Allow-Origin: *\r\n"
      << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
      << "Connection: close\r\n"
      << "Content-Length: " << body.size() << "\r\n\r\n";
  std::string hdr = oss.str();
  net::SendAll(sock, hdr);
  if (!body.empty()) {
    net::SendAll(sock, body);
  }
}

std::string FormatStepJson(const StepToken& step) {
  std::ostringstream s;
  s.setf(std::ios::fixed);
  s.precision(4);
  s << "{\"token_id\":" << step.token_id
    << ",\"piece\":\"" << json::Escape(step.text) << "\""
    << ",\"prob\":" << step.selected_prob
    << ",\"entropy\":" << step.entropy_bits
    << ",\"top5\":[";
  for (size_t i = 0; i < step.top_candidates.size(); ++i) {
    if (i > 0) s << ",";
    const auto& c = step.top_candidates[i];
    s << "{\"id\":" << c.token_id
      << ",\"piece\":\"" << json::Escape(c.piece) << "\""
      << ",\"prob\":" << c.prob << "}";
  }
  s << "]}";
  return s.str();
}

}  // namespace

HttpServer::HttpServer(ContinuousBatchScheduler* scheduler, std::string model_name)
    : scheduler_(scheduler), model_name_(std::move(model_name)) {}

HttpServer::~HttpServer() { Stop(); }

Status HttpServer::Start(const std::string& host, uint16_t port) {
  if (running_.load(std::memory_order_acquire)) {
    return Status::InvalidArgument("server already running");
  }
  net::SocketHandle s = net::kInvalidSocket;
  uint16_t actual_port = 0;
  Status st = net::ListenTcp(host, port, &s, &actual_port);
  if (!st.ok()) return st;

  listen_sock_ = static_cast<uintptr_t>(s);
  bound_port_ = actual_port;
  running_.store(true, std::memory_order_release);
  accept_thread_ = std::thread(&HttpServer::AcceptLoop, this);
  return Status::OK();
}

void HttpServer::Stop() {
  if (!running_.exchange(false, std::memory_order_acq_rel)) return;
  net::SocketHandle s = static_cast<net::SocketHandle>(listen_sock_);
  listen_sock_ = ~static_cast<uintptr_t>(0);
  net::ShutdownSocket(s);
  net::CloseSocket(s);

  if (accept_thread_.joinable()) {
    accept_thread_.join();
  }
  std::vector<std::thread> threads;
  {
    std::lock_guard<std::mutex> lock(workers_mu_);
    threads.swap(client_threads_);
  }
  for (auto& t : threads) {
    if (t.joinable()) t.join();
  }
}

void HttpServer::AcceptLoop() {
  while (running_.load(std::memory_order_acquire)) {
    net::SocketHandle client = net::AcceptClient(static_cast<net::SocketHandle>(listen_sock_));
    if (client == net::kInvalidSocket) {
      if (!running_.load(std::memory_order_acquire)) break;
      continue;
    }
    std::lock_guard<std::mutex> lock(workers_mu_);
    client_threads_.emplace_back(&HttpServer::HandleClient, this, static_cast<uintptr_t>(client));
  }
}

std::string HttpServer::BuildMetricsJson() const {
  EngineMetrics m = scheduler_->SnapshotMetrics();
  std::ostringstream oss;
  oss.setf(std::ios::fixed);
  oss.precision(2);
  oss << "{"
      << "\"model\":\"" << json::Escape(model_name_) << "\","
      << "\"simd_arch\":\"" << json::Escape(m.simd_arch) << "\","
      << "\"active_backend\":\"" << json::Escape(m.active_backend) << "\","
      << "\"worker_threads\":" << m.worker_threads << ","
      << "\"fp32_weight_bytes\":" << m.fp32_weight_bytes << ","
      << "\"int8_weight_bytes\":" << m.int8_weight_bytes << ","
      << "\"requests_completed\":" << m.requests_completed << ","
      << "\"active_sequences\":" << m.active_sequences << ","
      << "\"queued_sequences\":" << m.queued_sequences << ","
      << "\"total_prompt_tokens\":" << m.total_prompt_tokens << ","
      << "\"total_prefix_cached_tokens\":" << m.total_prefix_cached_tokens << ","
      << "\"total_generated_tokens\":" << m.total_generated_tokens << ","
      << "\"last_ttft_ms\":" << m.last_ttft_ms << ","
      << "\"avg_ttft_ms\":" << m.avg_ttft_ms << ","
      << "\"last_decode_tok_per_s\":" << m.last_decode_tok_per_s << ","
      << "\"peak_decode_tok_per_s\":" << m.peak_decode_tok_per_s << ","
      << "\"last_prefill_tok_per_s\":" << m.last_prefill_tok_per_s << ","
      << "\"kv_cache\":{"
      << "\"num_blocks\":" << m.kv_stats.num_blocks << ","
      << "\"block_tokens\":" << m.kv_stats.block_tokens << ","
      << "\"free_blocks\":" << m.kv_stats.free_blocks << ","
      << "\"active_pinned_blocks\":" << m.kv_stats.active_pinned_blocks << ","
      << "\"shared_blocks\":" << m.kv_stats.shared_blocks << ","
      << "\"cached_prefix_blocks\":" << m.kv_stats.cached_prefix_blocks << ","
      << "\"prefix_hit_blocks\":" << m.kv_stats.prefix_hit_blocks << ","
      << "\"prefix_lookup_blocks\":" << m.kv_stats.prefix_lookup_blocks << ","
      << "\"cow_splits\":" << m.kv_stats.cow_splits << ","
      << "\"lru_evictions\":" << m.kv_stats.lru_evictions << ","
      << "\"pool_memory_bytes\":" << m.kv_stats.pool_memory_bytes << ","
      << "\"pinned_memory_bytes\":" << m.kv_stats.pinned_memory_bytes << ","
      << "\"contiguous_equiv_bytes\":" << m.kv_stats.contiguous_equiv_bytes << ","
      << "\"blocks\":[";
  for (size_t i = 0; i < m.kv_stats.blocks.size(); ++i) {
    if (i > 0) oss << ",";
    const auto& b = m.kv_stats.blocks[i];
    oss << "{\"id\":" << b.block_id
        << ",\"ref\":" << b.ref_count
        << ",\"filled\":" << b.filled_tokens
        << ",\"cached\":" << (b.is_cached_prefix ? "true" : "false")
        << ",\"owner\":" << b.owner_seq_id << "}";
  }
  oss << "]}}";
  return oss.str();
}

void HttpServer::HandleClient(uintptr_t raw_sock) {
  net::SocketHandle sock = static_cast<net::SocketHandle>(raw_sock);
  HttpRequest req;
  if (!ReadHttpRequest(sock, &req)) {
    net::CloseSocket(sock);
    return;
  }

  if (req.method == "OPTIONS") {
    SendHttpResponse(sock, 204, "No Content", "text/plain", "");
    net::CloseSocket(sock);
    return;
  }

  if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
    SendHttpResponse(sock, 200, "OK", "text/html; charset=utf-8", kStudioHtml);
    net::CloseSocket(sock);
    return;
  }

  if (req.method == "GET" && req.path == "/health") {
    SendHttpResponse(sock, 200, "OK", "application/json", "{\"status\":\"ok\"}");
    net::CloseSocket(sock);
    return;
  }

  if (req.method == "GET" && req.path == "/v1/models") {
    std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"" +
                       json::Escape(model_name_) + "\",\"object\":\"model\"}]}";
    SendHttpResponse(sock, 200, "OK", "application/json", body);
    net::CloseSocket(sock);
    return;
  }

  if (req.method == "GET" && req.path == "/v1/metrics") {
    SendHttpResponse(sock, 200, "OK", "application/json", BuildMetricsJson());
    net::CloseSocket(sock);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/control") {
    std::string b = json::GetString(req.body, "backend", "");
    if (b == "scalar_fp32") scheduler_->SetBackend(BackendKind::kScalar);
    else if (b == "simd_fp32") scheduler_->SetBackend(BackendKind::kSimdFp32);
    else if (b == "simd_int8_q8") scheduler_->SetBackend(BackendKind::kSimdInt8);
    else if (b == "auto") scheduler_->SetBackend(BackendKind::kAuto);

    if (json::GetBool(req.body, "clear_prefix_cache", false)) {
      scheduler_->ClearPrefixCache();
    }
    SendHttpResponse(sock, 200, "OK", "application/json", BuildMetricsJson());
    net::CloseSocket(sock);
    return;
  }

  const bool is_chat = (req.path == "/v1/chat/completions");
  const bool is_comp = (req.path == "/v1/completions");
  if (req.method == "POST" && (is_comp || is_chat)) {
    std::string prompt = is_chat ? json::ExtractChatPrompt(req.body)
                                 : json::GetString(req.body, "prompt", "");
    SamplingParams params;
    params.max_new_tokens = json::GetInt(req.body, "max_tokens", 96);
    params.temperature = static_cast<float>(json::GetNumber(req.body, "temperature", 0.75));
    params.top_k = json::GetInt(req.body, "top_k", 40);
    params.top_p = static_cast<float>(json::GetNumber(req.body, "top_p", 0.90));
    params.repetition_penalty = static_cast<float>(json::GetNumber(req.body, "repetition_penalty", 1.05));
    params.seed = static_cast<uint64_t>(json::GetInt(req.body, "seed", 42));
    bool stream = json::GetBool(req.body, "stream", false);

    if (!stream) {
      RequestResult res;
      Status st = scheduler_->Generate(prompt, params, &res);
      if (!st.ok()) {
        std::string err = "{\"error\":{\"message\":\"" + json::Escape(st.ToString()) + "\"}}";
        SendHttpResponse(sock, 500, "Internal Server Error", "application/json", err);
        net::CloseSocket(sock);
        return;
      }

      std::ostringstream oss;
      oss.setf(std::ios::fixed);
      oss.precision(2);
      oss << "{"
          << "\"id\":\"cmpl-" << res.request_id << "\","
          << "\"object\":\"" << (is_chat ? "chat.completion" : "text_completion") << "\","
          << "\"model\":\"" << json::Escape(model_name_) << "\","
          << "\"choices\":[{";
      if (is_chat) {
        oss << "\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
            << json::Escape(res.output_text) << "\"},\"finish_reason\":\"stop\"";
      } else {
        oss << "\"index\":0,\"text\":\"" << json::Escape(res.output_text)
            << "\",\"finish_reason\":\"stop\"";
      }
      oss << "}],"
          << "\"usage\":{"
          << "\"prompt_tokens\":" << res.prompt_tokens << ","
          << "\"completion_tokens\":" << res.generated_tokens << ","
          << "\"total_tokens\":" << (res.prompt_tokens + res.generated_tokens) << ","
          << "\"prefix_cached_tokens\":" << res.prefix_cached_tokens
          << "},"
          << "\"llmserve_telemetry\":{"
          << "\"ttft_ms\":" << res.ttft_ms << ","
          << "\"total_time_ms\":" << res.total_time_ms << ","
          << "\"prefill_tok_per_s\":" << res.prefill_tok_per_s << ","
          << "\"decode_tok_per_s\":" << res.decode_tok_per_s
          << "}}";
      SendHttpResponse(sock, 200, "OK", "application/json", oss.str());
      net::CloseSocket(sock);
      return;
    }

    // Server-Sent Events (SSE) token-by-token streaming mode.
    std::string sse_hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n"
        "Access-Control-Allow-Origin: *\r\n\r\n";
    if (!net::SendAll(sock, sse_hdr)) {
      net::CloseSocket(sock);
      return;
    }

    RequestResult res;
    scheduler_->Generate(prompt, params, &res, [&](const StepToken& step) -> bool {
      std::ostringstream ev;
      ev << "data: {\"object\":\""
         << (is_chat ? "chat.completion.chunk" : "text_completion.chunk")
         << "\",\"choices\":[{\"index\":0,";
      if (is_chat) {
        ev << "\"delta\":{\"content\":\"" << json::Escape(step.text) << "\"}";
      } else {
        ev << "\"text\":\"" << json::Escape(step.text) << "\"";
      }
      ev << ",\"finish_reason\":null}],\"llmserve_step\":" << FormatStepJson(step) << "}\n\n";
      return net::SendAll(sock, ev.str());
    });

    std::ostringstream fin;
    fin.setf(std::ios::fixed);
    fin.precision(2);
    fin << "data: {\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"stop\"}],"
        << "\"llmserve_summary\":{"
        << "\"prompt_tokens\":" << res.prompt_tokens << ","
        << "\"prefix_cached_tokens\":" << res.prefix_cached_tokens << ","
        << "\"generated_tokens\":" << res.generated_tokens << ","
        << "\"ttft_ms\":" << res.ttft_ms << ","
        << "\"decode_tok_per_s\":" << res.decode_tok_per_s << ","
        << "\"prefill_tok_per_s\":" << res.prefill_tok_per_s
        << "}}\n\ndata: [DONE]\n\n";
    net::SendAll(sock, fin.str());
    net::CloseSocket(sock);
    return;
  }

  SendHttpResponse(sock, 404, "Not Found", "application/json", "{\"error\":\"not found\"}");
  net::CloseSocket(sock);
}

}  // namespace llmserve
