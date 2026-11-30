#include <cstring>
#include <sstream>
#include <string>

#include "llmserve/model.h"
#include "llmserve/scheduler.h"
#include "llmserve/server.h"
#include "llmserve/tokenizer.h"
#include "server/net.h"
#include "test_framework.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <sys/socket.h>
#endif

namespace {

std::string RawHttpCall(uint16_t port, const std::string& method, const std::string& path,
                        const std::string& body = "") {
  llmserve::net::InitNetwork();
#ifdef _WIN32
  SOCKET s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
#else
  int s = ::socket(AF_INET, SOCK_STREAM, 0);
#endif
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  int rc = ::connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
  ASSERT_EQ(rc, 0);

  std::ostringstream req;
  req << method << " " << path << " HTTP/1.1\r\n"
      << "Host: 127.0.0.1:" << port << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Connection: close\r\n"
      << "Content-Length: " << body.size() << "\r\n\r\n"
      << body;

  llmserve::net::SocketHandle h = static_cast<llmserve::net::SocketHandle>(s);
  ASSERT_TRUE(llmserve::net::SendAll(h, req.str()));

  std::string resp;
  char buf[4096];
  while (true) {
    int n = llmserve::net::RecvSome(h, buf, sizeof(buf));
    if (n <= 0) break;
    resp.append(buf, static_cast<size_t>(n));
  }
  llmserve::net::CloseSocket(h);
  return resp;
}

}  // namespace

LLMSERVE_TEST(HttpServer_StudioMetricsJsonAndSseStreaming) {
  llmserve::ModelConfig cfg;
  cfg.dim = 64;
  cfg.hidden_dim = 128;
  cfg.n_layers = 2;
  cfg.n_heads = 4;
  cfg.n_kv_heads = 4;
  cfg.vocab_size = 300;
  cfg.max_seq_len = 64;

  auto model = llmserve::LlamaModel::BuildSyntheticForTesting(cfg, true, 8888);
  auto tok = llmserve::Tokenizer::BuildSyntheticForTesting(cfg.vocab_size);
  llmserve::SchedulerOptions sopts;
  sopts.kv_num_blocks = 32;
  sopts.kv_block_tokens = 8;
  llmserve::ContinuousBatchScheduler sched(model.get(), &tok, sopts);

  llmserve::HttpServer server(&sched, "synthetic-test-model");
  ASSERT_TRUE(server.Start("127.0.0.1", /*port=*/0).ok());
  uint16_t port = server.bound_port();
  ASSERT_TRUE(port > 0);

  // 1. Health & Web Studio HTML
  std::string health = RawHttpCall(port, "GET", "/health");
  ASSERT_TRUE(health.find("200 OK") != std::string::npos);
  ASSERT_TRUE(health.find("\"ok\"") != std::string::npos);

  std::string studio = RawHttpCall(port, "GET", "/");
  ASSERT_TRUE(studio.find("200 OK") != std::string::npos);
  ASSERT_TRUE(studio.find("Physical KV-Cache Block Map") != std::string::npos);

  // 2. Non-streaming OpenAI /v1/completions
  std::string comp = RawHttpCall(
      port, "POST", "/v1/completions",
      "{\"prompt\":\"Once upon a time in the forest\",\"max_tokens\":6,\"temperature\":0}");
  ASSERT_TRUE(comp.find("200 OK") != std::string::npos);
  ASSERT_TRUE(comp.find("\"text_completion\"") != std::string::npos);
  ASSERT_TRUE(comp.find("\"completion_tokens\":6") != std::string::npos);

  // 3. Streaming SSE OpenAI /v1/chat/completions
  std::string sse = RawHttpCall(
      port, "POST", "/v1/chat/completions",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"Once upon a time in the forest again\"}],"
      "\"max_tokens\":5,\"temperature\":0,\"stream\":true}");
  ASSERT_TRUE(sse.find("text/event-stream") != std::string::npos);
  ASSERT_TRUE(sse.find("chat.completion.chunk") != std::string::npos);
  ASSERT_TRUE(sse.find("data: [DONE]") != std::string::npos);

  // 4. Live backend switch & metrics endpoint
  std::string ctrl = RawHttpCall(port, "POST", "/v1/control", "{\"backend\":\"simd_fp32\"}");
  ASSERT_TRUE(ctrl.find("\"active_backend\":\"simd_fp32\"") != std::string::npos);

  server.Stop();
}
