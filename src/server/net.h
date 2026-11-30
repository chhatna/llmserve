#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "llmserve/status.h"

namespace llmserve::net {

#ifdef _WIN32
using SocketHandle = uintptr_t;
constexpr SocketHandle kInvalidSocket = ~static_cast<uintptr_t>(0);
#else
using SocketHandle = int;
constexpr SocketHandle kInvalidSocket = -1;
#endif

void InitNetwork();
void CloseSocket(SocketHandle sock);
void ShutdownSocket(SocketHandle sock);

// Binds a listening TCP socket on `host:port` (port=0 binds an OS-assigned ephemeral port).
Status ListenTcp(const std::string& host, uint16_t port, SocketHandle* out_sock, uint16_t* out_bound_port);

SocketHandle AcceptClient(SocketHandle listen_sock);

bool SendAll(SocketHandle sock, std::string_view data);
int RecvSome(SocketHandle sock, char* buf, size_t len);

}  // namespace llmserve::net
