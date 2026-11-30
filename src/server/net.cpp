#include "server/net.h"

#include <cstring>
#include <mutex>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <csignal>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace llmserve::net {

void InitNetwork() {
  static std::once_flag once;
  std::call_once(once, [] {
#ifdef _WIN32
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
#else
    std::signal(SIGPIPE, SIG_IGN);
#endif
  });
}

void CloseSocket(SocketHandle sock) {
  if (sock == kInvalidSocket) return;
#ifdef _WIN32
  ::closesocket(static_cast<SOCKET>(sock));
#else
  ::close(sock);
#endif
}

void ShutdownSocket(SocketHandle sock) {
  if (sock == kInvalidSocket) return;
#ifdef _WIN32
  ::shutdown(static_cast<SOCKET>(sock), SD_BOTH);
#else
  ::shutdown(sock, SHUT_RDWR);
#endif
}

Status ListenTcp(const std::string& host, uint16_t port, SocketHandle* out_sock, uint16_t* out_bound_port) {
  InitNetwork();
#ifdef _WIN32
  SOCKET s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (s == INVALID_SOCKET) return Status::IOError("socket() failed");
  char opt = 1;
  ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#else
  int s = ::socket(AF_INET, SOCK_STREAM, 0);
  if (s < 0) return Status::IOError("socket() failed");
  int opt = 1;
  ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (host.empty() || host == "0.0.0.0") {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  } else {
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
      addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }
  }

  if (::bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    CloseSocket(static_cast<SocketHandle>(s));
    return Status::IOError("bind() failed on port " + std::to_string(port));
  }
  if (::listen(s, 64) != 0) {
    CloseSocket(static_cast<SocketHandle>(s));
    return Status::IOError("listen() failed");
  }

  sockaddr_in bound{};
#ifdef _WIN32
  int addr_len = sizeof(bound);
#else
  socklen_t addr_len = sizeof(bound);
#endif
  if (::getsockname(s, reinterpret_cast<sockaddr*>(&bound), &addr_len) == 0 && out_bound_port != nullptr) {
    *out_bound_port = ntohs(bound.sin_port);
  } else if (out_bound_port != nullptr) {
    *out_bound_port = port;
  }

  *out_sock = static_cast<SocketHandle>(s);
  return Status::OK();
}

SocketHandle AcceptClient(SocketHandle listen_sock) {
  sockaddr_in client_addr{};
#ifdef _WIN32
  int len = sizeof(client_addr);
  SOCKET c = ::accept(static_cast<SOCKET>(listen_sock), reinterpret_cast<sockaddr*>(&client_addr), &len);
  if (c == INVALID_SOCKET) return kInvalidSocket;
  char nodelay = 1;
  ::setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
  return static_cast<SocketHandle>(c);
#else
  socklen_t len = sizeof(client_addr);
  int c = ::accept(listen_sock, reinterpret_cast<sockaddr*>(&client_addr), &len);
  if (c < 0) return kInvalidSocket;
  int nodelay = 1;
  ::setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
  return c;
#endif
}

bool SendAll(SocketHandle sock, std::string_view data) {
  size_t sent = 0;
  while (sent < data.size()) {
#ifdef _WIN32
    int n = ::send(static_cast<SOCKET>(sock), data.data() + sent,
                   static_cast<int>(data.size() - sent), 0);
#else
    ssize_t n = ::send(sock, data.data() + sent, data.size() - sent, 0);
#endif
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

int RecvSome(SocketHandle sock, char* buf, size_t len) {
#ifdef _WIN32
  return ::recv(static_cast<SOCKET>(sock), buf, static_cast<int>(len), 0);
#else
  return static_cast<int>(::recv(sock, buf, len, 0));
#endif
}

}  // namespace llmserve::net
