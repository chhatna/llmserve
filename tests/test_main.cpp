#include <chrono>
#include <cstdio>

#include "test_framework.h"

int main() {
  const auto& tests = llmserve::test::Registry();
  std::printf("Running %zu llmserve tests...\n", tests.size());
  auto t0 = std::chrono::steady_clock::now();

  int passed = 0;
  for (const auto& tc : tests) {
    auto s0 = std::chrono::steady_clock::now();
    tc.fn();
    auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
    std::printf("  [PASS] %-46s (%.2f ms)\n", tc.name.c_str(), ms);
    ++passed;
  }

  auto total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::printf("\nSummary: %d/%zu passed, 0 failed (%.1f ms total)\n", passed, tests.size(), total_ms);
  return 0;
}
