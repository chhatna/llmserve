#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace llmserve::test {

struct TestCase {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& Registry() {
  static std::vector<TestCase> tests;
  return tests;
}

struct Registrar {
  Registrar(const char* name, std::function<void()> fn) {
    Registry().push_back(TestCase{name, std::move(fn)});
  }
};

#define LLMSERVE_TEST(name)                                                   \
  static void Test_##name();                                                  \
  static ::llmserve::test::Registrar reg_##name(#name, &Test_##name);         \
  static void Test_##name()

#define ASSERT_TRUE(cond)                                                     \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "  [FAIL] %s:%d: ASSERT_TRUE(%s)\n",               \
                   __FILE__, __LINE__, #cond);                                \
      std::abort();                                                           \
    }                                                                         \
  } while (0)

#define ASSERT_EQ(a, b)                                                       \
  do {                                                                        \
    auto _va = (a);                                                           \
    auto _vb = (b);                                                           \
    if (!(_va == _vb)) {                                                      \
      std::ostringstream _oss;                                                \
      _oss << "  [FAIL] " << __FILE__ << ":" << __LINE__                      \
           << ": expected " << #a << " == " << #b                             \
           << " (got " << _va << " vs " << _vb << ")\n";                      \
      std::cerr << _oss.str();                                                \
      std::abort();                                                           \
    }                                                                         \
  } while (0)

#define ASSERT_NEAR(a, b, tol)                                                \
  do {                                                                        \
    double _da = static_cast<double>(a);                                      \
    double _db = static_cast<double>(b);                                      \
    double _dt = static_cast<double>(tol);                                    \
    if (std::fabs(_da - _db) > _dt) {                                         \
      std::fprintf(stderr, "  [FAIL] %s:%d: |%g - %g| = %g > %g\n",           \
                   __FILE__, __LINE__, _da, _db, std::fabs(_da - _db), _dt);  \
      std::abort();                                                           \
    }                                                                         \
  } while (0)

}  // namespace llmserve::test
