#include <cmath>
#include <vector>

#include "kernels/kernels.h"
#include "kernels/quantize.h"
#include "test_framework.h"

namespace {

std::vector<float> MakeRandomVec(size_t n, uint64_t seed) {
  std::vector<float> v(n);
  uint64_t s = seed;
  for (size_t i = 0; i < n; ++i) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    uint64_t r = s * 0x2545f4914f6cdd1dULL;
    v[i] = (static_cast<float>((r >> 40) & 0xFFFFFF) / 8388608.0f) - 1.0f;
  }
  return v;
}

double CosineSim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

}  // namespace

LLMSERVE_TEST(QuantizeQ8_ReconstructionAndTailPadding) {
  // Exercise both exact multiples of 32 (AVX2 fast path) and odd column counts.
  for (int cols : {128, 45, 96}) {
    const int rows = 17;
    auto w = MakeRandomVec(static_cast<size_t>(rows * cols), 101 + static_cast<uint64_t>(cols));
    llmserve::QuantizedTensor qt = llmserve::QuantizeMatrixQ8(w.data(), rows, cols);
    std::vector<float> deq(w.size(), 0.0f);
    llmserve::DequantizeMatrixQ8(qt, deq.data());

    for (size_t i = 0; i < w.size(); ++i) {
      // Max quantization step in [-1, 1] is <= 1 / 127 ~= 0.0079; half-step error <= 0.0041.
      ASSERT_NEAR(w[i], deq[i], 0.006f);
    }
  }
}

LLMSERVE_TEST(MatVecFp32_SimdAndThreadPoolMatchScalar) {
  const int rows = 517;  // Non-multiple of 4 exercises both 4-row unrolled and remainder paths
  const int cols = 288;
  auto w = MakeRandomVec(static_cast<size_t>(rows * cols), 202);
  auto x = MakeRandomVec(static_cast<size_t>(cols), 303);

  std::vector<float> y_scalar(rows), y_simd(rows), y_mt(rows);
  llmserve::ThreadPool pool(4);

  llmserve::kernels::MatVecFp32(y_scalar.data(), w.data(), x.data(), rows, cols,
                                llmserve::BackendKind::kScalar, nullptr);
  llmserve::kernels::MatVecFp32(y_simd.data(), w.data(), x.data(), rows, cols,
                                llmserve::BackendKind::kSimdFp32, nullptr);
  llmserve::kernels::MatVecFp32(y_mt.data(), w.data(), x.data(), rows, cols,
                                llmserve::BackendKind::kSimdFp32, &pool);

  for (int r = 0; r < rows; ++r) {
    ASSERT_NEAR(y_scalar[static_cast<size_t>(r)], y_simd[static_cast<size_t>(r)], 1e-4f);
    ASSERT_NEAR(y_scalar[static_cast<size_t>(r)], y_mt[static_cast<size_t>(r)], 1e-4f);
  }
}

LLMSERVE_TEST(MatVecInt8_SimdMatchesScalarAndApproximatesFp32) {
  const int rows = 515;
  const int cols = 512;
  auto w = MakeRandomVec(static_cast<size_t>(rows * cols), 404);
  auto x = MakeRandomVec(static_cast<size_t>(cols), 505);

  llmserve::QuantizedTensor w_q8 = llmserve::QuantizeMatrixQ8(w.data(), rows, cols);
  llmserve::QuantizedVector x_q8;
  llmserve::QuantizeVectorQ8(x.data(), cols, &x_q8);

  std::vector<float> y_fp32(rows), y_q8_scalar(rows), y_q8_simd(rows);
  llmserve::ThreadPool pool(4);

  llmserve::kernels::MatVecFp32(y_fp32.data(), w.data(), x.data(), rows, cols,
                                llmserve::BackendKind::kScalar, nullptr);
  llmserve::kernels::MatVecInt8(y_q8_scalar.data(), w_q8, x_q8,
                                llmserve::BackendKind::kScalar, nullptr);
  llmserve::kernels::MatVecInt8(y_q8_simd.data(), w_q8, x_q8,
                                llmserve::BackendKind::kSimdInt8, &pool);

  for (int r = 0; r < rows; ++r) {
    ASSERT_NEAR(y_q8_scalar[static_cast<size_t>(r)], y_q8_simd[static_cast<size_t>(r)], 1e-3f);
  }
  double cos_sim = CosineSim(y_fp32, y_q8_simd);
  ASSERT_TRUE(cos_sim > 0.9995);
}

LLMSERVE_TEST(NormSoftmaxAndRoPEInvariants) {
  auto x = MakeRandomVec(64, 606);
  std::vector<float> ones(64, 1.0f);
  std::vector<float> normed(64);
  llmserve::kernels::RmsNorm(normed.data(), x.data(), ones.data(), 64, 1e-6f,
                             llmserve::BackendKind::kSimdFp32);
  float mean_sq = llmserve::kernels::DotFp32(normed.data(), normed.data(), 64,
                                             llmserve::BackendKind::kScalar) / 64.0f;
  ASSERT_NEAR(mean_sq, 1.0f, 1e-4f);

  // Softmax shift invariance + sum-to-one.
  std::vector<float> s1 = x;
  std::vector<float> s2 = x;
  for (float& v : s2) v += 50.0f;
  llmserve::kernels::Softmax(s1.data(), 64);
  llmserve::kernels::Softmax(s2.data(), 64);
  float sum = 0.0f;
  for (size_t i = 0; i < 64; ++i) {
    sum += s1[i];
    ASSERT_NEAR(s1[i], s2[i], 1e-6f);
  }
  ASSERT_NEAR(sum, 1.0f, 1e-5f);

  // RoPE preserves Euclidean norm of query and key vectors.
  std::vector<float> q = x;
  std::vector<float> k(x.begin(), x.begin() + 32);
  float q_norm_before = llmserve::kernels::DotFp32(q.data(), q.data(), 64, llmserve::BackendKind::kScalar);
  float k_norm_before = llmserve::kernels::DotFp32(k.data(), k.data(), 32, llmserve::BackendKind::kScalar);
  llmserve::kernels::ApplyRoPE(q.data(), k.data(), 64, 32, 16, /*pos=*/37, 10000.0f);
  float q_norm_after = llmserve::kernels::DotFp32(q.data(), q.data(), 64, llmserve::BackendKind::kScalar);
  float k_norm_after = llmserve::kernels::DotFp32(k.data(), k.data(), 32, llmserve::BackendKind::kScalar);
  ASSERT_NEAR(q_norm_before, q_norm_after, 1e-4f);
  ASSERT_NEAR(k_norm_before, k_norm_after, 1e-4f);
}
