#include <vector>

#include "llmserve/kv_cache.h"
#include "test_framework.h"

LLMSERVE_TEST(PagedKVCache_PrefixHitAndZeroLeak) {
  // 8 blocks, 4 tokens per block, 2 layers, kv_dim=8
  llmserve::PagedKVCache cache(8, 4, 2, 8, 64);

  std::vector<int> p1 = {1, 10, 20, 30, 40, 50, 60, 70, 80, 90};  // 10 tokens -> 2 full blocks (0..7) + 2 tail
  llmserve::PrefixAllocation alloc1{};
  ASSERT_TRUE(cache.AllocateSequence(100, p1, &alloc1).ok());
  ASSERT_EQ(alloc1.reused_tokens, 0);

  for (int pos = 0; pos < static_cast<int>(p1.size()); ++pos) {
    for (int l = 0; l < 2; ++l) {
      float *k = nullptr, *v = nullptr;
      ASSERT_TRUE(cache.AcquireWriteSlot(100, l, pos, &k, &v).ok());
      for (int d = 0; d < 8; ++d) {
        k[d] = static_cast<float>(pos * 100 + l * 10 + d);
        v[d] = static_cast<float>(-(pos * 100 + l * 10 + d));
      }
    }
    std::vector<int> prefix(p1.begin(), p1.begin() + pos + 1);
    cache.CommitToken(100, pos, prefix);
  }

  // Second sequence shares first 8 tokens (2 full blocks) and diverges at token 8.
  std::vector<int> p2 = {1, 10, 20, 30, 40, 50, 60, 70, 999};
  llmserve::PrefixAllocation alloc2{};
  ASSERT_TRUE(cache.AllocateSequence(200, p2, &alloc2).ok());
  ASSERT_EQ(alloc2.reused_blocks, 2);
  ASSERT_EQ(alloc2.reused_tokens, 8);

  auto stats_mid = cache.SnapshotStats();
  ASSERT_EQ(stats_mid.shared_blocks, 2);  // Both full prefix blocks have ref_count == 2!

  // Verify shared K/V values read through seq 200 match seq 100's writes.
  const float *rk = nullptr, *rv = nullptr;
  cache.GetReadSlot(200, /*layer=*/1, /*pos=*/6, &rk, &rv);
  ASSERT_NEAR(rk[3], 613.0f, 1e-6f);
  ASSERT_NEAR(rv[3], -613.0f, 1e-6f);

  cache.FreeSequence(100);
  cache.FreeSequence(200);

  auto stats_end = cache.SnapshotStats();
  ASSERT_EQ(stats_end.active_pinned_blocks, 0);
  ASSERT_EQ(stats_end.cached_prefix_blocks, 2);  // Retained in LRU prefix cache with ref=0
  ASSERT_EQ(cache.AvailableBlocks(), 8);         // All 8 blocks available (6 free + 2 evictable)
}

LLMSERVE_TEST(PagedKVCache_ForkAndCopyOnWriteIsolation) {
  llmserve::PagedKVCache cache(8, 4, 2, 4, 32);
  std::vector<int> p = {1, 11, 22};  // 3 tokens (partially filling block 0)
  ASSERT_TRUE(cache.AllocateSequence(1, p, nullptr).ok());

  for (int pos = 0; pos < 2; ++pos) {
    for (int l = 0; l < 2; ++l) {
      float *k = nullptr, *v = nullptr;
      ASSERT_TRUE(cache.AcquireWriteSlot(1, l, pos, &k, &v).ok());
      for (int d = 0; d < 4; ++d) {
        k[d] = 10.0f + static_cast<float>(pos);
        v[d] = 20.0f + static_cast<float>(pos);
      }
    }
    std::vector<int> sub(p.begin(), p.begin() + pos + 1);
    cache.CommitToken(1, pos, sub);
  }

  // Fork seq 1 -> seq 2 (shares block 0 with ref_count=2).
  ASSERT_TRUE(cache.ForkSequence(1, 2).ok());
  ASSERT_EQ(cache.SnapshotStats().shared_blocks, 1);

  // Writing pos=2 on seq 2 must trigger Copy-on-Write without mutating seq 1!
  for (int l = 0; l < 2; ++l) {
    float *k = nullptr, *v = nullptr;
    ASSERT_TRUE(cache.AcquireWriteSlot(2, l, 2, &k, &v).ok());
    k[0] = 777.0f;
    v[0] = 888.0f;
  }
  cache.CommitToken(2, 2, p);
  ASSERT_EQ(cache.SnapshotStats().cow_splits, 1ULL);

  // Overwrite seq 1 at pos=2 with completely different values and check isolation.
  for (int l = 0; l < 2; ++l) {
    float *k = nullptr, *v = nullptr;
    ASSERT_TRUE(cache.AcquireWriteSlot(1, l, 2, &k, &v).ok());
    k[0] = -111.0f;
    v[0] = -222.0f;
  }
  cache.CommitToken(1, 2, p);

  const float *k1 = nullptr, *v1 = nullptr, *k2 = nullptr, *v2 = nullptr;
  cache.GetReadSlot(1, 0, 2, &k1, &v1);
  cache.GetReadSlot(2, 0, 2, &k2, &v2);
  ASSERT_NEAR(k1[0], -111.0f, 1e-6f);
  ASSERT_NEAR(k2[0], 777.0f, 1e-6f);
  // Earlier shared slots (pos=1) remain intact in both branches.
  cache.GetReadSlot(2, 1, 1, &k2, &v2);
  ASSERT_NEAR(k2[0], 11.0f, 1e-6f);

  cache.FreeSequence(1);
  cache.FreeSequence(2);
}

LLMSERVE_TEST(PagedKVCache_LruEvictionUnderPressure) {
  // Small 3-block pool, 4 tokens per block.
  llmserve::PagedKVCache cache(3, 4, 1, 4, 32);

  // Populate 3 distinct cached prefix blocks and release each sequence so ref_count == 0.
  for (int s = 1; s <= 3; ++s) {
    std::vector<int> toks = {s * 10 + 1, s * 10 + 2, s * 10 + 3, s * 10 + 4, 99};
    ASSERT_TRUE(cache.AllocateSequence(s, toks, nullptr).ok());
    for (int pos = 0; pos < 4; ++pos) {
      float *k = nullptr, *v = nullptr;
      ASSERT_TRUE(cache.AcquireWriteSlot(s, 0, pos, &k, &v).ok());
      std::vector<int> sub(toks.begin(), toks.begin() + pos + 1);
      cache.CommitToken(s, pos, sub);
    }
    cache.FreeSequence(s);
  }
  ASSERT_EQ(cache.SnapshotStats().cached_prefix_blocks, 3);
  ASSERT_EQ(cache.SnapshotStats().free_blocks, 0);

  // Touch sequence 1's prefix so sequence 2 becomes the oldest LRU entry.
  std::vector<int> touch1 = {11, 12, 13, 14, 55};
  llmserve::PrefixAllocation pa{};
  ASSERT_TRUE(cache.AllocateSequence(99, touch1, &pa).ok());
  ASSERT_EQ(pa.reused_blocks, 1);
  cache.FreeSequence(99);

  // Allocate a brand-new uncached block -> must evict sequence 2's cached block via LRU!
  std::vector<int> fresh = {500, 501};
  ASSERT_TRUE(cache.AllocateSequence(100, fresh, nullptr).ok());
  float *k = nullptr, *v = nullptr;
  ASSERT_TRUE(cache.AcquireWriteSlot(100, 0, 0, &k, &v).ok());
  ASSERT_EQ(cache.SnapshotStats().lru_evictions, 1ULL);

  // Verify sequence 2's prefix was evicted while sequence 1's prefix is still cached.
  std::vector<int> check2 = {21, 22, 23, 24, 55};
  llmserve::PrefixAllocation pa2{}, pa1{};
  ASSERT_TRUE(cache.AllocateSequence(101, check2, &pa2).ok());
  ASSERT_EQ(pa2.reused_blocks, 0);
  ASSERT_TRUE(cache.AllocateSequence(102, touch1, &pa1).ok());
  ASSERT_EQ(pa1.reused_blocks, 1);

  cache.FreeSequence(100);
  cache.FreeSequence(101);
  cache.FreeSequence(102);
}
