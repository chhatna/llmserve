#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "llmserve/status.h"

namespace llmserve {

// Visual / telemetry state of a single physical KV block for observability endpoints.
struct PhysicalBlockInfo {
  int block_id = 0;
  int ref_count = 0;
  int filled_tokens = 0;
  bool is_cached_prefix = false;
  int owner_seq_id = -1;
};

struct KVCacheStats {
  int num_blocks = 0;
  int block_tokens = 16;
  int free_blocks = 0;
  int active_pinned_blocks = 0;     // Blocks with ref_count >= 1
  int shared_blocks = 0;            // Blocks with ref_count >= 2 (shared across live sequences)
  int cached_prefix_blocks = 0;     // Blocks stored in content-addressable prefix map
  uint64_t prefix_hit_blocks = 0;   // Cumulative full blocks reused without prefill
  uint64_t prefix_lookup_blocks = 0;
  uint64_t cow_splits = 0;          // Copy-on-Write block clones performed
  uint64_t lru_evictions = 0;       // Unreferenced prefix blocks evicted under memory pressure
  size_t pool_memory_bytes = 0;
  size_t pinned_memory_bytes = 0;
  size_t contiguous_equiv_bytes = 0;  // Memory active sequences would consume under fixed max_seq_len slabs
  std::vector<PhysicalBlockInfo> blocks;
};

struct PrefixAllocation {
  int reused_tokens = 0;   // Number of prompt tokens already materialized via prefix cache
  int reused_blocks = 0;
};

// vLLM-style Paged KV-Cache with Reference-Counted Prefix Caching and Copy-on-Write.
//
// Divides KV memory across all layers into fixed-size physical blocks (`block_tokens` tokens
// per block). Sequences hold lightweight logical->physical block tables rather than contiguous
// max_seq_len slabs. Completed full blocks are hashed by their exact token-prefix chain into an
// evictable cache so concurrent or subsequent requests sharing a system prompt reuse the same
// physical KV blocks (`ref_count++`) and skip redundant prefill computation.
class PagedKVCache {
 public:
  PagedKVCache(int num_blocks, int block_tokens, int n_layers, int kv_dim, int max_seq_len_ref = 1024);

  int num_blocks() const { return num_blocks_; }
  int block_tokens() const { return block_tokens_; }
  int n_layers() const { return n_layers_; }
  int kv_dim() const { return kv_dim_; }
  size_t bytes_per_block() const { return floats_per_block_ * 2 * sizeof(float); }

  // Returns how many blocks can be allocated right now (free blocks + unreferenced cached blocks).
  int AvailableBlocks() const;

  // Creates a new sequence and attaches any matching full prefix blocks from the prefix cache.
  // Leaves at least 1 final prompt token uncached so the model computes final-token logits.
  Status AllocateSequence(int seq_id, const std::vector<int>& prompt_tokens, PrefixAllocation* out);

  // Forks `src_seq_id` into `dst_seq_id` in O(num_logical_blocks) via ref_count++ (zero KV copy).
  Status ForkSequence(int src_seq_id, int dst_seq_id);

  // Ensures `seq_id` has an exclusive writable slot for `pos` (performing Copy-on-Write if shared
  // or cached) and returns pointers to K and V vectors `[kv_dim]` for `(layer, pos)`.
  Status AcquireWriteSlot(int seq_id, int layer, int pos, float** k_out, float** v_out);

  // Read-only pointer to K and V `[kv_dim]` for `(seq_id, layer, pos)`.
  void GetReadSlot(int seq_id, int layer, int pos, const float** k_out, const float** v_out) const;

  // Snapshots a sequence's logical->physical block table once per forward step so
  // PagedAttention iterates across physical pages with zero mutex overhead in the hot loop.
  void GetSequenceBlocks(int seq_id, std::vector<int>* block_ids_out) const;

  const float* BlockKeyLayerPtr(int phys_block_id, int layer) const {
    return KeyPtr(phys_block_id, layer, 0);
  }
  const float* BlockValLayerPtr(int phys_block_id, int layer) const {
    return ValPtr(phys_block_id, layer, 0);
  }

  // Marks token `pos` as committed in `seq_id`. When a logical block becomes full (`block_tokens`
  // tokens), hashes its chained token sequence and publishes/deduplicates it in the prefix cache.
  void CommitToken(int seq_id, int pos, const std::vector<int>& seq_tokens_so_far);

  // Releases all blocks pinned by `seq_id`. Cached prefix blocks remain resident with ref_count=0
  // until evicted by LRU; uncached tail blocks return immediately to the free list.
  void FreeSequence(int seq_id);

  // Clears all unreferenced cached prefix blocks.
  void ClearPrefixCache();

  int SequenceLength(int seq_id) const;
  KVCacheStats SnapshotStats() const;

 private:
  struct PhysicalBlock {
    int ref_count = 0;
    int filled_tokens = 0;
    bool in_prefix_cache = false;
    uint64_t prefix_hash = 0;
    std::vector<int> cached_tokens;  // Exact tokens for collision-proof verification
    uint64_t parent_hash = 0;
    uint64_t last_access_tick = 0;
    int owner_seq_id = -1;
  };

  struct SequenceTable {
    std::vector<int> block_ids;
    std::vector<uint64_t> block_hashes;
    int num_tokens = 0;
  };

  int AllocatePhysicalBlockLocked(int owner_seq_id);
  void ReleasePhysicalBlockLocked(int block_id);
  float* KeyPtr(int block_id, int layer, int slot);
  float* ValPtr(int block_id, int layer, int slot);
  const float* KeyPtr(int block_id, int layer, int slot) const;
  const float* ValPtr(int block_id, int layer, int slot) const;

  static uint64_t HashTokenBlock(uint64_t parent_hash, const int* tokens, int count);

  int num_blocks_ = 0;
  int block_tokens_ = 16;
  int n_layers_ = 0;
  int kv_dim_ = 0;
  int max_seq_len_ref_ = 1024;
  size_t floats_per_block_ = 0;  // n_layers * block_tokens * kv_dim

  std::vector<float> key_pool_;
  std::vector<float> val_pool_;

  mutable std::mutex mu_;
  std::vector<PhysicalBlock> blocks_;
  std::vector<int> free_list_;
  std::unordered_map<uint64_t, int> prefix_cache_;  // prefix_hash -> block_id
  std::unordered_map<int, SequenceTable> sequences_;

  uint64_t clock_tick_ = 0;
  uint64_t prefix_hit_blocks_ = 0;
  uint64_t prefix_lookup_blocks_ = 0;
  uint64_t cow_splits_ = 0;
  uint64_t lru_evictions_ = 0;
};

}  // namespace llmserve
