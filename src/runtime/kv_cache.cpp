#include "llmserve/kv_cache.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <limits>

namespace llmserve {

namespace {

inline uint64_t Mix64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

}  // namespace

PagedKVCache::PagedKVCache(int num_blocks, int block_tokens, int n_layers, int kv_dim, int max_seq_len_ref)
    : num_blocks_(std::max(1, num_blocks)),
      block_tokens_(std::max(1, block_tokens)),
      n_layers_(std::max(1, n_layers)),
      kv_dim_(std::max(1, kv_dim)),
      max_seq_len_ref_(std::max(1, max_seq_len_ref)),
      floats_per_block_(static_cast<size_t>(n_layers_) * block_tokens_ * kv_dim_) {
  key_pool_.resize(static_cast<size_t>(num_blocks_) * floats_per_block_, 0.0f);
  val_pool_.resize(static_cast<size_t>(num_blocks_) * floats_per_block_, 0.0f);
  blocks_.resize(static_cast<size_t>(num_blocks_));
  free_list_.reserve(static_cast<size_t>(num_blocks_));
  // Push in reverse so block 0 is allocated first (clean visual layout in Studio UI).
  for (int i = num_blocks_ - 1; i >= 0; --i) {
    free_list_.push_back(i);
  }
}

uint64_t PagedKVCache::HashTokenBlock(uint64_t parent_hash, const int* tokens, int count) {
  uint64_t h = Mix64(parent_hash ^ 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(count));
  for (int i = 0; i < count; ++i) {
    h = Mix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) + 0x517cc1b727220a95ULL));
  }
  return h == 0 ? 1 : h;
}

float* PagedKVCache::KeyPtr(int block_id, int layer, int slot) {
  size_t offset = static_cast<size_t>(block_id) * floats_per_block_ +
                  (static_cast<size_t>(layer) * block_tokens_ + slot) * kv_dim_;
  return key_pool_.data() + offset;
}

float* PagedKVCache::ValPtr(int block_id, int layer, int slot) {
  size_t offset = static_cast<size_t>(block_id) * floats_per_block_ +
                  (static_cast<size_t>(layer) * block_tokens_ + slot) * kv_dim_;
  return val_pool_.data() + offset;
}

const float* PagedKVCache::KeyPtr(int block_id, int layer, int slot) const {
  size_t offset = static_cast<size_t>(block_id) * floats_per_block_ +
                  (static_cast<size_t>(layer) * block_tokens_ + slot) * kv_dim_;
  return key_pool_.data() + offset;
}

const float* PagedKVCache::ValPtr(int block_id, int layer, int slot) const {
  size_t offset = static_cast<size_t>(block_id) * floats_per_block_ +
                  (static_cast<size_t>(layer) * block_tokens_ + slot) * kv_dim_;
  return val_pool_.data() + offset;
}

int PagedKVCache::AvailableBlocks() const {
  std::lock_guard<std::mutex> lock(mu_);
  int evictable = 0;
  for (const auto& b : blocks_) {
    if (b.ref_count == 0 && b.in_prefix_cache) ++evictable;
  }
  return static_cast<int>(free_list_.size()) + evictable;
}

int PagedKVCache::AllocatePhysicalBlockLocked(int owner_seq_id) {
  if (!free_list_.empty()) {
    int id = free_list_.back();
    free_list_.pop_back();
    PhysicalBlock& b = blocks_[static_cast<size_t>(id)];
    b.ref_count = 1;
    b.filled_tokens = 0;
    b.in_prefix_cache = false;
    b.prefix_hash = 0;
    b.parent_hash = 0;
    b.cached_tokens.clear();
    b.last_access_tick = ++clock_tick_;
    b.owner_seq_id = owner_seq_id;
    return id;
  }

  // Evict the Least-Recently-Used unreferenced (ref_count == 0) cached prefix block.
  int victim = -1;
  uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
  for (int i = 0; i < num_blocks_; ++i) {
    const PhysicalBlock& b = blocks_[static_cast<size_t>(i)];
    if (b.ref_count == 0 && b.in_prefix_cache && b.last_access_tick < oldest_tick) {
      oldest_tick = b.last_access_tick;
      victim = i;
    }
  }
  if (victim < 0) return -1;

  PhysicalBlock& vb = blocks_[static_cast<size_t>(victim)];
  prefix_cache_.erase(vb.prefix_hash);
  vb.ref_count = 1;
  vb.filled_tokens = 0;
  vb.in_prefix_cache = false;
  vb.prefix_hash = 0;
  vb.parent_hash = 0;
  vb.cached_tokens.clear();
  vb.last_access_tick = ++clock_tick_;
  vb.owner_seq_id = owner_seq_id;
  ++lru_evictions_;
  return victim;
}

void PagedKVCache::ReleasePhysicalBlockLocked(int block_id) {
  PhysicalBlock& b = blocks_[static_cast<size_t>(block_id)];
  assert(b.ref_count > 0);
  --b.ref_count;
  if (b.ref_count == 0 && !b.in_prefix_cache) {
    b.filled_tokens = 0;
    b.owner_seq_id = -1;
    free_list_.push_back(block_id);
  }
}

Status PagedKVCache::AllocateSequence(int seq_id, const std::vector<int>& prompt_tokens, PrefixAllocation* out) {
  std::lock_guard<std::mutex> lock(mu_);
  if (sequences_.count(seq_id) > 0) {
    return Status::InvalidArgument("duplicate seq_id: " + std::to_string(seq_id));
  }

  SequenceTable seq;
  int reused_blocks = 0;
  uint64_t parent_hash = 0;

  // Keep at least the final prompt token uncached so Forward() produces next-token logits.
  int max_reusable_tokens = prompt_tokens.empty() ? 0 : static_cast<int>(prompt_tokens.size()) - 1;
  int candidate_full_blocks = max_reusable_tokens / block_tokens_;

  for (int lb = 0; lb < candidate_full_blocks; ++lb) {
    ++prefix_lookup_blocks_;
    const int* slice = prompt_tokens.data() + lb * block_tokens_;
    uint64_t h = HashTokenBlock(parent_hash, slice, block_tokens_);
    auto it = prefix_cache_.find(h);
    if (it == prefix_cache_.end()) break;

    int phys_id = it->second;
    PhysicalBlock& pb = blocks_[static_cast<size_t>(phys_id)];
    if (pb.parent_hash != parent_hash ||
        static_cast<int>(pb.cached_tokens.size()) != block_tokens_ ||
        !std::equal(pb.cached_tokens.begin(), pb.cached_tokens.end(), slice)) {
      break;  // Hash collision guard
    }

    ++pb.ref_count;
    pb.last_access_tick = ++clock_tick_;
    seq.block_ids.push_back(phys_id);
    seq.block_hashes.push_back(h);
    seq.num_tokens += block_tokens_;
    parent_hash = h;
    ++reused_blocks;
    ++prefix_hit_blocks_;
  }

  sequences_.emplace(seq_id, std::move(seq));
  if (out != nullptr) {
    out->reused_blocks = reused_blocks;
    out->reused_tokens = reused_blocks * block_tokens_;
  }
  return Status::OK();
}

Status PagedKVCache::ForkSequence(int src_seq_id, int dst_seq_id) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = sequences_.find(src_seq_id);
  if (it == sequences_.end()) {
    return Status::NotFound("source sequence not found");
  }
  if (sequences_.count(dst_seq_id) > 0) {
    return Status::InvalidArgument("destination sequence already exists");
  }
  SequenceTable copy = it->second;
  for (int phys : copy.block_ids) {
    ++blocks_[static_cast<size_t>(phys)].ref_count;
    blocks_[static_cast<size_t>(phys)].last_access_tick = ++clock_tick_;
  }
  sequences_.emplace(dst_seq_id, std::move(copy));
  return Status::OK();
}

Status PagedKVCache::AcquireWriteSlot(int seq_id, int layer, int pos, float** k_out, float** v_out) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = sequences_.find(seq_id);
  if (it == sequences_.end()) {
    return Status::NotFound("unknown seq_id in AcquireWriteSlot");
  }
  SequenceTable& seq = it->second;
  int lb = pos / block_tokens_;
  int slot = pos % block_tokens_;

  if (lb > static_cast<int>(seq.block_ids.size())) {
    return Status::InvalidArgument("non-sequential KV block write");
  }

  if (lb == static_cast<int>(seq.block_ids.size())) {
    int phys = AllocatePhysicalBlockLocked(seq_id);
    if (phys < 0) {
      return Status::ResourceExhausted("PagedKVCache out of physical KV blocks");
    }
    seq.block_ids.push_back(phys);
    seq.block_hashes.push_back(0);
  } else {
    int phys = seq.block_ids[static_cast<size_t>(lb)];
    PhysicalBlock& pb = blocks_[static_cast<size_t>(phys)];
    // Copy-on-Write if this physical block is shared across sequences or sealed in prefix cache.
    if (pb.ref_count > 1 || pb.in_prefix_cache) {
      int new_phys = AllocatePhysicalBlockLocked(seq_id);
      if (new_phys < 0) {
        return Status::ResourceExhausted("PagedKVCache out of blocks during Copy-on-Write");
      }
      int valid_slots = std::min(pb.filled_tokens, block_tokens_);
      for (int l = 0; l < n_layers_; ++l) {
        std::memcpy(KeyPtr(new_phys, l, 0), KeyPtr(phys, l, 0),
                    static_cast<size_t>(valid_slots) * kv_dim_ * sizeof(float));
        std::memcpy(ValPtr(new_phys, l, 0), ValPtr(phys, l, 0),
                    static_cast<size_t>(valid_slots) * kv_dim_ * sizeof(float));
      }
      blocks_[static_cast<size_t>(new_phys)].filled_tokens = valid_slots;
      ReleasePhysicalBlockLocked(phys);
      seq.block_ids[static_cast<size_t>(lb)] = new_phys;
      seq.block_hashes[static_cast<size_t>(lb)] = 0;
      ++cow_splits_;
    }
  }

  int active_phys = seq.block_ids[static_cast<size_t>(lb)];
  blocks_[static_cast<size_t>(active_phys)].last_access_tick = ++clock_tick_;
  *k_out = KeyPtr(active_phys, layer, slot);
  *v_out = ValPtr(active_phys, layer, slot);
  return Status::OK();
}

void PagedKVCache::GetReadSlot(int seq_id, int layer, int pos, const float** k_out, const float** v_out) const {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = sequences_.find(seq_id);
  assert(it != sequences_.end());
  int lb = pos / block_tokens_;
  int slot = pos % block_tokens_;
  int phys = it->second.block_ids[static_cast<size_t>(lb)];
  *k_out = KeyPtr(phys, layer, slot);
  *v_out = ValPtr(phys, layer, slot);
}

void PagedKVCache::GetSequenceBlocks(int seq_id, std::vector<int>* block_ids_out) const {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = sequences_.find(seq_id);
  if (it == sequences_.end()) {
    block_ids_out->clear();
    return;
  }
  *block_ids_out = it->second.block_ids;
}

void PagedKVCache::CommitToken(int seq_id, int pos, const std::vector<int>& seq_tokens_so_far) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = sequences_.find(seq_id);
  if (it == sequences_.end()) return;
  SequenceTable& seq = it->second;

  int lb = pos / block_tokens_;
  int slot = pos % block_tokens_;
  if (lb >= static_cast<int>(seq.block_ids.size())) return;

  int phys = seq.block_ids[static_cast<size_t>(lb)];
  PhysicalBlock& pb = blocks_[static_cast<size_t>(phys)];
  pb.filled_tokens = std::max(pb.filled_tokens, slot + 1);
  seq.num_tokens = std::max(seq.num_tokens, pos + 1);

  // When the final slot of a logical block is committed, seal and publish it into the prefix cache.
  if (slot + 1 == block_tokens_ && !pb.in_prefix_cache &&
      static_cast<int>(seq_tokens_so_far.size()) >= (lb + 1) * block_tokens_) {
    uint64_t parent_hash = (lb == 0) ? 0 : seq.block_hashes[static_cast<size_t>(lb - 1)];
    if (lb == 0 || parent_hash != 0) {
      const int* slice = seq_tokens_so_far.data() + lb * block_tokens_;
      uint64_t h = HashTokenBlock(parent_hash, slice, block_tokens_);

      auto existing = prefix_cache_.find(h);
      if (existing != prefix_cache_.end()) {
        int canon_phys = existing->second;
        PhysicalBlock& canon = blocks_[static_cast<size_t>(canon_phys)];
        if (canon_phys != phys && canon.parent_hash == parent_hash &&
            static_cast<int>(canon.cached_tokens.size()) == block_tokens_ &&
            std::equal(canon.cached_tokens.begin(), canon.cached_tokens.end(), slice)) {
          // Deduplicate: point sequence at canonical block and return duplicate immediately!
          ++canon.ref_count;
          canon.last_access_tick = ++clock_tick_;
          ReleasePhysicalBlockLocked(phys);
          seq.block_ids[static_cast<size_t>(lb)] = canon_phys;
          seq.block_hashes[static_cast<size_t>(lb)] = h;
          return;
        }
      }

      pb.in_prefix_cache = true;
      pb.prefix_hash = h;
      pb.parent_hash = parent_hash;
      pb.cached_tokens.assign(slice, slice + block_tokens_);
      pb.last_access_tick = ++clock_tick_;
      prefix_cache_[h] = phys;
      seq.block_hashes[static_cast<size_t>(lb)] = h;
    }
  }
}

void PagedKVCache::FreeSequence(int seq_id) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = sequences_.find(seq_id);
  if (it == sequences_.end()) return;
  for (int phys : it->second.block_ids) {
    ReleasePhysicalBlockLocked(phys);
  }
  sequences_.erase(it);
}

void PagedKVCache::ClearPrefixCache() {
  std::lock_guard<std::mutex> lock(mu_);
  for (int i = 0; i < num_blocks_; ++i) {
    PhysicalBlock& b = blocks_[static_cast<size_t>(i)];
    if (b.in_prefix_cache && b.ref_count == 0) {
      prefix_cache_.erase(b.prefix_hash);
      b.in_prefix_cache = false;
      b.prefix_hash = 0;
      b.parent_hash = 0;
      b.filled_tokens = 0;
      b.owner_seq_id = -1;
      b.cached_tokens.clear();
      free_list_.push_back(i);
    }
  }
}

int PagedKVCache::SequenceLength(int seq_id) const {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = sequences_.find(seq_id);
  return it == sequences_.end() ? 0 : it->second.num_tokens;
}

KVCacheStats PagedKVCache::SnapshotStats() const {
  std::lock_guard<std::mutex> lock(mu_);
  KVCacheStats s;
  s.num_blocks = num_blocks_;
  s.block_tokens = block_tokens_;
  s.free_blocks = static_cast<int>(free_list_.size());
  s.prefix_hit_blocks = prefix_hit_blocks_;
  s.prefix_lookup_blocks = prefix_lookup_blocks_;
  s.cow_splits = cow_splits_;
  s.lru_evictions = lru_evictions_;
  s.pool_memory_bytes = static_cast<size_t>(num_blocks_) * bytes_per_block();

  s.blocks.reserve(static_cast<size_t>(num_blocks_));
  for (int i = 0; i < num_blocks_; ++i) {
    const PhysicalBlock& b = blocks_[static_cast<size_t>(i)];
    if (b.ref_count >= 1) ++s.active_pinned_blocks;
    if (b.ref_count >= 2) ++s.shared_blocks;
    if (b.in_prefix_cache) ++s.cached_prefix_blocks;
    s.blocks.push_back(PhysicalBlockInfo{
        .block_id = i,
        .ref_count = b.ref_count,
        .filled_tokens = b.filled_tokens,
        .is_cached_prefix = b.in_prefix_cache,
        .owner_seq_id = b.owner_seq_id,
    });
  }

  s.pinned_memory_bytes = static_cast<size_t>(s.active_pinned_blocks) * bytes_per_block();
  size_t per_token_kv_bytes = static_cast<size_t>(n_layers_) * kv_dim_ * 2 * sizeof(float);
  s.contiguous_equiv_bytes = sequences_.size() * static_cast<size_t>(max_seq_len_ref_) * per_token_kv_bytes;
  return s;
}

}  // namespace llmserve
