// C++20 deterministic Radix-Prefix, Token-Block Hash & ABA-Safe Min-Heap Eviction Kernel.
// Compiled with -std=c++20 -O3 -Wall -Wextra -Werror -Wconversion -Wshadow -fPIC -shared;
// also verified under -fsanitize=address,undefined. Pure-Python fallback is bit-exact.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr uint64_t kMask64 = 0xFFFFFFFFFFFFFFFFULL;
constexpr size_t kCompactMinHeapSize = 256;
constexpr size_t kCompactBloatFactor = 4;
constexpr int64_t kDenseCap = 1LL << 20;
constexpr uint32_t kAbsent = std::numeric_limits<uint32_t>::max();

inline uint64_t splitmix64_u64(uint64_t x) noexcept {
    uint64_t z = (x + 0x9E3779B97F4A7C15ULL) & kMask64;
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL) & kMask64;
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EBULL) & kMask64;
    return (z ^ (z >> 31)) & kMask64;
}

inline uint64_t chain_hash_u64(uint64_t parent_hash, uint64_t block_key) noexcept {
    return splitmix64_u64((parent_hash * 0xD6E8FEB86659FD93ULL) ^ block_key ^ 0xA0761D6478BD642FULL);
}

inline uint64_t hash_token_block_u64(const int64_t* tokens, size_t page_size) noexcept {
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < page_size; ++i) {
        // Two's-complement wrap matches Python's arbitrary-precision `& _MASK64` on signed ints.
        const uint64_t t_plus_1 = static_cast<uint64_t>(tokens[i]) + 1ULL;
        const uint64_t mixed = (t_plus_1 * 0xBF58476D1CE4E5B9ULL) & kMask64;
        h = splitmix64_u64(h ^ mixed);
    }
    return h;
}

// Canonicalize NaN to +inf so HeapItem::operator> always defines a strict weak ordering
// (prevents undefined behavior in std::priority_queue even under adversarial inputs).
inline double sanitize_key(double v) noexcept {
    return std::isnan(v) ? std::numeric_limits<double>::infinity() : v;
}

struct HeapItem {
    double primary;
    double secondary;
    int64_t seq;
    int64_t node_id;
    uint64_t version;

    bool operator>(const HeapItem& o) const noexcept {
        if (primary != o.primary) return primary > o.primary;
        if (secondary != o.secondary) return secondary > o.secondary;
        if (seq != o.seq) return seq > o.seq;
        return node_id > o.node_id;
    }
};

struct NativeLeafHeap {
    using PQ = std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>>;

    PQ pq;
    // O(1) cache-resident sparse-set for dense positive node IDs [0, kDenseCap),
    // with automatic hash-map fallback for negative or huge IDs.
    // Prevents ABA bugs via globally unique monotonic `version` while eliminating
    // per-upsert hash-node heap allocations.
    std::vector<uint32_t> dense_pos;
    std::vector<HeapItem> dense_items;
    std::unordered_map<int64_t, HeapItem> sparse_active;
    uint64_t next_version = 0;

    static inline bool is_dense(int64_t id) noexcept {
        return id >= 0 && id < kDenseCap;
    }

    size_t live_size() const noexcept {
        return dense_items.size() + sparse_active.size();
    }

    void upsert_active(int64_t id, const HeapItem& item) {
        if (is_dense(id)) {
            const size_t uid = static_cast<size_t>(id);
            if (uid >= dense_pos.size()) {
                size_t new_sz = dense_pos.empty() ? size_t{256} : dense_pos.size();
                while (new_sz <= uid) {
                    new_sz = std::min(static_cast<size_t>(kDenseCap), new_sz * size_t{2});
                }
                dense_pos.resize(new_sz, kAbsent);
            }
            const uint32_t pos = dense_pos[uid];
            if (pos != kAbsent) {
                dense_items[pos] = item;
            } else {
                dense_pos[uid] = static_cast<uint32_t>(dense_items.size());
                dense_items.push_back(item);
            }
        } else {
            sparse_active.insert_or_assign(id, item);
        }
    }

    void erase_active(int64_t id) noexcept {
        if (is_dense(id)) {
            const size_t uid = static_cast<size_t>(id);
            if (uid < dense_pos.size()) {
                const uint32_t pos = dense_pos[uid];
                if (pos != kAbsent) {
                    const uint32_t last_idx = static_cast<uint32_t>(dense_items.size() - 1U);
                    if (pos != last_idx) {
                        const HeapItem moved = dense_items[last_idx];
                        dense_items[pos] = moved;
                        dense_pos[static_cast<size_t>(moved.node_id)] = pos;
                    }
                    dense_items.pop_back();
                    dense_pos[uid] = kAbsent;
                }
            }
        } else {
            sparse_active.erase(id);
        }
    }

    bool is_live_match(int64_t id, uint64_t ver) const noexcept {
        if (is_dense(id)) {
            const size_t uid = static_cast<size_t>(id);
            if (uid >= dense_pos.size()) {
                return false;
            }
            const uint32_t pos = dense_pos[uid];
            return pos != kAbsent && dense_items[pos].version == ver;
        }
        const auto it = sparse_active.find(id);
        return it != sparse_active.end() && it->second.version == ver;
    }

    void clear_all() noexcept {
        for (const auto& item : dense_items) {
            dense_pos[static_cast<size_t>(item.node_id)] = kAbsent;
        }
        dense_items.clear();
        sparse_active.clear();
        pq = PQ();
    }

    void maybe_compact() {
        const size_t live_n = live_size();
        const size_t pq_n = pq.size();
        if (pq_n <= kCompactMinHeapSize || pq_n <= live_n * kCompactBloatFactor + kCompactMinHeapSize) {
            return;
        }
        std::vector<HeapItem> fresh;
        fresh.reserve(live_n);
        fresh.insert(fresh.end(), dense_items.begin(), dense_items.end());
        for (const auto& kv : sparse_active) {
            fresh.push_back(kv.second);
        }
        pq = PQ(std::greater<HeapItem>(), std::move(fresh));
    }

    void discard_stale_top() noexcept {
        while (!pq.empty()) {
            const HeapItem& top = pq.top();
            if (is_live_match(top.node_id, top.version)) {
                return;
            }
            pq.pop();
        }
    }
};

}  // namespace

extern "C" {

uint64_t hisim_splitmix64(uint64_t x) {
    return splitmix64_u64(x);
}

uint64_t hisim_chain_block_hash(uint64_t parent_hash, uint64_t block_key) {
    return chain_hash_u64(parent_hash, block_key);
}

void hisim_chain_hash_sequence(uint64_t root_hash, const uint64_t* keys, size_t n, uint64_t* out_hashes) {
    if (n == 0 || keys == nullptr || out_hashes == nullptr) {
        return;
    }
    uint64_t cur = root_hash;
    for (size_t i = 0; i < n; ++i) {
        cur = chain_hash_u64(cur, keys[i]);
        out_hashes[i] = cur;
    }
}

void hisim_hash_token_blocks(
    const int64_t* token_ids,
    size_t num_blocks,
    size_t page_size,
    uint64_t* out_block_keys
) {
    if (num_blocks == 0 || page_size == 0 || token_ids == nullptr || out_block_keys == nullptr) {
        return;
    }
    for (size_t b = 0; b < num_blocks; ++b) {
        out_block_keys[b] = hash_token_block_u64(token_ids + (b * page_size), page_size);
    }
}

void* hisim_heap_create() {
    return new (std::nothrow) NativeLeafHeap();
}

void hisim_heap_destroy(void* handle) {
    delete static_cast<NativeLeafHeap*>(handle);
}

void hisim_heap_upsert(void* handle, int64_t node_id, double primary, double secondary, int64_t seq) {
    if (handle == nullptr) {
        return;
    }
    auto* h = static_cast<NativeLeafHeap*>(handle);
    const uint64_t ver = ++h->next_version;
    const HeapItem item{sanitize_key(primary), sanitize_key(secondary), seq, node_id, ver};
    h->upsert_active(node_id, item);
    h->pq.push(item);
    h->maybe_compact();
}

void hisim_heap_remove(void* handle, int64_t node_id) {
    if (handle == nullptr) {
        return;
    }
    auto* h = static_cast<NativeLeafHeap*>(handle);
    h->erase_active(node_id);
    h->maybe_compact();
}

int64_t hisim_heap_peek_min(void* handle) {
    if (handle == nullptr) {
        return -1;
    }
    auto* h = static_cast<NativeLeafHeap*>(handle);
    h->discard_stale_top();
    if (h->pq.empty()) {
        return -1;
    }
    return h->pq.top().node_id;
}

int64_t hisim_heap_pop_min(void* handle) {
    if (handle == nullptr) {
        return -1;
    }
    auto* h = static_cast<NativeLeafHeap*>(handle);
    h->discard_stale_top();
    if (h->pq.empty()) {
        return -1;
    }
    const int64_t id = h->pq.top().node_id;
    h->pq.pop();
    h->erase_active(id);
    h->maybe_compact();
    return id;
}

size_t hisim_heap_size(void* handle) {
    if (handle == nullptr) {
        return 0;
    }
    const auto* h = static_cast<const NativeLeafHeap*>(handle);
    return h->live_size();
}

size_t hisim_heap_raw_size(void* handle) {
    if (handle == nullptr) {
        return 0;
    }
    const auto* h = static_cast<const NativeLeafHeap*>(handle);
    return h->pq.size();
}

void hisim_heap_clear(void* handle) {
    if (handle == nullptr) {
        return;
    }
    auto* h = static_cast<NativeLeafHeap*>(handle);
    h->clear_all();
}

}  // extern "C"
