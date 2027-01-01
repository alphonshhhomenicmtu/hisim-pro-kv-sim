// Standalone C++20 ASan + UBSan stress harness for radix_heap.cpp.
// Exercises ABA remove/re-insert cycles, NaN/Inf strict weak ordering,
// null handles, empty sequences, lazy heap compaction, and 50,000-op churn.

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <tuple>
#include <vector>

extern "C" {
uint64_t hisim_splitmix64(uint64_t x);
uint64_t hisim_chain_block_hash(uint64_t parent_hash, uint64_t block_key);
void hisim_chain_hash_sequence(uint64_t root_hash, const uint64_t* keys, size_t n, uint64_t* out_hashes);
void hisim_hash_token_blocks(const int64_t* token_ids, size_t num_blocks, size_t page_size, uint64_t* out_block_keys);
void* hisim_heap_create();
void hisim_heap_destroy(void* handle);
void hisim_heap_upsert(void* handle, int64_t node_id, double primary, double secondary, int64_t seq);
void hisim_heap_remove(void* handle, int64_t node_id);
int64_t hisim_heap_peek_min(void* handle);
int64_t hisim_heap_pop_min(void* handle);
size_t hisim_heap_size(void* handle);
size_t hisim_heap_raw_size(void* handle);
void hisim_heap_clear(void* handle);
}

int main() {
    // 1. Null-handle and empty-array safety (zero UB / crash).
    hisim_chain_hash_sequence(0, nullptr, 0, nullptr);
    hisim_chain_hash_sequence(0, nullptr, 4, nullptr);
    hisim_hash_token_blocks(nullptr, 0, 16, nullptr);
    hisim_hash_token_blocks(nullptr, 2, 0, nullptr);
    hisim_heap_upsert(nullptr, 1, 1.0, 2.0, 3);
    hisim_heap_remove(nullptr, 1);
    hisim_heap_clear(nullptr);
    assert(hisim_heap_peek_min(nullptr) == -1);
    assert(hisim_heap_pop_min(nullptr) == -1);
    assert(hisim_heap_size(nullptr) == 0);
    assert(hisim_heap_raw_size(nullptr) == 0);
    hisim_heap_destroy(nullptr);

    // 2. ABA stale-version regression check:
    //    upsert(5, 1.0) -> remove(5) -> upsert(5, 100.0) must NEVER pop 5 before 6 (50.0).
    void* h = hisim_heap_create();
    assert(h != nullptr);
    hisim_heap_upsert(h, 5, 1.0, 0.0, 1);
    hisim_heap_remove(h, 5);
    hisim_heap_upsert(h, 5, 100.0, 0.0, 2);
    hisim_heap_upsert(h, 6, 50.0, 0.0, 3);
    assert(hisim_heap_size(h) == 2);
    assert(hisim_heap_peek_min(h) == 6);
    assert(hisim_heap_pop_min(h) == 6);
    assert(hisim_heap_pop_min(h) == 5);
    assert(hisim_heap_pop_min(h) == -1);

    // 3. NaN / +Inf / -Inf key ordering (must obey strict weak ordering).
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    const double pos_inf = std::numeric_limits<double>::infinity();
    const double neg_inf = -std::numeric_limits<double>::infinity();
    hisim_heap_upsert(h, 1, nan_v, 0.0, 10);
    hisim_heap_upsert(h, 2, pos_inf, 0.0, 11);
    hisim_heap_upsert(h, 3, neg_inf, 0.0, 12);
    hisim_heap_upsert(h, 4, 0.0, nan_v, 13);
    assert(hisim_heap_pop_min(h) == 3);
    assert(hisim_heap_pop_min(h) == 4);
    assert(hisim_heap_pop_min(h) == 1);
    assert(hisim_heap_pop_min(h) == 2);
    assert(hisim_heap_pop_min(h) == -1);

    // 4. Compaction + 50,000-op randomized churn verified against std::map reference oracle.
    using RefKey = std::tuple<double, double, int64_t, int64_t>;
    std::map<int64_t, RefKey> ref_by_id;
    std::map<RefKey, int64_t> ref_ordered;

    uint64_t rng = 0xCAFEBABE20270300ULL;
    auto next_u64 = [&]() -> uint64_t {
        rng = hisim_splitmix64(rng);
        return rng;
    };

    for (int64_t step = 0; step < 50000; ++step) {
        const uint64_t r = next_u64();
        const int64_t id = static_cast<int64_t>(r % 128ULL) + 1;
        const uint64_t op = (r >> 8) % 10ULL;
        if (op < 6) {
            // Upsert
            const double p = static_cast<double>(next_u64() % 500ULL) * 0.25;
            const double s = static_cast<double>(next_u64() % 50ULL);
            const int64_t seq = step;
            auto it = ref_by_id.find(id);
            if (it != ref_by_id.end()) {
                ref_ordered.erase(it->second);
            }
            const RefKey k{p, s, seq, id};
            ref_by_id[id] = k;
            ref_ordered[k] = id;
            hisim_heap_upsert(h, id, p, s, seq);
        } else if (op < 8) {
            // Remove
            auto it = ref_by_id.find(id);
            if (it != ref_by_id.end()) {
                ref_ordered.erase(it->second);
                ref_by_id.erase(it);
            }
            hisim_heap_remove(h, id);
        } else {
            // Peek & pop min
            const int64_t expected = ref_ordered.empty() ? -1 : ref_ordered.begin()->second;
            assert(hisim_heap_peek_min(h) == expected);
            const int64_t got = hisim_heap_pop_min(h);
            assert(got == expected);
            if (expected != -1) {
                ref_by_id.erase(expected);
                ref_ordered.erase(ref_ordered.begin());
            }
        }
        assert(hisim_heap_size(h) == ref_by_id.size());
        // Compaction invariant: raw heap never explodes unboundedly.
        assert(hisim_heap_raw_size(h) <= ref_by_id.size() * 4 + 260);
    }

    // Drain remaining items and verify exact order.
    while (!ref_ordered.empty()) {
        const int64_t expected = ref_ordered.begin()->second;
        assert(hisim_heap_pop_min(h) == expected);
        ref_by_id.erase(expected);
        ref_ordered.erase(ref_ordered.begin());
    }
    assert(hisim_heap_pop_min(h) == -1);
    assert(hisim_heap_size(h) == 0);

    // 5. Token block hashing determinism smoke check.
    std::vector<int64_t> toks = {0, 1, 2, 3, -1, 42, 128000, 999999};
    uint64_t out_blk[2] = {0, 0};
    hisim_hash_token_blocks(toks.data(), 2, 4, out_blk);
    assert(out_blk[0] != 0 && out_blk[1] != 0 && out_blk[0] != out_blk[1]);

    hisim_heap_destroy(h);
    std::printf("PASS radix_heap_san_test (50000 ops, ABA+NaN+Null+Compaction clean)\n");
    return 0;
}
