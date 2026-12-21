#pragma once

#include "types.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#if defined(_MSC_VER)
#include <xmmintrin.h>
#endif

namespace chess {

enum TTFlag : uint8_t {
    TT_NONE  = 0,
    TT_EXACT = 1,
    TT_LOWER = 2,
    TT_UPPER = 3
};

struct TTEntry {
    Key key = 0;
    Move best_move{};
    int16_t score = 0;
    int16_t eval = SCORE_NONE;
    int8_t depth = 0;
    uint8_t flag = TT_NONE;
    uint8_t gen = 0;
    bool pv = false;
};

// 6-way set-associative bucket aligned to a single 64-byte CPU cache line.
// Split keys[6] (12 bytes) + 4-byte pad + 64-bit packed atomic payloads data[6] (48 bytes) = 64 bytes.
// Allows fast tag scanning (1 load/way on miss) and single-instruction 64-bit atomic payload access.
struct alignas(64) TTBucket {
    static constexpr int WAYS = 6;
    std::atomic<uint16_t> keys[WAYS]{};
    uint8_t pad[4]{};
    std::atomic<uint64_t> data[WAYS]{};
};
static_assert(sizeof(TTBucket) == 64, "TTBucket must be 64 bytes");

class TranspositionTable {
public:
    explicit TranspositionTable(size_t mb = 32);
    ~TranspositionTable();
    TranspositionTable(const TranspositionTable&) = delete;
    TranspositionTable& operator=(const TranspositionTable&) = delete;

    void resize(size_t mb);
    void clear();
    void new_search() { gen_ = static_cast<uint8_t>((gen_ + 1) & 0x1FU); }

    inline void prefetch(Key key) const {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&buckets_[key & mask_], 0, 1);
#elif defined(_MSC_VER)
        _mm_prefetch(reinterpret_cast<const char*>(&buckets_[key & mask_]), _MM_HINT_T2);
#else
        (void)key;
#endif
    }

    bool probe(Key key, TTEntry& out) const;
    void store(Key key, int depth, int score, TTFlag flag, Move best_move, int ply,
               bool pv = false, int static_eval = SCORE_NONE);

    static int score_to_tt(int score, int ply);
    static int score_from_tt(int score, int ply);

    int hashfull_permille() const;

private:
    void free_buckets();

    TTBucket* buckets_ = nullptr;
    bool using_aligned_alloc_ = false;
    size_t size_ = 0;
    size_t mask_ = 0;
    uint8_t gen_ = 0;

    static inline uint16_t key_tag(Key key) {
        return static_cast<uint16_t>(key >> 48);
    }
    static inline uint16_t fold_data(uint64_t d) {
        return static_cast<uint16_t>(d ^ (d >> 16) ^ (d >> 32) ^ (d >> 48));
    }
    static inline uint8_t pack_meta(uint8_t flag, uint8_t gen, bool pv) {
        return static_cast<uint8_t>((flag & 0x03U) | (pv ? 0x04U : 0U) | ((gen & 0x1FU) << 3));
    }
    static inline uint64_t pack_data(uint16_t mv, int16_t sc, int16_t ev, int8_t dp, uint8_t meta) {
        return static_cast<uint64_t>(mv)
             | (static_cast<uint64_t>(static_cast<uint16_t>(sc)) << 16)
             | (static_cast<uint64_t>(static_cast<uint16_t>(ev)) << 32)
             | (static_cast<uint64_t>(static_cast<uint8_t>(dp)) << 48)
             | (static_cast<uint64_t>(meta) << 56);
    }
};

} // namespace chess
