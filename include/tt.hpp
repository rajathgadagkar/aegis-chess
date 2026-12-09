#pragma once

#include "types.hpp"
#include <atomic>
#include <cstddef>
#include <memory>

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

// Lockless XOR-verified atomic transposition table entry (16 bytes, safe for Lazy SMP).
struct AtomicTTEntry {
    std::atomic<uint64_t> key_xor{0};
    std::atomic<uint64_t> data{0};
};

// 4-way set-associative bucket aligned to a single 64-byte CPU cache line.
struct alignas(64) TTBucket {
    static constexpr int WAYS = 4;
    AtomicTTEntry entries[WAYS];
};

class TranspositionTable {
public:
    explicit TranspositionTable(size_t mb = 32);

    void resize(size_t mb);
    void clear();
    void new_search() { gen_ = static_cast<uint8_t>((gen_ + 1) & 0x1FU); }

    inline void prefetch(Key key) const {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&buckets_[key & mask_], 0, 1);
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
    std::unique_ptr<TTBucket[]> buckets_;
    size_t size_ = 0;
    size_t mask_ = 0;
    uint8_t gen_ = 0;

    static uint64_t pack(Move best_move, int16_t score, int16_t eval, int8_t depth, uint8_t flag, uint8_t gen, bool pv);
    static TTEntry unpack(Key key, uint64_t data);
};

} // namespace chess
