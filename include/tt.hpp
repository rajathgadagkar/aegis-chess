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
    int8_t depth = 0;
    uint8_t flag = TT_NONE;
};

// Lockless XOR-verified atomic transposition table entry (safe for Lazy SMP).
struct AtomicTTEntry {
    std::atomic<uint64_t> key_xor{0};
    std::atomic<uint64_t> data{0};
};

class TranspositionTable {
public:
    explicit TranspositionTable(size_t mb = 32);

    void resize(size_t mb);
    void clear();

    bool probe(Key key, TTEntry& out) const;
    void store(Key key, int depth, int score, TTFlag flag, Move best_move, int ply);

    static int score_to_tt(int score, int ply);
    static int score_from_tt(int score, int ply);

    int hashfull_permille() const;

private:
    std::unique_ptr<AtomicTTEntry[]> table_;
    size_t size_ = 0;
    size_t mask_ = 0;

    static uint64_t pack(Move best_move, int16_t score, int8_t depth, uint8_t flag);
    static TTEntry unpack(Key key, uint64_t data);
};

} // namespace chess
