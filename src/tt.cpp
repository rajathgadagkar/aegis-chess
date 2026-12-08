#include "tt.hpp"
#include <algorithm>

namespace chess {

TranspositionTable::TranspositionTable(size_t mb) {
    resize(mb);
}

uint64_t TranspositionTable::pack(Move best_move, int16_t score, int8_t depth, uint8_t flag) {
    uint64_t d = static_cast<uint64_t>(best_move.data);
    d |= static_cast<uint64_t>(static_cast<uint16_t>(score)) << 16;
    d |= static_cast<uint64_t>(static_cast<uint8_t>(depth)) << 32;
    d |= static_cast<uint64_t>(flag) << 40;
    return d;
}

TTEntry TranspositionTable::unpack(Key key, uint64_t data) {
    TTEntry e;
    e.key = key;
    e.best_move = Move(static_cast<uint16_t>(data & 0xFFFFULL));
    e.score = static_cast<int16_t>((data >> 16) & 0xFFFFULL);
    e.depth = static_cast<int8_t>((data >> 32) & 0xFFULL);
    e.flag = static_cast<uint8_t>((data >> 40) & 0xFFULL);
    return e;
}

void TranspositionTable::resize(size_t mb) {
    size_t bytes = std::max<size_t>(1, mb) * 1024ULL * 1024ULL;
    size_t entries = bytes / sizeof(AtomicTTEntry);
    size_t power_of_two = 1;
    while ((power_of_two << 1) <= entries) {
        power_of_two <<= 1;
    }
    table_ = std::make_unique<AtomicTTEntry[]>(power_of_two);
    size_ = power_of_two;
    mask_ = power_of_two - 1;
    clear();
}

void TranspositionTable::clear() {
    for (size_t i = 0; i < size_; ++i) {
        table_[i].key_xor.store(0, std::memory_order_relaxed);
        table_[i].data.store(0, std::memory_order_relaxed);
    }
}

bool TranspositionTable::probe(Key key, TTEntry& out) const {
    const AtomicTTEntry& slot = table_[key & mask_];
    uint64_t data = slot.data.load(std::memory_order_relaxed);
    uint64_t kx = slot.key_xor.load(std::memory_order_relaxed);
    if (data != 0 && (kx ^ data) == key) {
        out = unpack(key, data);
        return out.flag != TT_NONE;
    }
    return false;
}

void TranspositionTable::store(Key key, int depth, int score, TTFlag flag, Move best_move, int ply) {
    AtomicTTEntry& slot = table_[key & mask_];
    uint64_t old_data = slot.data.load(std::memory_order_relaxed);
    uint64_t old_kx = slot.key_xor.load(std::memory_order_relaxed);

    bool same_key = (old_data != 0) && ((old_kx ^ old_data) == key);
    if (same_key) {
        TTEntry old = unpack(key, old_data);
        if (old.flag != TT_NONE && depth < old.depth && flag != TT_EXACT) {
            return;
        }
        if (best_move.is_null()) {
            best_move = old.best_move;
        }
    }

    int16_t tt_score = static_cast<int16_t>(score_to_tt(score, ply));
    uint64_t new_data = pack(best_move, tt_score, static_cast<int8_t>(depth), flag);
    slot.key_xor.store(key ^ new_data, std::memory_order_relaxed);
    slot.data.store(new_data, std::memory_order_relaxed);
}

int TranspositionTable::score_to_tt(int score, int ply) {
    if (score > SCORE_MATE_IN_MAX) return score + ply;
    if (score < -SCORE_MATE_IN_MAX) return score - ply;
    return score;
}

int TranspositionTable::score_from_tt(int score, int ply) {
    if (score > SCORE_MATE_IN_MAX) return score - ply;
    if (score < -SCORE_MATE_IN_MAX) return score + ply;
    return score;
}

int TranspositionTable::hashfull_permille() const {
    size_t sample = std::min<size_t>(1000, size_);
    size_t used = 0;
    for (size_t i = 0; i < sample; ++i) {
        if (table_[i].data.load(std::memory_order_relaxed) != 0) ++used;
    }
    return static_cast<int>((used * 1000) / std::max<size_t>(1, sample));
}

} // namespace chess
