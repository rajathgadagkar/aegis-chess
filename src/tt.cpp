#include "tt.hpp"
#include <algorithm>

namespace chess {

TranspositionTable::TranspositionTable(size_t mb) {
    resize(mb);
}

void TranspositionTable::resize(size_t mb) {
    size_t bytes = std::max<size_t>(1, mb) * 1024ULL * 1024ULL;
    size_t entries = bytes / sizeof(TTEntry);
    size_t power_of_two = 1;
    while ((power_of_two << 1) <= entries) {
        power_of_two <<= 1;
    }
    table_.assign(power_of_two, TTEntry{});
    mask_ = power_of_two - 1;
}

void TranspositionTable::clear() {
    std::fill(table_.begin(), table_.end(), TTEntry{});
}

bool TranspositionTable::probe(Key key, TTEntry& out) const {
    const TTEntry& entry = table_[key & mask_];
    if (entry.flag != TT_NONE && entry.key == key) {
        out = entry;
        return true;
    }
    return false;
}

void TranspositionTable::store(Key key, int depth, int score, TTFlag flag, Move best_move, int ply) {
    TTEntry& entry = table_[key & mask_];
    if (entry.flag == TT_NONE || entry.key != key || depth >= entry.depth || flag == TT_EXACT) {
        entry.key = key;
        entry.depth = static_cast<int8_t>(depth);
        entry.score = static_cast<int16_t>(score_to_tt(score, ply));
        entry.flag = flag;
        if (!best_move.is_null() || entry.key != key) {
            entry.best_move = best_move;
        }
    }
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
    size_t sample = std::min<size_t>(1000, table_.size());
    size_t used = 0;
    for (size_t i = 0; i < sample; ++i) {
        if (table_[i].flag != TT_NONE) ++used;
    }
    return static_cast<int>((used * 1000) / std::max<size_t>(1, sample));
}

} // namespace chess
