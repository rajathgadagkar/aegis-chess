#include "tt.hpp"
#include <algorithm>

namespace chess {

TranspositionTable::TranspositionTable(size_t mb) {
    resize(mb);
}

uint64_t TranspositionTable::pack(Move best_move, int16_t score, int16_t eval, int8_t depth, uint8_t flag, uint8_t gen, bool pv) {
    uint64_t d = static_cast<uint64_t>(best_move.data);
    d |= static_cast<uint64_t>(static_cast<uint16_t>(score)) << 16;
    d |= static_cast<uint64_t>(static_cast<uint16_t>(eval)) << 32;
    d |= static_cast<uint64_t>(static_cast<uint8_t>(depth)) << 48;
    uint8_t meta = static_cast<uint8_t>((flag & 0x03U) | (pv ? 0x04U : 0U) | ((gen & 0x1FU) << 3));
    d |= static_cast<uint64_t>(meta) << 56;
    return d;
}

TTEntry TranspositionTable::unpack(Key key, uint64_t data) {
    TTEntry e;
    e.key = key;
    e.best_move = Move(static_cast<uint16_t>(data & 0xFFFFULL));
    e.score = static_cast<int16_t>((data >> 16) & 0xFFFFULL);
    e.eval = static_cast<int16_t>((data >> 32) & 0xFFFFULL);
    e.depth = static_cast<int8_t>((data >> 48) & 0xFFULL);
    uint8_t meta = static_cast<uint8_t>((data >> 56) & 0xFFULL);
    e.flag = meta & 0x03U;
    e.pv = (meta & 0x04U) != 0;
    e.gen = static_cast<uint8_t>((meta >> 3) & 0x1FU);
    return e;
}

void TranspositionTable::resize(size_t mb) {
    size_t bytes = std::max<size_t>(1, mb) * 1024ULL * 1024ULL;
    size_t bucket_count = bytes / sizeof(TTBucket);
    size_t power_of_two = 1;
    while ((power_of_two << 1) <= bucket_count) {
        power_of_two <<= 1;
    }
    buckets_ = std::make_unique<TTBucket[]>(power_of_two);
    size_ = power_of_two;
    mask_ = power_of_two - 1;
    clear();
}

void TranspositionTable::clear() {
    gen_ = 0;
    for (size_t i = 0; i < size_; ++i) {
        for (int w = 0; w < TTBucket::WAYS; ++w) {
            buckets_[i].entries[w].key_xor.store(0, std::memory_order_relaxed);
            buckets_[i].entries[w].data.store(0, std::memory_order_relaxed);
        }
    }
}

bool TranspositionTable::probe(Key key, TTEntry& out) const {
    const TTBucket& bucket = buckets_[key & mask_];
    for (int w = 0; w < TTBucket::WAYS; ++w) {
        uint64_t data = bucket.entries[w].data.load(std::memory_order_relaxed);
        if (data == 0) continue;
        uint64_t kx = bucket.entries[w].key_xor.load(std::memory_order_relaxed);
        if ((kx ^ data) == key) {
            out = unpack(key, data);
            return out.flag != TT_NONE;
        }
    }
    return false;
}

void TranspositionTable::store(Key key, int depth, int score, TTFlag flag, Move best_move, int ply,
                               bool pv, int static_eval) {
    TTBucket& bucket = buckets_[key & mask_];

    int replace_idx = 0;
    int worst_quality = 1000000;

    for (int w = 0; w < TTBucket::WAYS; ++w) {
        uint64_t old_data = bucket.entries[w].data.load(std::memory_order_relaxed);
        if (old_data == 0) {
            replace_idx = w;
            break;
        }
        uint64_t old_kx = bucket.entries[w].key_xor.load(std::memory_order_relaxed);
        if ((old_kx ^ old_data) == key) {
            TTEntry old = unpack(key, old_data);
            if (old.flag != TT_NONE && depth < old.depth && flag != TT_EXACT && old.gen == gen_) {
                return;
            }
            if (best_move.is_null()) {
                best_move = old.best_move;
            }
            if (static_eval == SCORE_NONE) {
                static_eval = old.eval;
            }
            pv = pv || old.pv;
            replace_idx = w;
            break;
        }

        TTEntry old = unpack(0, old_data);
        int age = static_cast<int>((gen_ - old.gen) & 0x1FU);
        int quality = static_cast<int>(old.depth) - 4 * age + (old.flag == TT_EXACT ? 2 : 0) + (old.pv ? 1 : 0);
        if (quality < worst_quality) {
            worst_quality = quality;
            replace_idx = w;
        }
    }

    int16_t tt_score = static_cast<int16_t>(score_to_tt(score, ply));
    int16_t tt_eval = static_cast<int16_t>(static_eval);
    uint64_t new_data = pack(best_move, tt_score, tt_eval, static_cast<int8_t>(depth), flag, gen_, pv);
    bucket.entries[replace_idx].key_xor.store(key ^ new_data, std::memory_order_relaxed);
    bucket.entries[replace_idx].data.store(new_data, std::memory_order_relaxed);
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
    size_t sample_buckets = std::min<size_t>(250, size_);
    size_t used = 0;
    size_t total = sample_buckets * TTBucket::WAYS;
    for (size_t i = 0; i < sample_buckets; ++i) {
        for (int w = 0; w < TTBucket::WAYS; ++w) {
            uint64_t data = buckets_[i].entries[w].data.load(std::memory_order_relaxed);
            if (data != 0 && static_cast<uint8_t>((data >> 59) & 0x1FULL) == gen_) {
                ++used;
            }
        }
    }
    return static_cast<int>((used * 1000) / std::max<size_t>(1, total));
}

} // namespace chess
