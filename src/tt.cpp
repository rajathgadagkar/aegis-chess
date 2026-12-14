#include "tt.hpp"
#include <algorithm>
#include <cstring>

namespace chess {

TranspositionTable::TranspositionTable(size_t mb) {
    resize(mb);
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
            PackedTTEntry& e = buckets_[i].entries[w];
            e.key16.store(0, std::memory_order_relaxed);
            e.move.store(0, std::memory_order_relaxed);
            e.score.store(0, std::memory_order_relaxed);
            e.eval.store(SCORE_NONE, std::memory_order_relaxed);
            e.depth.store(0, std::memory_order_relaxed);
            e.meta.store(0, std::memory_order_relaxed);
        }
    }
}

static inline uint16_t entry_checksum(uint16_t mv, int16_t sc, int16_t ev, int8_t d, uint8_t m) {
    return static_cast<uint16_t>(mv ^ static_cast<uint16_t>(sc) ^ static_cast<uint16_t>(ev) ^
                                 (static_cast<uint16_t>(static_cast<uint8_t>(d)) << 8) ^ m);
}

bool TranspositionTable::probe(Key key, TTEntry& out) const {
    const TTBucket& bucket = buckets_[key & mask_];
    const uint16_t tag = key_tag(key);
    for (int w = 0; w < TTBucket::WAYS; ++w) {
        const PackedTTEntry& e = bucket.entries[w];
        uint8_t meta = e.meta.load(std::memory_order_relaxed);
        if ((meta & 0x03U) == TT_NONE) continue;
        uint16_t k16 = e.key16.load(std::memory_order_relaxed);
        uint16_t mv  = e.move.load(std::memory_order_relaxed);
        int16_t  sc  = e.score.load(std::memory_order_relaxed);
        int16_t  ev  = e.eval.load(std::memory_order_relaxed);
        int8_t   dp  = e.depth.load(std::memory_order_relaxed);
        if (static_cast<uint16_t>(k16 ^ entry_checksum(mv, sc, ev, dp, meta)) == tag) {
            out.key = key;
            out.best_move = Move(mv);
            out.score = sc;
            out.eval = ev;
            out.depth = dp;
            out.flag = meta & 0x03U;
            out.pv = (meta & 0x04U) != 0;
            out.gen = static_cast<uint8_t>((meta >> 3) & 0x1FU);
            return true;
        }
    }
    return false;
}

void TranspositionTable::store(Key key, int depth, int score, TTFlag flag, Move best_move, int ply,
                               bool pv, int static_eval) {
    TTBucket& bucket = buckets_[key & mask_];
    const uint16_t tag = key_tag(key);

    int replace_idx = 0;
    int worst_quality = 1000000;

    for (int w = 0; w < TTBucket::WAYS; ++w) {
        const PackedTTEntry& old = bucket.entries[w];
        uint8_t old_meta = old.meta.load(std::memory_order_relaxed);
        uint8_t old_flag = old_meta & 0x03U;
        if (old_flag == TT_NONE) {
            replace_idx = w;
            break;
        }
        uint16_t old_k16 = old.key16.load(std::memory_order_relaxed);
        uint16_t old_mv  = old.move.load(std::memory_order_relaxed);
        int16_t  old_sc  = old.score.load(std::memory_order_relaxed);
        int16_t  old_ev  = old.eval.load(std::memory_order_relaxed);
        int8_t   old_dp  = old.depth.load(std::memory_order_relaxed);
        uint16_t old_tag = static_cast<uint16_t>(old_k16 ^ entry_checksum(old_mv, old_sc, old_ev, old_dp, old_meta));

        uint8_t old_gen = static_cast<uint8_t>((old_meta >> 3) & 0x1FU);
        if (old_tag == tag) {
            if (depth < old_dp && flag != TT_EXACT && old_gen == gen_) {
                return;
            }
            if (best_move.is_null()) {
                best_move = Move(old_mv);
            }
            if (static_eval == SCORE_NONE) {
                static_eval = old_ev;
            }
            pv = pv || ((old_meta & 0x04U) != 0);
            replace_idx = w;
            break;
        }

        bool old_pv = (old_meta & 0x04U) != 0;
        int age = static_cast<int>((gen_ - old_gen) & 0x1FU);
        int quality = static_cast<int>(old_dp) - 4 * age + (old_flag == TT_EXACT ? 2 : 0) + (old_pv ? 1 : 0);
        if (quality < worst_quality) {
            worst_quality = quality;
            replace_idx = w;
        }
    }

    int16_t next_sc = static_cast<int16_t>(score_to_tt(score, ply));
    int16_t next_ev = static_cast<int16_t>(static_eval);
    int8_t  next_dp = static_cast<int8_t>(depth);
    uint8_t next_mt = pack_meta(flag, gen_, pv);
    uint16_t next_k = static_cast<uint16_t>(tag ^ entry_checksum(best_move.data, next_sc, next_ev, next_dp, next_mt));

    PackedTTEntry& dst = bucket.entries[replace_idx];
    dst.move.store(best_move.data, std::memory_order_relaxed);
    dst.score.store(next_sc, std::memory_order_relaxed);
    dst.eval.store(next_ev, std::memory_order_relaxed);
    dst.depth.store(next_dp, std::memory_order_relaxed);
    dst.meta.store(next_mt, std::memory_order_relaxed);
    dst.key16.store(next_k, std::memory_order_relaxed);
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
    size_t sample_buckets = std::min<size_t>(200, size_);
    size_t used = 0;
    size_t total = sample_buckets * TTBucket::WAYS;
    for (size_t i = 0; i < sample_buckets; ++i) {
        for (int w = 0; w < TTBucket::WAYS; ++w) {
            uint8_t meta = buckets_[i].entries[w].meta.load(std::memory_order_relaxed);
            if ((meta & 0x03U) != TT_NONE && static_cast<uint8_t>((meta >> 3) & 0x1FU) == gen_) {
                ++used;
            }
        }
    }
    return static_cast<int>((used * 1000) / std::max<size_t>(1, total));
}

} // namespace chess
