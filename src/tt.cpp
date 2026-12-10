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
    std::memset(buckets_.get(), 0, size_ * sizeof(TTBucket));
}

bool TranspositionTable::probe(Key key, TTEntry& out) const {
    const TTBucket& bucket = buckets_[key & mask_];
    const uint16_t tag = key_tag(key);
    for (int w = 0; w < TTBucket::WAYS; ++w) {
        PackedTTEntry e = bucket.entries[w];
        if (e.key16 == tag && (e.meta & 0x03U) != TT_NONE) {
            out.key = key;
            out.best_move = Move(e.move);
            out.score = e.score;
            out.eval = e.eval;
            out.depth = e.depth;
            out.flag = e.meta & 0x03U;
            out.pv = (e.meta & 0x04U) != 0;
            out.gen = static_cast<uint8_t>((e.meta >> 3) & 0x1FU);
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
        PackedTTEntry old = bucket.entries[w];
        uint8_t old_flag = old.meta & 0x03U;
        if (old_flag == TT_NONE) {
            replace_idx = w;
            break;
        }
        if (old.key16 == tag) {
            uint8_t old_gen = static_cast<uint8_t>((old.meta >> 3) & 0x1FU);
            if (depth < old.depth && flag != TT_EXACT && old_gen == gen_) {
                return;
            }
            if (best_move.is_null()) {
                best_move = Move(old.move);
            }
            if (static_eval == SCORE_NONE) {
                static_eval = old.eval;
            }
            pv = pv || ((old.meta & 0x04U) != 0);
            replace_idx = w;
            break;
        }

        uint8_t old_gen = static_cast<uint8_t>((old.meta >> 3) & 0x1FU);
        bool old_pv = (old.meta & 0x04U) != 0;
        int age = static_cast<int>((gen_ - old_gen) & 0x1FU);
        int quality = static_cast<int>(old.depth) - 4 * age + (old_flag == TT_EXACT ? 2 : 0) + (old_pv ? 1 : 0);
        if (quality < worst_quality) {
            worst_quality = quality;
            replace_idx = w;
        }
    }

    PackedTTEntry next;
    next.key16 = tag;
    next.move = best_move.data;
    next.score = static_cast<int16_t>(score_to_tt(score, ply));
    next.eval = static_cast<int16_t>(static_eval);
    next.depth = static_cast<int8_t>(depth);
    next.meta = pack_meta(flag, gen_, pv);
    bucket.entries[replace_idx] = next;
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
            uint8_t meta = buckets_[i].entries[w].meta;
            if ((meta & 0x03U) != TT_NONE && static_cast<uint8_t>((meta >> 3) & 0x1FU) == gen_) {
                ++used;
            }
        }
    }
    return static_cast<int>((used * 1000) / std::max<size_t>(1, total));
}

} // namespace chess
