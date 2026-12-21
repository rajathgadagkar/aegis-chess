#include "tt.hpp"
#include "tb.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <new>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace chess {

TranspositionTable::TranspositionTable(size_t mb) {
    resize(mb);
}

TranspositionTable::~TranspositionTable() {
    free_buckets();
}

void TranspositionTable::free_buckets() {
    if (!buckets_) return;
    if (using_aligned_alloc_) {
        std::free(buckets_);
    } else {
        delete[] buckets_;
    }
    buckets_ = nullptr;
    using_aligned_alloc_ = false;
    size_ = 0;
    mask_ = 0;
}

void TranspositionTable::resize(size_t mb) {
    free_buckets();
    size_t bytes = std::max<size_t>(1, mb) * 1024ULL * 1024ULL;
    size_t bucket_count = bytes / sizeof(TTBucket);
    size_t power_of_two = 1;
    while ((power_of_two << 1) <= bucket_count) {
        power_of_two <<= 1;
    }
    const size_t alloc_bytes = power_of_two * sizeof(TTBucket);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr size_t HUGE_PAGE_ALIGN = 2ULL * 1024ULL * 1024ULL;
    void* raw = nullptr;
    if (alloc_bytes >= HUGE_PAGE_ALIGN && posix_memalign(&raw, HUGE_PAGE_ALIGN, alloc_bytes) == 0 && raw) {
        madvise(raw, alloc_bytes, MADV_HUGEPAGE);
        buckets_ = static_cast<TTBucket*>(raw);
        for (size_t i = 0; i < power_of_two; ++i) {
            new (&buckets_[i]) TTBucket();
        }
        using_aligned_alloc_ = true;
    } else {
        buckets_ = new TTBucket[power_of_two];
        using_aligned_alloc_ = false;
    }
#else
    (void)alloc_bytes;
    buckets_ = new TTBucket[power_of_two];
    using_aligned_alloc_ = false;
#endif
    size_ = power_of_two;
    mask_ = power_of_two - 1;
    clear();
}

void TranspositionTable::clear() {
    gen_ = 0;
    const uint64_t empty_data = pack_data(0, 0, SCORE_NONE, 0, 0);
    const uint16_t empty_key  = fold_data(empty_data);
    for (size_t i = 0; i < size_; ++i) {
        for (int w = 0; w < TTBucket::WAYS; ++w) {
            buckets_[i].keys[w].store(empty_key, std::memory_order_relaxed);
            buckets_[i].data[w].store(empty_data, std::memory_order_relaxed);
        }
    }
}

bool TranspositionTable::probe(Key key, TTEntry& out) const {
    const TTBucket& bucket = buckets_[key & mask_];
    const uint16_t tag = key_tag(key);
    for (int w = 0; w < TTBucket::WAYS; ++w) {
        uint16_t k = bucket.keys[w].load(std::memory_order_relaxed);
        uint64_t d = bucket.data[w].load(std::memory_order_relaxed);
        if (static_cast<uint16_t>(k ^ fold_data(d)) != tag) continue;
        uint8_t meta = static_cast<uint8_t>(d >> 56);
        if ((meta & 0x03U) == TT_NONE) continue;
        out.key = key;
        out.best_move = Move(static_cast<uint16_t>(d));
        out.score = static_cast<int16_t>(static_cast<uint16_t>(d >> 16));
        out.eval = static_cast<int16_t>(static_cast<uint16_t>(d >> 32));
        out.depth = static_cast<int8_t>(static_cast<uint8_t>(d >> 48));
        out.flag = meta & 0x03U;
        out.pv = (meta & 0x04U) != 0;
        out.gen = static_cast<uint8_t>((meta >> 3) & 0x1FU);
        return true;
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
        uint64_t old_d = bucket.data[w].load(std::memory_order_relaxed);
        uint8_t old_meta = static_cast<uint8_t>(old_d >> 56);
        uint8_t old_flag = old_meta & 0x03U;
        if (old_flag == TT_NONE) {
            replace_idx = w;
            break;
        }
        uint16_t old_k = bucket.keys[w].load(std::memory_order_relaxed);
        uint16_t old_tag = static_cast<uint16_t>(old_k ^ fold_data(old_d));
        int8_t old_dp = static_cast<int8_t>(static_cast<uint8_t>(old_d >> 48));
        uint8_t old_gen = static_cast<uint8_t>((old_meta >> 3) & 0x1FU);

        if (old_tag == tag) {
            Move old_move(static_cast<uint16_t>(old_d));
            if (depth < old_dp && flag != TT_EXACT && old_gen == gen_) {
                if (old_move.is_null() && !best_move.is_null()) {
                    uint64_t patched_d = (old_d & ~0xFFFFULL) | static_cast<uint64_t>(best_move.data);
                    bucket.data[w].store(patched_d, std::memory_order_relaxed);
                    bucket.keys[w].store(static_cast<uint16_t>(tag ^ fold_data(patched_d)), std::memory_order_relaxed);
                }
                return;
            }
            if (best_move.is_null()) {
                best_move = old_move;
            }
            if (static_eval == SCORE_NONE) {
                static_eval = static_cast<int16_t>(static_cast<uint16_t>(old_d >> 32));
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
    uint64_t next_d = pack_data(best_move.data, next_sc, next_ev, next_dp, next_mt);

    bucket.data[replace_idx].store(next_d, std::memory_order_relaxed);
    bucket.keys[replace_idx].store(static_cast<uint16_t>(tag ^ fold_data(next_d)), std::memory_order_relaxed);
}

int TranspositionTable::score_to_tt(int score, int ply) {
    constexpr int SCORE_TB_WIN_IN_MAX = tb::SCORE_TB_WIN - MAX_PLY;
    if (score >= SCORE_TB_WIN_IN_MAX) return score + ply;
    if (score <= -SCORE_TB_WIN_IN_MAX) return score - ply;
    return score;
}

int TranspositionTable::score_from_tt(int score, int ply) {
    constexpr int SCORE_TB_WIN_IN_MAX = tb::SCORE_TB_WIN - MAX_PLY;
    if (score >= SCORE_TB_WIN_IN_MAX) return score - ply;
    if (score <= -SCORE_TB_WIN_IN_MAX) return score + ply;
    return score;
}

int TranspositionTable::hashfull_permille() const {
    size_t sample_buckets = std::min<size_t>(200, size_);
    size_t used = 0;
    size_t total = sample_buckets * TTBucket::WAYS;
    for (size_t i = 0; i < sample_buckets; ++i) {
        for (int w = 0; w < TTBucket::WAYS; ++w) {
            uint8_t meta = static_cast<uint8_t>(buckets_[i].data[w].load(std::memory_order_relaxed) >> 56);
            if ((meta & 0x03U) != TT_NONE && static_cast<uint8_t>((meta >> 3) & 0x1FU) == gen_) {
                ++used;
            }
        }
    }
    return static_cast<int>((used * 1000) / std::max<size_t>(1, total));
}

} // namespace chess
