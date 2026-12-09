#include "nnue.hpp"
#include "bitboard.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define AEGIS_USE_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define AEGIS_USE_AVX2 1
#endif

namespace chess {
namespace nnue {

namespace {

constexpr char MAGIC_V1[8] = {'A', 'E', 'G', 'I', 'S', 'N', 'N', '1'};
constexpr char MAGIC_V2[8] = {'A', 'E', 'G', 'I', 'S', 'N', 'N', '2'};

Network g_net;
bool g_enabled = false;
std::string g_path;

inline void add_feature(Accumulator& acc, Piece p, int sq, const Network& net) {
    const int16_t* w_weights = net.ft_weights + feature_index(WHITE, p, sq) * HIDDEN_SIZE;
    const int16_t* b_weights = net.ft_weights + feature_index(BLACK, p, sq) * HIDDEN_SIZE;
#if defined(AEGIS_USE_NEON)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        int16x8_t aw0 = vld1q_s16(acc.white + i);
        int16x8_t aw1 = vld1q_s16(acc.white + i + 8);
        int16x8_t ab0 = vld1q_s16(acc.black + i);
        int16x8_t ab1 = vld1q_s16(acc.black + i + 8);
        vst1q_s16(acc.white + i,     vaddq_s16(aw0, vld1q_s16(w_weights + i)));
        vst1q_s16(acc.white + i + 8, vaddq_s16(aw1, vld1q_s16(w_weights + i + 8)));
        vst1q_s16(acc.black + i,     vaddq_s16(ab0, vld1q_s16(b_weights + i)));
        vst1q_s16(acc.black + i + 8, vaddq_s16(ab1, vld1q_s16(b_weights + i + 8)));
    }
#elif defined(AEGIS_USE_AVX2)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i aw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc.white + i));
        __m256i ab = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc.black + i));
        __m256i ww = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_weights + i));
        __m256i bw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_weights + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc.white + i), _mm256_add_epi16(aw, ww));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc.black + i), _mm256_add_epi16(ab, bw));
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        acc.white[i] = static_cast<int16_t>(acc.white[i] + w_weights[i]);
        acc.black[i] = static_cast<int16_t>(acc.black[i] + b_weights[i]);
    }
#endif
}

inline void sub_feature(Accumulator& acc, Piece p, int sq, const Network& net) {
    const int16_t* w_weights = net.ft_weights + feature_index(WHITE, p, sq) * HIDDEN_SIZE;
    const int16_t* b_weights = net.ft_weights + feature_index(BLACK, p, sq) * HIDDEN_SIZE;
#if defined(AEGIS_USE_NEON)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        int16x8_t aw0 = vld1q_s16(acc.white + i);
        int16x8_t aw1 = vld1q_s16(acc.white + i + 8);
        int16x8_t ab0 = vld1q_s16(acc.black + i);
        int16x8_t ab1 = vld1q_s16(acc.black + i + 8);
        vst1q_s16(acc.white + i,     vsubq_s16(aw0, vld1q_s16(w_weights + i)));
        vst1q_s16(acc.white + i + 8, vsubq_s16(aw1, vld1q_s16(w_weights + i + 8)));
        vst1q_s16(acc.black + i,     vsubq_s16(ab0, vld1q_s16(b_weights + i)));
        vst1q_s16(acc.black + i + 8, vsubq_s16(ab1, vld1q_s16(b_weights + i + 8)));
    }
#elif defined(AEGIS_USE_AVX2)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i aw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc.white + i));
        __m256i ab = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc.black + i));
        __m256i ww = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_weights + i));
        __m256i bw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_weights + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc.white + i), _mm256_sub_epi16(aw, ww));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc.black + i), _mm256_sub_epi16(ab, bw));
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        acc.white[i] = static_cast<int16_t>(acc.white[i] - w_weights[i]);
        acc.black[i] = static_cast<int16_t>(acc.black[i] - b_weights[i]);
    }
#endif
}

inline void move_feature(const Accumulator& src, Accumulator& dst,
                         Piece sub_p, int sub_sq,
                         Piece add_p, int add_sq,
                         const Network& net) {
    const int16_t* w_sub = net.ft_weights + feature_index(WHITE, sub_p, sub_sq) * HIDDEN_SIZE;
    const int16_t* w_add = net.ft_weights + feature_index(WHITE, add_p, add_sq) * HIDDEN_SIZE;
    const int16_t* b_sub = net.ft_weights + feature_index(BLACK, sub_p, sub_sq) * HIDDEN_SIZE;
    const int16_t* b_add = net.ft_weights + feature_index(BLACK, add_p, add_sq) * HIDDEN_SIZE;
#if defined(AEGIS_USE_NEON)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        int16x8_t sw0 = vld1q_s16(src.white + i);
        int16x8_t sw1 = vld1q_s16(src.white + i + 8);
        int16x8_t sb0 = vld1q_s16(src.black + i);
        int16x8_t sb1 = vld1q_s16(src.black + i + 8);
        sw0 = vaddq_s16(vsubq_s16(sw0, vld1q_s16(w_sub + i)),     vld1q_s16(w_add + i));
        sw1 = vaddq_s16(vsubq_s16(sw1, vld1q_s16(w_sub + i + 8)), vld1q_s16(w_add + i + 8));
        sb0 = vaddq_s16(vsubq_s16(sb0, vld1q_s16(b_sub + i)),     vld1q_s16(b_add + i));
        sb1 = vaddq_s16(vsubq_s16(sb1, vld1q_s16(b_sub + i + 8)), vld1q_s16(b_add + i + 8));
        vst1q_s16(dst.white + i,     sw0);
        vst1q_s16(dst.white + i + 8, sw1);
        vst1q_s16(dst.black + i,     sb0);
        vst1q_s16(dst.black + i + 8, sb1);
    }
#elif defined(AEGIS_USE_AVX2)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i sw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.white + i));
        __m256i sb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.black + i));
        sw = _mm256_add_epi16(_mm256_sub_epi16(sw, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_sub + i))),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_add + i)));
        sb = _mm256_add_epi16(_mm256_sub_epi16(sb, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_sub + i))),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_add + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.white + i), sw);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.black + i), sb);
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        dst.white[i] = static_cast<int16_t>(src.white[i] - w_sub[i] + w_add[i]);
        dst.black[i] = static_cast<int16_t>(src.black[i] - b_sub[i] + b_add[i]);
    }
#endif
}

inline void capture_feature(const Accumulator& src, Accumulator& dst,
                            Piece sub1_p, int sub1_sq,
                            Piece sub2_p, int sub2_sq,
                            Piece add_p, int add_sq,
                            const Network& net) {
    const int16_t* w_s1 = net.ft_weights + feature_index(WHITE, sub1_p, sub1_sq) * HIDDEN_SIZE;
    const int16_t* w_s2 = net.ft_weights + feature_index(WHITE, sub2_p, sub2_sq) * HIDDEN_SIZE;
    const int16_t* w_ad = net.ft_weights + feature_index(WHITE, add_p, add_sq) * HIDDEN_SIZE;
    const int16_t* b_s1 = net.ft_weights + feature_index(BLACK, sub1_p, sub1_sq) * HIDDEN_SIZE;
    const int16_t* b_s2 = net.ft_weights + feature_index(BLACK, sub2_p, sub2_sq) * HIDDEN_SIZE;
    const int16_t* b_ad = net.ft_weights + feature_index(BLACK, add_p, add_sq) * HIDDEN_SIZE;
#if defined(AEGIS_USE_NEON)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        int16x8_t sw0 = vld1q_s16(src.white + i);
        int16x8_t sw1 = vld1q_s16(src.white + i + 8);
        int16x8_t sb0 = vld1q_s16(src.black + i);
        int16x8_t sb1 = vld1q_s16(src.black + i + 8);
        sw0 = vaddq_s16(vsubq_s16(vsubq_s16(sw0, vld1q_s16(w_s1 + i)),     vld1q_s16(w_s2 + i)),     vld1q_s16(w_ad + i));
        sw1 = vaddq_s16(vsubq_s16(vsubq_s16(sw1, vld1q_s16(w_s1 + i + 8)), vld1q_s16(w_s2 + i + 8)), vld1q_s16(w_ad + i + 8));
        sb0 = vaddq_s16(vsubq_s16(vsubq_s16(sb0, vld1q_s16(b_s1 + i)),     vld1q_s16(b_s2 + i)),     vld1q_s16(b_ad + i));
        sb1 = vaddq_s16(vsubq_s16(vsubq_s16(sb1, vld1q_s16(b_s1 + i + 8)), vld1q_s16(b_s2 + i + 8)), vld1q_s16(b_ad + i + 8));
        vst1q_s16(dst.white + i,     sw0);
        vst1q_s16(dst.white + i + 8, sw1);
        vst1q_s16(dst.black + i,     sb0);
        vst1q_s16(dst.black + i + 8, sb1);
    }
#elif defined(AEGIS_USE_AVX2)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i sw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.white + i));
        __m256i sb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.black + i));
        sw = _mm256_add_epi16(
            _mm256_sub_epi16(_mm256_sub_epi16(sw, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_s1 + i))),
                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_s2 + i))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ad + i)));
        sb = _mm256_add_epi16(
            _mm256_sub_epi16(_mm256_sub_epi16(sb, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_s1 + i))),
                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_s2 + i))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_ad + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.white + i), sw);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.black + i), sb);
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        dst.white[i] = static_cast<int16_t>(src.white[i] - w_s1[i] - w_s2[i] + w_ad[i]);
        dst.black[i] = static_cast<int16_t>(src.black[i] - b_s1[i] - b_s2[i] + b_ad[i]);
    }
#endif
}

} // namespace

bool load_network(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;

    char magic[8];
    in.read(magic, 8);
    if (!in) return false;

    Network tmp{};

    if (std::memcmp(magic, MAGIC_V2, 8) == 0) {
        uint32_t in_sz = 0, hid_sz = 0, buckets = 0;
        in.read(reinterpret_cast<char*>(&in_sz), sizeof(in_sz));
        in.read(reinterpret_cast<char*>(&hid_sz), sizeof(hid_sz));
        in.read(reinterpret_cast<char*>(&buckets), sizeof(buckets));
        if (!in || in_sz != INPUT_SIZE || hid_sz != HIDDEN_SIZE || buckets != OUTPUT_BUCKETS) {
            return false;
        }
        in.read(reinterpret_cast<char*>(tmp.ft_weights), sizeof(tmp.ft_weights));
        in.read(reinterpret_cast<char*>(tmp.ft_biases), sizeof(tmp.ft_biases));
        in.read(reinterpret_cast<char*>(tmp.out_weights), sizeof(tmp.out_weights));
        in.read(reinterpret_cast<char*>(tmp.out_bias), sizeof(tmp.out_bias));
        if (!in) return false;
    } else if (std::memcmp(magic, MAGIC_V1, 8) == 0) {
        // Backward-compatible loader for legacy AEGISNN1 (768 -> 128)x2 -> 1 nets:
        // zero-pad neurons [old_hid..HIDDEN_SIZE) and replicate the single output head across all buckets.
        uint32_t in_sz = 0, old_hid = 0;
        in.read(reinterpret_cast<char*>(&in_sz), sizeof(in_sz));
        in.read(reinterpret_cast<char*>(&old_hid), sizeof(old_hid));
        if (!in || in_sz != INPUT_SIZE || old_hid == 0 || old_hid > HIDDEN_SIZE) {
            return false;
        }
        std::vector<int16_t> old_ft_w(static_cast<size_t>(in_sz) * old_hid);
        std::vector<int16_t> old_ft_b(old_hid);
        std::vector<int16_t> old_out_w(2 * old_hid);
        int32_t old_out_b = 0;
        in.read(reinterpret_cast<char*>(old_ft_w.data()),
                static_cast<std::streamsize>(old_ft_w.size() * sizeof(int16_t)));
        in.read(reinterpret_cast<char*>(old_ft_b.data()),
                static_cast<std::streamsize>(old_ft_b.size() * sizeof(int16_t)));
        in.read(reinterpret_cast<char*>(old_out_w.data()),
                static_cast<std::streamsize>(old_out_w.size() * sizeof(int16_t)));
        in.read(reinterpret_cast<char*>(&old_out_b), sizeof(old_out_b));
        if (!in) return false;

        for (uint32_t f = 0; f < in_sz; ++f) {
            std::memcpy(tmp.ft_weights + f * HIDDEN_SIZE,
                        old_ft_w.data() + f * old_hid,
                        old_hid * sizeof(int16_t));
        }
        std::memcpy(tmp.ft_biases, old_ft_b.data(), old_hid * sizeof(int16_t));
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            std::memcpy(tmp.out_weights[b],               old_out_w.data(),           old_hid * sizeof(int16_t));
            std::memcpy(tmp.out_weights[b] + HIDDEN_SIZE, old_out_w.data() + old_hid, old_hid * sizeof(int16_t));
            tmp.out_bias[b] = old_out_b;
        }
    } else {
        return false;
    }

    tmp.loaded = true;
    g_net = tmp;
    g_path = path;
    return true;
}

bool save_network(const std::string& path, const Network& net) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;

    uint32_t in_sz   = INPUT_SIZE;
    uint32_t hid_sz  = HIDDEN_SIZE;
    uint32_t buckets = OUTPUT_BUCKETS;
    out.write(MAGIC_V2, 8);
    out.write(reinterpret_cast<const char*>(&in_sz), sizeof(in_sz));
    out.write(reinterpret_cast<const char*>(&hid_sz), sizeof(hid_sz));
    out.write(reinterpret_cast<const char*>(&buckets), sizeof(buckets));
    out.write(reinterpret_cast<const char*>(net.ft_weights), sizeof(net.ft_weights));
    out.write(reinterpret_cast<const char*>(net.ft_biases), sizeof(net.ft_biases));
    out.write(reinterpret_cast<const char*>(net.out_weights), sizeof(net.out_weights));
    out.write(reinterpret_cast<const char*>(net.out_bias), sizeof(net.out_bias));
    return static_cast<bool>(out);
}

bool is_loaded() { return g_net.loaded; }
bool is_enabled() { return g_enabled && g_net.loaded; }
void set_enabled(bool enabled) { g_enabled = enabled; }
const std::string& loaded_path() { return g_path; }
const Network& global_network() { return g_net; }

int evaluate_accumulator(const Accumulator& acc, Color stm, int piece_count, const Network& net) {
    const int bucket = output_bucket(piece_count);
    const int16_t* us     = (stm == WHITE) ? acc.white : acc.black;
    const int16_t* them   = (stm == WHITE) ? acc.black : acc.white;
    const int16_t* w_us   = net.out_weights[bucket];
    const int16_t* w_them = net.out_weights[bucket] + HIDDEN_SIZE;

    int64_t sum = 0;
#if defined(AEGIS_USE_NEON)
    const int16x8_t vzero = vdupq_n_s16(0);
    const int16x8_t vqa   = vdupq_n_s16(QA);
    int64x2_t acc64_a = vdupq_n_s64(0);
    int64x2_t acc64_b = vdupq_n_s64(0);
    int64x2_t acc64_c = vdupq_n_s64(0);
    int64x2_t acc64_d = vdupq_n_s64(0);

    auto screlu_accum = [&](const int16_t* a, const int16_t* w) {
        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            int16x8_t v0  = vminq_s16(vmaxq_s16(vld1q_s16(a + i),     vzero), vqa);
            int16x8_t vw0 = vld1q_s16(w + i);
            int16x8_t v1  = vminq_s16(vmaxq_s16(vld1q_s16(a + i + 8), vzero), vqa);
            int16x8_t vw1 = vld1q_s16(w + i + 8);

            int16x4_t v0_lo = vget_low_s16(v0);
            int16x4_t v0_hi = vget_high_s16(v0);
            int32x4_t p0_lo = vmull_s16(v0_lo, vget_low_s16(vw0));
            int32x4_t p0_hi = vmull_s16(v0_hi, vget_high_s16(vw0));
            int32x4_t v0_32_lo = vmovl_s16(v0_lo);
            int32x4_t v0_32_hi = vmovl_s16(v0_hi);

            acc64_a = vmlal_s32(acc64_a, vget_low_s32(p0_lo),  vget_low_s32(v0_32_lo));
            acc64_b = vmlal_s32(acc64_b, vget_high_s32(p0_lo), vget_high_s32(v0_32_lo));
            acc64_a = vmlal_s32(acc64_a, vget_low_s32(p0_hi),  vget_low_s32(v0_32_hi));
            acc64_b = vmlal_s32(acc64_b, vget_high_s32(p0_hi), vget_high_s32(v0_32_hi));

            int16x4_t v1_lo = vget_low_s16(v1);
            int16x4_t v1_hi = vget_high_s16(v1);
            int32x4_t p1_lo = vmull_s16(v1_lo, vget_low_s16(vw1));
            int32x4_t p1_hi = vmull_s16(v1_hi, vget_high_s16(vw1));
            int32x4_t v1_32_lo = vmovl_s16(v1_lo);
            int32x4_t v1_32_hi = vmovl_s16(v1_hi);

            acc64_c = vmlal_s32(acc64_c, vget_low_s32(p1_lo),  vget_low_s32(v1_32_lo));
            acc64_d = vmlal_s32(acc64_d, vget_high_s32(p1_lo), vget_high_s32(v1_32_lo));
            acc64_c = vmlal_s32(acc64_c, vget_low_s32(p1_hi),  vget_low_s32(v1_32_hi));
            acc64_d = vmlal_s32(acc64_d, vget_high_s32(p1_hi), vget_high_s32(v1_32_hi));
        }
    };

    screlu_accum(us, w_us);
    screlu_accum(them, w_them);
    int64x2_t total = vaddq_s64(vaddq_s64(acc64_a, acc64_b), vaddq_s64(acc64_c, acc64_d));
    sum = vgetq_lane_s64(total, 0) + vgetq_lane_s64(total, 1);
#elif defined(AEGIS_USE_AVX2)
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vqa   = _mm256_set1_epi16(QA);
    __m256i acc64 = _mm256_setzero_si256();

    auto screlu_accum = [&](const int16_t* a, const int16_t* w) {
        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            __m256i v  = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)), vzero), vqa);
            __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));

            __m128i v_lo  = _mm256_castsi256_si128(v);
            __m128i v_hi  = _mm256_extracti128_si256(v, 1);
            __m128i w_lo  = _mm256_castsi256_si128(vw);
            __m128i w_hi  = _mm256_extracti128_si256(vw, 1);

            __m256i v32_0 = _mm256_cvtepi16_epi32(v_lo);
            __m256i w32_0 = _mm256_cvtepi16_epi32(w_lo);
            __m256i p32_0 = _mm256_mullo_epi32(v32_0, w32_0);
            acc64 = _mm256_add_epi64(acc64, _mm256_mul_epi32(p32_0, v32_0));
            acc64 = _mm256_add_epi64(acc64, _mm256_mul_epi32(_mm256_srli_epi64(p32_0, 32), _mm256_srli_epi64(v32_0, 32)));

            __m256i v32_1 = _mm256_cvtepi16_epi32(v_hi);
            __m256i w32_1 = _mm256_cvtepi16_epi32(w_hi);
            __m256i p32_1 = _mm256_mullo_epi32(v32_1, w32_1);
            acc64 = _mm256_add_epi64(acc64, _mm256_mul_epi32(p32_1, v32_1));
            acc64 = _mm256_add_epi64(acc64, _mm256_mul_epi32(_mm256_srli_epi64(p32_1, 32), _mm256_srli_epi64(v32_1, 32)));
        }
    };

    screlu_accum(us, w_us);
    screlu_accum(them, w_them);
    alignas(32) int64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc64);
    sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        int32_t vu = std::clamp<int32_t>(us[i], 0, QA);
        int32_t vt = std::clamp<int32_t>(them[i], 0, QA);
        sum += static_cast<int64_t>(vu * vu) * w_us[i];
        sum += static_cast<int64_t>(vt * vt) * w_them[i];
    }
#endif

    int64_t out = (sum / QA + net.out_bias[bucket]) * SCALE / (QA * QB);
    return static_cast<int>(std::clamp<int64_t>(out, -SCORE_MATE_IN_MAX + 1, SCORE_MATE_IN_MAX - 1));
}

int evaluate_direct(const Board& board, const Network& net) {
    Accumulator acc;
    std::memcpy(acc.white, net.ft_biases, sizeof(acc.white));
    std::memcpy(acc.black, net.ft_biases, sizeof(acc.black));

    Bitboard occ = board.all_occ();
    const int piece_count = popcount(occ);
    while (occ) {
        int sq = pop_lsb(occ);
        add_feature(acc, board.piece_on(sq), sq, net);
    }
    return evaluate_accumulator(acc, board.side(), piece_count, net);
}

int evaluate_direct(const Board& board) {
    return evaluate_direct(board, g_net);
}

void AccumulatorStack::refresh(const Board& board, int ply, const Network& net) {
    Accumulator& acc = stack_[ply];
    std::memcpy(acc.white, net.ft_biases, sizeof(acc.white));
    std::memcpy(acc.black, net.ft_biases, sizeof(acc.black));

    Bitboard occ = board.all_occ();
    while (occ) {
        int sq = pop_lsb(occ);
        add_feature(acc, board.piece_on(sq), sq, net);
    }
    dirty_[ply].dirty = false;
}

void AccumulatorStack::push_null(int ply) {
    DirtyMove& dm = dirty_[ply + 1];
    dm.dirty = true;
    dm.is_null = true;
    dm.has_sub2 = false;
    dm.has_add2 = false;
}

void AccumulatorStack::push_move(const Board& before_board, Move m, int ply, const Network&) {
    DirtyMove& dm = dirty_[ply + 1];
    dm.dirty = true;
    dm.is_null = false;
    dm.has_sub2 = false;
    dm.has_add2 = false;

    const int from = m.from();
    const int to   = m.to();
    const uint16_t flag = m.flag();
    const Color us = before_board.side();
    const Piece moving = before_board.piece_on(from);

    dm.sub1_p  = moving;
    dm.sub1_sq = static_cast<int8_t>(from);

    if (flag == KING_CASTLE) {
        const Piece rook = make_piece(us, ROOK);
        dm.add1_p  = moving;
        dm.add1_sq = static_cast<int8_t>(to);
        dm.has_sub2 = true;
        dm.has_add2 = true;
        dm.sub2_p  = rook;
        dm.sub2_sq = static_cast<int8_t>((us == WHITE) ? H1 : H8);
        dm.add2_p  = rook;
        dm.add2_sq = static_cast<int8_t>((us == WHITE) ? F1 : F8);
        return;
    }

    if (flag == QUEEN_CASTLE) {
        const Piece rook = make_piece(us, ROOK);
        dm.add1_p  = moving;
        dm.add1_sq = static_cast<int8_t>(to);
        dm.has_sub2 = true;
        dm.has_add2 = true;
        dm.sub2_p  = rook;
        dm.sub2_sq = static_cast<int8_t>((us == WHITE) ? A1 : A8);
        dm.add2_p  = rook;
        dm.add2_sq = static_cast<int8_t>((us == WHITE) ? D1 : D8);
        return;
    }

    if (flag == EP_CAPTURE) {
        dm.add1_p  = moving;
        dm.add1_sq = static_cast<int8_t>(to);
        dm.has_sub2 = true;
        dm.sub2_p  = make_piece(~us, PAWN);
        dm.sub2_sq = static_cast<int8_t>((us == WHITE) ? (to - 8) : (to + 8));
        return;
    }

    const Piece placed = m.is_promotion() ? make_piece(us, m.promo_piece()) : moving;
    dm.add1_p  = placed;
    dm.add1_sq = static_cast<int8_t>(to);
    if (m.is_capture()) {
        dm.has_sub2 = true;
        dm.sub2_p  = before_board.piece_on(to);
        dm.sub2_sq = static_cast<int8_t>(to);
    }
}

void AccumulatorStack::materialize(int ply, const Network& net) const {
    if (!dirty_[ply].dirty) return;
    int clean = ply - 1;
    while (clean > 0 && dirty_[clean].dirty) --clean;

    for (int j = clean + 1; j <= ply; ++j) {
        const DirtyMove& dm = dirty_[j];
        const Accumulator& src = stack_[j - 1];
        Accumulator& dst = stack_[j];
        if (dm.is_null) {
            dst = src;
        } else if (dm.has_sub2 && !dm.has_add2) {
            capture_feature(src, dst, dm.sub1_p, dm.sub1_sq, dm.sub2_p, dm.sub2_sq, dm.add1_p, dm.add1_sq, net);
        } else {
            move_feature(src, dst, dm.sub1_p, dm.sub1_sq, dm.add1_p, dm.add1_sq, net);
            if (dm.has_sub2) sub_feature(dst, dm.sub2_p, dm.sub2_sq, net);
            if (dm.has_add2) add_feature(dst, dm.add2_p, dm.add2_sq, net);
        }
        dirty_[j].dirty = false;
    }
}

} // namespace nnue
} // namespace chess
