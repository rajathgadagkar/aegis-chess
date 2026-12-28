#include "nnue.hpp"
#include "bitboard.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define AEGIS_USE_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define AEGIS_USE_AVX2 1
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#define AEGIS_USE_WASM_SIMD 1
#endif

namespace chess {
namespace nnue {

namespace {

constexpr char MAGIC_V1[8] = {'A', 'E', 'G', 'I', 'S', 'N', 'N', '1'};
constexpr char MAGIC_V2[8] = {'A', 'E', 'G', 'I', 'S', 'N', 'N', '2'};
constexpr char MAGIC_V3[8] = {'A', 'E', 'G', 'I', 'S', 'N', 'N', '3'};
constexpr char MAGIC_V4[8] = {'A', 'E', 'G', 'I', 'S', 'N', 'N', '4'};
constexpr char MAGIC_V5[8] = {'A', 'E', 'G', 'I', 'S', 'N', 'N', '5'};
constexpr char MAGIC_V6[8] = {'A', 'E', 'G', 'I', 'S', 'N', 'N', '6'};

Network g_net;
Network g_small_net;
uint64_t g_net_gen = 0;
bool g_enabled = false;
std::string g_path;
std::string g_small_path;

inline void psqt_add(int32_t* dst, const int16_t* w) {
    for (int b = 0; b < OUTPUT_BUCKETS; ++b) dst[b] += w[b];
}

inline void psqt_sub(int32_t* dst, const int16_t* w) {
    for (int b = 0; b < OUTPUT_BUCKETS; ++b) dst[b] -= w[b];
}

inline void psqt_move(const int32_t* src, int32_t* dst, const int16_t* w_sub, const int16_t* w_add) {
    for (int b = 0; b < OUTPUT_BUCKETS; ++b) dst[b] = src[b] - w_sub[b] + w_add[b];
}

inline void psqt_capture(const int32_t* src, int32_t* dst,
                         const int16_t* w_s1, const int16_t* w_s2, const int16_t* w_ad) {
    for (int b = 0; b < OUTPUT_BUCKETS; ++b) dst[b] = src[b] - w_s1[b] - w_s2[b] + w_ad[b];
}

inline void psqt_castle(const int32_t* src, int32_t* dst,
                        const int16_t* w_s1, const int16_t* w_s2,
                        const int16_t* w_a1, const int16_t* w_a2) {
    for (int b = 0; b < OUTPUT_BUCKETS; ++b) dst[b] = src[b] - w_s1[b] - w_s2[b] + w_a1[b] + w_a2[b];
}

inline void add_side(int16_t* dst, const int16_t* w, int ah) {
#if defined(AEGIS_USE_NEON)
    for (int i = 0; i < ah; i += 32) {
        int16x8_t a0 = vld1q_s16(dst + i);
        int16x8_t a1 = vld1q_s16(dst + i + 8);
        int16x8_t a2 = vld1q_s16(dst + i + 16);
        int16x8_t a3 = vld1q_s16(dst + i + 24);
        vst1q_s16(dst + i,      vaddq_s16(a0, vld1q_s16(w + i)));
        vst1q_s16(dst + i + 8,  vaddq_s16(a1, vld1q_s16(w + i + 8)));
        vst1q_s16(dst + i + 16, vaddq_s16(a2, vld1q_s16(w + i + 16)));
        vst1q_s16(dst + i + 24, vaddq_s16(a3, vld1q_s16(w + i + 24)));
    }
#elif defined(AEGIS_USE_AVX2)
    for (int i = 0; i < ah; i += 32) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 16));
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i + 16));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),      _mm256_add_epi16(a0, v0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 16), _mm256_add_epi16(a1, v1));
    }
#elif defined(AEGIS_USE_WASM_SIMD)
    for (int i = 0; i < ah; i += 16) {
        v128_t a0 = wasm_v128_load(dst + i);
        v128_t a1 = wasm_v128_load(dst + i + 8);
        wasm_v128_store(dst + i,     wasm_i16x8_add(a0, wasm_v128_load(w + i)));
        wasm_v128_store(dst + i + 8, wasm_i16x8_add(a1, wasm_v128_load(w + i + 8)));
    }
#else
    for (int i = 0; i < ah; ++i) {
        dst[i] = static_cast<int16_t>(dst[i] + w[i]);
    }
#endif
}

inline void sub_side(int16_t* dst, const int16_t* w, int ah) {
#if defined(AEGIS_USE_NEON)
    for (int i = 0; i < ah; i += 32) {
        int16x8_t a0 = vld1q_s16(dst + i);
        int16x8_t a1 = vld1q_s16(dst + i + 8);
        int16x8_t a2 = vld1q_s16(dst + i + 16);
        int16x8_t a3 = vld1q_s16(dst + i + 24);
        vst1q_s16(dst + i,      vsubq_s16(a0, vld1q_s16(w + i)));
        vst1q_s16(dst + i + 8,  vsubq_s16(a1, vld1q_s16(w + i + 8)));
        vst1q_s16(dst + i + 16, vsubq_s16(a2, vld1q_s16(w + i + 16)));
        vst1q_s16(dst + i + 24, vsubq_s16(a3, vld1q_s16(w + i + 24)));
    }
#elif defined(AEGIS_USE_AVX2)
    for (int i = 0; i < ah; i += 32) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 16));
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i + 16));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),      _mm256_sub_epi16(a0, v0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 16), _mm256_sub_epi16(a1, v1));
    }
#elif defined(AEGIS_USE_WASM_SIMD)
    for (int i = 0; i < ah; i += 16) {
        v128_t a0 = wasm_v128_load(dst + i);
        v128_t a1 = wasm_v128_load(dst + i + 8);
        wasm_v128_store(dst + i,     wasm_i16x8_sub(a0, wasm_v128_load(w + i)));
        wasm_v128_store(dst + i + 8, wasm_i16x8_sub(a1, wasm_v128_load(w + i + 8)));
    }
#else
    for (int i = 0; i < ah; ++i) {
        dst[i] = static_cast<int16_t>(dst[i] - w[i]);
    }
#endif
}

inline void move_side(const int16_t* __restrict src, int16_t* __restrict dst,
                      const int16_t* __restrict w_sub, const int16_t* __restrict w_add, int ah) {
#if defined(AEGIS_USE_NEON)
    for (int i = 0; i < ah; i += 32) {
        int16x8_t s0 = vld1q_s16(src + i);
        int16x8_t s1 = vld1q_s16(src + i + 8);
        int16x8_t s2 = vld1q_s16(src + i + 16);
        int16x8_t s3 = vld1q_s16(src + i + 24);
        s0 = vaddq_s16(vsubq_s16(s0, vld1q_s16(w_sub + i)),      vld1q_s16(w_add + i));
        s1 = vaddq_s16(vsubq_s16(s1, vld1q_s16(w_sub + i + 8)),  vld1q_s16(w_add + i + 8));
        s2 = vaddq_s16(vsubq_s16(s2, vld1q_s16(w_sub + i + 16)), vld1q_s16(w_add + i + 16));
        s3 = vaddq_s16(vsubq_s16(s3, vld1q_s16(w_sub + i + 24)), vld1q_s16(w_add + i + 24));
        vst1q_s16(dst + i,      s0);
        vst1q_s16(dst + i + 8,  s1);
        vst1q_s16(dst + i + 16, s2);
        vst1q_s16(dst + i + 24, s3);
    }
#elif defined(AEGIS_USE_AVX2)
    for (int i = 0; i < ah; i += 32) {
        __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        s0 = _mm256_add_epi16(
            _mm256_sub_epi16(s0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_sub + i))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_add + i)));
        s1 = _mm256_add_epi16(
            _mm256_sub_epi16(s1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_sub + i + 16))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_add + i + 16)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),      s0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 16), s1);
    }
#elif defined(AEGIS_USE_WASM_SIMD)
    for (int i = 0; i < ah; i += 16) {
        v128_t s0 = wasm_v128_load(src + i);
        v128_t s1 = wasm_v128_load(src + i + 8);
        s0 = wasm_i16x8_add(wasm_i16x8_sub(s0, wasm_v128_load(w_sub + i)),     wasm_v128_load(w_add + i));
        s1 = wasm_i16x8_add(wasm_i16x8_sub(s1, wasm_v128_load(w_sub + i + 8)), wasm_v128_load(w_add + i + 8));
        wasm_v128_store(dst + i,     s0);
        wasm_v128_store(dst + i + 8, s1);
    }
#else
    for (int i = 0; i < ah; ++i) {
        dst[i] = static_cast<int16_t>(src[i] - w_sub[i] + w_add[i]);
    }
#endif
}

inline void capture_side(const int16_t* __restrict src, int16_t* __restrict dst,
                         const int16_t* __restrict w_s1, const int16_t* __restrict w_s2,
                         const int16_t* __restrict w_ad, int ah) {
#if defined(AEGIS_USE_NEON)
    for (int i = 0; i < ah; i += 32) {
        int16x8_t s0 = vld1q_s16(src + i);
        int16x8_t s1 = vld1q_s16(src + i + 8);
        int16x8_t s2 = vld1q_s16(src + i + 16);
        int16x8_t s3 = vld1q_s16(src + i + 24);
        s0 = vaddq_s16(vsubq_s16(vsubq_s16(s0, vld1q_s16(w_s1 + i)),      vld1q_s16(w_s2 + i)),      vld1q_s16(w_ad + i));
        s1 = vaddq_s16(vsubq_s16(vsubq_s16(s1, vld1q_s16(w_s1 + i + 8)),  vld1q_s16(w_s2 + i + 8)),  vld1q_s16(w_ad + i + 8));
        s2 = vaddq_s16(vsubq_s16(vsubq_s16(s2, vld1q_s16(w_s1 + i + 16)), vld1q_s16(w_s2 + i + 16)), vld1q_s16(w_ad + i + 16));
        s3 = vaddq_s16(vsubq_s16(vsubq_s16(s3, vld1q_s16(w_s1 + i + 24)), vld1q_s16(w_s2 + i + 24)), vld1q_s16(w_ad + i + 24));
        vst1q_s16(dst + i,      s0);
        vst1q_s16(dst + i + 8,  s1);
        vst1q_s16(dst + i + 16, s2);
        vst1q_s16(dst + i + 24, s3);
    }
#elif defined(AEGIS_USE_AVX2)
    for (int i = 0; i < ah; i += 32) {
        __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        s0 = _mm256_add_epi16(
            _mm256_sub_epi16(_mm256_sub_epi16(s0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_s1 + i))),
                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_s2 + i))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ad + i)));
        s1 = _mm256_add_epi16(
            _mm256_sub_epi16(_mm256_sub_epi16(s1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_s1 + i + 16))),
                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_s2 + i + 16))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ad + i + 16)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),      s0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 16), s1);
    }
#elif defined(AEGIS_USE_WASM_SIMD)
    for (int i = 0; i < ah; i += 16) {
        v128_t s0 = wasm_v128_load(src + i);
        v128_t s1 = wasm_v128_load(src + i + 8);
        s0 = wasm_i16x8_add(wasm_i16x8_sub(wasm_i16x8_sub(s0, wasm_v128_load(w_s1 + i)),     wasm_v128_load(w_s2 + i)),     wasm_v128_load(w_ad + i));
        s1 = wasm_i16x8_add(wasm_i16x8_sub(wasm_i16x8_sub(s1, wasm_v128_load(w_s1 + i + 8)), wasm_v128_load(w_s2 + i + 8)), wasm_v128_load(w_ad + i + 8));
        wasm_v128_store(dst + i,     s0);
        wasm_v128_store(dst + i + 8, s1);
    }
#else
    for (int i = 0; i < ah; ++i) {
        dst[i] = static_cast<int16_t>(src[i] - w_s1[i] - w_s2[i] + w_ad[i]);
    }
#endif
}

inline void castle_side(const int16_t* src, int16_t* dst,
                        const int16_t* w_s1, const int16_t* w_s2,
                        const int16_t* w_a1, const int16_t* w_a2, int ah) {
#if defined(AEGIS_USE_NEON)
    for (int i = 0; i < ah; i += 32) {
        int16x8_t s0 = vld1q_s16(src + i);
        int16x8_t s1 = vld1q_s16(src + i + 8);
        int16x8_t s2 = vld1q_s16(src + i + 16);
        int16x8_t s3 = vld1q_s16(src + i + 24);
        s0 = vaddq_s16(vaddq_s16(vsubq_s16(vsubq_s16(s0, vld1q_s16(w_s1 + i)),      vld1q_s16(w_s2 + i)),      vld1q_s16(w_a1 + i)),      vld1q_s16(w_a2 + i));
        s1 = vaddq_s16(vaddq_s16(vsubq_s16(vsubq_s16(s1, vld1q_s16(w_s1 + i + 8)),  vld1q_s16(w_s2 + i + 8)),  vld1q_s16(w_a1 + i + 8)),  vld1q_s16(w_a2 + i + 8));
        s2 = vaddq_s16(vaddq_s16(vsubq_s16(vsubq_s16(s2, vld1q_s16(w_s1 + i + 16)), vld1q_s16(w_s2 + i + 16)), vld1q_s16(w_a1 + i + 16)), vld1q_s16(w_a2 + i + 16));
        s3 = vaddq_s16(vaddq_s16(vsubq_s16(vsubq_s16(s3, vld1q_s16(w_s1 + i + 24)), vld1q_s16(w_s2 + i + 24)), vld1q_s16(w_a1 + i + 24)), vld1q_s16(w_a2 + i + 24));
        vst1q_s16(dst + i,      s0);
        vst1q_s16(dst + i + 8,  s1);
        vst1q_s16(dst + i + 16, s2);
        vst1q_s16(dst + i + 24, s3);
    }
#elif defined(AEGIS_USE_AVX2)
    for (int i = 0; i < ah; i += 32) {
        __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        s0 = _mm256_add_epi16(
            _mm256_add_epi16(
                _mm256_sub_epi16(_mm256_sub_epi16(s0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_s1 + i))),
                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_s2 + i))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_a1 + i))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_a2 + i)));
        s1 = _mm256_add_epi16(
            _mm256_add_epi16(
                _mm256_sub_epi16(_mm256_sub_epi16(s1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_s1 + i + 16))),
                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_s2 + i + 16))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_a1 + i + 16))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_a2 + i + 16)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), s0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 16), s1);
    }
#elif defined(AEGIS_USE_WASM_SIMD)
    for (int i = 0; i < ah; i += 16) {
        v128_t s0 = wasm_v128_load(src + i);
        v128_t s1 = wasm_v128_load(src + i + 8);
        s0 = wasm_i16x8_add(wasm_i16x8_add(wasm_i16x8_sub(wasm_i16x8_sub(s0, wasm_v128_load(w_s1 + i)),     wasm_v128_load(w_s2 + i)),     wasm_v128_load(w_a1 + i)),     wasm_v128_load(w_a2 + i));
        s1 = wasm_i16x8_add(wasm_i16x8_add(wasm_i16x8_sub(wasm_i16x8_sub(s1, wasm_v128_load(w_s1 + i + 8)), wasm_v128_load(w_s2 + i + 8)), wasm_v128_load(w_a1 + i + 8)), wasm_v128_load(w_a2 + i + 8));
        wasm_v128_store(dst + i,     s0);
        wasm_v128_store(dst + i + 8, s1);
    }
#else
    for (int i = 0; i < ah; ++i) {
        dst[i] = static_cast<int16_t>(src[i] - w_s1[i] - w_s2[i] + w_a1[i] + w_a2[i]);
    }
#endif
}

inline void apply_delta_fused(int16_t* fe_acc, int16_t* dst,
                              const int16_t* const* sub_ptrs, int n_sub,
                              const int16_t* const* add_ptrs, int n_add, int ah) {
#if defined(AEGIS_USE_NEON)
    for (int i = 0; i < ah; i += 32) {
        int16x8_t a0 = vld1q_s16(fe_acc + i);
        int16x8_t a1 = vld1q_s16(fe_acc + i + 8);
        int16x8_t a2 = vld1q_s16(fe_acc + i + 16);
        int16x8_t a3 = vld1q_s16(fe_acc + i + 24);
        for (int s = 0; s < n_sub; ++s) {
            const int16_t* w = sub_ptrs[s] + i;
            a0 = vsubq_s16(a0, vld1q_s16(w));
            a1 = vsubq_s16(a1, vld1q_s16(w + 8));
            a2 = vsubq_s16(a2, vld1q_s16(w + 16));
            a3 = vsubq_s16(a3, vld1q_s16(w + 24));
        }
        for (int a = 0; a < n_add; ++a) {
            const int16_t* w = add_ptrs[a] + i;
            a0 = vaddq_s16(a0, vld1q_s16(w));
            a1 = vaddq_s16(a1, vld1q_s16(w + 8));
            a2 = vaddq_s16(a2, vld1q_s16(w + 16));
            a3 = vaddq_s16(a3, vld1q_s16(w + 24));
        }
        vst1q_s16(fe_acc + i,      a0);
        vst1q_s16(fe_acc + i + 8,  a1);
        vst1q_s16(fe_acc + i + 16, a2);
        vst1q_s16(fe_acc + i + 24, a3);
        vst1q_s16(dst + i,      a0);
        vst1q_s16(dst + i + 8,  a1);
        vst1q_s16(dst + i + 16, a2);
        vst1q_s16(dst + i + 24, a3);
    }
#elif defined(AEGIS_USE_AVX2)
    for (int i = 0; i < ah; i += 32) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fe_acc + i));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fe_acc + i + 16));
        for (int s = 0; s < n_sub; ++s) {
            a0 = _mm256_sub_epi16(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub_ptrs[s] + i)));
            a1 = _mm256_sub_epi16(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub_ptrs[s] + i + 16)));
        }
        for (int k = 0; k < n_add; ++k) {
            a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add_ptrs[k] + i)));
            a1 = _mm256_add_epi16(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(add_ptrs[k] + i + 16)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(fe_acc + i), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(fe_acc + i + 16), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 16), a1);
    }
#elif defined(AEGIS_USE_WASM_SIMD)
    for (int i = 0; i < ah; i += 16) {
        v128_t a0 = wasm_v128_load(fe_acc + i);
        v128_t a1 = wasm_v128_load(fe_acc + i + 8);
        for (int s = 0; s < n_sub; ++s) {
            a0 = wasm_i16x8_sub(a0, wasm_v128_load(sub_ptrs[s] + i));
            a1 = wasm_i16x8_sub(a1, wasm_v128_load(sub_ptrs[s] + i + 8));
        }
        for (int k = 0; k < n_add; ++k) {
            a0 = wasm_i16x8_add(a0, wasm_v128_load(add_ptrs[k] + i));
            a1 = wasm_i16x8_add(a1, wasm_v128_load(add_ptrs[k] + i + 8));
        }
        wasm_v128_store(fe_acc + i,     a0);
        wasm_v128_store(fe_acc + i + 8, a1);
        wasm_v128_store(dst + i,     a0);
        wasm_v128_store(dst + i + 8, a1);
    }
#else
    for (int i = 0; i < ah; ++i) {
        int16_t v = fe_acc[i];
        for (int s = 0; s < n_sub; ++s) v = static_cast<int16_t>(v - sub_ptrs[s][i]);
        for (int a = 0; a < n_add; ++a) v = static_cast<int16_t>(v + add_ptrs[a][i]);
        fe_acc[i] = v;
        dst[i] = v;
    }
#endif
}

template <int MaxHidden>
inline void add_feature(AccumulatorT<MaxHidden>& acc, int w_kb, int w_m, int b_kb, int b_m,
                        Piece p, int sq, const Network& net) {
    const int ah = net.active_hidden;
    const int wf = feature_index(WHITE, w_kb, w_m, p, sq);
    const int bf = feature_index(BLACK, b_kb, b_m, p, sq);
    const int16_t* ft = net.ft_weights.data();
    add_side(acc.white, ft + static_cast<size_t>(wf) * ah, ah);
    add_side(acc.black, ft + static_cast<size_t>(bf) * ah, ah);
    if (net.has_psqt) {
        psqt_add(acc.psqt_white, net.psqt_weights[wf]);
        psqt_add(acc.psqt_black, net.psqt_weights[bf]);
    }
}

template <int MaxHidden>
inline void move_feature(const AccumulatorT<MaxHidden>& src, AccumulatorT<MaxHidden>& dst,
                         int w_kb, int w_m, int b_kb, int b_m,
                         Piece sub_p, int sub_sq, Piece add_p, int add_sq, const Network& net) {
    const int ah = net.active_hidden;
    const int ws = feature_index(WHITE, w_kb, w_m, sub_p, sub_sq);
    const int wa = feature_index(WHITE, w_kb, w_m, add_p, add_sq);
    const int bs = feature_index(BLACK, b_kb, b_m, sub_p, sub_sq);
    const int ba = feature_index(BLACK, b_kb, b_m, add_p, add_sq);
    const int16_t* ft = net.ft_weights.data();
    move_side(src.white, dst.white,
              ft + static_cast<size_t>(ws) * ah,
              ft + static_cast<size_t>(wa) * ah, ah);
    move_side(src.black, dst.black,
              ft + static_cast<size_t>(bs) * ah,
              ft + static_cast<size_t>(ba) * ah, ah);
    if (net.has_psqt) {
        psqt_move(src.psqt_white, dst.psqt_white, net.psqt_weights[ws], net.psqt_weights[wa]);
        psqt_move(src.psqt_black, dst.psqt_black, net.psqt_weights[bs], net.psqt_weights[ba]);
    }
}

template <int MaxHidden>
inline void capture_feature(const AccumulatorT<MaxHidden>& src, AccumulatorT<MaxHidden>& dst,
                            int w_kb, int w_m, int b_kb, int b_m,
                            Piece sub1_p, int sub1_sq, Piece sub2_p, int sub2_sq,
                            Piece add_p, int add_sq, const Network& net) {
    const int ah = net.active_hidden;
    const int ws1 = feature_index(WHITE, w_kb, w_m, sub1_p, sub1_sq);
    const int ws2 = feature_index(WHITE, w_kb, w_m, sub2_p, sub2_sq);
    const int wad = feature_index(WHITE, w_kb, w_m, add_p, add_sq);
    const int bs1 = feature_index(BLACK, b_kb, b_m, sub1_p, sub1_sq);
    const int bs2 = feature_index(BLACK, b_kb, b_m, sub2_p, sub2_sq);
    const int bad = feature_index(BLACK, b_kb, b_m, add_p, add_sq);
    const int16_t* ft = net.ft_weights.data();
    capture_side(src.white, dst.white,
                 ft + static_cast<size_t>(ws1) * ah,
                 ft + static_cast<size_t>(ws2) * ah,
                 ft + static_cast<size_t>(wad) * ah, ah);
    capture_side(src.black, dst.black,
                 ft + static_cast<size_t>(bs1) * ah,
                 ft + static_cast<size_t>(bs2) * ah,
                 ft + static_cast<size_t>(bad) * ah, ah);
    if (net.has_psqt) {
        psqt_capture(src.psqt_white, dst.psqt_white, net.psqt_weights[ws1], net.psqt_weights[ws2], net.psqt_weights[wad]);
        psqt_capture(src.psqt_black, dst.psqt_black, net.psqt_weights[bs1], net.psqt_weights[bs2], net.psqt_weights[bad]);
    }
}

} // namespace

void prepare_l1_weights(Network& net) {
    if (!net.deep_l1) return;
    const int num_strips = net.active_hidden / 16;
    const int num_chunks = net.active_hidden / 4;
    const int l1_sz = net.active_l1;
    for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
        for (int s = 0; s < num_strips; ++s) {
            int8_t* dst = net.l1_weights_t[b][s];
            for (int j = 0; j < l1_sz; ++j) {
                std::memcpy(dst + j * 16, net.l1_weights[b][j] + s * 16, 16);
            }
        }
        for (int c = 0; c < num_chunks; ++c) {
            int8_t* dst = net.l1_weights_4[b][c];
            for (int j = 0; j < l1_sz; ++j) {
                std::memcpy(dst + j * 4, net.l1_weights[b][j] + c * 4, 4);
            }
        }
    }
}

namespace {

bool load_network_into(const std::string& path, bool compact, int max_hidden, Network& target) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;

    char magic[8];
    in.read(magic, 8);
    if (!in) return false;

    auto tmp_ptr = std::make_unique<Network>();
    Network& tmp = *tmp_ptr;
    tmp.active_hidden = HIDDEN_SIZE;
    tmp.active_l1 = L1_SIZE;

    if (std::memcmp(magic, MAGIC_V6, 8) == 0 || std::memcmp(magic, MAGIC_V5, 8) == 0) {
        const bool is_v6 = (std::memcmp(magic, MAGIC_V6, 8) == 0);
        // AEGISNN5: (kb x 768 -> hid_sz)x2 Pairwise -> L1(16|32) SCReLU -> 8 + direct skip.
        // AEGISNN6: AEGISNN5 + 8-bucket PSQT dual-head accumulator.
        uint32_t kb = 0, base_in = 0, hid_sz = 0, l1_sz = 0, buckets = 0;
        in.read(reinterpret_cast<char*>(&kb), sizeof(kb));
        in.read(reinterpret_cast<char*>(&base_in), sizeof(base_in));
        in.read(reinterpret_cast<char*>(&hid_sz), sizeof(hid_sz));
        in.read(reinterpret_cast<char*>(&l1_sz), sizeof(l1_sz));
        in.read(reinterpret_cast<char*>(&buckets), sizeof(buckets));
        if (!in || (kb != 4 && kb != 8 && kb != 16 && kb != 32) || base_in != BASE_INPUT_SIZE ||
            hid_sz == 0 || static_cast<int>(hid_sz) > max_hidden || (hid_sz % 64) != 0 ||
            (l1_sz != 16 && l1_sz != 32) || buckets != OUTPUT_BUCKETS) {
            return false;
        }
        const size_t ft_elems = static_cast<size_t>(kb) * BASE_INPUT_SIZE * hid_sz;
        tmp.ft_weights.resize(ft_elems);
        in.read(reinterpret_cast<char*>(tmp.ft_weights.data()),
                static_cast<std::streamsize>(ft_elems * sizeof(int16_t)));
        in.read(reinterpret_cast<char*>(tmp.ft_biases),
                static_cast<std::streamsize>(hid_sz * sizeof(int16_t)));
        if (is_v6) {
            const size_t psqt_elems = static_cast<size_t>(kb) * BASE_INPUT_SIZE * OUTPUT_BUCKETS;
            in.read(reinterpret_cast<char*>(tmp.psqt_weights),
                    static_cast<std::streamsize>(psqt_elems * sizeof(int16_t)));
        }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            for (uint32_t j = 0; j < l1_sz; ++j) {
                in.read(reinterpret_cast<char*>(tmp.l1_weights[b][j]),
                        static_cast<std::streamsize>(hid_sz * sizeof(int8_t)));
            }
        }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            in.read(reinterpret_cast<char*>(tmp.l1_biases[b]),
                    static_cast<std::streamsize>(l1_sz * sizeof(int32_t)));
        }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            in.read(reinterpret_cast<char*>(tmp.l2_weights[b]),
                    static_cast<std::streamsize>(l1_sz * sizeof(int16_t)));
        }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            in.read(reinterpret_cast<char*>(tmp.skip_weights[b]),
                    static_cast<std::streamsize>(hid_sz * sizeof(int16_t)));
        }
        in.read(reinterpret_cast<char*>(tmp.out_bias), sizeof(tmp.out_bias));
        if (!in) return false;
        tmp.num_king_buckets = static_cast<uint8_t>(kb);
        tmp.active_hidden = static_cast<int>(hid_sz);
        tmp.active_l1 = static_cast<int>(l1_sz);
        tmp.mirrored = true;
        tmp.pairwise = false;
        tmp.deep_l1 = true;
        tmp.has_psqt = is_v6;
        prepare_l1_weights(tmp);
    } else if (std::memcmp(magic, MAGIC_V4, 8) == 0) {
        // AEGISNN4: (kb x 768 -> hid_sz)x2 -> 8 Pairwise (u0 * u1) single-layer network.
        uint32_t kb = 0, base_in = 0, hid_sz = 0, buckets = 0;
        in.read(reinterpret_cast<char*>(&kb), sizeof(kb));
        in.read(reinterpret_cast<char*>(&base_in), sizeof(base_in));
        in.read(reinterpret_cast<char*>(&hid_sz), sizeof(hid_sz));
        in.read(reinterpret_cast<char*>(&buckets), sizeof(buckets));
        if (!in || (kb != 4 && kb != 8 && kb != 16 && kb != 32) || base_in != BASE_INPUT_SIZE ||
            hid_sz == 0 || static_cast<int>(hid_sz) > max_hidden || (hid_sz % 64) != 0 || buckets != OUTPUT_BUCKETS) {
            return false;
        }
        const size_t ft_elems = static_cast<size_t>(kb) * BASE_INPUT_SIZE * hid_sz;
        tmp.ft_weights.resize(ft_elems);
        in.read(reinterpret_cast<char*>(tmp.ft_weights.data()),
                static_cast<std::streamsize>(ft_elems * sizeof(int16_t)));
        in.read(reinterpret_cast<char*>(tmp.ft_biases),
                static_cast<std::streamsize>(hid_sz * sizeof(int16_t)));
        const int half_l1 = static_cast<int>(hid_sz) / 2;
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            in.read(reinterpret_cast<char*>(tmp.out_weights[b]),
                    static_cast<std::streamsize>(half_l1 * sizeof(int16_t)));
            in.read(reinterpret_cast<char*>(tmp.out_weights[b] + HIDDEN_SIZE),
                    static_cast<std::streamsize>(half_l1 * sizeof(int16_t)));
        }
        in.read(reinterpret_cast<char*>(tmp.out_bias), sizeof(tmp.out_bias));
        if (!in) return false;
        tmp.num_king_buckets = static_cast<uint8_t>(kb);
        tmp.active_hidden = static_cast<int>(hid_sz);
        tmp.mirrored = true;
        tmp.pairwise = true;
    } else if (std::memcmp(magic, MAGIC_V3, 8) == 0) {
        uint32_t kb = 0, base_in = 0, hid_sz = 0, buckets = 0;
        in.read(reinterpret_cast<char*>(&kb), sizeof(kb));
        in.read(reinterpret_cast<char*>(&base_in), sizeof(base_in));
        in.read(reinterpret_cast<char*>(&hid_sz), sizeof(hid_sz));
        in.read(reinterpret_cast<char*>(&buckets), sizeof(buckets));
        if (!in || (kb != 4 && kb != 8 && kb != 16 && kb != 32) || base_in != BASE_INPUT_SIZE ||
            hid_sz == 0 || static_cast<int>(hid_sz) > max_hidden || buckets != OUTPUT_BUCKETS) {
            return false;
        }
        tmp.num_king_buckets = static_cast<uint8_t>(kb);
        tmp.ft_weights.assign(static_cast<size_t>(kb) * BASE_INPUT_SIZE * HIDDEN_SIZE, 0);
        if (hid_sz == HIDDEN_SIZE) {
            const size_t ft_elems = static_cast<size_t>(kb) * BASE_INPUT_SIZE * HIDDEN_SIZE;
            in.read(reinterpret_cast<char*>(tmp.ft_weights.data()),
                    static_cast<std::streamsize>(ft_elems * sizeof(int16_t)));
            in.read(reinterpret_cast<char*>(tmp.ft_biases), sizeof(tmp.ft_biases));
            in.read(reinterpret_cast<char*>(tmp.out_weights), sizeof(tmp.out_weights));
            in.read(reinterpret_cast<char*>(tmp.out_bias), sizeof(tmp.out_bias));
            if (!in) return false;
        } else {
            const size_t old_in = static_cast<size_t>(kb) * BASE_INPUT_SIZE;
            std::vector<int16_t> old_ft_w(old_in * hid_sz);
            std::vector<int16_t> old_ft_b(hid_sz);
            std::vector<int16_t> old_out_w(static_cast<size_t>(OUTPUT_BUCKETS) * 2 * hid_sz);
            in.read(reinterpret_cast<char*>(old_ft_w.data()),
                    static_cast<std::streamsize>(old_ft_w.size() * sizeof(int16_t)));
            in.read(reinterpret_cast<char*>(old_ft_b.data()),
                    static_cast<std::streamsize>(old_ft_b.size() * sizeof(int16_t)));
            in.read(reinterpret_cast<char*>(old_out_w.data()),
                    static_cast<std::streamsize>(old_out_w.size() * sizeof(int16_t)));
            in.read(reinterpret_cast<char*>(tmp.out_bias), sizeof(tmp.out_bias));
            if (!in) return false;

            for (uint32_t k = 0; k < kb; ++k) {
                for (int f = 0; f < BASE_INPUT_SIZE; ++f) {
                    std::memcpy(tmp.ft_weights.data() + (static_cast<size_t>(k) * BASE_INPUT_SIZE + f) * HIDDEN_SIZE,
                                old_ft_w.data() + (static_cast<size_t>(k) * BASE_INPUT_SIZE + f) * hid_sz,
                                hid_sz * sizeof(int16_t));
                }
            }
            std::memcpy(tmp.ft_biases, old_ft_b.data(), hid_sz * sizeof(int16_t));
            for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
                const int16_t* src = old_out_w.data() + static_cast<size_t>(b) * 2 * hid_sz;
                std::memcpy(tmp.out_weights[b],               src,          hid_sz * sizeof(int16_t));
                std::memcpy(tmp.out_weights[b] + HIDDEN_SIZE, src + hid_sz, hid_sz * sizeof(int16_t));
            }
        }
        tmp.mirrored = true;
    } else if (std::memcmp(magic, MAGIC_V2, 8) == 0) {
        uint32_t in_sz = 0, hid_sz = 0, buckets = 0;
        in.read(reinterpret_cast<char*>(&in_sz), sizeof(in_sz));
        in.read(reinterpret_cast<char*>(&hid_sz), sizeof(hid_sz));
        in.read(reinterpret_cast<char*>(&buckets), sizeof(buckets));
        if (!in || in_sz != BASE_INPUT_SIZE || hid_sz == 0 || static_cast<int>(hid_sz) > max_hidden || buckets != OUTPUT_BUCKETS) {
            return false;
        }
        std::vector<int16_t> old_ft_w(static_cast<size_t>(in_sz) * hid_sz);
        std::vector<int16_t> old_ft_b(hid_sz);
        std::vector<int16_t> old_out_w(static_cast<size_t>(OUTPUT_BUCKETS) * 2 * hid_sz);
        in.read(reinterpret_cast<char*>(old_ft_w.data()),
                static_cast<std::streamsize>(old_ft_w.size() * sizeof(int16_t)));
        in.read(reinterpret_cast<char*>(old_ft_b.data()),
                static_cast<std::streamsize>(old_ft_b.size() * sizeof(int16_t)));
        in.read(reinterpret_cast<char*>(old_out_w.data()),
                static_cast<std::streamsize>(old_out_w.size() * sizeof(int16_t)));
        in.read(reinterpret_cast<char*>(tmp.out_bias), sizeof(tmp.out_bias));
        if (!in) return false;

        tmp.num_king_buckets = 4;
        tmp.ft_weights.assign(static_cast<size_t>(4) * BASE_INPUT_SIZE * HIDDEN_SIZE, 0);
        for (int kb = 0; kb < 4; ++kb) {
            for (uint32_t f = 0; f < in_sz; ++f) {
                std::memcpy(tmp.ft_weights.data() + (static_cast<size_t>(kb) * BASE_INPUT_SIZE + f) * HIDDEN_SIZE,
                            old_ft_w.data() + static_cast<size_t>(f) * hid_sz,
                            hid_sz * sizeof(int16_t));
            }
        }
        std::memcpy(tmp.ft_biases, old_ft_b.data(), hid_sz * sizeof(int16_t));
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            const int16_t* src = old_out_w.data() + static_cast<size_t>(b) * 2 * hid_sz;
            std::memcpy(tmp.out_weights[b],               src,          hid_sz * sizeof(int16_t));
            std::memcpy(tmp.out_weights[b] + HIDDEN_SIZE, src + hid_sz, hid_sz * sizeof(int16_t));
        }
        tmp.mirrored = false;
    } else if (std::memcmp(magic, MAGIC_V1, 8) == 0) {
        uint32_t in_sz = 0, old_hid = 0;
        in.read(reinterpret_cast<char*>(&in_sz), sizeof(in_sz));
        in.read(reinterpret_cast<char*>(&old_hid), sizeof(old_hid));
        if (!in || in_sz != BASE_INPUT_SIZE || old_hid == 0 || static_cast<int>(old_hid) > max_hidden) {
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

        tmp.num_king_buckets = 4;
        tmp.ft_weights.assign(static_cast<size_t>(4) * BASE_INPUT_SIZE * HIDDEN_SIZE, 0);
        for (int kb = 0; kb < 4; ++kb) {
            for (uint32_t f = 0; f < in_sz; ++f) {
                std::memcpy(tmp.ft_weights.data() + (static_cast<size_t>(kb) * BASE_INPUT_SIZE + f) * HIDDEN_SIZE,
                            old_ft_w.data() + f * old_hid,
                            old_hid * sizeof(int16_t));
            }
        }
        std::memcpy(tmp.ft_biases, old_ft_b.data(), old_hid * sizeof(int16_t));
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            std::memcpy(tmp.out_weights[b],               old_out_w.data(),           old_hid * sizeof(int16_t));
            std::memcpy(tmp.out_weights[b] + HIDDEN_SIZE, old_out_w.data() + old_hid, old_hid * sizeof(int16_t));
            tmp.out_bias[b] = old_out_b;
        }
        tmp.mirrored = false;
    } else {
        return false;
    }

    // Lossless inference compaction for SCReLU nets: pack active hidden neurons into
    // [0, active_hidden) rounded to a multiple of 32 for 4x-unrolled SIMD.
    if (compact && !tmp.pairwise && !tmp.deep_l1) {
        std::vector<int> active;
        active.reserve(HIDDEN_SIZE);
        for (int h = 0; h < HIDDEN_SIZE; ++h) {
            bool live = false;
            for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
                if (tmp.out_weights[b][h] != 0 || tmp.out_weights[b][HIDDEN_SIZE + h] != 0) {
                    live = true;
                    break;
                }
            }
            if (live) active.push_back(h);
        }
        const int ah = std::max(32, static_cast<int>((active.size() + 31) / 32) * 32);
        if (ah < HIDDEN_SIZE) {
            const int kb_count = tmp.num_king_buckets;
            std::vector<int16_t> new_ft_w(static_cast<size_t>(kb_count) * BASE_INPUT_SIZE * ah, 0);
            std::array<int16_t, HIDDEN_SIZE> new_ft_b{};
            int16_t new_out_w[OUTPUT_BUCKETS][2 * HIDDEN_SIZE]{};

            for (size_t idx = 0; idx < active.size(); ++idx) {
                const int old_h = active[idx];
                new_ft_b[idx] = tmp.ft_biases[old_h];
                for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
                    new_out_w[b][idx]               = tmp.out_weights[b][old_h];
                    new_out_w[b][HIDDEN_SIZE + idx] = tmp.out_weights[b][HIDDEN_SIZE + old_h];
                }
            }
            for (int kb = 0; kb < kb_count; ++kb) {
                for (int f = 0; f < BASE_INPUT_SIZE; ++f) {
                    const int16_t* src_row = tmp.ft_weights.data() + (static_cast<size_t>(kb) * BASE_INPUT_SIZE + f) * HIDDEN_SIZE;
                    int16_t* dst_row = new_ft_w.data() + (static_cast<size_t>(kb) * BASE_INPUT_SIZE + f) * ah;
                    for (size_t idx = 0; idx < active.size(); ++idx) {
                        dst_row[idx] = src_row[active[idx]];
                    }
                }
            }

            tmp.ft_weights = std::move(new_ft_w);
            std::memcpy(tmp.ft_biases, new_ft_b.data(), sizeof(tmp.ft_biases));
            std::memcpy(tmp.out_weights, new_out_w, sizeof(tmp.out_weights));
            tmp.active_hidden = ah;
        }
    }

    if (tmp.active_hidden > max_hidden) return false;

    int max_abs_out = 0;
    for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
        for (int i = 0; i < 2 * HIDDEN_SIZE; ++i) {
            int a = std::abs(static_cast<int>(tmp.out_weights[b][i]));
            if (a > max_abs_out) max_abs_out = a;
        }
    }
    tmp.fast_screlu_safe = (max_abs_out <= 127);
    tmp.loaded = true;
    tmp.generation = ++g_net_gen;
    target = std::move(tmp);
    return true;
}

} // namespace

bool load_network(const std::string& path, bool compact) {
    if (!load_network_into(path, compact, HIDDEN_SIZE, g_net)) return false;
    g_path = path;
    return true;
}

bool load_small_network(const std::string& path, bool compact) {
    if (!load_network_into(path, compact, SMALL_HIDDEN_SIZE, g_small_net)) return false;
    g_small_path = path;
    return true;
}

void clear_small_network() {
    g_small_net = Network{};
    g_small_net.ft_weights.clear();
    g_small_net.ft_weights.shrink_to_fit();
    g_small_net.loaded = false;
    g_small_net.generation = ++g_net_gen;
    g_small_path.clear();
}

bool save_network(const std::string& path, const Network& net) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;

    uint32_t kb      = net.num_king_buckets;
    uint32_t base_in = BASE_INPUT_SIZE;
    uint32_t hid_sz  = (net.pairwise || net.deep_l1) ? static_cast<uint32_t>(net.active_hidden) : HIDDEN_SIZE;
    uint32_t buckets = OUTPUT_BUCKETS;
    const size_t ft_elems = static_cast<size_t>(kb) * BASE_INPUT_SIZE * hid_sz;
    if (net.ft_weights.size() < ft_elems) return false;
    if (net.deep_l1) {
        uint32_t l1_sz = static_cast<uint32_t>(net.active_l1);
        out.write(net.has_psqt ? MAGIC_V6 : MAGIC_V5, 8);
        out.write(reinterpret_cast<const char*>(&kb), sizeof(kb));
        out.write(reinterpret_cast<const char*>(&base_in), sizeof(base_in));
        out.write(reinterpret_cast<const char*>(&hid_sz), sizeof(hid_sz));
        out.write(reinterpret_cast<const char*>(&l1_sz), sizeof(l1_sz));
        out.write(reinterpret_cast<const char*>(&buckets), sizeof(buckets));
        out.write(reinterpret_cast<const char*>(net.ft_weights.data()),
                  static_cast<std::streamsize>(ft_elems * sizeof(int16_t)));
        out.write(reinterpret_cast<const char*>(net.ft_biases),
                  static_cast<std::streamsize>(hid_sz * sizeof(int16_t)));
        if (net.has_psqt) {
            const size_t psqt_elems = static_cast<size_t>(kb) * BASE_INPUT_SIZE * OUTPUT_BUCKETS;
            out.write(reinterpret_cast<const char*>(net.psqt_weights),
                      static_cast<std::streamsize>(psqt_elems * sizeof(int16_t)));
        }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            for (uint32_t j = 0; j < l1_sz; ++j) {
                out.write(reinterpret_cast<const char*>(net.l1_weights[b][j]),
                          static_cast<std::streamsize>(hid_sz * sizeof(int8_t)));
            }
        }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            out.write(reinterpret_cast<const char*>(net.l1_biases[b]),
                      static_cast<std::streamsize>(l1_sz * sizeof(int32_t)));
        }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            out.write(reinterpret_cast<const char*>(net.l2_weights[b]),
                      static_cast<std::streamsize>(l1_sz * sizeof(int16_t)));
        }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            out.write(reinterpret_cast<const char*>(net.skip_weights[b]),
                      static_cast<std::streamsize>(hid_sz * sizeof(int16_t)));
        }
        out.write(reinterpret_cast<const char*>(net.out_bias), sizeof(net.out_bias));
        return static_cast<bool>(out);
    }
    out.write(net.pairwise ? MAGIC_V4 : MAGIC_V3, 8);
    out.write(reinterpret_cast<const char*>(&kb), sizeof(kb));
    out.write(reinterpret_cast<const char*>(&base_in), sizeof(base_in));
    out.write(reinterpret_cast<const char*>(&hid_sz), sizeof(hid_sz));
    out.write(reinterpret_cast<const char*>(&buckets), sizeof(buckets));
    out.write(reinterpret_cast<const char*>(net.ft_weights.data()),
              static_cast<std::streamsize>(ft_elems * sizeof(int16_t)));
    out.write(reinterpret_cast<const char*>(net.ft_biases),
              static_cast<std::streamsize>(hid_sz * sizeof(int16_t)));
    if (net.pairwise) {
        const int half_l1 = static_cast<int>(hid_sz) / 2;
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            out.write(reinterpret_cast<const char*>(net.out_weights[b]),
                      static_cast<std::streamsize>(half_l1 * sizeof(int16_t)));
            out.write(reinterpret_cast<const char*>(net.out_weights[b] + HIDDEN_SIZE),
                      static_cast<std::streamsize>(half_l1 * sizeof(int16_t)));
        }
    } else {
        out.write(reinterpret_cast<const char*>(net.out_weights), sizeof(net.out_weights));
    }
    out.write(reinterpret_cast<const char*>(net.out_bias), sizeof(net.out_bias));
    return static_cast<bool>(out);
}

bool is_loaded() { return g_net.loaded; }
bool is_enabled() { return g_enabled && g_net.loaded; }
void set_enabled(bool enabled) { g_enabled = enabled; }
const std::string& loaded_path() { return g_path; }
const Network& global_network() { return g_net; }

bool is_small_loaded() { return g_small_net.loaded; }
const std::string& loaded_small_path() { return g_small_path; }
const Network& global_small_network() { return g_small_net; }

int evaluate_accumulator_raw(const int16_t* white, const int16_t* black,
                             const int32_t* psqt_white, const int32_t* psqt_black,
                             Color stm, int piece_count, const Network& net) {
    const int bucket = output_bucket(piece_count);
    const int ah     = net.active_hidden;
    const int16_t* us     = (stm == WHITE) ? white : black;
    const int16_t* them   = (stm == WHITE) ? black : white;
    const int16_t* w_us   = net.out_weights[bucket];
    const int16_t* w_them = net.out_weights[bucket] + HIDDEN_SIZE;

    if (net.deep_l1) {
        const int half  = ah / 2;
        const int l1_sz = net.active_l1;
        alignas(64) int32_t z1[MAX_L1_SIZE];
        int64_t skip_sum = 0;
        int64_t psqt_scaled = 0;
        if (net.has_psqt && psqt_white && psqt_black) {
            const int32_t psqt_us   = (stm == WHITE) ? psqt_white[bucket] : psqt_black[bucket];
            const int32_t psqt_them = (stm == WHITE) ? psqt_black[bucket] : psqt_white[bucket];
            psqt_scaled = (static_cast<int64_t>(psqt_us - psqt_them) * (Q_ACT * QB)) / (2 * Q_PSQT);
        }

#if defined(AEGIS_USE_NEON)
        const int16x8_t vzero = vdupq_n_s16(0);
        const int16x8_t vqa   = vdupq_n_s16(QA);
        int32x4_t a0  = vdupq_n_s32(0), a1  = vdupq_n_s32(0), a2  = vdupq_n_s32(0), a3  = vdupq_n_s32(0);
        int32x4_t a4  = vdupq_n_s32(0), a5  = vdupq_n_s32(0), a6  = vdupq_n_s32(0), a7  = vdupq_n_s32(0);
        int32x4_t a8  = vdupq_n_s32(0), a9  = vdupq_n_s32(0), a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0);
        int32x4_t a12 = vdupq_n_s32(0), a13 = vdupq_n_s32(0), a14 = vdupq_n_s32(0), a15 = vdupq_n_s32(0);
        int32x4_t s_lo = vdupq_n_s32(0);
        int32x4_t s_hi = vdupq_n_s32(0);
        const auto& ws_tbl = net.l1_weights_t[bucket];
        const int16_t* sw = net.skip_weights[bucket];
        alignas(64) int8_t act_buf[HIDDEN_SIZE];
        const bool store_act = (l1_sz > 16);

        auto fused_pass = [&](const int16_t* __restrict a, int base_offset) {
            for (int i = 0; i < half; i += 16) {
                int16x8_t u0_0 = vminq_s16(vmaxq_s16(vld1q_s16(a + i),            vzero), vqa);
                int16x8_t u1_0 = vminq_s16(vmaxq_s16(vld1q_s16(a + half + i),     vzero), vqa);
                int16x8_t u0_1 = vminq_s16(vmaxq_s16(vld1q_s16(a + i + 8),        vzero), vqa);
                int16x8_t u1_1 = vminq_s16(vmaxq_s16(vld1q_s16(a + half + i + 8), vzero), vqa);
                uint16x8_t p0  = vshrq_n_u16(vmulq_u16(vreinterpretq_u16_s16(u0_0), vreinterpretq_u16_s16(u1_0)), 9);
                uint16x8_t p1  = vshrq_n_u16(vmulq_u16(vreinterpretq_u16_s16(u0_1), vreinterpretq_u16_s16(u1_1)), 9);
                int8x16_t va   = vreinterpretq_s8_u8(vcombine_u8(vmovn_u16(p0), vmovn_u16(p1)));
                const int off  = base_offset + i;
                if (store_act) vst1q_s8(act_buf + off, va);
                const int8_t* ws = ws_tbl[off >> 4];
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
                auto mac_row = [&](int32x4_t acc_v, const int8_t* wp) -> int32x4_t {
                    return vdotq_s32(acc_v, va, vld1q_s8(wp));
                };
#else
                int8x8_t va_lo = vget_low_s8(va);
                int8x8_t va_hi = vget_high_s8(va);
                auto mac_row = [&](int32x4_t acc_v, const int8_t* wp) -> int32x4_t {
                    int8x16_t vw = vld1q_s8(wp);
                    return vpadalq_s16(vpadalq_s16(acc_v, vmull_s8(va_lo, vget_low_s8(vw))),
                                       vmull_s8(va_hi, vget_high_s8(vw)));
                };
#endif
                a0  = mac_row(a0,  ws +   0); a1  = mac_row(a1,  ws +  16);
                a2  = mac_row(a2,  ws +  32); a3  = mac_row(a3,  ws +  48);
                a4  = mac_row(a4,  ws +  64); a5  = mac_row(a5,  ws +  80);
                a6  = mac_row(a6,  ws +  96); a7  = mac_row(a7,  ws + 112);
                a8  = mac_row(a8,  ws + 128); a9  = mac_row(a9,  ws + 144);
                a10 = mac_row(a10, ws + 160); a11 = mac_row(a11, ws + 176);
                a12 = mac_row(a12, ws + 192); a13 = mac_row(a13, ws + 208);
                a14 = mac_row(a14, ws + 224); a15 = mac_row(a15, ws + 240);
                // Reuse p0, p1 (already uint16x8_t in [0, 127]) directly for skip_weights!
                int16x8_t a_lo = vreinterpretq_s16_u16(p0);
                int16x8_t a_hi = vreinterpretq_s16_u16(p1);
                int16x8_t w_lo = vld1q_s16(sw + off);
                int16x8_t w_hi = vld1q_s16(sw + off + 8);
#if defined(__aarch64__)
                s_lo = vmlal_s16(s_lo, vget_low_s16(a_lo), vget_low_s16(w_lo));
                s_hi = vmlal_high_s16(s_hi, a_lo, w_lo);
                s_lo = vmlal_s16(s_lo, vget_low_s16(a_hi), vget_low_s16(w_hi));
                s_hi = vmlal_high_s16(s_hi, a_hi, w_hi);
#else
                s_lo = vmlal_s16(s_lo, vget_low_s16(a_lo),  vget_low_s16(w_lo));
                s_hi = vmlal_s16(s_hi, vget_high_s16(a_lo), vget_high_s16(w_lo));
                s_lo = vmlal_s16(s_lo, vget_low_s16(a_hi),  vget_low_s16(w_hi));
                s_hi = vmlal_s16(s_hi, vget_high_s16(a_hi), vget_high_s16(w_hi));
#endif
            }
        };
        fused_pass(us, 0);
        fused_pass(them, half);

#if defined(__aarch64__)
        {
            (void)z1;
            const int32x4_t vzero32 = vdupq_n_s32(0);
            const int32x4_t vqact32 = vdupq_n_s32(Q_ACT);
            auto clamp_q = [&](int32x4_t z) -> int16x4_t {
                return vmovn_s32(vminq_s32(vmaxq_s32(vshrq_n_s32(z, 6), vzero32), vqact32));
            };
            auto eval_block16 = [&](int32x4_t c0,  int32x4_t c1,  int32x4_t c2,  int32x4_t c3,
                                    int32x4_t c4,  int32x4_t c5,  int32x4_t c6,  int32x4_t c7,
                                    int32x4_t c8,  int32x4_t c9,  int32x4_t c10, int32x4_t c11,
                                    int32x4_t c12, int32x4_t c13, int32x4_t c14, int32x4_t c15,
                                    int j_off) -> int32x4_t {
                int32x4_t z0  = vaddq_s32(vpaddq_s32(vpaddq_s32(c0,  c1),  vpaddq_s32(c2,  c3)),  vld1q_s32(net.l1_biases[bucket] + j_off +  0));
                int32x4_t z1v = vaddq_s32(vpaddq_s32(vpaddq_s32(c4,  c5),  vpaddq_s32(c6,  c7)),  vld1q_s32(net.l1_biases[bucket] + j_off +  4));
                int32x4_t z2  = vaddq_s32(vpaddq_s32(vpaddq_s32(c8,  c9),  vpaddq_s32(c10, c11)), vld1q_s32(net.l1_biases[bucket] + j_off +  8));
                int32x4_t z3  = vaddq_s32(vpaddq_s32(vpaddq_s32(c12, c13), vpaddq_s32(c14, c15)), vld1q_s32(net.l1_biases[bucket] + j_off + 12));
                int16x8_t h01  = vcombine_s16(clamp_q(z0), clamp_q(z1v));
                int16x8_t h23  = vcombine_s16(clamp_q(z2), clamp_q(z3));
                int16x8_t sq01 = vmulq_s16(h01, h01);
                int16x8_t sq23 = vmulq_s16(h23, h23);
                int16x8_t w01  = vld1q_s16(net.l2_weights[bucket] + j_off + 0);
                int16x8_t w23  = vld1q_s16(net.l2_weights[bucket] + j_off + 8);
                int32x4_t acc  = vmull_s16(vget_low_s16(sq01), vget_low_s16(w01));
                acc = vmlal_high_s16(acc, sq01, w01);
                acc = vmlal_s16(acc, vget_low_s16(sq23), vget_low_s16(w23));
                acc = vmlal_high_s16(acc, sq23, w23);
                return acc;
            };
            int32x4_t l2_acc = eval_block16(a0, a1, a2, a3, a4, a5, a6, a7,
                                            a8, a9, a10, a11, a12, a13, a14, a15, 0);
            if (store_act) {
                a0  = vdupq_n_s32(0); a1  = vdupq_n_s32(0); a2  = vdupq_n_s32(0); a3  = vdupq_n_s32(0);
                a4  = vdupq_n_s32(0); a5  = vdupq_n_s32(0); a6  = vdupq_n_s32(0); a7  = vdupq_n_s32(0);
                a8  = vdupq_n_s32(0); a9  = vdupq_n_s32(0); a10 = vdupq_n_s32(0); a11 = vdupq_n_s32(0);
                a12 = vdupq_n_s32(0); a13 = vdupq_n_s32(0); a14 = vdupq_n_s32(0); a15 = vdupq_n_s32(0);
                for (int off = 0; off < ah; off += 16) {
                    int8x16_t va = vld1q_s8(act_buf + off);
                    const int8_t* ws = ws_tbl[off >> 4] + 256;
#if defined(__ARM_FEATURE_DOTPROD)
                    auto mac_row = [&](int32x4_t acc_v, const int8_t* wp) -> int32x4_t {
                        return vdotq_s32(acc_v, va, vld1q_s8(wp));
                    };
#else
                    int8x8_t va_lo = vget_low_s8(va);
                    int8x8_t va_hi = vget_high_s8(va);
                    auto mac_row = [&](int32x4_t acc_v, const int8_t* wp) -> int32x4_t {
                        int8x16_t vw = vld1q_s8(wp);
                        return vpadalq_s16(vpadalq_s16(acc_v, vmull_s8(va_lo, vget_low_s8(vw))),
                                           vmull_s8(va_hi, vget_high_s8(vw)));
                    };
#endif
                    a0  = mac_row(a0,  ws +   0); a1  = mac_row(a1,  ws +  16);
                    a2  = mac_row(a2,  ws +  32); a3  = mac_row(a3,  ws +  48);
                    a4  = mac_row(a4,  ws +  64); a5  = mac_row(a5,  ws +  80);
                    a6  = mac_row(a6,  ws +  96); a7  = mac_row(a7,  ws + 112);
                    a8  = mac_row(a8,  ws + 128); a9  = mac_row(a9,  ws + 144);
                    a10 = mac_row(a10, ws + 160); a11 = mac_row(a11, ws + 176);
                    a12 = mac_row(a12, ws + 192); a13 = mac_row(a13, ws + 208);
                    a14 = mac_row(a14, ws + 224); a15 = mac_row(a15, ws + 240);
                }
                l2_acc = vaddq_s32(l2_acc, eval_block16(a0, a1, a2, a3, a4, a5, a6, a7,
                                                        a8, a9, a10, a11, a12, a13, a14, a15, 16));
            }
            int64_t l2_sum = static_cast<int64_t>(vaddvq_s32(l2_acc));
            skip_sum = static_cast<int64_t>(vaddvq_s32(vaddq_s32(s_lo, s_hi)));
            int64_t total = (l2_sum / Q_ACT) + skip_sum + net.out_bias[bucket] + psqt_scaled;
            int64_t out = total * SCALE / (Q_ACT * QB);
            return static_cast<int>(std::clamp<int64_t>(out, -SCORE_MATE_IN_MAX + 1, SCORE_MATE_IN_MAX - 1));
        }
#else
        auto hsum = [](int32x4_t v) {
            return vgetq_lane_s32(v, 0) + vgetq_lane_s32(v, 1) + vgetq_lane_s32(v, 2) + vgetq_lane_s32(v, 3);
        };
        int32x4_t accs[16] = {a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15};
        for (int j = 0; j < 16; ++j) z1[j] = net.l1_biases[bucket][j] + hsum(accs[j]);
        if (store_act) {
            for (int j = 16; j < l1_sz; ++j) {
                int32_t acc_s = net.l1_biases[bucket][j];
                for (int i = 0; i < ah; ++i) {
                    acc_s += static_cast<int32_t>(act_buf[i]) * static_cast<int32_t>(net.l1_weights[bucket][j][i]);
                }
                z1[j] = acc_s;
            }
        }
        int32x4_t s_tot = vaddq_s32(s_lo, s_hi);
        skip_sum = static_cast<int64_t>(vgetq_lane_s32(s_tot, 0))
                 + static_cast<int64_t>(vgetq_lane_s32(s_tot, 1))
                 + static_cast<int64_t>(vgetq_lane_s32(s_tot, 2))
                 + static_cast<int64_t>(vgetq_lane_s32(s_tot, 3));
#endif
#elif defined(AEGIS_USE_AVX2)
        alignas(64) static constexpr uint16_t NNZ4_OFF[16][4] = {
            {0, 0, 0, 0}, {0, 0, 0, 0}, {1, 0, 0, 0}, {0, 1, 0, 0},
            {2, 0, 0, 0}, {0, 2, 0, 0}, {1, 2, 0, 0}, {0, 1, 2, 0},
            {3, 0, 0, 0}, {0, 3, 0, 0}, {1, 3, 0, 0}, {0, 1, 3, 0},
            {2, 3, 0, 0}, {0, 2, 3, 0}, {1, 2, 3, 0}, {0, 1, 2, 3},
        };
        static constexpr uint8_t NNZ4_CNT[16] = {
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
        };

        alignas(64) int8_t act[HIDDEN_SIZE];
        alignas(64) uint16_t nnz[HIDDEN_SIZE / 4 + 8];
        int nnz_count = 0;
        const __m256i vzero = _mm256_setzero_si256();
        const __m256i vqa   = _mm256_set1_epi16(QA);
        const __m256i vones = _mm256_set1_epi16(1);
        __m256i sacc = _mm256_setzero_si256();
        const int16_t* sw = net.skip_weights[bucket];
        auto pack_pairwise = [&](const int16_t* a, int base_offset) {
            for (int i = 0; i < half; i += 32) {
                __m256i u0_0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)), vzero), vqa);
                __m256i u1_0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + half + i)), vzero), vqa);
                __m256i u0_1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 16)), vzero), vqa);
                __m256i u1_1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + half + i + 16)), vzero), vqa);
                __m256i p0   = _mm256_srli_epi16(_mm256_mullo_epi16(u0_0, u1_0), 9);
                __m256i p1   = _mm256_srli_epi16(_mm256_mullo_epi16(u0_1, u1_1), 9);
                const int off = base_offset + i;
                sacc = _mm256_add_epi32(sacc, _mm256_madd_epi16(p0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sw + off))));
                sacc = _mm256_add_epi32(sacc, _mm256_madd_epi16(p1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sw + off + 16))));
                __m256i pk   = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
                _mm256_store_si256(reinterpret_cast<__m256i*>(act + off), pk);

                const unsigned mask = static_cast<unsigned>(
                    _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(pk, vzero))));
                const unsigned m_lo = mask & 0xFu;
                const unsigned m_hi = mask >> 4;
                const int c_base = off >> 2;
                _mm_storel_epi64(reinterpret_cast<__m128i*>(nnz + nnz_count),
                                 _mm_add_epi16(_mm_set1_epi16(static_cast<short>(c_base)),
                                               _mm_loadl_epi64(reinterpret_cast<const __m128i*>(NNZ4_OFF[m_lo]))));
                nnz_count += NNZ4_CNT[m_lo];
                _mm_storel_epi64(reinterpret_cast<__m128i*>(nnz + nnz_count),
                                 _mm_add_epi16(_mm_set1_epi16(static_cast<short>(c_base + 4)),
                                               _mm_loadl_epi64(reinterpret_cast<const __m128i*>(NNZ4_OFF[m_hi]))));
                nnz_count += NNZ4_CNT[m_hi];
            }
        };
        pack_pairwise(us, 0);
        pack_pairwise(them, half);

        const auto& w4_tbl = net.l1_weights_4[bucket];
        const int32_t* act32 = reinterpret_cast<const int32_t*>(act);
        __m256i acc0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(net.l1_biases[bucket] + 0));
        __m256i acc1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(net.l1_biases[bucket] + 8));
        if (l1_sz == 16) {
            for (int k = 0; k < nnz_count; ++k) {
                const uint16_t idx = nnz[k];
                const __m256i va = _mm256_set1_epi32(act32[idx]);
                const int8_t* w  = w4_tbl[idx];
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w +  0))), vones));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32))), vones));
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(z1 + 0), acc0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(z1 + 8), acc1);
        } else {
            __m256i acc2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(net.l1_biases[bucket] + 16));
            __m256i acc3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(net.l1_biases[bucket] + 24));
            for (int k = 0; k < nnz_count; ++k) {
                const uint16_t idx = nnz[k];
                const __m256i va = _mm256_set1_epi32(act32[idx]);
                const int8_t* w  = w4_tbl[idx];
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w +  0))), vones));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32))), vones));
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64))), vones));
                acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96))), vones));
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(z1 +  0), acc0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(z1 +  8), acc1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(z1 + 16), acc2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(z1 + 24), acc3);
        }
        auto hsum256_s = [](__m256i v) {
            __m128i lo = _mm256_castsi256_si128(v);
            __m128i hi = _mm256_extracti128_si256(v, 1);
            __m128i s  = _mm_add_epi32(lo, hi);
            s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
            s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
            return _mm_cvtsi128_si32(s);
        };
        skip_sum = static_cast<int64_t>(hsum256_s(sacc));
#elif defined(AEGIS_USE_WASM_SIMD)
        std::memcpy(z1, net.l1_biases[bucket], static_cast<size_t>(l1_sz) * sizeof(int32_t));
        const v128_t vzero = wasm_i16x8_splat(0);
        const v128_t vqa   = wasm_i16x8_splat(QA);
        v128_t sacc = wasm_i32x4_splat(0);
        const auto& ws_tbl = net.l1_weights_t[bucket];
        const int16_t* sw  = net.skip_weights[bucket];
        v128_t accs[MAX_L1_SIZE];
        for (int j = 0; j < l1_sz; ++j) accs[j] = wasm_i32x4_splat(0);
        auto wasm_pass = [&](const int16_t* a, int base_offset) {
            for (int i = 0; i < half; i += 16) {
                v128_t u0_0 = wasm_i16x8_min(wasm_i16x8_max(wasm_v128_load(a + i),            vzero), vqa);
                v128_t u1_0 = wasm_i16x8_min(wasm_i16x8_max(wasm_v128_load(a + half + i),     vzero), vqa);
                v128_t u0_1 = wasm_i16x8_min(wasm_i16x8_max(wasm_v128_load(a + i + 8),        vzero), vqa);
                v128_t u1_1 = wasm_i16x8_min(wasm_i16x8_max(wasm_v128_load(a + half + i + 8), vzero), vqa);
                v128_t p0   = wasm_u16x8_shr(wasm_i16x8_mul(u0_0, u1_0), 9);
                v128_t p1   = wasm_u16x8_shr(wasm_i16x8_mul(u0_1, u1_1), 9);
                const int off = base_offset + i;
                sacc = wasm_i32x4_add(sacc, wasm_i32x4_dot_i16x8(p0, wasm_v128_load(sw + off)));
                sacc = wasm_i32x4_add(sacc, wasm_i32x4_dot_i16x8(p1, wasm_v128_load(sw + off + 8)));
                const int8_t* ws = ws_tbl[off >> 4];
                for (int j = 0; j < l1_sz; ++j) {
                    v128_t w8  = wasm_v128_load(ws + j * 16);
                    v128_t wlo = wasm_i16x8_extend_low_i8x16(w8);
                    v128_t whi = wasm_i16x8_extend_high_i8x16(w8);
                    accs[j] = wasm_i32x4_add(accs[j], wasm_i32x4_dot_i16x8(p0, wlo));
                    accs[j] = wasm_i32x4_add(accs[j], wasm_i32x4_dot_i16x8(p1, whi));
                }
            }
        };
        wasm_pass(us, 0);
        wasm_pass(them, half);
        auto hsum128 = [](v128_t v) {
            return wasm_i32x4_extract_lane(v, 0) + wasm_i32x4_extract_lane(v, 1)
                 + wasm_i32x4_extract_lane(v, 2) + wasm_i32x4_extract_lane(v, 3);
        };
        for (int j = 0; j < l1_sz; ++j) z1[j] += hsum128(accs[j]);
        skip_sum = static_cast<int64_t>(hsum128(sacc));
#else
        std::memcpy(z1, net.l1_biases[bucket], static_cast<size_t>(l1_sz) * sizeof(int32_t));
        const int16_t* sw = net.skip_weights[bucket];
        auto scalar_pass = [&](const int16_t* a, int base_offset) {
            for (int i = 0; i < half; ++i) {
                int32_t u0 = std::clamp<int32_t>(a[i], 0, QA);
                int32_t u1 = std::clamp<int32_t>(a[half + i], 0, QA);
                int32_t v  = (u0 * u1) >> 9;
                if (v == 0) continue;
                const int idx = base_offset + i;
                skip_sum += static_cast<int64_t>(v) * sw[idx];
                for (int j = 0; j < l1_sz; ++j) {
                    z1[j] += v * static_cast<int32_t>(net.l1_weights[bucket][j][idx]);
                }
            }
        };
        scalar_pass(us, 0);
        scalar_pass(them, half);
#endif
        int64_t l2_sum = 0;
        for (int j = 0; j < l1_sz; ++j) {
            int32_t h1 = std::clamp<int32_t>(z1[j] >> 6, 0, Q_ACT);
            l2_sum += static_cast<int64_t>(h1 * h1) * net.l2_weights[bucket][j];
        }
        int64_t total = (l2_sum / Q_ACT) + skip_sum + net.out_bias[bucket] + psqt_scaled;
        int64_t out = total * SCALE / (Q_ACT * QB);
        return static_cast<int>(std::clamp<int64_t>(out, -SCORE_MATE_IN_MAX + 1, SCORE_MATE_IN_MAX - 1));
    }

    if (net.pairwise) {
        const int HALF_L1 = ah / 2;
        int64_t sum = 0;
#if defined(AEGIS_USE_NEON)
        const int16x8_t vzero = vdupq_n_s16(0);
        const int16x8_t vqa   = vdupq_n_s16(QA);
        int32x4_t acc32_a = vdupq_n_s32(0);
        int32x4_t acc32_b = vdupq_n_s32(0);
        int32x4_t acc32_c = vdupq_n_s32(0);
        int32x4_t acc32_d = vdupq_n_s32(0);
        if (net.fast_screlu_safe) {
            auto pair_exact = [&](const int16_t* __restrict a, const int16_t* __restrict w) {
                for (int i = 0; i < HALF_L1; i += 32) {
                    int16x8_t u0_0 = vminq_s16(vmaxq_s16(vld1q_s16(a + i),           vzero), vqa);
                    int16x8_t u1_0 = vminq_s16(vmaxq_s16(vld1q_s16(a + HALF_L1 + i), vzero), vqa);
                    int16x8_t u0_1 = vminq_s16(vmaxq_s16(vld1q_s16(a + i + 8),           vzero), vqa);
                    int16x8_t u1_1 = vminq_s16(vmaxq_s16(vld1q_s16(a + HALF_L1 + i + 8), vzero), vqa);
                    int16x8_t u0_2 = vminq_s16(vmaxq_s16(vld1q_s16(a + i + 16),           vzero), vqa);
                    int16x8_t u1_2 = vminq_s16(vmaxq_s16(vld1q_s16(a + HALF_L1 + i + 16), vzero), vqa);
                    int16x8_t u0_3 = vminq_s16(vmaxq_s16(vld1q_s16(a + i + 24),           vzero), vqa);
                    int16x8_t u1_3 = vminq_s16(vmaxq_s16(vld1q_s16(a + HALF_L1 + i + 24), vzero), vqa);

                    int16x8_t p0 = vmulq_s16(u0_0, vld1q_s16(w + i));
                    int16x8_t p1 = vmulq_s16(u0_1, vld1q_s16(w + i + 8));
                    int16x8_t p2 = vmulq_s16(u0_2, vld1q_s16(w + i + 16));
                    int16x8_t p3 = vmulq_s16(u0_3, vld1q_s16(w + i + 24));
#if defined(__aarch64__)
                    acc32_a = vmlal_s16(acc32_a, vget_low_s16(p0), vget_low_s16(u1_0));
                    acc32_b = vmlal_high_s16(acc32_b, p0, u1_0);
                    acc32_c = vmlal_s16(acc32_c, vget_low_s16(p1), vget_low_s16(u1_1));
                    acc32_d = vmlal_high_s16(acc32_d, p1, u1_1);
                    acc32_a = vmlal_s16(acc32_a, vget_low_s16(p2), vget_low_s16(u1_2));
                    acc32_b = vmlal_high_s16(acc32_b, p2, u1_2);
                    acc32_c = vmlal_s16(acc32_c, vget_low_s16(p3), vget_low_s16(u1_3));
                    acc32_d = vmlal_high_s16(acc32_d, p3, u1_3);
#else
                    acc32_a = vmlal_s16(acc32_a, vget_low_s16(p0),  vget_low_s16(u1_0));
                    acc32_b = vmlal_s16(acc32_b, vget_high_s16(p0), vget_high_s16(u1_0));
                    acc32_c = vmlal_s16(acc32_c, vget_low_s16(p1),  vget_low_s16(u1_1));
                    acc32_d = vmlal_s16(acc32_d, vget_high_s16(p1), vget_high_s16(u1_1));
                    acc32_a = vmlal_s16(acc32_a, vget_low_s16(p2),  vget_low_s16(u1_2));
                    acc32_b = vmlal_s16(acc32_b, vget_high_s16(p2), vget_high_s16(u1_2));
                    acc32_c = vmlal_s16(acc32_c, vget_low_s16(p3),  vget_low_s16(u1_3));
                    acc32_d = vmlal_s16(acc32_d, vget_high_s16(p3), vget_high_s16(u1_3));
#endif
                }
            };
            pair_exact(us, w_us);
            pair_exact(them, w_them);
            int32x4_t total = vaddq_s32(vaddq_s32(acc32_a, acc32_b), vaddq_s32(acc32_c, acc32_d));
            sum = static_cast<int64_t>(vgetq_lane_s32(total, 0))
                + static_cast<int64_t>(vgetq_lane_s32(total, 1))
                + static_cast<int64_t>(vgetq_lane_s32(total, 2))
                + static_cast<int64_t>(vgetq_lane_s32(total, 3));
        } else {
            for (int i = 0; i < HALF_L1; ++i) {
                int32_t u0 = std::clamp<int32_t>(us[i], 0, QA);
                int32_t u1 = std::clamp<int32_t>(us[HALF_L1 + i], 0, QA);
                int32_t t0 = std::clamp<int32_t>(them[i], 0, QA);
                int32_t t1 = std::clamp<int32_t>(them[HALF_L1 + i], 0, QA);
                sum += static_cast<int64_t>(u0 * u1) * w_us[i];
                sum += static_cast<int64_t>(t0 * t1) * w_them[i];
            }
        }
#elif defined(AEGIS_USE_AVX2)
        if (net.fast_screlu_safe) {
            const __m256i vzero = _mm256_setzero_si256();
            const __m256i vqa   = _mm256_set1_epi16(QA);
            __m256i acc32_0 = _mm256_setzero_si256();
            __m256i acc32_1 = _mm256_setzero_si256();
            auto pair_avx2 = [&](const int16_t* __restrict a, const int16_t* __restrict w) {
                for (int i = 0; i < HALF_L1; i += 32) {
                    __m256i u0_0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)), vzero), vqa);
                    __m256i u1_0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + HALF_L1 + i)), vzero), vqa);
                    __m256i u0_1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 16)), vzero), vqa);
                    __m256i u1_1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + HALF_L1 + i + 16)), vzero), vqa);
                    __m256i vw0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
                    __m256i vw1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i + 16));
                    acc32_0 = _mm256_add_epi32(acc32_0, _mm256_madd_epi16(_mm256_mullo_epi16(u0_0, vw0), u1_0));
                    acc32_1 = _mm256_add_epi32(acc32_1, _mm256_madd_epi16(_mm256_mullo_epi16(u0_1, vw1), u1_1));
                }
            };
            pair_avx2(us, w_us);
            pair_avx2(them, w_them);
            __m256i acc32 = _mm256_add_epi32(acc32_0, acc32_1);
            alignas(32) int32_t lanes[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc32);
            sum = static_cast<int64_t>(lanes[0]) + lanes[1] + lanes[2] + lanes[3]
                + lanes[4] + lanes[5] + lanes[6] + lanes[7];
        } else {
            for (int i = 0; i < HALF_L1; ++i) {
                int32_t u0 = std::clamp<int32_t>(us[i], 0, QA);
                int32_t u1 = std::clamp<int32_t>(us[HALF_L1 + i], 0, QA);
                int32_t t0 = std::clamp<int32_t>(them[i], 0, QA);
                int32_t t1 = std::clamp<int32_t>(them[HALF_L1 + i], 0, QA);
                sum += static_cast<int64_t>(u0 * u1) * w_us[i];
                sum += static_cast<int64_t>(t0 * t1) * w_them[i];
            }
        }
#else
        for (int i = 0; i < HALF_L1; ++i) {
            int32_t u0 = std::clamp<int32_t>(us[i], 0, QA);
            int32_t u1 = std::clamp<int32_t>(us[HALF_L1 + i], 0, QA);
            int32_t t0 = std::clamp<int32_t>(them[i], 0, QA);
            int32_t t1 = std::clamp<int32_t>(them[HALF_L1 + i], 0, QA);
            sum += static_cast<int64_t>(u0 * u1) * w_us[i];
            sum += static_cast<int64_t>(t0 * t1) * w_them[i];
        }
#endif
        int64_t out = (sum / QA + net.out_bias[bucket]) * SCALE / (QA * QB);
        return static_cast<int>(std::clamp<int64_t>(out, -SCORE_MATE_IN_MAX + 1, SCORE_MATE_IN_MAX - 1));
    }

    int64_t sum = 0;
#if defined(AEGIS_USE_NEON)
    const int16x8_t vzero = vdupq_n_s16(0);
    const int16x8_t vqa   = vdupq_n_s16(QA);
    int32x4_t acc32_a = vdupq_n_s32(0);
    int32x4_t acc32_b = vdupq_n_s32(0);
    int32x4_t acc32_c = vdupq_n_s32(0);
    int32x4_t acc32_d = vdupq_n_s32(0);

    if (net.fast_screlu_safe) {
        // Exact int16 -> int32 NEON path: |v * w| <= 255 * 127 = 32385 < 32767 (zero overflow, zero shift)
        auto screlu_exact = [&](const int16_t* a, const int16_t* w) {
            for (int i = 0; i < ah; i += 32) {
                int16x8_t v0  = vminq_s16(vmaxq_s16(vld1q_s16(a + i),      vzero), vqa);
                int16x8_t v1  = vminq_s16(vmaxq_s16(vld1q_s16(a + i + 8),  vzero), vqa);
                int16x8_t v2  = vminq_s16(vmaxq_s16(vld1q_s16(a + i + 16), vzero), vqa);
                int16x8_t v3  = vminq_s16(vmaxq_s16(vld1q_s16(a + i + 24), vzero), vqa);

                int16x8_t p0  = vmulq_s16(v0, vld1q_s16(w + i));
                int16x8_t p1  = vmulq_s16(v1, vld1q_s16(w + i + 8));
                int16x8_t p2  = vmulq_s16(v2, vld1q_s16(w + i + 16));
                int16x8_t p3  = vmulq_s16(v3, vld1q_s16(w + i + 24));

#if defined(__aarch64__)
                acc32_a = vmlal_s16(acc32_a, vget_low_s16(p0), vget_low_s16(v0));
                acc32_b = vmlal_high_s16(acc32_b, p0, v0);
                acc32_c = vmlal_s16(acc32_c, vget_low_s16(p1), vget_low_s16(v1));
                acc32_d = vmlal_high_s16(acc32_d, p1, v1);
                acc32_a = vmlal_s16(acc32_a, vget_low_s16(p2), vget_low_s16(v2));
                acc32_b = vmlal_high_s16(acc32_b, p2, v2);
                acc32_c = vmlal_s16(acc32_c, vget_low_s16(p3), vget_low_s16(v3));
                acc32_d = vmlal_high_s16(acc32_d, p3, v3);
#else
                acc32_a = vmlal_s16(acc32_a, vget_low_s16(p0),  vget_low_s16(v0));
                acc32_b = vmlal_s16(acc32_b, vget_high_s16(p0), vget_high_s16(v0));
                acc32_c = vmlal_s16(acc32_c, vget_low_s16(p1),  vget_low_s16(v1));
                acc32_d = vmlal_s16(acc32_d, vget_high_s16(p1), vget_high_s16(v1));
                acc32_a = vmlal_s16(acc32_a, vget_low_s16(p2),  vget_low_s16(v2));
                acc32_b = vmlal_s16(acc32_b, vget_high_s16(p2), vget_high_s16(v2));
                acc32_c = vmlal_s16(acc32_c, vget_low_s16(p3),  vget_low_s16(v3));
                acc32_d = vmlal_s16(acc32_d, vget_high_s16(p3), vget_high_s16(v3));
#endif
            }
        };
        screlu_exact(us, w_us);
        screlu_exact(them, w_them);
        int32x4_t total = vaddq_s32(vaddq_s32(acc32_a, acc32_b), vaddq_s32(acc32_c, acc32_d));
        sum = static_cast<int64_t>(vgetq_lane_s32(total, 0))
            + static_cast<int64_t>(vgetq_lane_s32(total, 1))
            + static_cast<int64_t>(vgetq_lane_s32(total, 2))
            + static_cast<int64_t>(vgetq_lane_s32(total, 3));
    } else {
        auto screlu_accum = [&](const int16_t* a, const int16_t* w) {
            for (int i = 0; i < ah; i += 32) {
                int16x8_t v0  = vminq_s16(vmaxq_s16(vld1q_s16(a + i),      vzero), vqa);
                int16x8_t v1  = vminq_s16(vmaxq_s16(vld1q_s16(a + i + 8),  vzero), vqa);
                int16x8_t v2  = vminq_s16(vmaxq_s16(vld1q_s16(a + i + 16), vzero), vqa);
                int16x8_t v3  = vminq_s16(vmaxq_s16(vld1q_s16(a + i + 24), vzero), vqa);

                uint16x8_t u0 = vreinterpretq_u16_s16(v0);
                uint16x8_t u1 = vreinterpretq_u16_s16(v1);
                uint16x8_t u2 = vreinterpretq_u16_s16(v2);
                uint16x8_t u3 = vreinterpretq_u16_s16(v3);

                int16x8_t s0  = vreinterpretq_s16_u16(vrshrq_n_u16(vmulq_u16(u0, u0), 3));
                int16x8_t s1  = vreinterpretq_s16_u16(vrshrq_n_u16(vmulq_u16(u1, u1), 3));
                int16x8_t s2  = vreinterpretq_s16_u16(vrshrq_n_u16(vmulq_u16(u2, u2), 3));
                int16x8_t s3  = vreinterpretq_s16_u16(vrshrq_n_u16(vmulq_u16(u3, u3), 3));

                int16x8_t vw0 = vld1q_s16(w + i);
                int16x8_t vw1 = vld1q_s16(w + i + 8);
                int16x8_t vw2 = vld1q_s16(w + i + 16);
                int16x8_t vw3 = vld1q_s16(w + i + 24);

                acc32_a = vmlal_s16(acc32_a, vget_low_s16(s0),  vget_low_s16(vw0));
                acc32_b = vmlal_s16(acc32_b, vget_high_s16(s0), vget_high_s16(vw0));
                acc32_c = vmlal_s16(acc32_c, vget_low_s16(s1),  vget_low_s16(vw1));
                acc32_d = vmlal_s16(acc32_d, vget_high_s16(s1), vget_high_s16(vw1));
                acc32_a = vmlal_s16(acc32_a, vget_low_s16(s2),  vget_low_s16(vw2));
                acc32_b = vmlal_s16(acc32_b, vget_high_s16(s2), vget_high_s16(vw2));
                acc32_c = vmlal_s16(acc32_c, vget_low_s16(s3),  vget_low_s16(vw3));
                acc32_d = vmlal_s16(acc32_d, vget_high_s16(s3), vget_high_s16(vw3));
            }
        };
        screlu_accum(us, w_us);
        screlu_accum(them, w_them);
        int32x4_t total = vaddq_s32(vaddq_s32(acc32_a, acc32_b), vaddq_s32(acc32_c, acc32_d));
        int64_t sum32 = static_cast<int64_t>(vgetq_lane_s32(total, 0))
                      + static_cast<int64_t>(vgetq_lane_s32(total, 1))
                      + static_cast<int64_t>(vgetq_lane_s32(total, 2))
                      + static_cast<int64_t>(vgetq_lane_s32(total, 3));
        sum = sum32 * 8;
    }
#elif defined(AEGIS_USE_AVX2)
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vqa   = _mm256_set1_epi16(QA);
    __m256i acc64 = _mm256_setzero_si256();

    auto screlu_accum = [&](const int16_t* a, const int16_t* w) {
        for (int i = 0; i < ah; i += 16) {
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
    for (int i = 0; i < ah; ++i) {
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
    const size_t acc_bytes = static_cast<size_t>(net.active_hidden) * sizeof(int16_t);
    std::memcpy(acc.white, net.ft_biases, acc_bytes);
    std::memcpy(acc.black, net.ft_biases, acc_bytes);
    if (net.has_psqt) {
        std::memset(acc.psqt_white, 0, sizeof(acc.psqt_white));
        std::memset(acc.psqt_black, 0, sizeof(acc.psqt_black));
    }

    const int w_ks = king_state(WHITE, board.king_sq(WHITE), net.mirrored, net.num_king_buckets);
    const int b_ks = king_state(BLACK, board.king_sq(BLACK), net.mirrored, net.num_king_buckets);
    const int w_kb = w_ks >> 1, w_m = (w_ks & 1) ? 7 : 0;
    const int b_kb = b_ks >> 1, b_m = (b_ks & 1) ? 7 : 0;
    acc.white_ks = static_cast<uint8_t>(w_ks);
    acc.black_ks = static_cast<uint8_t>(b_ks);

    Bitboard occ = board.all_occ();
    const int piece_count = popcount(occ);
    while (occ) {
        int sq = pop_lsb(occ);
        add_feature(acc, w_kb, w_m, b_kb, b_m, board.piece_on(sq), sq, net);
    }
    return evaluate_accumulator(acc, board.side(), piece_count, net);
}

int evaluate_direct(const Board& board) {
    return evaluate_direct(board, g_net);
}

int evaluate_direct_small(const Board& board) {
    return evaluate_direct(board, g_small_net);
}

template <int MaxHidden>
void AccumulatorStackT<MaxHidden>::ensure_finny_net(const Network& net) const {
    if (finny_net_ != &net || finny_gen_ != net.generation) {
        for (int c = 0; c < 2; ++c) {
            for (int ks = 0; ks < KING_BUCKETS * 2; ++ks) {
                finny_[c][ks].valid = false;
            }
        }
        finny_net_ = &net;
        finny_gen_ = net.generation;
    }
}

template <int MaxHidden>
void AccumulatorStackT<MaxHidden>::refresh_perspective(Color persp, int ks, const Board& board,
                                                       int16_t* dst, int32_t* psqt_dst, const Network& net) const {
    ensure_finny_net(net);
    FinnyEntry& fe = finny_[persp][ks];
    const int kb = ks >> 1;
    const int m  = (ks & 1) ? 7 : 0;
    const int ah = net.active_hidden;
    const size_t acc_bytes = static_cast<size_t>(ah) * sizeof(int16_t);
    const int16_t* ft = net.ft_weights.data();

    const int16_t* sub_ptrs[32];
    const int16_t* add_ptrs[32];
    int sub_f[32];
    int add_f[32];
    int n_sub = 0;
    int n_add = 0;

    if (!fe.valid) {
        std::memcpy(fe.acc, net.ft_biases, acc_bytes);
        if (net.has_psqt) std::memset(fe.psqt, 0, sizeof(fe.psqt));
        for (int p_idx = 0; p_idx < 12; ++p_idx) {
            const Piece p = static_cast<Piece>(p_idx);
            Bitboard bb = board.piece_bb(p);
            fe.pieces[p_idx] = bb;
            while (bb) {
                int sq = pop_lsb(bb);
                int f = feature_index(persp, kb, m, p, sq);
                add_f[n_add] = f;
                add_ptrs[n_add++] = ft + static_cast<size_t>(f) * ah;
            }
        }
        fe.valid = true;
    } else {
        for (int p_idx = 0; p_idx < 12; ++p_idx) {
            const Piece p = static_cast<Piece>(p_idx);
            const Bitboard cur  = board.piece_bb(p);
            const Bitboard prev = fe.pieces[p_idx];
            if (cur == prev) continue;
            Bitboard removed = prev & ~cur;
            Bitboard added   = cur & ~prev;
            while (removed) {
                int sq = pop_lsb(removed);
                int f = feature_index(persp, kb, m, p, sq);
                sub_f[n_sub] = f;
                sub_ptrs[n_sub++] = ft + static_cast<size_t>(f) * ah;
            }
            while (added) {
                int sq = pop_lsb(added);
                int f = feature_index(persp, kb, m, p, sq);
                add_f[n_add] = f;
                add_ptrs[n_add++] = ft + static_cast<size_t>(f) * ah;
            }
            fe.pieces[p_idx] = cur;
        }
    }
    if (n_sub == 0 && n_add == 0) {
        std::memcpy(dst, fe.acc, acc_bytes);
        if (net.has_psqt) std::memcpy(psqt_dst, fe.psqt, sizeof(fe.psqt));
    } else {
        apply_delta_fused(fe.acc, dst, sub_ptrs, n_sub, add_ptrs, n_add, ah);
        if (net.has_psqt) {
            for (int s = 0; s < n_sub; ++s) psqt_sub(fe.psqt, net.psqt_weights[sub_f[s]]);
            for (int a = 0; a < n_add; ++a) psqt_add(fe.psqt, net.psqt_weights[add_f[a]]);
            std::memcpy(psqt_dst, fe.psqt, sizeof(fe.psqt));
        }
    }
}

template <int MaxHidden>
void AccumulatorStackT<MaxHidden>::refresh(const Board& board, int ply, const Network& net) {
    acc_idx_[ply] = ply;
    AccType& acc = stack_[ply];
    const int w_ks = king_state(WHITE, board.king_sq(WHITE), net.mirrored, net.num_king_buckets);
    const int b_ks = king_state(BLACK, board.king_sq(BLACK), net.mirrored, net.num_king_buckets);
    acc.white_ks = static_cast<uint8_t>(w_ks);
    acc.black_ks = static_cast<uint8_t>(b_ks);
    refresh_perspective(WHITE, w_ks, board, acc.white, acc.psqt_white, net);
    refresh_perspective(BLACK, b_ks, board, acc.black, acc.psqt_black, net);
    dirty_[ply].dirty = false;
    dirty_[ply].white_ks = acc.white_ks;
    dirty_[ply].black_ks = acc.black_ks;
}

template <int MaxHidden>
void AccumulatorStackT<MaxHidden>::push_null(int ply) {
    DirtyMove& dm = dirty_[ply + 1];
    dm.is_null = true;
    dm.has_sub2 = false;
    dm.has_add2 = false;
    dm.refresh_w = false;
    dm.refresh_b = false;
    if (!dirty_[ply].dirty) {
        acc_idx_[ply + 1] = acc_idx_[ply];
        dm.dirty = false;
        dm.white_ks = stack_[acc_idx_[ply]].white_ks;
        dm.black_ks = stack_[acc_idx_[ply]].black_ks;
    } else {
        acc_idx_[ply + 1] = ply + 1;
        dm.dirty = true;
        dm.white_ks = dirty_[ply].white_ks;
        dm.black_ks = dirty_[ply].black_ks;
    }
}

template <int MaxHidden>
void AccumulatorStackT<MaxHidden>::push_move(Color us, Piece moving, Piece captured, Move m, int ply, const Network& net) {
    acc_idx_[ply + 1] = ply + 1;
    DirtyMove& dm = dirty_[ply + 1];
    dm.dirty = true;
    dm.is_null = false;
    dm.has_sub2 = false;
    dm.has_add2 = false;
    dm.refresh_w = false;
    dm.refresh_b = false;

    const int from = m.from();
    const int to   = m.to();
    const uint16_t flag = m.flag();

    uint8_t w_ks = dirty_[ply].white_ks;
    uint8_t b_ks = dirty_[ply].black_ks;
    if (type_of(moving) == KING) {
        const uint8_t new_ks = static_cast<uint8_t>(king_state(us, to, net.mirrored, net.num_king_buckets));
        if (us == WHITE) {
            if (new_ks != w_ks) dm.refresh_w = true;
            w_ks = new_ks;
        } else {
            if (new_ks != b_ks) dm.refresh_b = true;
            b_ks = new_ks;
        }
    }
    dm.white_ks = w_ks;
    dm.black_ks = b_ks;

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
        dm.sub2_p  = captured;
        dm.sub2_sq = static_cast<int8_t>(to);
    }
}

template <int MaxHidden>
void AccumulatorStackT<MaxHidden>::push_move(const Board& before_board, Move m, int ply, const Network& net) {
    const Color us = before_board.side();
    const Piece moving = before_board.piece_on(m.from());
    const Piece captured = (m.is_capture() && !m.is_ep()) ? before_board.piece_on(m.to()) : NO_PIECE;
    push_move(us, moving, captured, m, ply, net);
}

template <int MaxHidden>
void AccumulatorStackT<MaxHidden>::materialize(int ply, const Board& board, const Network& net) const {
    if (!dirty_[ply].dirty) return;
    int clean = ply - 1;
    while (clean > 0 && dirty_[clean].dirty) --clean;

    bool any_refresh_w = false;
    bool any_refresh_b = false;
    for (int j = clean + 1; j <= ply; ++j) {
        if (dirty_[j].refresh_w) any_refresh_w = true;
        if (dirty_[j].refresh_b) any_refresh_b = true;
    }

    const int ah = net.active_hidden;
    const size_t acc_bytes = static_cast<size_t>(ah) * sizeof(int16_t);
    const int16_t* ft = net.ft_weights.data();

    if (!any_refresh_w && !any_refresh_b) {
        for (int j = clean + 1; j <= ply; ++j) {
            const DirtyMove& dm = dirty_[j];
            if (dm.is_null) {
                acc_idx_[j] = acc_idx_[j - 1];
                dirty_[j].dirty = false;
                continue;
            }
            const AccType& src = stack_[acc_idx_[j - 1]];
            AccType& dst = stack_[j];
            acc_idx_[j] = j;
            const int w_kb = dm.white_ks >> 1, w_m = (dm.white_ks & 1) ? 7 : 0;
            const int b_kb = dm.black_ks >> 1, b_m = (dm.black_ks & 1) ? 7 : 0;
            dst.white_ks = dm.white_ks;
            dst.black_ks = dm.black_ks;
            if (dm.has_sub2 && !dm.has_add2) {
                capture_feature(src, dst, w_kb, w_m, b_kb, b_m,
                                dm.sub1_p, dm.sub1_sq, dm.sub2_p, dm.sub2_sq, dm.add1_p, dm.add1_sq, net);
            } else if (dm.has_sub2 && dm.has_add2) {
                const int ws1 = feature_index(WHITE, w_kb, w_m, dm.sub1_p, dm.sub1_sq);
                const int ws2 = feature_index(WHITE, w_kb, w_m, dm.sub2_p, dm.sub2_sq);
                const int wa1 = feature_index(WHITE, w_kb, w_m, dm.add1_p, dm.add1_sq);
                const int wa2 = feature_index(WHITE, w_kb, w_m, dm.add2_p, dm.add2_sq);
                const int bs1 = feature_index(BLACK, b_kb, b_m, dm.sub1_p, dm.sub1_sq);
                const int bs2 = feature_index(BLACK, b_kb, b_m, dm.sub2_p, dm.sub2_sq);
                const int ba1 = feature_index(BLACK, b_kb, b_m, dm.add1_p, dm.add1_sq);
                const int ba2 = feature_index(BLACK, b_kb, b_m, dm.add2_p, dm.add2_sq);
                castle_side(src.white, dst.white,
                            ft + static_cast<size_t>(ws1) * ah,
                            ft + static_cast<size_t>(ws2) * ah,
                            ft + static_cast<size_t>(wa1) * ah,
                            ft + static_cast<size_t>(wa2) * ah, ah);
                castle_side(src.black, dst.black,
                            ft + static_cast<size_t>(bs1) * ah,
                            ft + static_cast<size_t>(bs2) * ah,
                            ft + static_cast<size_t>(ba1) * ah,
                            ft + static_cast<size_t>(ba2) * ah, ah);
                if (net.has_psqt) {
                    psqt_castle(src.psqt_white, dst.psqt_white,
                                net.psqt_weights[ws1], net.psqt_weights[ws2],
                                net.psqt_weights[wa1], net.psqt_weights[wa2]);
                    psqt_castle(src.psqt_black, dst.psqt_black,
                                net.psqt_weights[bs1], net.psqt_weights[bs2],
                                net.psqt_weights[ba1], net.psqt_weights[ba2]);
                }
            } else {
                move_feature(src, dst, w_kb, w_m, b_kb, b_m,
                             dm.sub1_p, dm.sub1_sq, dm.add1_p, dm.add1_sq, net);
            }
            dirty_[j].dirty = false;
        }
        return;
    }

    // At least one perspective crossed a king bucket/mirror boundary: use Finny-table delta refresh
    // on the crossing perspective(s) and incremental updates on the non-crossing perspective.
    const int cur_w_ks = king_state(WHITE, board.king_sq(WHITE), net.mirrored, net.num_king_buckets);
    const int cur_b_ks = king_state(BLACK, board.king_sq(BLACK), net.mirrored, net.num_king_buckets);
    const int cur_w_kb = cur_w_ks >> 1, cur_w_m = (cur_w_ks & 1) ? 7 : 0;
    const int cur_b_kb = cur_b_ks >> 1, cur_b_m = (cur_b_ks & 1) ? 7 : 0;
    acc_idx_[ply] = ply;
    AccType& target = stack_[ply];
    target.white_ks = static_cast<uint8_t>(cur_w_ks);
    target.black_ks = static_cast<uint8_t>(cur_b_ks);

    if (any_refresh_w) {
        refresh_perspective(WHITE, cur_w_ks, board, target.white, target.psqt_white, net);
    } else {
        for (int j = clean + 1; j <= ply; ++j) {
            const DirtyMove& dm = dirty_[j];
            const int src_i = (j == clean + 1) ? acc_idx_[clean] : (j - 1);
            const int16_t* sw = stack_[src_i].white;
            int16_t* dw = stack_[j].white;
            const int32_t* sp = stack_[src_i].psqt_white;
            int32_t* dp = stack_[j].psqt_white;
            if (dm.is_null) {
                std::memcpy(dw, sw, acc_bytes);
                if (net.has_psqt) std::memcpy(dp, sp, sizeof(stack_[j].psqt_white));
            } else if (dm.has_sub2 && !dm.has_add2) {
                const int ws1 = feature_index(WHITE, cur_w_kb, cur_w_m, dm.sub1_p, dm.sub1_sq);
                const int ws2 = feature_index(WHITE, cur_w_kb, cur_w_m, dm.sub2_p, dm.sub2_sq);
                const int wad = feature_index(WHITE, cur_w_kb, cur_w_m, dm.add1_p, dm.add1_sq);
                capture_side(sw, dw,
                             ft + static_cast<size_t>(ws1) * ah,
                             ft + static_cast<size_t>(ws2) * ah,
                             ft + static_cast<size_t>(wad) * ah, ah);
                if (net.has_psqt) psqt_capture(sp, dp, net.psqt_weights[ws1], net.psqt_weights[ws2], net.psqt_weights[wad]);
            } else {
                const int ws1 = feature_index(WHITE, cur_w_kb, cur_w_m, dm.sub1_p, dm.sub1_sq);
                const int wa1 = feature_index(WHITE, cur_w_kb, cur_w_m, dm.add1_p, dm.add1_sq);
                move_side(sw, dw,
                          ft + static_cast<size_t>(ws1) * ah,
                          ft + static_cast<size_t>(wa1) * ah, ah);
                if (net.has_psqt) psqt_move(sp, dp, net.psqt_weights[ws1], net.psqt_weights[wa1]);
                if (dm.has_sub2) {
                    const int ws2 = feature_index(WHITE, cur_w_kb, cur_w_m, dm.sub2_p, dm.sub2_sq);
                    sub_side(dw, ft + static_cast<size_t>(ws2) * ah, ah);
                    if (net.has_psqt) psqt_sub(dp, net.psqt_weights[ws2]);
                }
                if (dm.has_add2) {
                    const int wa2 = feature_index(WHITE, cur_w_kb, cur_w_m, dm.add2_p, dm.add2_sq);
                    add_side(dw, ft + static_cast<size_t>(wa2) * ah, ah);
                    if (net.has_psqt) psqt_add(dp, net.psqt_weights[wa2]);
                }
            }
        }
    }

    if (any_refresh_b) {
        refresh_perspective(BLACK, cur_b_ks, board, target.black, target.psqt_black, net);
    } else {
        for (int j = clean + 1; j <= ply; ++j) {
            const DirtyMove& dm = dirty_[j];
            const int src_i = (j == clean + 1) ? acc_idx_[clean] : (j - 1);
            const int16_t* sb = stack_[src_i].black;
            int16_t* db = stack_[j].black;
            const int32_t* sp = stack_[src_i].psqt_black;
            int32_t* dp = stack_[j].psqt_black;
            if (dm.is_null) {
                std::memcpy(db, sb, acc_bytes);
                if (net.has_psqt) std::memcpy(dp, sp, sizeof(stack_[j].psqt_black));
            } else if (dm.has_sub2 && !dm.has_add2) {
                const int bs1 = feature_index(BLACK, cur_b_kb, cur_b_m, dm.sub1_p, dm.sub1_sq);
                const int bs2 = feature_index(BLACK, cur_b_kb, cur_b_m, dm.sub2_p, dm.sub2_sq);
                const int bad = feature_index(BLACK, cur_b_kb, cur_b_m, dm.add1_p, dm.add1_sq);
                capture_side(sb, db,
                             ft + static_cast<size_t>(bs1) * ah,
                             ft + static_cast<size_t>(bs2) * ah,
                             ft + static_cast<size_t>(bad) * ah, ah);
                if (net.has_psqt) psqt_capture(sp, dp, net.psqt_weights[bs1], net.psqt_weights[bs2], net.psqt_weights[bad]);
            } else {
                const int bs1 = feature_index(BLACK, cur_b_kb, cur_b_m, dm.sub1_p, dm.sub1_sq);
                const int ba1 = feature_index(BLACK, cur_b_kb, cur_b_m, dm.add1_p, dm.add1_sq);
                move_side(sb, db,
                          ft + static_cast<size_t>(bs1) * ah,
                          ft + static_cast<size_t>(ba1) * ah, ah);
                if (net.has_psqt) psqt_move(sp, dp, net.psqt_weights[bs1], net.psqt_weights[ba1]);
                if (dm.has_sub2) {
                    const int bs2 = feature_index(BLACK, cur_b_kb, cur_b_m, dm.sub2_p, dm.sub2_sq);
                    sub_side(db, ft + static_cast<size_t>(bs2) * ah, ah);
                    if (net.has_psqt) psqt_sub(dp, net.psqt_weights[bs2]);
                }
                if (dm.has_add2) {
                    const int ba2 = feature_index(BLACK, cur_b_kb, cur_b_m, dm.add2_p, dm.add2_sq);
                    add_side(db, ft + static_cast<size_t>(ba2) * ah, ah);
                    if (net.has_psqt) psqt_add(dp, net.psqt_weights[ba2]);
                }
            }
        }
    }

    dirty_[ply].dirty = false;
}

template class AccumulatorStackT<HIDDEN_SIZE>;
template class AccumulatorStackT<SMALL_HIDDEN_SIZE>;

} // namespace nnue
} // namespace chess
