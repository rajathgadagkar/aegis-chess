#include "tb.hpp"
#include "bitboard.hpp"
#include "movegen.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace chess {
namespace tb {

namespace {

// ============================================================================
// Part 1: Built-in Exact Retrograde KPK Bitbase + 3/4-Piece Theoretical Draws
// ============================================================================

constexpr int KPK_SIZE = 2 * 64 * 64 * 24;

enum EntryState : uint8_t {
    ST_UNKNOWN = 0,
    ST_INVALID = 1,
    ST_DRAW    = 2,
    ST_WIN     = 3
};

std::array<uint8_t, KPK_SIZE> g_kpk{};
bool g_initialized = false;

inline int kpk_index(int stm, int wk, int bk, int psq) {
    int pfile = file_of(psq);
    int prank = rank_of(psq) - 1;
    int pidx  = prank * 4 + pfile;
    return (((stm * 64 + wk) * 64 + bk) * 24) + pidx;
}

inline bool kings_adjacent(int sq1, int sq2) {
    return std::abs(file_of(sq1) - file_of(sq2)) <= 1 &&
           std::abs(rank_of(sq1) - rank_of(sq2)) <= 1;
}

inline bool pawn_attacks_sq(int psq, int target) {
    return (rank_of(target) == rank_of(psq) + 1) &&
           (std::abs(file_of(target) - file_of(psq)) == 1);
}

void build_kpk_bitbase() {
    g_kpk.fill(ST_UNKNOWN);

    for (int stm = 0; stm < 2; ++stm) {
        for (int wk = 0; wk < 64; ++wk) {
            for (int bk = 0; bk < 64; ++bk) {
                for (int prank = 1; prank <= 6; ++prank) {
                    for (int pfile = 0; pfile < 4; ++pfile) {
                        int psq = make_square(pfile, prank);
                        int idx = kpk_index(stm, wk, bk, psq);

                        if (wk == bk || wk == psq || bk == psq || kings_adjacent(wk, bk)) {
                            g_kpk[idx] = ST_INVALID;
                            continue;
                        }
                        if (stm == WHITE && pawn_attacks_sq(psq, bk)) {
                            g_kpk[idx] = ST_INVALID;
                            continue;
                        }

                        if (stm == WHITE) {
                            if (prank == 6) {
                                int promo = psq + 8;
                                if (promo != wk && promo != bk &&
                                    (!kings_adjacent(bk, promo) || kings_adjacent(wk, promo))) {
                                    g_kpk[idx] = ST_WIN;
                                }
                            }
                        } else {
                            Bitboard bmoves = attacks::KING_ATTACKS[bk];
                            bool has_legal = false;
                            bool can_capture_pawn = false;
                            while (bmoves) {
                                int to = pop_lsb(bmoves);
                                if (kings_adjacent(wk, to) || pawn_attacks_sq(psq, to)) continue;
                                has_legal = true;
                                if (to == psq) can_capture_pawn = true;
                            }
                            if (!has_legal || can_capture_pawn) {
                                g_kpk[idx] = ST_DRAW;
                            }
                        }
                    }
                }
            }
        }
    }

    bool changed = true;
    while (changed) {
        changed = false;
        for (int stm = 0; stm < 2; ++stm) {
            for (int wk = 0; wk < 64; ++wk) {
                for (int bk = 0; bk < 64; ++bk) {
                    for (int prank = 1; prank <= 6; ++prank) {
                        for (int pfile = 0; pfile < 4; ++pfile) {
                            int psq = make_square(pfile, prank);
                            int idx = kpk_index(stm, wk, bk, psq);
                            if (g_kpk[idx] != ST_UNKNOWN) continue;

                            if (stm == WHITE) {
                                bool any_win = false;
                                bool all_draw = true;

                                Bitboard wmoves = attacks::KING_ATTACKS[wk];
                                while (wmoves) {
                                    int to = pop_lsb(wmoves);
                                    if (to == psq || kings_adjacent(to, bk)) continue;
                                    uint8_t child = g_kpk[kpk_index(BLACK, to, bk, psq)];
                                    if (child == ST_WIN) { any_win = true; break; }
                                    if (child != ST_DRAW) all_draw = false;
                                }

                                if (!any_win && prank < 6) {
                                    int p1 = psq + 8;
                                    if (p1 != wk && p1 != bk) {
                                        uint8_t child = g_kpk[kpk_index(BLACK, wk, bk, p1)];
                                        if (child == ST_WIN) any_win = true;
                                        else if (child != ST_DRAW) all_draw = false;

                                        if (!any_win && prank == 1) {
                                            int p2 = psq + 16;
                                            if (p2 != wk && p2 != bk) {
                                                uint8_t child2 = g_kpk[kpk_index(BLACK, wk, bk, p2)];
                                                if (child2 == ST_WIN) any_win = true;
                                                else if (child2 != ST_DRAW) all_draw = false;
                                            }
                                        }
                                    }
                                }

                                if (any_win) {
                                    g_kpk[idx] = ST_WIN;
                                    changed = true;
                                } else if (all_draw) {
                                    g_kpk[idx] = ST_DRAW;
                                    changed = true;
                                }
                            } else {
                                bool any_draw = false;
                                bool all_win = true;

                                Bitboard bmoves = attacks::KING_ATTACKS[bk];
                                while (bmoves) {
                                    int to = pop_lsb(bmoves);
                                    if (kings_adjacent(wk, to) || pawn_attacks_sq(psq, to)) continue;
                                    if (to == psq) { any_draw = true; break; }
                                    uint8_t child = g_kpk[kpk_index(WHITE, wk, to, psq)];
                                    if (child == ST_DRAW) { any_draw = true; break; }
                                    if (child != ST_WIN) all_win = false;
                                }

                                if (any_draw) {
                                    g_kpk[idx] = ST_DRAW;
                                    changed = true;
                                } else if (all_win) {
                                    g_kpk[idx] = ST_WIN;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for (uint8_t& st : g_kpk) {
        if (st == ST_UNKNOWN) st = ST_DRAW;
    }
}

// ============================================================================
// Part 2: Zero-Dependency C++17 Syzygy 3/4/5-Piece WDL/DTZ Disk Prober
// ============================================================================

constexpr uint8_t WDL_MAGIC[4] = {0x71, 0xe8, 0x23, 0x5d};
constexpr uint8_t DTZ_MAGIC[4] = {0xd7, 0x66, 0x0c, 0x5d};

inline uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t read_u64_be(const uint8_t* p) {
    return (static_cast<uint64_t>(p[0]) << 56) |
           (static_cast<uint64_t>(p[1]) << 48) |
           (static_cast<uint64_t>(p[2]) << 40) |
           (static_cast<uint64_t>(p[3]) << 32) |
           (static_cast<uint64_t>(p[4]) << 24) |
           (static_cast<uint64_t>(p[5]) << 16) |
           (static_cast<uint64_t>(p[6]) << 8) |
           static_cast<uint64_t>(p[7]);
}

// Combinatorial tables for Syzygy indexing (up to 5 pieces)
int g_binomial[6][64];
int g_kk_idx[10][64];

constexpr int8_t TRIANGLE[64] = {
    6, 0, 1, 2, 2, 1, 0, 6,
    0, 7, 3, 4, 4, 3, 7, 0,
    1, 3, 8, 5, 5, 8, 3, 1,
    2, 4, 5, 9, 9, 5, 4, 2,
    2, 4, 5, 9, 9, 5, 4, 2,
    1, 3, 8, 5, 5, 8, 3, 1,
    0, 7, 3, 4, 4, 3, 7, 0,
    6, 0, 1, 2, 2, 1, 0, 6
};

constexpr int8_t FLIP_DIAG[64] = {
     0,  8, 16, 24, 32, 40, 48, 56,
     1,  9, 17, 25, 33, 41, 49, 57,
     2, 10, 18, 26, 34, 42, 50, 58,
     3, 11, 19, 27, 35, 43, 51, 59,
     4, 12, 20, 28, 36, 44, 52, 60,
     5, 13, 21, 29, 37, 45, 53, 61,
     6, 14, 22, 30, 38, 46, 54, 62,
     7, 15, 23, 31, 39, 47, 55, 63
};

constexpr int8_t OFFDIAG[64] = {
    0,-1,-1,-1,-1,-1,-1,-1,
    1, 0,-1,-1,-1,-1,-1,-1,
    1, 1, 0,-1,-1,-1,-1,-1,
    1, 1, 1, 0,-1,-1,-1,-1,
    1, 1, 1, 1, 0,-1,-1,-1,
    1, 1, 1, 1, 1, 0,-1,-1,
    1, 1, 1, 1, 1, 1, 0,-1,
    1, 1, 1, 1, 1, 1, 1, 0
};

constexpr int8_t PAWN_TWIST[2][64] = {
    {
        0, 0, 0, 0, 0, 0, 0, 0,
       47,35,23,11,10,22,34,46,
       45,33,21, 9, 8,20,32,44,
       43,31,19, 7, 6,18,30,42,
       41,29,17, 5, 4,16,28,40,
       39,27,15, 3, 2,14,26,38,
       37,25,13, 1, 0,12,24,36,
        0, 0, 0, 0, 0, 0, 0, 0
    },
    {
        0, 0, 0, 0, 0, 0, 0, 0,
       47,45,43,41,40,42,44,46,
       39,37,35,33,32,34,36,38,
       31,29,27,25,24,26,28,30,
       23,21,19,17,16,18,20,22,
       15,13,11, 9, 8,10,12,14,
        7, 5, 3, 1, 0, 2, 4, 6,
        0, 0, 0, 0, 0, 0, 0, 0
    }
};

void init_syzygy_tables() {
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 64; ++j) {
            if (i == 0) g_binomial[i][j] = 1;
            else if (j < i) g_binomial[i][j] = 0;
            else {
                uint64_t f = 1, l = 1;
                for (int k = 0; k < i; ++k) {
                    f *= static_cast<uint64_t>(j - k);
                    l *= static_cast<uint64_t>(k + 1);
                }
                g_binomial[i][j] = static_cast<int>(f / l);
            }
        }
    }

    int kk_sq[10] = {1, 2, 3, 10, 11, 19, 0, 9, 18, 27};
    for (int i = 0; i < 10; ++i) {
        int s1 = kk_sq[i];
        int idx = 0;
        for (int s2 = 0; s2 < 64; ++s2) {
            if (s2 == s1 || kings_adjacent(s1, s2)) {
                g_kk_idx[i][s2] = -1;
            } else if (i >= 6 && OFFDIAG[s2] < 0) {
                g_kk_idx[i][s2] = -1;
            } else {
                g_kk_idx[i][s2] = idx++;
            }
        }
    }
}

struct PairsData {
    int block_size = 0;
    int idx_bits = 0;
    int min_len = 0;
    int max_len = 0;
    bool is_const = false;
    uint8_t const_val = 0;

    std::vector<uint64_t> base;
    std::vector<uint16_t> offset;
    std::vector<uint16_t> sym_len;
    std::vector<uint16_t> sym_left;
    std::vector<uint16_t> sym_right;

    const uint8_t* index_table = nullptr;
    const uint8_t* size_table = nullptr;
    const uint8_t* data = nullptr;
    size_t data_size = 0;
};

struct EncInfo {
    PairsData pairs;
    uint8_t pieces[5]{};
    uint8_t norm[5]{};
    uint64_t factor[5]{};
};

struct SyzygyTable {
    std::string name;
    int num_pieces = 0;
    bool symmetric = false;
    bool has_pawns = false;
    int pawn_count[2]{}; // [0] = leading side pawns, [1] = other side pawns

    // WDL (.rtbw)
    std::string wdl_path;
    std::vector<uint8_t> wdl_buf;
    bool wdl_loaded = false;
    bool wdl_valid = false;
    bool wdl_split = false;
    // For pawnless: [0]=white, [1]=black. For pawnful: [file 0..3][side 0..1]
    EncInfo wdl_enc[4][2];

    // DTZ (.rtbz)
    std::string dtz_path;
    std::vector<uint8_t> dtz_buf;
    bool dtz_loaded = false;
    bool dtz_valid = false;
    uint8_t dtz_flags[4]{};
    EncInfo dtz_enc[4];
    uint8_t dtz_map[4][4][256]{};
    uint16_t dtz_map_idx[4][4]{};
    bool dtz_has_map[4]{};
};

// Syzygy piece encoding: 1..6 = W_P..W_K, 9..14 = B_P..B_K
inline Piece from_syzygy_piece(uint8_t sp) {
    Color c = (sp & 8) ? BLACK : WHITE;
    PieceType pt = static_cast<PieceType>((sp & 7) - 1);
    return make_piece(c, pt);
}

void set_norm_piece(const uint8_t* pcs, uint8_t* norm, int n) {
    std::memset(norm, 0, 5);
    norm[0] = 2; // Two kings
    for (int i = 2; i < n; ) {
        int j = i;
        while (j < n && pcs[j] == pcs[i]) ++j;
        norm[i] = static_cast<uint8_t>(j - i);
        i = j;
    }
}

void set_norm_pawn(const uint8_t* pcs, uint8_t* norm, int n, int p0, int p1) {
    std::memset(norm, 0, 5);
    norm[0] = static_cast<uint8_t>(p0);
    if (p1 > 0) norm[p0] = static_cast<uint8_t>(p1);
    for (int i = p0 + p1; i < n; ) {
        int j = i;
        while (j < n && pcs[j] == pcs[i]) ++j;
        norm[i] = static_cast<uint8_t>(j - i);
        i = j;
    }
}

uint64_t calc_factors_piece(uint64_t* factor, int n, int order, const uint8_t* norm) {
    static constexpr uint64_t PIVFAC[2] = {31332, 28056};
    (void)PIVFAC;
    uint64_t f = 1;
    int n_rem = 64 - norm[0];
    int i = norm[0];
    if (order == 0) {
        factor[0] = 1;
        f = 462;
    }
    int k = 0;
    while (i < n || k == order) {
        if (k == order && order > 0) {
            factor[0] = f;
            f *= 462;
        }
        if (i < n) {
            factor[i] = f;
            f *= static_cast<uint64_t>(g_binomial[norm[i]][n_rem]);
            n_rem -= norm[i];
            i += norm[i];
        }
        ++k;
    }
    return f;
}

uint64_t calc_factors_pawn(uint64_t* factor, int n, int order, int order2,
                           const uint8_t* norm, int file, int p0, int p1) {
    (void)file;
    uint64_t f = 1;
    int i = norm[0];
    if (order2 < 0x0f) i += norm[i];
    int n_rem = 64 - i;

    for (int k = 0; i < n || k == order || k == order2; ++k) {
        if (k == order) {
            factor[0] = f;
            f *= (p0 == 1) ? 6ULL : static_cast<uint64_t>(6 * g_binomial[p0 - 1][47]);
        } else if (k == order2) {
            factor[p0] = f;
            f *= static_cast<uint64_t>(g_binomial[p1][48 - p0]);
        } else if (i < n) {
            factor[i] = f;
            f *= static_cast<uint64_t>(g_binomial[norm[i]][n_rem]);
            n_rem -= norm[i];
            i += norm[i];
        }
    }
    return f;
}

uint64_t encode_piece(const int* pos, const EncInfo& ei, int n) {
    int p[5];
    for (int i = 0; i < n; ++i) p[i] = pos[i];

    if (p[0] & 0x04) {
        for (int i = 0; i < n; ++i) p[i] ^= 0x07;
    }
    if (p[0] & 0x20) {
        for (int i = 0; i < n; ++i) p[i] ^= 0x38;
    }
    for (int i = 0; i < n; ++i) {
        if (OFFDIAG[p[i]]) {
            if (OFFDIAG[p[i]] > 0 && i < 2) {
                for (int j = 0; j < n; ++j) p[j] = FLIP_DIAG[p[j]];
            }
            break;
        }
    }

    int kk = g_kk_idx[TRIANGLE[p[0]]][p[1]];
    if (kk < 0) return 0;
    uint64_t idx = static_cast<uint64_t>(kk) * ei.factor[0];

    for (int i = 2; i < n; ) {
        int k = ei.norm[i];
        int sub[5];
        for (int j = 0; j < k; ++j) {
            int sq = p[i + j];
            int adj = sq;
            for (int m = 0; m < i; ++m) {
                if (p[m] < sq) --adj;
            }
            sub[j] = adj;
        }
        std::sort(sub, sub + k);
        uint64_t comb = 0;
        for (int j = 0; j < k; ++j) {
            comb += static_cast<uint64_t>(g_binomial[j + 1][sub[j]]);
        }
        idx += comb * ei.factor[i];
        i += k;
    }
    return idx;
}

uint64_t encode_pawn(const int* pos, const EncInfo& ei, int n, int p0, int p1) {
    int p[5];
    for (int i = 0; i < n; ++i) p[i] = pos[i];

    if (p[0] & 0x04) {
        for (int i = 0; i < n; ++i) p[i] ^= 0x07;
    }

    int r0 = rank_of(p[0]) - 1; // 0..5
    uint64_t idx = static_cast<uint64_t>(r0) * ei.factor[0];

    if (p0 > 1) {
        int sub[4];
        for (int j = 1; j < p0; ++j) {
            int t = PAWN_TWIST[0][p[j]];
            if (PAWN_TWIST[0][p[0]] < t) --t;
            sub[j - 1] = t;
        }
        std::sort(sub, sub + (p0 - 1));
        uint64_t comb = 0;
        for (int j = 0; j < p0 - 1; ++j) {
            comb += static_cast<uint64_t>(g_binomial[j + 1][sub[j]]);
        }
        idx += comb * 6ULL * (ei.factor[0] / 6ULL);
    }

    int start = p0;
    if (p1 > 0) {
        int sub[4];
        for (int j = 0; j < p1; ++j) {
            int t = p[p0 + j] - 8;
            for (int m = 0; m < p0; ++m) {
                if (p[m] < p[p0 + j]) --t;
            }
            sub[j] = t;
        }
        std::sort(sub, sub + p1);
        uint64_t comb = 0;
        for (int j = 0; j < p1; ++j) {
            comb += static_cast<uint64_t>(g_binomial[j + 1][sub[j]]);
        }
        idx += comb * ei.factor[p0];
        start += p1;
    }

    for (int i = start; i < n; ) {
        int k = ei.norm[i];
        int sub[5];
        for (int j = 0; j < k; ++j) {
            int sq = p[i + j];
            int adj = sq;
            for (int m = 0; m < i; ++m) {
                if (p[m] < sq) --adj;
            }
            sub[j] = adj;
        }
        std::sort(sub, sub + k);
        uint64_t comb = 0;
        for (int j = 0; j < k; ++j) {
            comb += static_cast<uint64_t>(g_binomial[j + 1][sub[j]]);
        }
        idx += comb * ei.factor[i];
        i += k;
    }
    return idx;
}

bool parse_pairs(const uint8_t* base_ptr, size_t total_size, size_t& off,
                 uint64_t tb_size, PairsData& pd, bool is_wdl) {
    if (off + 2 > total_size) return false;
    uint8_t flags = base_ptr[off];
    if (flags & 0x80) {
        pd.is_const = true;
        pd.const_val = is_wdl ? base_ptr[off + 1] : 0;
        off += 2;
        return true;
    }

    if (off + 12 > total_size) return false;
    pd.is_const = false;
    pd.block_size = 1 << base_ptr[off + 1];
    pd.idx_bits = base_ptr[off + 2];
    int real_num_blocks = static_cast<int>(read_u32_le(base_ptr + off + 4));
    int num_blocks = real_num_blocks + base_ptr[off + 3];
    int max_len = base_ptr[off + 8];
    int min_len = base_ptr[off + 9];
    int h = max_len - min_len + 1;
    if (min_len < 1 || max_len > 32 || h < 1 || h > 32) return false;
    off += 10;

    if (off + static_cast<size_t>(2 * h) > total_size) return false;
    pd.min_len = min_len;
    pd.max_len = max_len;
    pd.offset.resize(static_cast<size_t>(h));
    for (int i = 0; i < h; ++i) {
        pd.offset[static_cast<size_t>(i)] = read_u16_le(base_ptr + off + static_cast<size_t>(2 * i));
    }
    off += static_cast<size_t>(2 * h);

    if (off + 2 > total_size) return false;
    int num_syms = read_u16_le(base_ptr + off);
    off += 2;
    if (num_syms <= 0 || num_syms > 4096) return false;
    if (off + static_cast<size_t>(3 * num_syms) > total_size) return false;

    pd.sym_left.assign(static_cast<size_t>(num_syms), 0);
    pd.sym_right.assign(static_cast<size_t>(num_syms), 0);
    pd.sym_len.assign(static_cast<size_t>(num_syms), 0);

    for (int s = 0; s < num_syms; ++s) {
        const uint8_t* p = base_ptr + off + static_cast<size_t>(3 * s);
        uint16_t s1 = static_cast<uint16_t>(p[0] | ((p[1] & 0x0f) << 8));
        uint16_t s2 = static_cast<uint16_t>((p[1] >> 4) | (p[2] << 4));
        pd.sym_left[static_cast<size_t>(s)] = s1;
        pd.sym_right[static_cast<size_t>(s)] = s2;
    }
    off += static_cast<size_t>(3 * num_syms);
    if (off & 1) ++off;

    // Compute expanded symbol lengths with cycle guard
    std::vector<uint8_t> state(static_cast<size_t>(num_syms), 0);
    auto calc_len = [&](auto&& self, int s) -> uint16_t {
        if (s < 0 || s >= num_syms) return 1;
        if (state[static_cast<size_t>(s)] == 2) return pd.sym_len[static_cast<size_t>(s)];
        if (state[static_cast<size_t>(s)] == 1) return 1;
        state[static_cast<size_t>(s)] = 1;
        uint16_t s2 = pd.sym_right[static_cast<size_t>(s)];
        uint16_t len = 1;
        if (s2 != 0x0fff) {
            len = static_cast<uint16_t>(self(self, pd.sym_left[static_cast<size_t>(s)]) +
                                        self(self, s2));
        }
        pd.sym_len[static_cast<size_t>(s)] = len;
        state[static_cast<size_t>(s)] = 2;
        return len;
    };
    for (int s = 0; s < num_syms; ++s) calc_len(calc_len, s);

    // Build canonical Huffman base table
    pd.base.assign(static_cast<size_t>(h), 0);
    for (int i = h - 2; i >= 0; --i) {
        pd.base[static_cast<size_t>(i)] =
            (pd.base[static_cast<size_t>(i + 1)] +
             pd.offset[static_cast<size_t>(i)] -
             pd.offset[static_cast<size_t>(i + 1)]) / 2;
    }
    for (int i = 0; i < h; ++i) {
        pd.base[static_cast<size_t>(i)] <<= (64 - (min_len + i));
    }

    size_t num_indices = static_cast<size_t>((tb_size + (1ULL << pd.idx_bits) - 1) >> pd.idx_bits);
    size_t idx_bytes = num_indices * 6;
    size_t sz_bytes = static_cast<size_t>(num_blocks) * 2;
    if (off + idx_bytes + sz_bytes > total_size) return false;

    pd.index_table = base_ptr + off;
    off += idx_bytes;
    pd.size_table = base_ptr + off;
    off += sz_bytes;

    // Align to 64-byte boundary for compressed data blocks
    off = (off + 63) & ~size_t{63};
    size_t data_bytes = static_cast<size_t>(real_num_blocks) * static_cast<size_t>(pd.block_size);
    if (off + data_bytes > total_size) return false;

    pd.data = base_ptr + off;
    pd.data_size = data_bytes;
    off += data_bytes;
    return true;
}

uint8_t decompress_pairs(const PairsData& pd, uint64_t idx) {
    if (pd.is_const) return pd.const_val;
    if (!pd.index_table || !pd.size_table || !pd.data) return 0;

    uint64_t main_idx = idx >> pd.idx_bits;
    int lit_idx = static_cast<int>(idx & ((1ULL << pd.idx_bits) - 1)) - (1 << (pd.idx_bits - 1));

    const uint8_t* ip = pd.index_table + main_idx * 6;
    uint32_t block = read_u32_le(ip);
    lit_idx += static_cast<int>(read_u16_le(ip + 4));

    if (lit_idx < 0) {
        while (lit_idx < 0 && block > 0) {
            --block;
            lit_idx += static_cast<int>(read_u16_le(pd.size_table + block * 2)) + 1;
        }
    } else {
        while (true) {
            int bsz = static_cast<int>(read_u16_le(pd.size_table + block * 2)) + 1;
            if (lit_idx < bsz) break;
            lit_idx -= bsz;
            ++block;
        }
    }

    size_t byte_off = static_cast<size_t>(block) * static_cast<size_t>(pd.block_size);
    if (byte_off + 8 > pd.data_size) return 0;

    const uint8_t* ptr = pd.data + byte_off;
    const uint8_t* end = pd.data + pd.data_size;
    uint64_t buf = read_u64_be(ptr);
    ptr += 8;
    int bit_cnt = 0;

    int sym = 0;
    for (int iter = 0; iter < 4096; ++iter) {
        int l = pd.min_len;
        while (l < pd.max_len && buf < pd.base[static_cast<size_t>(l - pd.min_len)]) {
            ++l;
        }
        int li = l - pd.min_len;
        sym = static_cast<int>(pd.offset[static_cast<size_t>(li)] +
                               ((buf - pd.base[static_cast<size_t>(li)]) >> (64 - l)));
        if (sym < 0 || static_cast<size_t>(sym) >= pd.sym_len.size()) return 0;

        int slen = pd.sym_len[static_cast<size_t>(sym)];
        if (lit_idx < slen) break;
        lit_idx -= slen;

        buf <<= l;
        bit_cnt += l;
        while (bit_cnt >= 32 && ptr + 4 <= end) {
            bit_cnt -= 32;
            uint32_t next32 = (static_cast<uint32_t>(ptr[0]) << 24) |
                              (static_cast<uint32_t>(ptr[1]) << 16) |
                              (static_cast<uint32_t>(ptr[2]) << 8) |
                              static_cast<uint32_t>(ptr[3]);
            ptr += 4;
            buf |= static_cast<uint64_t>(next32) << bit_cnt;
        }
    }

    // Expand Re-Pair tree down to the target leaf byte
    for (int depth = 0; depth < 64; ++depth) {
        if (sym < 0 || static_cast<size_t>(sym) >= pd.sym_right.size()) return 0;
        uint16_t right = pd.sym_right[static_cast<size_t>(sym)];
        if (right == 0x0fff) {
            return static_cast<uint8_t>(pd.sym_left[static_cast<size_t>(sym)] & 0xff);
        }
        uint16_t left = pd.sym_left[static_cast<size_t>(sym)];
        int left_len = (left < pd.sym_len.size()) ? pd.sym_len[left] : 1;
        if (lit_idx < left_len) {
            sym = left;
        } else {
            lit_idx -= left_len;
            sym = right;
        }
    }
    return 0;
}

bool load_wdl_table(SyzygyTable& t) {
    if (t.wdl_loaded) return t.wdl_valid;
    t.wdl_loaded = true;
    t.wdl_valid = false;
    if (t.wdl_path.empty()) return false;

    std::ifstream in(t.wdl_path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    auto sz = in.tellg();
    if (sz < 16) return false;
    t.wdl_buf.resize(static_cast<size_t>(sz));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(t.wdl_buf.data()), sz);
    if (!in) return false;

    const uint8_t* data = t.wdl_buf.data();
    if (std::memcmp(data, WDL_MAGIC, 4) != 0) return false;

    t.wdl_split = (data[4] & 1) != 0;
    int num_files = t.has_pawns ? 4 : 1;
    int num_sides = t.wdl_split ? 2 : 1;
    size_t off = 5;

    for (int f = 0; f < num_files; ++f) {
        if (off + 1 > t.wdl_buf.size()) return false;
        uint8_t order_byte = data[off++];
        int ord0 = order_byte & 0x0f;
        int ord1 = order_byte >> 4;
        int ord2[2] = {0x0f, 0x0f};
        if (t.has_pawns && t.pawn_count[1] > 0) {
            if (off + 1 > t.wdl_buf.size()) return false;
            uint8_t o2 = data[off++];
            ord2[0] = o2 & 0x0f;
            ord2[1] = o2 >> 4;
        }

        if (off + static_cast<size_t>(t.num_pieces) > t.wdl_buf.size()) return false;
        for (int s = 0; s < num_sides; ++s) {
            EncInfo& ei = t.wdl_enc[f][s];
            for (int i = 0; i < t.num_pieces; ++i) {
                uint8_t b = data[off + static_cast<size_t>(i)];
                ei.pieces[i] = (s == 0) ? (b & 0x0f) : (b >> 4);
            }
            uint64_t tb_size = 0;
            if (t.has_pawns) {
                set_norm_pawn(ei.pieces, ei.norm, t.num_pieces, t.pawn_count[0], t.pawn_count[1]);
                tb_size = calc_factors_pawn(ei.factor, t.num_pieces, (s == 0 ? ord0 : ord1),
                                            ord2[s], ei.norm, f, t.pawn_count[0], t.pawn_count[1]);
            } else {
                set_norm_piece(ei.pieces, ei.norm, t.num_pieces);
                tb_size = calc_factors_piece(ei.factor, t.num_pieces, (s == 0 ? ord0 : ord1), ei.norm);
            }
            (void)tb_size;
        }
        off += static_cast<size_t>(t.num_pieces);
    }
    if (off & 1) ++off;

    for (int f = 0; f < num_files; ++f) {
        for (int s = 0; s < num_sides; ++s) {
            EncInfo& ei = t.wdl_enc[f][s];
            uint64_t tb_size = 1;
            if (t.has_pawns) {
                tb_size = calc_factors_pawn(ei.factor, t.num_pieces, 0,
                                            t.pawn_count[1] > 0 ? 1 : 0x0f,
                                            ei.norm, f, t.pawn_count[0], t.pawn_count[1]);
            } else {
                tb_size = calc_factors_piece(ei.factor, t.num_pieces, 0, ei.norm);
            }
            if (!parse_pairs(data, t.wdl_buf.size(), off, tb_size, ei.pairs, true)) {
                return false;
            }
        }
    }

    t.wdl_valid = true;
    return true;
}

bool load_dtz_table(SyzygyTable& t) {
    if (t.dtz_loaded) return t.dtz_valid;
    t.dtz_loaded = true;
    t.dtz_valid = false;
    if (t.dtz_path.empty()) return false;

    std::ifstream in(t.dtz_path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    auto sz = in.tellg();
    if (sz < 16) return false;
    t.dtz_buf.resize(static_cast<size_t>(sz));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(t.dtz_buf.data()), sz);
    if (!in) return false;

    const uint8_t* data = t.dtz_buf.data();
    if (std::memcmp(data, DTZ_MAGIC, 4) != 0) return false;

    int num_files = t.has_pawns ? 4 : 1;
    size_t off = 5;

    for (int f = 0; f < num_files; ++f) {
        if (off + 1 + static_cast<size_t>(t.num_pieces) > t.dtz_buf.size()) return false;
        int ord0 = data[off++] & 0x0f;
        int ord2 = 0x0f;
        if (t.has_pawns && t.pawn_count[1] > 0) {
            if (off + 1 > t.dtz_buf.size()) return false;
            ord2 = data[off++] & 0x0f;
        }
        EncInfo& ei = t.dtz_enc[f];
        for (int i = 0; i < t.num_pieces; ++i) {
            ei.pieces[i] = data[off + static_cast<size_t>(i)] & 0x0f;
        }
        off += static_cast<size_t>(t.num_pieces);
        if (t.has_pawns) {
            set_norm_pawn(ei.pieces, ei.norm, t.num_pieces, t.pawn_count[0], t.pawn_count[1]);
            calc_factors_pawn(ei.factor, t.num_pieces, ord0, ord2, ei.norm, f, t.pawn_count[0], t.pawn_count[1]);
        } else {
            set_norm_piece(ei.pieces, ei.norm, t.num_pieces);
            calc_factors_piece(ei.factor, t.num_pieces, ord0, ei.norm);
        }
    }
    if (off & 1) ++off;

    for (int f = 0; f < num_files; ++f) {
        if (off + 1 > t.dtz_buf.size()) return false;
        t.dtz_flags[f] = data[off];
        EncInfo& ei = t.dtz_enc[f];
        uint64_t tb_size = t.has_pawns
            ? calc_factors_pawn(ei.factor, t.num_pieces, 0, t.pawn_count[1] > 0 ? 1 : 0x0f,
                                ei.norm, f, t.pawn_count[0], t.pawn_count[1])
            : calc_factors_piece(ei.factor, t.num_pieces, 0, ei.norm);
        if (!parse_pairs(data, t.dtz_buf.size(), off, tb_size, ei.pairs, false)) {
            return false;
        }
        t.dtz_has_map[f] = (t.dtz_flags[f] & 2) != 0;
        if (t.dtz_has_map[f]) {
            for (int i = 0; i < 4; ++i) {
                if (off + 1 > t.dtz_buf.size()) return false;
                uint8_t cnt = data[off++];
                t.dtz_map_idx[f][i] = cnt;
                if (off + cnt > t.dtz_buf.size()) return false;
                for (int j = 0; j < cnt; ++j) {
                    t.dtz_map[f][i][j] = data[off++];
                }
            }
        }
    }

    t.dtz_valid = true;
    return true;
}

std::string g_tb_path;
int g_loaded_tables = 0;
int g_max_pieces = 4;
bool g_rule50 = true;
std::unordered_map<std::string, SyzygyTable> g_syzygy;
std::mutex g_tb_mutex;

void parse_table_name_meta(SyzygyTable& t, const std::string& name) {
    t.name = name;
    auto vpos = name.find('v');
    if (vpos == std::string::npos) return;
    std::string s0 = name.substr(0, vpos);
    std::string s1 = name.substr(vpos + 1);
    t.num_pieces = static_cast<int>(s0.size() + s1.size());
    t.symmetric = (s0 == s1);
    int p0 = 0, p1 = 0;
    for (char c : s0) if (c == 'P') ++p0;
    for (char c : s1) if (c == 'P') ++p1;
    t.has_pawns = (p0 + p1) > 0;
    t.pawn_count[0] = p0;
    t.pawn_count[1] = p1;
}

bool fill_positions(const Board& board, bool mirror, const uint8_t* pcs, int n, int* pos) {
    Bitboard used = 0;
    for (int i = 0; i < n; ++i) {
        Piece sp = from_syzygy_piece(pcs[i]);
        if (mirror) sp = make_piece(~color_of(sp), type_of(sp));
        Bitboard bb = board.piece_bb(sp) & ~used;
        if (!bb) return false;
        int sq = lsb(bb);
        used |= sq_bb(sq);
        pos[i] = mirror ? (sq ^ 56) : sq;
    }
    return true;
}

WDL probe_syzygy_table_raw(const Board& board) {
    if (g_syzygy.empty() || board.castling() != NO_CASTLING) return WDL_NONE;
    int count = popcount(board.all_occ());
    if (count < 3 || count > 5) return WDL_NONE;

    bool mirror = false;
    std::string tname = canonical_table_name(board, &mirror);
    auto it = g_syzygy.find(tname);
    if (it == g_syzygy.end()) return WDL_NONE;

    SyzygyTable& t = it->second;
    {
        std::lock_guard<std::mutex> lock(g_tb_mutex);
        if (!load_wdl_table(t)) return WDL_NONE;
    }

    Color stm = mirror ? ~board.side() : board.side();
    int side_idx = (t.wdl_split && stm == BLACK) ? 1 : 0;

    int file_idx = 0;
    int pos[5]{};
    const EncInfo& ei0 = t.wdl_enc[0][side_idx];
    if (!fill_positions(board, mirror, ei0.pieces, t.num_pieces, pos)) return WDL_NONE;
    if (t.has_pawns) {
        int pf = file_of(pos[0]);
        if (pf >= 4) pf = 7 - pf;
        file_idx = pf;
    }

    const EncInfo& ei = t.wdl_enc[file_idx][side_idx];
    if (file_idx > 0 && !fill_positions(board, mirror, ei.pieces, t.num_pieces, pos)) return WDL_NONE;

    uint64_t idx = t.has_pawns
        ? encode_pawn(pos, ei, t.num_pieces, t.pawn_count[0], t.pawn_count[1])
        : encode_piece(pos, ei, t.num_pieces);

    uint8_t val = decompress_pairs(ei.pairs, idx);
    if (val > 4) return WDL_NONE;
    static constexpr WDL MAP_WDL[5] = {
        WDL_LOSS, WDL_BLESSED_LOSS, WDL_DRAW, WDL_CURSED_WIN, WDL_WIN
    };
    return MAP_WDL[val];
}

// Alpha-beta capture/EP wrapper for exact Syzygy WDL probing
WDL probe_syzygy_ab(Board& board, WDL alpha, WDL beta) {
    MoveList caps;
    generate_pseudo_legal(board, caps, true);
    Color us = board.side();

    for (int i = 0; i < caps.size(); ++i) {
        Move m = caps[i];
        if (!m.is_capture()) continue;
        UndoState undo;
        board.make_move(m, undo);
        if (board.in_check(us)) {
            board.unmake_move(m, undo);
            continue;
        }
        WDL child = probe_syzygy_ab(board, static_cast<WDL>(-beta), static_cast<WDL>(-alpha));
        board.unmake_move(m, undo);
        if (child == WDL_NONE) return WDL_NONE;
        WDL v = static_cast<WDL>(-child);
        if (v > alpha) {
            alpha = v;
            if (alpha >= beta) return alpha;
        }
    }

    WDL v = probe_syzygy_table_raw(board);
    if (v == WDL_NONE) return WDL_NONE;
    return (v > alpha) ? v : alpha;
}

WDL probe_builtin_wdl(const Board& board) {
    Bitboard all = board.all_occ();
    int count = popcount(all);
    if (count > 4) return WDL_NONE;
    if (count == 2) return WDL_DRAW;

    if (count == 3) {
        Bitboard wp = board.piece_bb(WHITE, PAWN);
        Bitboard bp = board.piece_bb(BLACK, PAWN);
        if (wp) {
            int wk  = lsb(board.piece_bb(WHITE, KING));
            int bk  = lsb(board.piece_bb(BLACK, KING));
            int psq = lsb(wp);
            bool w_wins = probe_kpk_white(board.side(), wk, bk, psq);
            if (!w_wins) return WDL_DRAW;
            return (board.side() == WHITE) ? WDL_WIN : WDL_LOSS;
        }
        if (bp) {
            int wk  = lsb(board.piece_bb(BLACK, KING)) ^ 56;
            int bk  = lsb(board.piece_bb(WHITE, KING)) ^ 56;
            int psq = lsb(bp) ^ 56;
            Color stm = ~board.side();
            bool b_wins = probe_kpk_white(stm, wk, bk, psq);
            if (!b_wins) return WDL_DRAW;
            return (board.side() == BLACK) ? WDL_WIN : WDL_LOSS;
        }
        if (board.piece_bb(WHITE, KNIGHT) || board.piece_bb(BLACK, KNIGHT) ||
            board.piece_bb(WHITE, BISHOP) || board.piece_bb(BLACK, BISHOP)) {
            return WDL_DRAW;
        }
    }

    if (count == 4) {
        if (popcount(board.piece_bb(WHITE, KNIGHT)) == 2 ||
            popcount(board.piece_bb(BLACK, KNIGHT)) == 2) {
            return WDL_DRAW;
        }
        Bitboard majors_pawns = board.piece_bb(WHITE, PAWN) | board.piece_bb(BLACK, PAWN) |
                                board.piece_bb(WHITE, ROOK) | board.piece_bb(BLACK, ROOK) |
                                board.piece_bb(WHITE, QUEEN) | board.piece_bb(BLACK, QUEEN);
        if (!majors_pawns) {
            int w_minors = popcount(board.piece_bb(WHITE, KNIGHT) | board.piece_bb(WHITE, BISHOP));
            int b_minors = popcount(board.piece_bb(BLACK, KNIGHT) | board.piece_bb(BLACK, BISHOP));
            if (w_minors == 1 && b_minors == 1) return WDL_DRAW;
        }
        Bitboard wp = board.piece_bb(WHITE, PAWN);
        Bitboard wb = board.piece_bb(WHITE, BISHOP);
        if (wp && wb && popcount(wp) == 1 && popcount(wb) == 1) {
            int psq = lsb(wp);
            int pf = file_of(psq);
            if (pf == 0 || pf == 7) {
                int promo_sq = (pf == 0) ? A8 : H8;
                int bsq = lsb(wb);
                bool promo_light = ((file_of(promo_sq) + rank_of(promo_sq)) & 1) != 0;
                bool bishop_light = ((file_of(bsq) + rank_of(bsq)) & 1) != 0;
                if (promo_light != bishop_light) {
                    int bk = lsb(board.piece_bb(BLACK, KING));
                    int dist_bk = std::max(std::abs(file_of(bk) - file_of(promo_sq)),
                                           std::abs(rank_of(bk) - rank_of(promo_sq)));
                    if (dist_bk <= 1) return WDL_DRAW;
                }
            }
        }
        Bitboard bp = board.piece_bb(BLACK, PAWN);
        Bitboard bb = board.piece_bb(BLACK, BISHOP);
        if (bp && bb && popcount(bp) == 1 && popcount(bb) == 1) {
            int psq = lsb(bp);
            int pf = file_of(psq);
            if (pf == 0 || pf == 7) {
                int promo_sq = (pf == 0) ? A1 : H1;
                int bsq = lsb(bb);
                bool promo_light = ((file_of(promo_sq) + rank_of(promo_sq)) & 1) != 0;
                bool bishop_light = ((file_of(bsq) + rank_of(bsq)) & 1) != 0;
                if (promo_light != bishop_light) {
                    int wk = lsb(board.piece_bb(WHITE, KING));
                    int dist_wk = std::max(std::abs(file_of(wk) - file_of(promo_sq)),
                                           std::abs(rank_of(wk) - rank_of(promo_sq)));
                    if (dist_wk <= 1) return WDL_DRAW;
                }
            }
        }
    }

    return WDL_NONE;
}

} // namespace

void init() {
    if (g_initialized) return;
    build_kpk_bitbase();
    init_syzygy_tables();
    g_initialized = true;
}

bool is_initialized() { return g_initialized; }

std::string canonical_table_name(const Board& board, bool* out_mirror) {
    static constexpr PieceType ORDER[5] = {QUEEN, ROOK, BISHOP, KNIGHT, PAWN};
    static constexpr char SYM[5] = {'Q', 'R', 'B', 'N', 'P'};

    auto side_str = [&](Color c) {
        std::string s = "K";
        for (int i = 0; i < 5; ++i) {
            int cnt = popcount(board.piece_bb(c, ORDER[i]));
            for (int k = 0; k < cnt; ++k) s.push_back(SYM[i]);
        }
        return s;
    };

    std::string ws = side_str(WHITE);
    std::string bs = side_str(BLACK);

    // Canonical Syzygy ordering: more pieces first; tie-break by highest piece type
    auto rank_side = [](const std::string& s) {
        static const std::string PRIO = "KQRBNP";
        std::vector<int> key;
        key.push_back(static_cast<int>(s.size()));
        for (char c : s) {
            auto p = PRIO.find(c);
            key.push_back(p == std::string::npos ? 0 : (6 - static_cast<int>(p)));
        }
        return key;
    };

    bool mirror = (rank_side(bs) > rank_side(ws));
    if (out_mirror) *out_mirror = mirror;
    return mirror ? (bs + "v" + ws) : (ws + "v" + bs);
}

bool set_path(const std::string& p) {
    if (!g_initialized) init();
    std::lock_guard<std::mutex> lock(g_tb_mutex);
    g_tb_path = p;
    g_loaded_tables = 0;
    g_max_pieces = 4;
    g_syzygy.clear();

    if (p.empty() || p == "<empty>") {
        g_tb_path.clear();
        return true;
    }

    bool any_valid_dir = false;
    size_t start = 0;
    while (start <= p.size()) {
        size_t sep = p.find_first_of(":;", start);
        std::string dir = (sep == std::string::npos) ? p.substr(start) : p.substr(start, sep - start);
        if (!dir.empty()) {
            std::error_code ec;
            if (std::filesystem::exists(dir, ec) && std::filesystem::is_directory(dir, ec)) {
                any_valid_dir = true;
                for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
                    if (!entry.is_regular_file(ec)) continue;
                    auto ext = entry.path().extension().string();
                    if (ext != ".rtbw" && ext != ".rtbz") continue;
                    std::string stem = entry.path().stem().string();
                    auto& tbl = g_syzygy[stem];
                    if (tbl.name.empty()) parse_table_name_meta(tbl, stem);
                    if (tbl.num_pieces >= 3 && tbl.num_pieces <= 5) {
                        if (ext == ".rtbw") tbl.wdl_path = entry.path().string();
                        else                tbl.dtz_path = entry.path().string();
                        ++g_loaded_tables;
                        if (tbl.num_pieces > g_max_pieces) g_max_pieces = tbl.num_pieces;
                    }
                }
            }
        }
        if (sep == std::string::npos) break;
        start = sep + 1;
    }
    return any_valid_dir;
}

const std::string& path() { return g_tb_path; }
int loaded_tables() { return g_loaded_tables; }
int max_pieces() { return g_max_pieces; }
void set_rule50(bool enable) { g_rule50 = enable; }
bool rule50() { return g_rule50; }

bool probe_kpk_white(Color stm, int wk, int bk, int psq) {
    if (!g_initialized) init();
    if (file_of(psq) >= 4) {
        wk  ^= 7;
        bk  ^= 7;
        psq ^= 7;
    }
    return g_kpk[kpk_index(static_cast<int>(stm), wk, bk, psq)] == ST_WIN;
}

WDL probe_wdl(const Board& board) {
    if (!g_initialized) init();

    WDL builtin = probe_builtin_wdl(board);
    if (builtin != WDL_NONE) return builtin;

    if (!g_syzygy.empty() && board.castling() == NO_CASTLING &&
        popcount(board.all_occ()) <= g_max_pieces) {
        Board copy = board;
        return probe_syzygy_ab(copy, WDL_LOSS, WDL_WIN);
    }
    return WDL_NONE;
}

int probe_dtz(const Board& board, WDL* out_wdl) {
    if (!g_initialized) init();
    if (g_syzygy.empty() || board.castling() != NO_CASTLING) return -1;
    int count = popcount(board.all_occ());
    if (count < 3 || count > 5) return -1;

    WDL wdl = probe_wdl(board);
    if (out_wdl) *out_wdl = wdl;
    if (wdl == WDL_NONE) return -1;
    if (wdl == WDL_DRAW) return 0;

    bool mirror = false;
    std::string tname = canonical_table_name(board, &mirror);
    auto it = g_syzygy.find(tname);
    if (it == g_syzygy.end()) return -1;

    SyzygyTable& t = it->second;
    {
        std::lock_guard<std::mutex> lock(g_tb_mutex);
        if (!load_dtz_table(t)) return -1;
    }

    int file_idx = 0;
    int pos[5]{};
    if (!fill_positions(board, mirror, t.dtz_enc[0].pieces, t.num_pieces, pos)) return -1;
    if (t.has_pawns) {
        int pf = file_of(pos[0]);
        if (pf >= 4) pf = 7 - pf;
        file_idx = pf;
    }
    const EncInfo& ei = t.dtz_enc[file_idx];
    if (file_idx > 0 && !fill_positions(board, mirror, ei.pieces, t.num_pieces, pos)) return -1;

    uint64_t idx = t.has_pawns
        ? encode_pawn(pos, ei, t.num_pieces, t.pawn_count[0], t.pawn_count[1])
        : encode_piece(pos, ei, t.num_pieces);

    uint8_t raw = decompress_pairs(ei.pairs, idx);
    int dtz = raw;
    if (t.dtz_has_map[file_idx]) {
        int wdl_slot = (wdl == WDL_WIN) ? 0 : (wdl == WDL_LOSS ? 1 : (wdl == WDL_CURSED_WIN ? 2 : 3));
        if (raw < t.dtz_map_idx[file_idx][wdl_slot]) {
            dtz = t.dtz_map[file_idx][wdl_slot][raw];
        }
    }
    if (!t.has_pawns && (t.dtz_flags[file_idx] & 1) == 0) {
        dtz *= 2;
    }
    return dtz;
}

bool probe_root_dtz(const Board& board, Move& best_move, int& score) {
    if (!g_initialized) init();
    if (board.castling() != NO_CASTLING) return false;
    int count = popcount(board.all_occ());
    if (count < 3 || count > g_max_pieces) return false;

    WDL root_wdl = probe_wdl(board);
    if (root_wdl == WDL_NONE) return false;

    MoveList legal;
    generate_legal(const_cast<Board&>(board), legal, false);
    if (legal.empty()) return false;

    bool have_best = false;
    int best_rank = -1000000;
    Move chosen = legal[0];
    int chosen_score = 0;

    Board copy = board;
    for (int i = 0; i < legal.size(); ++i) {
        Move m = legal[i];
        bool zeroing = m.is_capture() || m.is_promotion() ||
                       type_of(copy.piece_on(m.from())) == PAWN;
        UndoState undo;
        copy.make_move(m, undo);

        WDL child_wdl = WDL_NONE;
        int child_dtz = probe_dtz(copy, &child_wdl);
        if (child_wdl == WDL_NONE) {
            child_wdl = probe_wdl(copy);
        }
        int child_sc = probe_score(copy, 1);
        copy.unmake_move(m, undo);

        if (child_wdl == WDL_NONE) continue;
        WDL my_wdl = static_cast<WDL>(-child_wdl);

        // Adjust for 50-move rule when DTZ is known and rule50 is enabled
        int eff_wdl = static_cast<int>(my_wdl);
        int dtz_plies = (child_dtz >= 0) ? (child_dtz + 1) : 50;
        if (g_rule50) {
            if (my_wdl == WDL_WIN && !zeroing && board.halfmove_clock() + dtz_plies > 100) {
                eff_wdl = static_cast<int>(WDL_CURSED_WIN);
            } else if (my_wdl == WDL_LOSS && !zeroing && board.halfmove_clock() + dtz_plies > 100) {
                eff_wdl = static_cast<int>(WDL_BLESSED_LOSS);
            }
        } else {
            if (my_wdl == WDL_CURSED_WIN) eff_wdl = static_cast<int>(WDL_WIN);
            else if (my_wdl == WDL_BLESSED_LOSS) eff_wdl = static_cast<int>(WDL_LOSS);
        }

        // Higher rank is better: prioritize WDL class, then zeroing/shorter DTZ for wins,
        // longer DTZ for losses, and fallback heuristic score for KPK.
        int rank = eff_wdl * 10000;
        if (eff_wdl > 0) {
            rank += (zeroing ? 500 : 0) - dtz_plies * 2;
            if (child_sc != SCORE_NONE) rank += (-child_sc) / 256;
        } else if (eff_wdl < 0) {
            rank += dtz_plies * 2;
        }

        if (!have_best || rank > best_rank) {
            have_best = true;
            best_rank = rank;
            chosen = m;
            if (eff_wdl == WDL_WIN)         chosen_score =  SCORE_TB_WIN - dtz_plies;
            else if (eff_wdl == WDL_LOSS)   chosen_score = -SCORE_TB_WIN + dtz_plies;
            else                            chosen_score = 0;
        }
    }

    if (!have_best) return false;
    best_move = chosen;
    score = chosen_score;
    return true;
}

int probe_score(const Board& board, int ply) {
    WDL wdl = probe_wdl(board);
    if (wdl == WDL_NONE) return SCORE_NONE;
    if (wdl == WDL_DRAW) return 0;
    if (g_rule50 && (wdl == WDL_CURSED_WIN || wdl == WDL_BLESSED_LOSS)) return 0;

    int progress = 0;
    Bitboard wp = board.piece_bb(WHITE, PAWN);
    Bitboard bp = board.piece_bb(BLACK, PAWN);
    if (wp && popcount(board.all_occ()) == 3) {
        int psq = lsb(wp);
        int wk  = lsb(board.piece_bb(WHITE, KING));
        int bk  = lsb(board.piece_bb(BLACK, KING));
        int dist = std::max(std::abs(file_of(wk) - file_of(psq)),
                            std::abs(rank_of(wk) - rank_of(psq)));
        int bk_dist = std::max(std::abs(file_of(bk) - file_of(psq)),
                               std::abs(rank_of(bk) - rank_of(psq)));
        progress = rank_of(psq) * 40 - dist * 8 + bk_dist * 4;
    } else if (bp && popcount(board.all_occ()) == 3) {
        int psq = lsb(bp);
        int wk  = lsb(board.piece_bb(WHITE, KING));
        int bk  = lsb(board.piece_bb(BLACK, KING));
        int dist = std::max(std::abs(file_of(bk) - file_of(psq)),
                            std::abs(rank_of(bk) - rank_of(psq)));
        int wk_dist = std::max(std::abs(file_of(wk) - file_of(psq)),
                               std::abs(rank_of(wk) - rank_of(psq)));
        progress = (7 - rank_of(psq)) * 40 - dist * 8 + wk_dist * 4;
    }

    if (wdl == WDL_WIN || wdl == WDL_CURSED_WIN) return (SCORE_TB_WIN - ply + progress);
    return -(SCORE_TB_WIN - ply + progress);
}

} // namespace tb
} // namespace chess
