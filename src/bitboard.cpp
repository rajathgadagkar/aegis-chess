#include "bitboard.hpp"
#include <array>
#include <cstring>
#include <vector>

namespace chess::attacks {

Bitboard PAWN_ATTACKS[COLOR_NB][SQUARE_NB]{};
Bitboard KNIGHT_ATTACKS[SQUARE_NB]{};
Bitboard KING_ATTACKS[SQUARE_NB]{};
Bitboard BETWEEN_BB[SQUARE_NB][SQUARE_NB]{};

namespace {

struct Magic {
    Bitboard mask = 0;
    Bitboard magic = 0;
    int shift = 0;
    int offset = 0;
};

Magic BISHOP_MAGICS[SQUARE_NB]{};
Magic ROOK_MAGICS[SQUARE_NB]{};
std::vector<Bitboard> BISHOP_TABLE;
std::vector<Bitboard> ROOK_TABLE;

Bitboard bishop_mask(int sq) {
    Bitboard mask = 0;
    int tr = rank_of(sq), tf = file_of(sq);
    for (int r = tr + 1, f = tf + 1; r <= 6 && f <= 6; ++r, ++f) mask |= sq_bb(make_square(f, r));
    for (int r = tr + 1, f = tf - 1; r <= 6 && f >= 1; ++r, --f) mask |= sq_bb(make_square(f, r));
    for (int r = tr - 1, f = tf + 1; r >= 1 && f <= 6; --r, ++f) mask |= sq_bb(make_square(f, r));
    for (int r = tr - 1, f = tf - 1; r >= 1 && f >= 1; --r, --f) mask |= sq_bb(make_square(f, r));
    return mask;
}

Bitboard rook_mask(int sq) {
    Bitboard mask = 0;
    int tr = rank_of(sq), tf = file_of(sq);
    for (int r = tr + 1; r <= 6; ++r) mask |= sq_bb(make_square(tf, r));
    for (int r = tr - 1; r >= 1; --r) mask |= sq_bb(make_square(tf, r));
    for (int f = tf + 1; f <= 6; ++f) mask |= sq_bb(make_square(f, tr));
    for (int f = tf - 1; f >= 1; --f) mask |= sq_bb(make_square(f, tr));
    return mask;
}

Bitboard bishop_attacks_slow(int sq, Bitboard occ) {
    Bitboard att = 0;
    int tr = rank_of(sq), tf = file_of(sq);
    for (int r = tr + 1, f = tf + 1; r <= 7 && f <= 7; ++r, ++f) {
        Bitboard b = sq_bb(make_square(f, r));
        att |= b;
        if (occ & b) break;
    }
    for (int r = tr + 1, f = tf - 1; r <= 7 && f >= 0; ++r, --f) {
        Bitboard b = sq_bb(make_square(f, r));
        att |= b;
        if (occ & b) break;
    }
    for (int r = tr - 1, f = tf + 1; r >= 0 && f <= 7; --r, ++f) {
        Bitboard b = sq_bb(make_square(f, r));
        att |= b;
        if (occ & b) break;
    }
    for (int r = tr - 1, f = tf - 1; r >= 0 && f >= 0; --r, --f) {
        Bitboard b = sq_bb(make_square(f, r));
        att |= b;
        if (occ & b) break;
    }
    return att;
}

Bitboard rook_attacks_slow(int sq, Bitboard occ) {
    Bitboard att = 0;
    int tr = rank_of(sq), tf = file_of(sq);
    for (int r = tr + 1; r <= 7; ++r) {
        Bitboard b = sq_bb(make_square(tf, r));
        att |= b;
        if (occ & b) break;
    }
    for (int r = tr - 1; r >= 0; --r) {
        Bitboard b = sq_bb(make_square(tf, r));
        att |= b;
        if (occ & b) break;
    }
    for (int f = tf + 1; f <= 7; ++f) {
        Bitboard b = sq_bb(make_square(f, tr));
        att |= b;
        if (occ & b) break;
    }
    for (int f = tf - 1; f >= 0; --f) {
        Bitboard b = sq_bb(make_square(f, tr));
        att |= b;
        if (occ & b) break;
    }
    return att;
}

uint64_t xorshift64(uint64_t& state) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 0x2545F4914F6CDD1DULL;
}

uint64_t sparse_random(uint64_t& state) {
    return xorshift64(state) & xorshift64(state) & xorshift64(state);
}

void init_slider_magics(bool is_bishop) {
    uint64_t rng = is_bishop ? 0x123456789ABCDEF0ULL : 0xFEDCBA9876543210ULL;
    Magic* magics = is_bishop ? BISHOP_MAGICS : ROOK_MAGICS;
    std::vector<Bitboard>& table = is_bishop ? BISHOP_TABLE : ROOK_TABLE;
    table.clear();
    table.reserve(is_bishop ? 5248 : 102400);

    std::array<Bitboard, 4096> occs{};
    std::array<Bitboard, 4096> atts{};
    std::array<Bitboard, 4096> used{};
    std::array<int, 4096> epoch{};
    int cur_epoch = 0;

    for (int sq = 0; sq < SQUARE_NB; ++sq) {
        Bitboard mask = is_bishop ? bishop_mask(sq) : rook_mask(sq);
        int bits = popcount(mask);
        int count = 1 << bits;
        int shift = 64 - bits;

        // Carry-Rippler enumeration of all subsets of mask
        Bitboard sub = 0;
        for (int i = 0; i < count; ++i) {
            occs[i] = sub;
            atts[i] = is_bishop ? bishop_attacks_slow(sq, sub) : rook_attacks_slow(sq, sub);
            sub = (sub - mask) & mask;
        }

        int offset = static_cast<int>(table.size());
        table.resize(offset + count, 0ULL);

        for (;;) {
            Bitboard candidate = sparse_random(rng);
            if (popcount((mask * candidate) & 0xFF00000000000000ULL) < 6) continue;

            ++cur_epoch;
            bool ok = true;
            for (int i = 0; i < count; ++i) {
                int idx = static_cast<int>((occs[i] * candidate) >> shift);
                if (epoch[idx] != cur_epoch) {
                    epoch[idx] = cur_epoch;
                    used[idx] = atts[i];
                } else if (used[idx] != atts[i]) {
                    ok = false;
                    break;
                }
            }

            if (ok) {
                magics[sq] = Magic{mask, candidate, shift, offset};
                for (int i = 0; i < count; ++i) {
                    int idx = static_cast<int>((occs[i] * candidate) >> shift);
                    table[offset + idx] = atts[i];
                }
                break;
            }
        }
    }
}

} // namespace

void init() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;

    for (int sq = 0; sq < SQUARE_NB; ++sq) {
        int f = file_of(sq);
        int r = rank_of(sq);
        Bitboard b = sq_bb(sq);

        Bitboard wp = 0, bp = 0;
        if (r < 7) {
            if (f > 0) wp |= (b << 7);
            if (f < 7) wp |= (b << 9);
        }
        if (r > 0) {
            if (f > 0) bp |= (b >> 9);
            if (f < 7) bp |= (b >> 7);
        }
        PAWN_ATTACKS[WHITE][sq] = wp;
        PAWN_ATTACKS[BLACK][sq] = bp;

        Bitboard kn = 0;
        constexpr int kd[8][2] = {
            {-2, -1}, {-2, 1}, {-1, -2}, {-1, 2},
            { 1, -2}, { 1, 2}, { 2, -1}, { 2, 1}
        };
        for (const auto& d : kd) {
            int nf = f + d[0];
            int nr = r + d[1];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) {
                kn |= sq_bb(make_square(nf, nr));
            }
        }
        KNIGHT_ATTACKS[sq] = kn;

        Bitboard kg = 0;
        for (int df = -1; df <= 1; ++df) {
            for (int dr = -1; dr <= 1; ++dr) {
                if (df == 0 && dr == 0) continue;
                int nf = f + df;
                int nr = r + dr;
                if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) {
                    kg |= sq_bb(make_square(nf, nr));
                }
            }
        }
        KING_ATTACKS[sq] = kg;
    }

    init_slider_magics(true);
    init_slider_magics(false);

    for (int s1 = 0; s1 < SQUARE_NB; ++s1) {
        Bitboard b1 = sq_bb(s1);
        Bitboard b_rays = bishop_attacks(s1, 0ULL);
        Bitboard r_rays = rook_attacks(s1, 0ULL);
        for (int s2 = 0; s2 < SQUARE_NB; ++s2) {
            if (s1 == s2) continue;
            Bitboard b2 = sq_bb(s2);
            if (b_rays & b2) {
                BETWEEN_BB[s1][s2] = bishop_attacks(s1, b2) & bishop_attacks(s2, b1);
            } else if (r_rays & b2) {
                BETWEEN_BB[s1][s2] = rook_attacks(s1, b2) & rook_attacks(s2, b1);
            }
        }
    }
}

Bitboard bishop_attacks(int sq, Bitboard occ) {
    const Magic& m = BISHOP_MAGICS[sq];
    return BISHOP_TABLE[m.offset + ((occ & m.mask) * m.magic >> m.shift)];
}

Bitboard rook_attacks(int sq, Bitboard occ) {
    const Magic& m = ROOK_MAGICS[sq];
    return ROOK_TABLE[m.offset + ((occ & m.mask) * m.magic >> m.shift)];
}

} // namespace chess::attacks
