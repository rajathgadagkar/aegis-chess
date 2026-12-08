#include "bitboard.hpp"

namespace chess::attacks {

Bitboard PAWN_ATTACKS[COLOR_NB][SQUARE_NB]{};
Bitboard KNIGHT_ATTACKS[SQUARE_NB]{};
Bitboard KING_ATTACKS[SQUARE_NB]{};

namespace {

enum RayDir : int {
    NORTH = 0,
    SOUTH = 1,
    EAST  = 2,
    WEST  = 3,
    NE    = 4,
    NW    = 5,
    SE    = 6,
    SW    = 7
};

Bitboard RAY_ATTACKS[8][SQUARE_NB]{};

inline int msb(Bitboard b) {
    return 63 - __builtin_clzll(b);
}

inline Bitboard positive_ray(RayDir dir, int sq, Bitboard occ) {
    Bitboard attacks = RAY_ATTACKS[dir][sq];
    Bitboard blockers = attacks & occ;
    if (blockers) {
        int blocker_sq = lsb(blockers);
        attacks ^= RAY_ATTACKS[dir][blocker_sq];
    }
    return attacks;
}

inline Bitboard negative_ray(RayDir dir, int sq, Bitboard occ) {
    Bitboard attacks = RAY_ATTACKS[dir][sq];
    Bitboard blockers = attacks & occ;
    if (blockers) {
        int blocker_sq = msb(blockers);
        attacks ^= RAY_ATTACKS[dir][blocker_sq];
    }
    return attacks;
}

} // namespace

void init() {
    for (int sq = 0; sq < SQUARE_NB; ++sq) {
        int f = file_of(sq);
        int r = rank_of(sq);
        Bitboard b = sq_bb(sq);

        // Pawn attacks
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

        // Knight attacks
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

        // King attacks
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

        // Sliding rays
        constexpr int dirs[8][2] = {
            { 0,  1}, // NORTH (+8)
            { 0, -1}, // SOUTH (-8)
            { 1,  0}, // EAST  (+1)
            {-1,  0}, // WEST  (-1)
            { 1,  1}, // NE    (+9)
            {-1,  1}, // NW    (+7)
            { 1, -1}, // SE    (-7)
            {-1, -1}  // SW    (-9)
        };
        for (int d = 0; d < 8; ++d) {
            Bitboard ray = 0;
            int nf = f + dirs[d][0];
            int nr = r + dirs[d][1];
            while (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) {
                ray |= sq_bb(make_square(nf, nr));
                nf += dirs[d][0];
                nr += dirs[d][1];
            }
            RAY_ATTACKS[d][sq] = ray;
        }
    }
}

Bitboard bishop_attacks(int sq, Bitboard occ) {
    return positive_ray(NE, sq, occ) |
           positive_ray(NW, sq, occ) |
           negative_ray(SE, sq, occ) |
           negative_ray(SW, sq, occ);
}

Bitboard rook_attacks(int sq, Bitboard occ) {
    return positive_ray(NORTH, sq, occ) |
           positive_ray(EAST,  sq, occ) |
           negative_ray(SOUTH, sq, occ) |
           negative_ray(WEST,  sq, occ);
}

} // namespace chess::attacks
