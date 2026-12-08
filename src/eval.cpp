#include "eval.hpp"
#include "bitboard.hpp"
#include <algorithm>
#include <cstdlib>

namespace chess {

namespace {

// PeSTO material anchor + Texel-calibrated structural weights
constexpr int MG_VALUE[PIECE_TYPE_NB] = { 82, 337, 365, 477, 1025, 0 };
constexpr int EG_VALUE[PIECE_TYPE_NB] = { 94, 281, 297, 512,  936, 0 };
constexpr int PHASE_WEIGHT[PIECE_TYPE_NB] = { 0, 1, 1, 2, 4, 0 };
constexpr int MAX_PHASE = 24;

// PeSTO-style Piece-Square Tables (rank 8 at index 0..7 down to rank 1 at index 56..63)
constexpr int MG_PST[PIECE_TYPE_NB][64] = {
    {
          0,   0,   0,   0,   0,   0,  0,   0,
         98, 134,  61,  95,  68, 126, 34, -11,
         -6,   7,  26,  31,  65,  56, 25, -20,
        -14,  13,   6,  21,  23,  12, 17, -23,
        -27,  -2,  -5,  12,  17,   6, 10, -25,
        -26,  -4,  -4, -10,   3,   3, 33, -12,
        -35,  -1, -20, -23, -15,  24, 38, -22,
          0,   0,   0,   0,   0,   0,  0,   0
    },
    {
        -167, -89, -34, -49,  61, -97, -15, -107,
         -73, -41,  72,  36,  23,  62,   7,  -17,
         -47,  60,  37,  65,  84, 129,  73,   44,
          -9,  17,  19,  53,  37,  69,  18,   22,
         -13,   4,  16,  13,  28,  19,  21,   -8,
         -23,  -9,  12,  10,  19,  17,  25,  -16,
         -29, -53, -12,  -3,  -1,  18, -14,  -19,
        -105, -21, -58, -33, -17, -28, -19,  -23
    },
    {
        -29,   4, -82, -37, -25, -42,   7,  -8,
        -26,  16, -18, -13,  30,  59,  18, -47,
        -16,  37,  43,  40,  35,  50,  37,  -2,
         -4,   5,  19,  50,  37,  37,   7,  -2,
         -6,  13,  13,  26,  34,  12,  10,   4,
          0,  15,  15,  15,  14,  27,  18,  10,
          4,  15,  16,   0,   7,  21,  33,   1,
        -33,  -3, -14, -21, -13, -12, -39, -21
    },
    {
         32,  42,  32,  51, 63,  9,  31,  43,
         27,  32,  58,  62, 80, 67,  26,  44,
         -5,  19,  26,  36, 17, 45,  61,  16,
        -24, -11,   7,  26, 24, 35,  -8, -20,
        -36, -26, -12,  -1,  9, -7,   6, -23,
        -45, -25, -16, -17,  3,  0,  -5, -33,
        -44, -16, -20,  -9, -1, 11,  -6, -71,
        -19, -13,   1,  17, 16,  7, -37, -26
    },
    {
        -28,   0,  29,  12,  59,  44,  43,  45,
        -24, -39,  -5,   1, -16,  57,  28,  54,
        -13, -17,   7,   8,  29,  56,  47,  57,
        -27, -27, -16, -16,  -1,  17,  -2,   1,
         -9, -26,  -9, -10,  -2,  -4,   3,  -3,
        -14,   2, -11,  -2,  -5,   2,  14,   5,
        -35,  -8,  11,   2,   8,  15,  -3,   1,
         -1, -18,  -9,  10, -15, -25, -31, -50
    },
    {
        -65,  23,  16, -15, -56, -34,   2,  13,
         29,  -1, -20,  -7,  -8,  -4, -38, -29,
         -9,  24,   2, -16, -20,   6,  22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -49,  -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27,
          1,   7,  -8, -64, -43, -16,   9,   8,
        -15,  36,  12, -54,   8, -28,  24,  14
    }
};

constexpr int EG_PST[PIECE_TYPE_NB][64] = {
    {
          0,   0,   0,   0,   0,   0,   0,   0,
        178, 173, 158, 134, 147, 132, 165, 187,
         94, 100,  85,  67,  56,  53,  82,  84,
         32,  24,  13,   5,  -2,   4,  17,  17,
         13,   9,  -3,  -7,  -7,  -8,   3,  -1,
          4,   7,  -6,   1,   0,  -5,  -1,  -8,
         13,   8,   8,  10,  13,   0,   2,  -7,
          0,   0,   0,   0,   0,   0,   0,   0
    },
    {
        -58, -38, -13, -28, -31, -27, -63, -99,
        -25,  -8, -25,  -2,  -9, -25, -24, -52,
        -24, -20,  10,   9,  -1,  -9, -19, -41,
        -17,   3,  22,  22,  22,  11,   8, -18,
        -18,  -6,  16,  25,  16,  17,   4, -18,
        -23,  -3,  -1,  15,  10,  -3, -20, -22,
        -42, -20, -10,  -5,  -2, -20, -23, -44,
        -29, -51, -23, -15, -22, -18, -50, -64
    },
    {
        -14, -21, -11,  -8, -7,  -9, -17, -24,
         -8,  -4,   7, -12, -3, -13,  -4, -14,
          2,  -8,   0,  -1, -2,   6,   0,   4,
         -3,   9,  12,   9, 14,  10,   3,   2,
         -6,   3,  13,  19,  7,  10,  -3,  -9,
        -12,  -3,   8,  10, 13,   3,  -7, -15,
        -14, -18,  -7,  -1,  4,  -9, -15, -27,
        -23,  -9, -23,  -5, -9, -16,  -5, -17
    },
    {
         13, 10, 18, 15, 12,  12,   8,   5,
         11, 13, 13, 11, -3,   3,   8,   3,
          7,  7,  7,  5,  4,  -3,  -5,  -3,
          4,  3, 13,  1,  2,   1,  -1,   2,
          3,  5,  8,  4, -5,  -6,  -8, -11,
         -4,  0, -5, -1, -7, -12,  -8, -16,
         -6, -6,  0,  2, -9,  -9, -11,  -3,
         -9,  2,  3, -1, -5, -13,   4, -20
    },
    {
         -9,  22,  22,  27,  27,  19,  10,  20,
        -17,  20,  32,  41,  58,  25,  30,   0,
        -20,   6,   9,  49,  47,  35,  19,   9,
          3,  22,  24,  45,  57,  40,  57,  36,
        -18,  28,  19,  47,  31,  34,  39,  23,
        -16, -27,  15,   6,   9,  17,  10,   5,
        -22, -23, -30, -16, -16, -23, -36, -32,
        -33, -28, -22, -43,  -5, -32, -20, -41
    },
    {
        -74, -35, -18, -18, -11,  15,   4, -17,
        -12,  17,  14,  17,  17,  38,  23,  11,
         10,  17,  23,  15,  20,  45,  44,  13,
         -8,  22,  24,  27,  26,  33,  26,   3,
        -18,  -4,  21,  24,  27,  23,   9, -11,
        -19,  -3,  11,  21,  23,  16,   7,  -9,
        -27, -11,   4,  13,  14,   4,  -5, -17,
        -53, -34, -21, -11, -28, -14, -24, -43
    }
};

constexpr int PASSED_PAWN_MG[8] = { 0, 5, 10, 22, 40, 70, 115, 0 };
constexpr int PASSED_PAWN_EG[8] = { 0, 10, 20, 42, 76, 125, 195, 0 };
constexpr int PASSED_FREE_MG[8] = { 0, 0, 2, 5, 10, 18, 30, 0 };
constexpr int PASSED_FREE_EG[8] = { 0, 0, 4, 10, 20, 36, 60, 0 };
constexpr int CONNECTED_PAWN_MG[8] = { 0, 0, 4, 8, 12, 20, 32, 0 };
constexpr int CONNECTED_PAWN_EG[8] = { 0, 0, 4, 6, 10, 18, 30, 0 };
constexpr int ISOLATED_PAWN_MG = 10;
constexpr int ISOLATED_PAWN_EG = 15;
constexpr int DOUBLED_PAWN_MG = 14;
constexpr int DOUBLED_PAWN_EG = 14;
constexpr int BISHOP_PAIR_MG = 34;
constexpr int BISHOP_PAIR_EG = 54;
constexpr int ROOK_OPEN_FILE_MG = 26;
constexpr int ROOK_OPEN_FILE_EG = 8;
constexpr int ROOK_SEMI_OPEN_MG = 13;
constexpr int ROOK_SEMI_OPEN_EG = 6;
constexpr int ROOK_ON_7TH_MG = 18;
constexpr int ROOK_ON_7TH_EG = 32;
constexpr int ROOK_BATTERY_MG = 10;
constexpr int ROOK_BATTERY_EG = 6;
constexpr int KNIGHT_OUTPOST_MG = 24;
constexpr int KNIGHT_OUTPOST_EG = 14;
constexpr int KING_SHIELD_BONUS = 15;
constexpr int KING_OPEN_FILE_PENALTY = 16;
constexpr int KING_SEMI_OPEN_FILE_PENALTY = 6;
constexpr int PAWN_THREAT_MINOR_MG = 12;
constexpr int PAWN_THREAT_MINOR_EG = 6;
constexpr int TEMPO_BONUS = 11;

// Concave piece mobility tables (indexed by safe mobility count)
constexpr int KNIGHT_MOB_MG[9] = { -24, -10, 0, 8, 14, 19, 23, 26, 28 };
constexpr int KNIGHT_MOB_EG[9] = { -26, -12, 0, 8, 15, 20, 24, 27, 29 };
constexpr int BISHOP_MOB_MG[14] = { -26, -12, -2, 6, 13, 19, 24, 28, 31, 34, 36, 38, 39, 40 };
constexpr int BISHOP_MOB_EG[14] = { -28, -14, -2, 7, 14, 20, 25, 29, 32, 35, 37, 39, 40, 41 };
constexpr int ROOK_MOB_MG[15] = { -16, -8, -2, 3, 7, 11, 14, 17, 19, 21, 23, 24, 25, 26, 27 };
constexpr int ROOK_MOB_EG[15] = { -22, -10, -2, 5, 11, 16, 21, 25, 28, 31, 34, 36, 38, 39, 40 };
constexpr int QUEEN_MOB_MG[28] = {
    -14, -8, -4, -1, 1, 3, 5, 7, 9, 10, 12, 13, 14, 15,
     16, 17, 18, 19, 20, 20, 21, 21, 22, 22, 23, 23, 24, 24
};
constexpr int QUEEN_MOB_EG[28] = {
    -22, -12, -6, -1, 3, 7, 10, 13, 16, 19, 21, 23, 25, 27,
     29, 31, 32, 34, 35, 36, 37, 38, 39, 40, 41, 41, 42, 42
};

constexpr Bitboard LIGHT_SQUARES_BB = 0x55AA55AA55AA55AAULL;

inline int chebyshev_dist(int a, int b) {
    return std::max(std::abs(file_of(a) - file_of(b)), std::abs(rank_of(a) - rank_of(b)));
}

inline int center_manhattan_dist(int sq) {
    int f = file_of(sq);
    int r = rank_of(sq);
    int df = std::max(3 - f, f - 4);
    int dr = std::max(3 - r, r - 4);
    return df + dr;
}

struct EvalMasks {
    Bitboard passed_mask[COLOR_NB][SQUARE_NB]{};
    Bitboard outpost_mask[COLOR_NB][SQUARE_NB]{};
    Bitboard adjacent_files[8]{};

    EvalMasks() {
        for (int f = 0; f < 8; ++f) {
            Bitboard adj = 0;
            if (f > 0) adj |= (FILE_A_BB << (f - 1));
            if (f < 7) adj |= (FILE_A_BB << (f + 1));
            adjacent_files[f] = adj;
        }
        for (int sq = 0; sq < SQUARE_NB; ++sq) {
            int f = file_of(sq);
            int r = rank_of(sq);
            Bitboard span = (FILE_A_BB << f) | adjacent_files[f];
            Bitboard w_ahead = 0, b_ahead = 0;
            for (int rr = r + 1; rr < 8; ++rr) w_ahead |= (RANK_1_BB << (rr * 8));
            for (int rr = r - 1; rr >= 0; --rr) b_ahead |= (RANK_1_BB << (rr * 8));
            passed_mask[WHITE][sq] = span & w_ahead;
            passed_mask[BLACK][sq] = span & b_ahead;
            outpost_mask[WHITE][sq] = adjacent_files[f] & w_ahead;
            outpost_mask[BLACK][sq] = adjacent_files[f] & b_ahead;
        }
    }
};

const EvalMasks MASKS;

// Thread-local Pawn Structure Hash Table (lockless, zero contention in Lazy SMP)
constexpr size_t PAWN_TT_SIZE = 16384;
constexpr size_t PAWN_TT_MASK = PAWN_TT_SIZE - 1;

struct PawnTTEntry {
    Key key = 0;
    int16_t mg = 0;
    int16_t eg = 0;
    Bitboard passed[COLOR_NB]{};
    Bitboard pawn_att[COLOR_NB]{};
};

thread_local PawnTTEntry PAWN_TT[PAWN_TT_SIZE];

Bitboard pawn_attacks_bb(Bitboard pawns, Color c) {
    if (c == WHITE) {
        return ((pawns & ~FILE_A_BB) << 7) | ((pawns & ~FILE_H_BB) << 9);
    }
    return ((pawns & ~FILE_A_BB) >> 9) | ((pawns & ~FILE_H_BB) >> 7);
}

const PawnTTEntry& eval_pawns(const Board& board) {
    Key pkey = board.pawn_hash();
    PawnTTEntry& entry = PAWN_TT[pkey & PAWN_TT_MASK];
    if (entry.key == pkey && pkey != 0) {
        return entry;
    }

    Bitboard pawns[COLOR_NB] = {
        board.piece_bb(WHITE, PAWN),
        board.piece_bb(BLACK, PAWN)
    };
    Bitboard att[COLOR_NB] = {
        pawn_attacks_bb(pawns[WHITE], WHITE),
        pawn_attacks_bb(pawns[BLACK], BLACK)
    };

    int mg[COLOR_NB] = {0, 0};
    int eg[COLOR_NB] = {0, 0};
    Bitboard passed[COLOR_NB] = {0, 0};

    for (int c = 0; c < COLOR_NB; ++c) {
        Color color = static_cast<Color>(c);
        Color them = ~color;
        Bitboard phalanx = ((pawns[c] & ~FILE_A_BB) >> 1) | ((pawns[c] & ~FILE_H_BB) << 1);

        Bitboard bb = pawns[c];
        while (bb) {
            int sq = pop_lsb(bb);
            int idx = (color == WHITE) ? (sq ^ 56) : sq;
            int rel_rank = (color == WHITE) ? rank_of(sq) : (7 - rank_of(sq));
            mg[c] += MG_VALUE[PAWN] + MG_PST[PAWN][idx];
            eg[c] += EG_VALUE[PAWN] + EG_PST[PAWN][idx];

            if ((MASKS.passed_mask[c][sq] & pawns[them]) == 0) {
                passed[c] |= sq_bb(sq);
                mg[c] += PASSED_PAWN_MG[rel_rank];
                eg[c] += PASSED_PAWN_EG[rel_rank];
            }
            if ((MASKS.adjacent_files[file_of(sq)] & pawns[c]) == 0) {
                mg[c] -= ISOLATED_PAWN_MG;
                eg[c] -= ISOLATED_PAWN_EG;
            } else if ((sq_bb(sq) & (att[c] | phalanx)) != 0) {
                mg[c] += CONNECTED_PAWN_MG[rel_rank];
                eg[c] += CONNECTED_PAWN_EG[rel_rank];
            }
        }
    }

    // Doubled pawns
    for (int f = 0; f < 8; ++f) {
        Bitboard file_mask = FILE_A_BB << f;
        int wp = popcount(pawns[WHITE] & file_mask);
        int bp = popcount(pawns[BLACK] & file_mask);
        if (wp > 1) {
            mg[WHITE] -= DOUBLED_PAWN_MG * (wp - 1);
            eg[WHITE] -= DOUBLED_PAWN_EG * (wp - 1);
        }
        if (bp > 1) {
            mg[BLACK] -= DOUBLED_PAWN_MG * (bp - 1);
            eg[BLACK] -= DOUBLED_PAWN_EG * (bp - 1);
        }
    }

    entry.key = pkey;
    entry.mg = static_cast<int16_t>(mg[WHITE] - mg[BLACK]);
    entry.eg = static_cast<int16_t>(eg[WHITE] - eg[BLACK]);
    entry.passed[WHITE] = passed[WHITE];
    entry.passed[BLACK] = passed[BLACK];
    entry.pawn_att[WHITE] = att[WHITE];
    entry.pawn_att[BLACK] = att[BLACK];
    return entry;
}

} // namespace

int evaluate(const Board& board) {
    const PawnTTEntry& ptt = eval_pawns(board);

    int mg[COLOR_NB] = {ptt.mg, 0};
    int eg[COLOR_NB] = {ptt.eg, 0};
    int phase = 0;

    Bitboard all_occ = board.all_occ();
    Bitboard pawns[COLOR_NB] = {
        board.piece_bb(WHITE, PAWN),
        board.piece_bb(BLACK, PAWN)
    };

    int ksq[COLOR_NB] = { board.king_sq(WHITE), board.king_sq(BLACK) };
    Bitboard king_zone[COLOR_NB] = {
        attacks::KING_ATTACKS[ksq[WHITE]] | sq_bb(ksq[WHITE]),
        attacks::KING_ATTACKS[ksq[BLACK]] | sq_bb(ksq[BLACK])
    };

    int king_attack_units[COLOR_NB] = {0, 0};
    int king_attackers[COLOR_NB] = {0, 0};

    for (int c = 0; c < COLOR_NB; ++c) {
        Color color = static_cast<Color>(c);
        Color them = ~color;
        Bitboard us_occ = board.color_bb(color);
        Bitboard safe_mob_mask = ~(us_occ | ptt.pawn_att[them]);
        Bitboard enemy_kzone = king_zone[them];

        // Pawn threats on enemy minor pieces (using cached pawn attacks)
        Bitboard enemy_minors = board.piece_bb(them, KNIGHT) | board.piece_bb(them, BISHOP);
        int minor_threats = popcount(ptt.pawn_att[c] & enemy_minors);
        mg[c] += minor_threats * PAWN_THREAT_MINOR_MG;
        eg[c] += minor_threats * PAWN_THREAT_MINOR_EG;

        // Endgame king proximity & unblocked bonus for passed pawns (using cached passed bitboard)
        Bitboard passed = ptt.passed[c];
        while (passed) {
            int sq = pop_lsb(passed);
            int rel_rank = (color == WHITE) ? rank_of(sq) : (7 - rank_of(sq));
            int push_sq = (color == WHITE) ? (sq + 8) : (sq - 8);
            if ((all_occ & sq_bb(push_sq)) == 0) {
                mg[c] += PASSED_FREE_MG[rel_rank];
                eg[c] += PASSED_FREE_EG[rel_rank];
            }
            if (rel_rank >= 4) {
                eg[c] += (chebyshev_dist(ksq[them], sq) * 5 - chebyshev_dist(ksq[c], sq) * 2) * (rel_rank - 3);
            }
        }

        // Knights
        Bitboard bb = board.piece_bb(color, KNIGHT);
        while (bb) {
            int sq = pop_lsb(bb);
            int idx = (color == WHITE) ? (sq ^ 56) : sq;
            mg[c] += MG_VALUE[KNIGHT] + MG_PST[KNIGHT][idx];
            eg[c] += EG_VALUE[KNIGHT] + EG_PST[KNIGHT][idx];
            phase += PHASE_WEIGHT[KNIGHT];

            Bitboard att = attacks::KNIGHT_ATTACKS[sq];
            int mob = popcount(att & safe_mob_mask);
            mg[c] += KNIGHT_MOB_MG[mob];
            eg[c] += KNIGHT_MOB_EG[mob];

            if (att & enemy_kzone) {
                ++king_attackers[c];
                king_attack_units[c] += 2 * popcount(att & enemy_kzone);
            }

            int rel_rank = (color == WHITE) ? rank_of(sq) : (7 - rank_of(sq));
            if (rel_rank >= 3 && rel_rank <= 5 &&
                (sq_bb(sq) & ptt.pawn_att[c]) &&
                (MASKS.outpost_mask[c][sq] & pawns[them]) == 0) {
                mg[c] += KNIGHT_OUTPOST_MG;
                eg[c] += KNIGHT_OUTPOST_EG;
            }
        }

        // Bishops
        bb = board.piece_bb(color, BISHOP);
        int bishop_cnt = 0;
        while (bb) {
            ++bishop_cnt;
            int sq = pop_lsb(bb);
            int idx = (color == WHITE) ? (sq ^ 56) : sq;
            mg[c] += MG_VALUE[BISHOP] + MG_PST[BISHOP][idx];
            eg[c] += EG_VALUE[BISHOP] + EG_PST[BISHOP][idx];
            phase += PHASE_WEIGHT[BISHOP];

            Bitboard att = attacks::bishop_attacks(sq, all_occ);
            int mob = popcount(att & safe_mob_mask);
            mg[c] += BISHOP_MOB_MG[mob];
            eg[c] += BISHOP_MOB_EG[mob];

            if (att & enemy_kzone) {
                ++king_attackers[c];
                king_attack_units[c] += 2 * popcount(att & enemy_kzone);
            }
        }
        if (bishop_cnt >= 2) {
            mg[c] += BISHOP_PAIR_MG;
            eg[c] += BISHOP_PAIR_EG;
        }

        // Rooks
        Bitboard rooks_bb = board.piece_bb(color, ROOK);
        bb = rooks_bb;
        while (bb) {
            int sq = pop_lsb(bb);
            int idx = (color == WHITE) ? (sq ^ 56) : sq;
            mg[c] += MG_VALUE[ROOK] + MG_PST[ROOK][idx];
            eg[c] += EG_VALUE[ROOK] + EG_PST[ROOK][idx];
            phase += PHASE_WEIGHT[ROOK];

            Bitboard att = attacks::rook_attacks(sq, all_occ);
            int mob = popcount(att & safe_mob_mask);
            mg[c] += ROOK_MOB_MG[mob];
            eg[c] += ROOK_MOB_EG[mob];

            Bitboard file_mask = FILE_A_BB << file_of(sq);
            if ((pawns[c] & file_mask) == 0) {
                if ((pawns[them] & file_mask) == 0) {
                    mg[c] += ROOK_OPEN_FILE_MG;
                    eg[c] += ROOK_OPEN_FILE_EG;
                } else {
                    mg[c] += ROOK_SEMI_OPEN_MG;
                    eg[c] += ROOK_SEMI_OPEN_EG;
                }
            }

            int rel_rank = (color == WHITE) ? rank_of(sq) : (7 - rank_of(sq));
            if (rel_rank == 6) {
                mg[c] += ROOK_ON_7TH_MG;
                eg[c] += ROOK_ON_7TH_EG;
            }
            if (att & enemy_kzone) {
                ++king_attackers[c];
                king_attack_units[c] += 3 * popcount(att & enemy_kzone);
            }
        }
        // Rook battery (doubled rooks on the same file)
        if (popcount(rooks_bb) >= 2) {
            int sq1 = lsb(rooks_bb);
            int sq2 = lsb(rooks_bb & (rooks_bb - 1));
            if (file_of(sq1) == file_of(sq2)) {
                mg[c] += ROOK_BATTERY_MG;
                eg[c] += ROOK_BATTERY_EG;
            }
        }

        // Queens
        bb = board.piece_bb(color, QUEEN);
        while (bb) {
            int sq = pop_lsb(bb);
            int idx = (color == WHITE) ? (sq ^ 56) : sq;
            mg[c] += MG_VALUE[QUEEN] + MG_PST[QUEEN][idx];
            eg[c] += EG_VALUE[QUEEN] + EG_PST[QUEEN][idx];
            phase += PHASE_WEIGHT[QUEEN];

            Bitboard att = attacks::queen_attacks(sq, all_occ);
            int mob = popcount(att & safe_mob_mask);
            mg[c] += QUEEN_MOB_MG[mob];
            eg[c] += QUEEN_MOB_EG[mob];

            if (att & enemy_kzone) {
                ++king_attackers[c];
                king_attack_units[c] += 4 * popcount(att & enemy_kzone);
            }
        }

        // King PST + pawn shield
        int kidx = (color == WHITE) ? (ksq[c] ^ 56) : ksq[c];
        mg[c] += MG_PST[KING][kidx];
        eg[c] += EG_PST[KING][kidx];

        if (color == WHITE && rank_of(ksq[WHITE]) <= 1) {
            Bitboard shield = (attacks::KING_ATTACKS[ksq[WHITE]] & (RANK_2_BB | RANK_3_BB)) & pawns[WHITE];
            mg[WHITE] += popcount(shield) * KING_SHIELD_BONUS;
        } else if (color == BLACK && rank_of(ksq[BLACK]) >= 6) {
            Bitboard shield = (attacks::KING_ATTACKS[ksq[BLACK]] & (RANK_7_BB | RANK_6_BB)) & pawns[BLACK];
            mg[BLACK] += popcount(shield) * KING_SHIELD_BONUS;
        }

        if ((board.piece_bb(them, QUEEN) | board.piece_bb(them, ROOK)) != 0) {
            Bitboard kfile = FILE_A_BB << file_of(ksq[c]);
            if ((pawns[c] & kfile) == 0) {
                mg[c] -= ((pawns[them] & kfile) == 0) ? KING_OPEN_FILE_PENALTY : KING_SEMI_OPEN_FILE_PENALTY;
            }
        }
    }

    // Quadratic king-safety pressure (middlegame)
    for (int c = 0; c < COLOR_NB; ++c) {
        if (king_attackers[c] >= 2) {
            int u = std::min(king_attack_units[c], 20);
            mg[c] += (u * u) / 2;
        }
    }

    int mg_phase = std::min(phase, MAX_PHASE);
    int eg_phase = MAX_PHASE - mg_phase;

    int mg_score = mg[WHITE] - mg[BLACK];
    int eg_score = eg[WHITE] - eg[BLACK];

    // Endgame mop-up bonus for clearly winning low-material endgames
    if (phase <= 6 && std::abs(eg_score) >= 350) {
        Color winner = (eg_score > 0) ? WHITE : BLACK;
        Color loser = ~winner;
        int mopup = center_manhattan_dist(ksq[loser]) * 10 + (14 - chebyshev_dist(ksq[winner], ksq[loser])) * 4;
        eg_score += (winner == WHITE) ? mopup : -mopup;
    }

    int score = (mg_score * mg_phase + eg_score * eg_phase) / MAX_PHASE;

    // Opposite-colored bishop endgame drawishness scaling
    if (phase == 2 &&
        popcount(board.piece_bb(WHITE, BISHOP)) == 1 &&
        popcount(board.piece_bb(BLACK, BISHOP)) == 1) {
        bool wb_light = (board.piece_bb(WHITE, BISHOP) & LIGHT_SQUARES_BB) != 0;
        bool bb_light = (board.piece_bb(BLACK, BISHOP) & LIGHT_SQUARES_BB) != 0;
        if (wb_light != bb_light) {
            score = (score * 7) / 10;
        }
    }

    return (board.side() == WHITE ? score : -score) + TEMPO_BONUS;
}

} // namespace chess
