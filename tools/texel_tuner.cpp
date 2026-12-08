#include "bitboard.hpp"
#include "board.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "search.hpp"
#include "zobrist.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace chess;

namespace {

constexpr int MAX_PHASE = 24;
constexpr int PHASE_WEIGHT[PIECE_TYPE_NB] = {0, 1, 1, 2, 4, 0};
constexpr Bitboard LIGHT_SQUARES_BB = 0x55AA55AA55AA55AAULL;

// Fixed PeSTO Piece-Square Tables (kept fixed as positional base during scalar Texel tuning)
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
        -14, -21, -11,  -8,  -7,  -9, -17, -24,
         -8,  -4,   7, -12,  -3, -13,  -4, -14,
          2,  -8,   0,  -1,  -2,   6,   0,   4,
         -3,   9,  12,   9,  14,  10,   3,   2,
         -6,   3,  13,  19,   7,  10,  -3,  -9,
        -12,  -3,   8,  10,  13,   3,  -7, -15,
        -14, -18,  -7,  -1,   4,  -9, -15, -27,
        -23,  -9, -23,  -5,  -9, -16,  -5, -17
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

struct Masks {
    Bitboard passed_mask[COLOR_NB][SQUARE_NB]{};
    Bitboard outpost_mask[COLOR_NB][SQUARE_NB]{};
    Bitboard adjacent_files[8]{};

    Masks() {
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

const Masks MASKS;

Bitboard pawn_attacks_bb(Bitboard pawns, Color c) {
    if (c == WHITE) {
        return ((pawns & ~FILE_A_BB) << 7) | ((pawns & ~FILE_H_BB) << 9);
    }
    return ((pawns & ~FILE_A_BB) >> 9) | ((pawns & ~FILE_H_BB) >> 7);
}

inline int chebyshev_dist(int a, int b) {
    return std::max(std::abs(file_of(a) - file_of(b)), std::abs(rank_of(a) - rank_of(b)));
}

// Tunable scalar features (each has an MG and EG parameter, except TEMPO which is phase-independent)
enum FeatureId : int {
    F_MAT_PAWN = 0,
    F_MAT_KNIGHT,
    F_MAT_BISHOP,
    F_MAT_ROOK,
    F_MAT_QUEEN,
    F_PASSED_R1,
    F_PASSED_R2,
    F_PASSED_R3,
    F_PASSED_R4,
    F_PASSED_R5,
    F_PASSED_R6,
    F_CONN_R2,
    F_CONN_R3,
    F_CONN_R4,
    F_CONN_R5,
    F_CONN_R6,
    F_ISOLATED,
    F_DOUBLED,
    F_BISHOP_PAIR,
    F_ROOK_OPEN,
    F_ROOK_SEMI_OPEN,
    F_ROOK_7TH,
    F_ROOK_BATTERY,
    F_KNIGHT_OUTPOST,
    F_KING_SHIELD,
    F_KING_OPEN_FILE,
    F_KING_SEMI_OPEN_FILE,
    F_MOB_KNIGHT,
    F_MOB_BISHOP,
    F_MOB_ROOK,
    F_MOB_QUEEN,
    F_PAWN_THREAT_MINOR,
    F_PAWN_THREAT_ROOK,
    F_PAWN_THREAT_QUEEN,
    NUM_PAIR_FEATURES
};

// Total parameters: 2 * NUM_PAIR_FEATURES (MG, EG) + 1 (TEMPO)
constexpr int NUM_PARAMS = 2 * NUM_PAIR_FEATURES + 1;
constexpr int P_TEMPO = 2 * NUM_PAIR_FEATURES;

inline int mg_idx(FeatureId f) { return 2 * f; }
inline int eg_idx(FeatureId f) { return 2 * f + 1; }

struct SparseTerm {
    int idx;
    double coeff;
};

struct TrainingEntry {
    std::vector<SparseTerm> terms;
    double base_eval = 0.0; // Fixed PST + nonlinear king safety + passed-king proximity (scaled)
    double result = 0.5;    // 1.0 = White win, 0.5 = Draw, 0.0 = Black win
};

std::vector<double> default_weights() {
    std::vector<double> w(NUM_PARAMS, 0.0);
    w[mg_idx(F_MAT_PAWN)] = 82;      w[eg_idx(F_MAT_PAWN)] = 94;
    w[mg_idx(F_MAT_KNIGHT)] = 337;   w[eg_idx(F_MAT_KNIGHT)] = 281;
    w[mg_idx(F_MAT_BISHOP)] = 365;   w[eg_idx(F_MAT_BISHOP)] = 297;
    w[mg_idx(F_MAT_ROOK)] = 477;     w[eg_idx(F_MAT_ROOK)] = 512;
    w[mg_idx(F_MAT_QUEEN)] = 1025;   w[eg_idx(F_MAT_QUEEN)] = 936;

    w[mg_idx(F_PASSED_R1)] = 5;      w[eg_idx(F_PASSED_R1)] = 10;
    w[mg_idx(F_PASSED_R2)] = 10;     w[eg_idx(F_PASSED_R2)] = 20;
    w[mg_idx(F_PASSED_R3)] = 22;     w[eg_idx(F_PASSED_R3)] = 40;
    w[mg_idx(F_PASSED_R4)] = 40;     w[eg_idx(F_PASSED_R4)] = 75;
    w[mg_idx(F_PASSED_R5)] = 70;     w[eg_idx(F_PASSED_R5)] = 125;
    w[mg_idx(F_PASSED_R6)] = 115;    w[eg_idx(F_PASSED_R6)] = 195;

    w[mg_idx(F_CONN_R2)] = 4;        w[eg_idx(F_CONN_R2)] = 3;
    w[mg_idx(F_CONN_R3)] = 8;        w[eg_idx(F_CONN_R3)] = 6;
    w[mg_idx(F_CONN_R4)] = 12;       w[eg_idx(F_CONN_R4)] = 10;
    w[mg_idx(F_CONN_R5)] = 20;       w[eg_idx(F_CONN_R5)] = 18;
    w[mg_idx(F_CONN_R6)] = 32;       w[eg_idx(F_CONN_R6)] = 30;

    w[mg_idx(F_ISOLATED)] = -10;     w[eg_idx(F_ISOLATED)] = -16;
    w[mg_idx(F_DOUBLED)] = -12;      w[eg_idx(F_DOUBLED)] = -12;
    w[mg_idx(F_BISHOP_PAIR)] = 32;   w[eg_idx(F_BISHOP_PAIR)] = 48;
    w[mg_idx(F_ROOK_OPEN)] = 22;     w[eg_idx(F_ROOK_OPEN)] = 10;
    w[mg_idx(F_ROOK_SEMI_OPEN)] = 11; w[eg_idx(F_ROOK_SEMI_OPEN)] = 5;
    w[mg_idx(F_ROOK_7TH)] = 18;      w[eg_idx(F_ROOK_7TH)] = 30;
    w[mg_idx(F_ROOK_BATTERY)] = 0;   w[eg_idx(F_ROOK_BATTERY)] = 0;
    w[mg_idx(F_KNIGHT_OUTPOST)] = 24; w[eg_idx(F_KNIGHT_OUTPOST)] = 14;
    w[mg_idx(F_KING_SHIELD)] = 13;   w[eg_idx(F_KING_SHIELD)] = 0;
    w[mg_idx(F_KING_OPEN_FILE)] = 0; w[eg_idx(F_KING_OPEN_FILE)] = 0;
    w[mg_idx(F_KING_SEMI_OPEN_FILE)] = 0; w[eg_idx(F_KING_SEMI_OPEN_FILE)] = 0;

    w[mg_idx(F_MOB_KNIGHT)] = 4;     w[eg_idx(F_MOB_KNIGHT)] = 4;
    w[mg_idx(F_MOB_BISHOP)] = 4;     w[eg_idx(F_MOB_BISHOP)] = 4;
    w[mg_idx(F_MOB_ROOK)] = 2;       w[eg_idx(F_MOB_ROOK)] = 3;
    w[mg_idx(F_MOB_QUEEN)] = 1;      w[eg_idx(F_MOB_QUEEN)] = 2;

    w[mg_idx(F_PAWN_THREAT_MINOR)] = 0;  w[eg_idx(F_PAWN_THREAT_MINOR)] = 0;
    w[mg_idx(F_PAWN_THREAT_ROOK)] = 0;   w[eg_idx(F_PAWN_THREAT_ROOK)] = 0;
    w[mg_idx(F_PAWN_THREAT_QUEEN)] = 0;  w[eg_idx(F_PAWN_THREAT_QUEEN)] = 0;

    w[P_TEMPO] = 12;
    return w;
}

TrainingEntry extract_features(const Board& board, double result) {
    int feat[NUM_PAIR_FEATURES]{};
    int mg_base[COLOR_NB] = {0, 0};
    int eg_base[COLOR_NB] = {0, 0};
    int phase = 0;

    Bitboard all_occ = board.all_occ();
    Bitboard pawns[COLOR_NB] = {
        board.piece_bb(WHITE, PAWN),
        board.piece_bb(BLACK, PAWN)
    };
    Bitboard pawn_att[COLOR_NB] = {
        pawn_attacks_bb(pawns[WHITE], WHITE),
        pawn_attacks_bb(pawns[BLACK], BLACK)
    };

    int ksq[COLOR_NB] = {board.king_sq(WHITE), board.king_sq(BLACK)};
    Bitboard king_zone[COLOR_NB] = {
        attacks::KING_ATTACKS[ksq[WHITE]] | sq_bb(ksq[WHITE]),
        attacks::KING_ATTACKS[ksq[BLACK]] | sq_bb(ksq[BLACK])
    };
    int king_attack_units[COLOR_NB] = {0, 0};
    int king_attackers[COLOR_NB] = {0, 0};

    for (int c = 0; c < COLOR_NB; ++c) {
        Color color = static_cast<Color>(c);
        Color them = ~color;
        int sign = (color == WHITE) ? 1 : -1;
        Bitboard us_occ = board.color_bb(color);
        Bitboard safe_mob_mask = ~(us_occ | pawn_att[them]);
        Bitboard enemy_kzone = king_zone[them];

        // Pawns
        Bitboard phalanx = ((pawns[c] & ~FILE_A_BB) >> 1) | ((pawns[c] & ~FILE_H_BB) << 1);
        Bitboard bb = pawns[c];
        while (bb) {
            int sq = pop_lsb(bb);
            int idx = (color == WHITE) ? (sq ^ 56) : sq;
            int rel_rank = (color == WHITE) ? rank_of(sq) : (7 - rank_of(sq));
            feat[F_MAT_PAWN] += sign;
            mg_base[c] += MG_PST[PAWN][idx];
            eg_base[c] += EG_PST[PAWN][idx];

            if ((MASKS.passed_mask[c][sq] & pawns[them]) == 0) {
                if (rel_rank >= 1 && rel_rank <= 6) {
                    feat[F_PASSED_R1 + (rel_rank - 1)] += sign;
                }
                if (rel_rank >= 4) {
                    eg_base[c] += (chebyshev_dist(ksq[them], sq) * 5 - chebyshev_dist(ksq[c], sq) * 2) * (rel_rank - 3);
                }
            }
            if ((MASKS.adjacent_files[file_of(sq)] & pawns[c]) == 0) {
                feat[F_ISOLATED] += sign;
            } else if ((sq_bb(sq) & (pawn_att[c] | phalanx)) != 0) {
                if (rel_rank >= 2 && rel_rank <= 6) {
                    feat[F_CONN_R2 + (rel_rank - 2)] += sign;
                }
            }
        }

        // Doubled pawns
        for (int f = 0; f < 8; ++f) {
            int cnt = popcount(pawns[c] & (FILE_A_BB << f));
            if (cnt > 1) feat[F_DOUBLED] += sign * (cnt - 1);
        }

        // Pawn threats on enemy pieces
        Bitboard enemy_minors = board.piece_bb(them, KNIGHT) | board.piece_bb(them, BISHOP);
        feat[F_PAWN_THREAT_MINOR] += sign * popcount(pawn_att[c] & enemy_minors);
        feat[F_PAWN_THREAT_ROOK] += sign * popcount(pawn_att[c] & board.piece_bb(them, ROOK));
        feat[F_PAWN_THREAT_QUEEN] += sign * popcount(pawn_att[c] & board.piece_bb(them, QUEEN));

        // Knights
        bb = board.piece_bb(color, KNIGHT);
        while (bb) {
            int sq = pop_lsb(bb);
            int idx = (color == WHITE) ? (sq ^ 56) : sq;
            feat[F_MAT_KNIGHT] += sign;
            mg_base[c] += MG_PST[KNIGHT][idx];
            eg_base[c] += EG_PST[KNIGHT][idx];
            phase += PHASE_WEIGHT[KNIGHT];

            Bitboard att = attacks::KNIGHT_ATTACKS[sq];
            feat[F_MOB_KNIGHT] += sign * popcount(att & safe_mob_mask);
            if (att & enemy_kzone) {
                ++king_attackers[c];
                king_attack_units[c] += 2 * popcount(att & enemy_kzone);
            }
            int rel_rank = (color == WHITE) ? rank_of(sq) : (7 - rank_of(sq));
            if (rel_rank >= 3 && rel_rank <= 5 &&
                (sq_bb(sq) & pawn_att[c]) &&
                (MASKS.outpost_mask[c][sq] & pawns[them]) == 0) {
                feat[F_KNIGHT_OUTPOST] += sign;
            }
        }

        // Bishops
        bb = board.piece_bb(color, BISHOP);
        int bishop_cnt = 0;
        while (bb) {
            ++bishop_cnt;
            int sq = pop_lsb(bb);
            int idx = (color == WHITE) ? (sq ^ 56) : sq;
            feat[F_MAT_BISHOP] += sign;
            mg_base[c] += MG_PST[BISHOP][idx];
            eg_base[c] += EG_PST[BISHOP][idx];
            phase += PHASE_WEIGHT[BISHOP];

            Bitboard att = attacks::bishop_attacks(sq, all_occ);
            feat[F_MOB_BISHOP] += sign * popcount(att & safe_mob_mask);
            if (att & enemy_kzone) {
                ++king_attackers[c];
                king_attack_units[c] += 2 * popcount(att & enemy_kzone);
            }
        }
        if (bishop_cnt >= 2) feat[F_BISHOP_PAIR] += sign;

        // Rooks
        Bitboard rooks_bb = board.piece_bb(color, ROOK);
        bb = rooks_bb;
        while (bb) {
            int sq = pop_lsb(bb);
            int idx = (color == WHITE) ? (sq ^ 56) : sq;
            feat[F_MAT_ROOK] += sign;
            mg_base[c] += MG_PST[ROOK][idx];
            eg_base[c] += EG_PST[ROOK][idx];
            phase += PHASE_WEIGHT[ROOK];

            Bitboard att = attacks::rook_attacks(sq, all_occ);
            feat[F_MOB_ROOK] += sign * popcount(att & safe_mob_mask);

            Bitboard file_mask = FILE_A_BB << file_of(sq);
            if ((pawns[c] & file_mask) == 0) {
                if ((pawns[them] & file_mask) == 0) feat[F_ROOK_OPEN] += sign;
                else feat[F_ROOK_SEMI_OPEN] += sign;
            }
            int rel_rank = (color == WHITE) ? rank_of(sq) : (7 - rank_of(sq));
            if (rel_rank == 6) feat[F_ROOK_7TH] += sign;

            if (att & enemy_kzone) {
                ++king_attackers[c];
                king_attack_units[c] += 3 * popcount(att & enemy_kzone);
            }
        }
        // Rook battery (two rooks on the same file)
        if (popcount(rooks_bb) >= 2) {
            int sq1 = lsb(rooks_bb);
            int sq2 = lsb(rooks_bb & (rooks_bb - 1));
            if (file_of(sq1) == file_of(sq2)) {
                feat[F_ROOK_BATTERY] += sign;
            }
        }

        // Queens
        bb = board.piece_bb(color, QUEEN);
        while (bb) {
            int sq = pop_lsb(bb);
            int idx = (color == WHITE) ? (sq ^ 56) : sq;
            feat[F_MAT_QUEEN] += sign;
            mg_base[c] += MG_PST[QUEEN][idx];
            eg_base[c] += EG_PST[QUEEN][idx];
            phase += PHASE_WEIGHT[QUEEN];

            Bitboard att = attacks::queen_attacks(sq, all_occ);
            feat[F_MOB_QUEEN] += sign * popcount(att & safe_mob_mask);
            if (att & enemy_kzone) {
                ++king_attackers[c];
                king_attack_units[c] += 4 * popcount(att & enemy_kzone);
            }
        }

        // King PST + shield + open/semi-open file
        int kidx = (color == WHITE) ? (ksq[c] ^ 56) : ksq[c];
        mg_base[c] += MG_PST[KING][kidx];
        eg_base[c] += EG_PST[KING][kidx];

        if (color == WHITE && rank_of(ksq[WHITE]) <= 1) {
            Bitboard shield = (attacks::KING_ATTACKS[ksq[WHITE]] & (RANK_2_BB | RANK_3_BB)) & pawns[WHITE];
            feat[F_KING_SHIELD] += popcount(shield);
        } else if (color == BLACK && rank_of(ksq[BLACK]) >= 6) {
            Bitboard shield = (attacks::KING_ATTACKS[ksq[BLACK]] & (RANK_7_BB | RANK_6_BB)) & pawns[BLACK];
            feat[F_KING_SHIELD] -= popcount(shield);
        }

        if ((board.piece_bb(them, QUEEN) | board.piece_bb(them, ROOK)) != 0) {
            Bitboard kfile = FILE_A_BB << file_of(ksq[c]);
            if ((pawns[c] & kfile) == 0) {
                if ((pawns[them] & kfile) == 0) feat[F_KING_OPEN_FILE] += sign;
                else feat[F_KING_SEMI_OPEN_FILE] += sign;
            }
        }
    }

    for (int c = 0; c < COLOR_NB; ++c) {
        if (king_attackers[c] >= 2) {
            int u = std::min(king_attack_units[c], 20);
            mg_base[c] += (u * u) / 2;
        }
    }

    int mg_phase = std::min(phase, MAX_PHASE);
    int eg_phase = MAX_PHASE - mg_phase;
    double mg_w = static_cast<double>(mg_phase) / MAX_PHASE;
    double eg_w = static_cast<double>(eg_phase) / MAX_PHASE;

    double scale = 1.0;
    if (phase == 2 &&
        popcount(board.piece_bb(WHITE, BISHOP)) == 1 &&
        popcount(board.piece_bb(BLACK, BISHOP)) == 1) {
        bool wb_light = (board.piece_bb(WHITE, BISHOP) & LIGHT_SQUARES_BB) != 0;
        bool bb_light = (board.piece_bb(BLACK, BISHOP) & LIGHT_SQUARES_BB) != 0;
        if (wb_light != bb_light) scale = 0.7;
    }

    TrainingEntry entry;
    entry.result = result;
    entry.base_eval = ((mg_base[WHITE] - mg_base[BLACK]) * mg_w +
                       (eg_base[WHITE] - eg_base[BLACK]) * eg_w) * scale;

    entry.terms.reserve(24);
    for (int f = 0; f < NUM_PAIR_FEATURES; ++f) {
        if (feat[f] == 0) continue;
        if (mg_phase > 0) {
            entry.terms.push_back({mg_idx(static_cast<FeatureId>(f)), feat[f] * mg_w * scale});
        }
        if (eg_phase > 0) {
            entry.terms.push_back({eg_idx(static_cast<FeatureId>(f)), feat[f] * eg_w * scale});
        }
    }
    entry.terms.push_back({P_TEMPO, board.side() == WHITE ? 1.0 : -1.0});
    return entry;
}

double eval_entry(const TrainingEntry& e, const std::vector<double>& w) {
    double s = e.base_eval;
    for (const auto& t : e.terms) {
        s += t.coeff * w[t.idx];
    }
    return s;
}

double sigmoid(double score, double K) {
    return 1.0 / (1.0 + std::exp(-K * score / 400.0));
}

double compute_mse(const std::vector<TrainingEntry>& data, const std::vector<double>& w, double K) {
    double sum = 0.0;
    for (const auto& e : data) {
        double p = sigmoid(eval_entry(e, w), K);
        double d = e.result - p;
        sum += d * d;
    }
    return sum / static_cast<double>(data.size());
}

double find_optimal_K(const std::vector<TrainingEntry>& data, const std::vector<double>& w) {
    double best_K = 1.0;
    double best_err = 1e9;
    for (double K = 0.5; K <= 2.5; K += 0.05) {
        double err = compute_mse(data, w, K);
        if (err < best_err) {
            best_err = err;
            best_K = K;
        }
    }
    // Fine search
    double lo = best_K - 0.05, hi = best_K + 0.05;
    for (double K = lo; K <= hi; K += 0.005) {
        double err = compute_mse(data, w, K);
        if (err < best_err) {
            best_err = err;
            best_K = K;
        }
    }
    return best_K;
}

void generate_selfplay_data(int num_games, int depth, int threads,
                            std::vector<TrainingEntry>& dataset,
                            const std::string& save_path) {
    std::atomic<int> games_done{0};
    std::mutex mtx;
    std::ofstream out;
    if (!save_path.empty()) out.open(save_path);

    auto worker = [&](int tid) {
        std::mt19937_64 rng(0xAE615C4E55ULL ^ (static_cast<uint64_t>(tid + 1) * 0x9E3779B97F4A7C15ULL));
        Searcher searcher(8, 1);

        while (true) {
            int g = games_done.fetch_add(1);
            if (g >= num_games) break;

            Board board;
            board.set_fen(Board::STARTPOS_FEN);
            searcher.clear_tt();

            // Play 6..8 random legal opening plies for diversity
            int rand_plies = 6 + static_cast<int>(rng() % 3);
            bool aborted = false;
            for (int p = 0; p < rand_plies; ++p) {
                MoveList legal;
                generate_legal(board, legal);
                if (legal.size() == 0) { aborted = true; break; }
                Move m = legal[rng() % legal.size()];
                UndoState u;
                board.make_move(m, u);
            }
            if (aborted) continue;

            struct RecordedPos {
                std::string fen;
                TrainingEntry entry;
            };
            std::vector<RecordedPos> game_positions;
            game_positions.reserve(120);

            int win_streak = 0;
            int draw_streak = 0;
            int adj_winner = 0; // 1 = White, -1 = Black, 0 = Draw
            bool finished = false;

            for (int ply = 0; ply < 220; ++ply) {
                MoveList legal;
                generate_legal(board, legal);
                if (legal.size() == 0) {
                    if (board.in_check()) {
                        adj_winner = (board.side() == WHITE) ? -1 : 1;
                    } else {
                        adj_winner = 0;
                    }
                    finished = true;
                    break;
                }
                if (board.is_repetition() || board.is_fifty_move_draw() || board.is_insufficient_material()) {
                    adj_winner = 0;
                    finished = true;
                    break;
                }

                SearchLimits lim;
                lim.max_depth = depth;
                lim.silent = true;
                SearchResult res = searcher.search(board, lim);
                if (res.best_move.is_null()) {
                    adj_winner = 0;
                    finished = true;
                    break;
                }

                int white_score = (board.side() == WHITE) ? res.score : -res.score;

                // Record quiet positions
                bool is_quiet = !res.best_move.is_capture() && !res.best_move.is_promotion() && !board.in_check();
                if (ply >= 4 && is_quiet && std::abs(white_score) < 1500) {
                    int static_w = (board.side() == WHITE) ? evaluate(board) : -evaluate(board);
                    if (std::abs(white_score - static_w) <= 90) {
                        RecordedPos rp;
                        if (!save_path.empty()) rp.fen = board.to_fen();
                        rp.entry = extract_features(board, 0.5);
                        game_positions.push_back(std::move(rp));
                    }
                }

                // Adjudication for fast self-play
                if (std::abs(white_score) >= 600) {
                    int side_win = (white_score > 0) ? 1 : -1;
                    if (win_streak * side_win > 0) win_streak += side_win;
                    else win_streak = side_win;
                    if (std::abs(win_streak) >= 5) {
                        adj_winner = side_win;
                        finished = true;
                        break;
                    }
                } else {
                    win_streak = 0;
                }

                if (ply >= 60 && std::abs(white_score) <= 15) {
                    ++draw_streak;
                    if (draw_streak >= 10) {
                        adj_winner = 0;
                        finished = true;
                        break;
                    }
                } else {
                    draw_streak = 0;
                }

                UndoState u;
                board.make_move(res.best_move, u);
            }

            if (!finished) adj_winner = 0;
            double final_res = (adj_winner == 1) ? 1.0 : (adj_winner == -1 ? 0.0 : 0.5);

            std::lock_guard<std::mutex> lk(mtx);
            for (auto& rp : game_positions) {
                rp.entry.result = final_res;
                if (out.is_open()) {
                    out << rp.fen << " | " << final_res << "\n";
                }
                dataset.push_back(std::move(rp.entry));
            }
            if ((g + 1) % 50 == 0 || g + 1 == num_games) {
                std::cout << "\rGenerated " << (g + 1) << "/" << num_games
                          << " games (" << dataset.size() << " quiet positions)..." << std::flush;
            }
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();
    std::cout << "\n";
}

bool load_dataset(const std::string& path, std::vector<TrainingEntry>& dataset) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        size_t sep = line.find('|');
        double res = 0.5;
        std::string fen;
        if (sep != std::string::npos) {
            fen = line.substr(0, sep);
            res = std::stod(line.substr(sep + 1));
        } else {
            // Support Zurichess-style EPD: <fen> c9 "1-0";
            size_t q1 = line.find('"');
            size_t q2 = (q1 != std::string::npos) ? line.find('"', q1 + 1) : std::string::npos;
            if (q1 == std::string::npos || q2 == std::string::npos) continue;
            fen = line.substr(0, line.find("c9"));
            std::string tag = line.substr(q1 + 1, q2 - q1 - 1);
            if (tag == "1-0") res = 1.0;
            else if (tag == "0-1") res = 0.0;
            else res = 0.5;
        }
        Board b;
        if (!b.set_fen(fen)) continue;
        dataset.push_back(extract_features(b, res));
    }
    return !dataset.empty();
}

void print_tuned_weights(const std::vector<double>& w) {
    auto r = [&](int idx) -> int { return static_cast<int>(std::llround(w[idx])); };
    std::cout << "\n// === Texel-Tuned Evaluation Weights ===\n";
    std::cout << "constexpr int MG_VALUE[PIECE_TYPE_NB] = { "
              << r(mg_idx(F_MAT_PAWN)) << ", " << r(mg_idx(F_MAT_KNIGHT)) << ", "
              << r(mg_idx(F_MAT_BISHOP)) << ", " << r(mg_idx(F_MAT_ROOK)) << ", "
              << r(mg_idx(F_MAT_QUEEN)) << ", 0 };\n";
    std::cout << "constexpr int EG_VALUE[PIECE_TYPE_NB] = { "
              << r(eg_idx(F_MAT_PAWN)) << ", " << r(eg_idx(F_MAT_KNIGHT)) << ", "
              << r(eg_idx(F_MAT_BISHOP)) << ", " << r(eg_idx(F_MAT_ROOK)) << ", "
              << r(eg_idx(F_MAT_QUEEN)) << ", 0 };\n";
    std::cout << "constexpr int PASSED_PAWN_MG[8] = { 0, "
              << r(mg_idx(F_PASSED_R1)) << ", " << r(mg_idx(F_PASSED_R2)) << ", "
              << r(mg_idx(F_PASSED_R3)) << ", " << r(mg_idx(F_PASSED_R4)) << ", "
              << r(mg_idx(F_PASSED_R5)) << ", " << r(mg_idx(F_PASSED_R6)) << ", 0 };\n";
    std::cout << "constexpr int PASSED_PAWN_EG[8] = { 0, "
              << r(eg_idx(F_PASSED_R1)) << ", " << r(eg_idx(F_PASSED_R2)) << ", "
              << r(eg_idx(F_PASSED_R3)) << ", " << r(eg_idx(F_PASSED_R4)) << ", "
              << r(eg_idx(F_PASSED_R5)) << ", " << r(eg_idx(F_PASSED_R6)) << ", 0 };\n";
    std::cout << "constexpr int CONNECTED_PAWN_MG[8] = { 0, 0, "
              << r(mg_idx(F_CONN_R2)) << ", " << r(mg_idx(F_CONN_R3)) << ", "
              << r(mg_idx(F_CONN_R4)) << ", " << r(mg_idx(F_CONN_R5)) << ", "
              << r(mg_idx(F_CONN_R6)) << ", 0 };\n";
    std::cout << "constexpr int CONNECTED_PAWN_EG[8] = { 0, 0, "
              << r(eg_idx(F_CONN_R2)) << ", " << r(eg_idx(F_CONN_R3)) << ", "
              << r(eg_idx(F_CONN_R4)) << ", " << r(eg_idx(F_CONN_R5)) << ", "
              << r(eg_idx(F_CONN_R6)) << ", 0 };\n";
    std::cout << "constexpr int ISOLATED_PAWN_MG = " << -r(mg_idx(F_ISOLATED)) << ";\n";
    std::cout << "constexpr int ISOLATED_PAWN_EG = " << -r(eg_idx(F_ISOLATED)) << ";\n";
    std::cout << "constexpr int DOUBLED_PAWN_MG = " << -r(mg_idx(F_DOUBLED)) << ";\n";
    std::cout << "constexpr int DOUBLED_PAWN_EG = " << -r(eg_idx(F_DOUBLED)) << ";\n";
    std::cout << "constexpr int BISHOP_PAIR_MG = " << r(mg_idx(F_BISHOP_PAIR)) << ";\n";
    std::cout << "constexpr int BISHOP_PAIR_EG = " << r(eg_idx(F_BISHOP_PAIR)) << ";\n";
    std::cout << "constexpr int ROOK_OPEN_FILE_MG = " << r(mg_idx(F_ROOK_OPEN)) << ";\n";
    std::cout << "constexpr int ROOK_OPEN_FILE_EG = " << r(eg_idx(F_ROOK_OPEN)) << ";\n";
    std::cout << "constexpr int ROOK_SEMI_OPEN_MG = " << r(mg_idx(F_ROOK_SEMI_OPEN)) << ";\n";
    std::cout << "constexpr int ROOK_SEMI_OPEN_EG = " << r(eg_idx(F_ROOK_SEMI_OPEN)) << ";\n";
    std::cout << "constexpr int ROOK_ON_7TH_MG = " << r(mg_idx(F_ROOK_7TH)) << ";\n";
    std::cout << "constexpr int ROOK_ON_7TH_EG = " << r(eg_idx(F_ROOK_7TH)) << ";\n";
    std::cout << "constexpr int ROOK_BATTERY_MG = " << r(mg_idx(F_ROOK_BATTERY)) << ";\n";
    std::cout << "constexpr int ROOK_BATTERY_EG = " << r(eg_idx(F_ROOK_BATTERY)) << ";\n";
    std::cout << "constexpr int KNIGHT_OUTPOST_MG = " << r(mg_idx(F_KNIGHT_OUTPOST)) << ";\n";
    std::cout << "constexpr int KNIGHT_OUTPOST_EG = " << r(eg_idx(F_KNIGHT_OUTPOST)) << ";\n";
    std::cout << "constexpr int KING_SHIELD_BONUS = " << r(mg_idx(F_KING_SHIELD)) << ";\n";
    std::cout << "constexpr int KING_OPEN_FILE_PENALTY = " << -r(mg_idx(F_KING_OPEN_FILE)) << ";\n";
    std::cout << "constexpr int KING_SEMI_OPEN_FILE_PENALTY = " << -r(mg_idx(F_KING_SEMI_OPEN_FILE)) << ";\n";
    std::cout << "constexpr int MOBILITY_MG[PIECE_TYPE_NB] = { 0, "
              << r(mg_idx(F_MOB_KNIGHT)) << ", " << r(mg_idx(F_MOB_BISHOP)) << ", "
              << r(mg_idx(F_MOB_ROOK)) << ", " << r(mg_idx(F_MOB_QUEEN)) << ", 0 };\n";
    std::cout << "constexpr int MOBILITY_EG[PIECE_TYPE_NB] = { 0, "
              << r(eg_idx(F_MOB_KNIGHT)) << ", " << r(eg_idx(F_MOB_BISHOP)) << ", "
              << r(eg_idx(F_MOB_ROOK)) << ", " << r(eg_idx(F_MOB_QUEEN)) << ", 0 };\n";
    std::cout << "constexpr int PAWN_THREAT_MINOR_MG = " << r(mg_idx(F_PAWN_THREAT_MINOR)) << ";\n";
    std::cout << "constexpr int PAWN_THREAT_MINOR_EG = " << r(eg_idx(F_PAWN_THREAT_MINOR)) << ";\n";
    std::cout << "constexpr int PAWN_THREAT_ROOK_MG = " << r(mg_idx(F_PAWN_THREAT_ROOK)) << ";\n";
    std::cout << "constexpr int PAWN_THREAT_ROOK_EG = " << r(eg_idx(F_PAWN_THREAT_ROOK)) << ";\n";
    std::cout << "constexpr int PAWN_THREAT_QUEEN_MG = " << r(mg_idx(F_PAWN_THREAT_QUEEN)) << ";\n";
    std::cout << "constexpr int PAWN_THREAT_QUEEN_EG = " << r(eg_idx(F_PAWN_THREAT_QUEEN)) << ";\n";
    std::cout << "constexpr int TEMPO_BONUS = " << r(P_TEMPO) << ";\n";
}

} // namespace

int main(int argc, char** argv) {
    attacks::init();
    zobrist::init();

    int games = 400;
    int depth = 5;
    int epochs = 600;
    int threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    double lr = 1.0;
    double l2_prior = 1e-6;
    std::string load_path;
    std::string save_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--games" && i + 1 < argc) games = std::stoi(argv[++i]);
        else if (arg == "--depth" && i + 1 < argc) depth = std::stoi(argv[++i]);
        else if (arg == "--epochs" && i + 1 < argc) epochs = std::stoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (arg == "--lr" && i + 1 < argc) lr = std::stod(argv[++i]);
        else if (arg == "--l2" && i + 1 < argc) l2_prior = std::stod(argv[++i]);
        else if (arg == "--load" && i + 1 < argc) load_path = argv[++i];
        else if (arg == "--save" && i + 1 < argc) save_path = argv[++i];
    }

    std::vector<TrainingEntry> dataset;
    auto t0 = std::chrono::steady_clock::now();

    if (!load_path.empty()) {
        std::cout << "Loading dataset from " << load_path << "...\n";
        if (!load_dataset(load_path, dataset)) {
            std::cerr << "Failed to load dataset from " << load_path << "\n";
            return 1;
        }
        std::cout << "Loaded " << dataset.size() << " positions.\n";
    } else {
        std::cout << "Generating quiet self-play dataset (" << games << " games, depth "
                  << depth << ", " << threads << " threads)...\n";
        generate_selfplay_data(games, depth, threads, dataset, save_path);
    }

    if (dataset.empty()) {
        std::cerr << "No positions collected.\n";
        return 1;
    }

    std::vector<double> prior = default_weights();
    std::vector<double> w = prior;

    double K = find_optimal_K(dataset, w);
    double init_mse = compute_mse(dataset, w, K);
    std::cout << std::fixed << std::setprecision(6)
              << "Optimal K = " << K << " | Initial MSE = " << init_mse << "\n";

    // Adam optimizer with L2 regularization toward prior weights to prevent overfitting
    std::vector<double> m(NUM_PARAMS, 0.0);
    std::vector<double> v(NUM_PARAMS, 0.0);
    constexpr double beta1 = 0.9;
    constexpr double beta2 = 0.999;
    constexpr double eps = 1e-8;
    const double inv_n = 1.0 / static_cast<double>(dataset.size());
    const double k_scale = K / 400.0;

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        std::vector<double> grad(NUM_PARAMS, 0.0);
        for (const auto& e : dataset) {
            double s = eval_entry(e, w);
            double p = sigmoid(s, K);
            double d = (p - e.result) * p * (1.0 - p) * 2.0 * k_scale;
            for (const auto& t : e.terms) {
                grad[t.idx] += d * t.coeff;
            }
        }

        double b1_corr = 1.0 - std::pow(beta1, epoch);
        double b2_corr = 1.0 - std::pow(beta2, epoch);

        for (int i = 0; i < NUM_PARAMS; ++i) {
            double g = grad[i] * inv_n + l2_prior * (w[i] - prior[i]);
            m[i] = beta1 * m[i] + (1.0 - beta1) * g;
            v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
            double m_hat = m[i] / b1_corr;
            double v_hat = v[i] / b2_corr;
            w[i] -= lr * m_hat / (std::sqrt(v_hat) + eps);
        }

        // Keep king-safety endgame unused terms at 0
        w[eg_idx(F_KING_SHIELD)] = 0.0;
        w[eg_idx(F_KING_OPEN_FILE)] = 0.0;
        w[eg_idx(F_KING_SEMI_OPEN_FILE)] = 0.0;

        if (epoch % 100 == 0 || epoch == epochs) {
            double mse = compute_mse(dataset, w, K);
            std::cout << "Epoch " << std::setw(4) << epoch << " | MSE = " << mse << "\n";
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "Tuning complete in " << std::setprecision(2) << secs << "s.\n";
    print_tuned_weights(w);
    return 0;
}
