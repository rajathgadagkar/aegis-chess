#include "tb.hpp"
#include "bitboard.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

namespace chess {
namespace tb {

namespace {

// KPK Bitbase:
// White always owns the pawn, mirrored horizontally so pawn file is in 0..3 (files a..d).
// Pawn rank is in 1..6 (6 ranks * 4 files = 24 pawn squares).
// State space: 2 (stm) * 64 (wk) * 64 (bk) * 24 (psq) = 196,608 entries.
constexpr int KPK_SIZE = 2 * 64 * 64 * 24;

enum EntryState : uint8_t {
    ST_UNKNOWN = 0,
    ST_INVALID = 1,
    ST_DRAW    = 2,
    ST_WIN     = 3
};

std::array<uint8_t, KPK_SIZE> g_kpk{};
bool g_initialized = false;
std::string g_tb_path;
int g_loaded_tables = 0;

inline int kpk_index(int stm, int wk, int bk, int psq) {
    int pfile = file_of(psq);
    int prank = rank_of(psq) - 1; // 0..5
    int pidx  = prank * 4 + pfile; // 0..23
    return (((stm * 64 + wk) * 64 + bk) * 24) + pidx;
}

inline bool kings_adjacent(int sq1, int sq2) {
    int df = std::abs(file_of(sq1) - file_of(sq2));
    int dr = std::abs(rank_of(sq1) - rank_of(sq2));
    return df <= 1 && dr <= 1;
}

inline bool pawn_attacks_sq(int psq, int target) {
    int pf = file_of(psq);
    int pr = rank_of(psq);
    int tf = file_of(target);
    int tr = rank_of(target);
    return (tr == pr + 1) && (std::abs(tf - pf) == 1);
}

void build_kpk_bitbase() {
    g_kpk.fill(ST_UNKNOWN);

    // Pass 1: Classify illegal and terminal positions
    for (int stm = 0; stm < 2; ++stm) {
        for (int wk = 0; wk < 64; ++wk) {
            for (int bk = 0; bk < 64; ++bk) {
                for (int prank = 1; prank <= 6; ++prank) {
                    for (int pfile = 0; pfile < 4; ++pfile) {
                        int psq = make_square(pfile, prank);
                        int idx = kpk_index(stm, wk, bk, psq);

                        // Overlapping pieces or adjacent kings
                        if (wk == bk || wk == psq || bk == psq || kings_adjacent(wk, bk)) {
                            g_kpk[idx] = ST_INVALID;
                            continue;
                        }
                        // White to move with Black king in check from pawn is illegal
                        if (stm == WHITE && pawn_attacks_sq(psq, bk)) {
                            g_kpk[idx] = ST_INVALID;
                            continue;
                        }

                        if (stm == WHITE) {
                            // Immediate winning promotion on rank 7 -> rank 8
                            if (prank == 6) {
                                int promo = psq + 8;
                                if (promo != wk && promo != bk &&
                                    (!kings_adjacent(bk, promo) || kings_adjacent(wk, promo))) {
                                    g_kpk[idx] = ST_WIN;
                                }
                            }
                        } else {
                            // Black to move: check if Black can capture the undefended pawn
                            // or if Black is stalemated.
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

    // Pass 2: Retrograde fixed-point propagation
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

                                // White king moves
                                Bitboard wmoves = attacks::KING_ATTACKS[wk];
                                while (wmoves) {
                                    int to = pop_lsb(wmoves);
                                    if (to == psq || kings_adjacent(to, bk)) continue;
                                    uint8_t child = g_kpk[kpk_index(BLACK, to, bk, psq)];
                                    if (child == ST_WIN) { any_win = true; break; }
                                    if (child != ST_DRAW) all_draw = false;
                                }

                                // White single pawn push (if not promotion, which was handled in Pass 1)
                                if (!any_win && prank < 6) {
                                    int p1 = psq + 8;
                                    if (p1 != wk && p1 != bk) {
                                        uint8_t child = g_kpk[kpk_index(BLACK, wk, bk, p1)];
                                        if (child == ST_WIN) any_win = true;
                                        else if (child != ST_DRAW) all_draw = false;

                                        // Double pawn push from rank 2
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

                                // White promotion push to rank 8 when bk captures if undefended
                                if (!any_win && prank == 6) {
                                    int promo = psq + 8;
                                    if (promo != wk && promo != bk) {
                                        // If bk is adjacent and wk doesn't defend, bk captures -> draw
                                        // (winning case was already marked ST_WIN in Pass 1)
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
                                // Black to move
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

    // Remaining ST_UNKNOWN positions are perpetual/repetition cycles -> ST_DRAW
    for (uint8_t& st : g_kpk) {
        if (st == ST_UNKNOWN) st = ST_DRAW;
    }
}

} // namespace

void init() {
    if (g_initialized) return;
    build_kpk_bitbase();
    g_initialized = true;
}

bool is_initialized() { return g_initialized; }

bool set_path(const std::string& p) {
    g_tb_path = p;
    g_loaded_tables = 0;
    if (p.empty() || p == "<empty>") {
        g_tb_path.clear();
        return true;
    }
    std::error_code ec;
    if (!std::filesystem::exists(p, ec) || !std::filesystem::is_directory(p, ec)) {
        return false;
    }
    for (const auto& entry : std::filesystem::directory_iterator(p, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        auto ext = entry.path().extension().string();
        if (ext == ".rtbw" || ext == ".rtbz" || ext == ".atb") {
            ++g_loaded_tables;
        }
    }
    return true;
}

const std::string& path() { return g_tb_path; }
int loaded_tables() { return g_loaded_tables; }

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

    Bitboard all = board.all_occ();
    int count = popcount(all);
    if (count > 4) return WDL_NONE;

    if (count == 2) return WDL_DRAW; // K vs K

    if (count == 3) {
        // Check KPK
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
            // Flip vertically and swap sides so White owns the pawn
            int wk  = lsb(board.piece_bb(BLACK, KING)) ^ 56;
            int bk  = lsb(board.piece_bb(WHITE, KING)) ^ 56;
            int psq = lsb(bp) ^ 56;
            Color stm = ~board.side();
            bool b_wins = probe_kpk_white(stm, wk, bk, psq);
            if (!b_wins) return WDL_DRAW;
            return (board.side() == BLACK) ? WDL_WIN : WDL_LOSS;
        }

        // KNK / KBK are theoretical draws
        if (board.piece_bb(WHITE, KNIGHT) || board.piece_bb(BLACK, KNIGHT) ||
            board.piece_bb(WHITE, BISHOP) || board.piece_bb(BLACK, BISHOP)) {
            return WDL_DRAW;
        }
    }

    if (count == 4) {
        // KNN vs K is a theoretical draw
        if (popcount(board.piece_bb(WHITE, KNIGHT)) == 2 ||
            popcount(board.piece_bb(BLACK, KNIGHT)) == 2) {
            return WDL_DRAW;
        }
        // Minor vs Minor (KBvKB, KNvKN, KBvKN) with no pawns/majors
        Bitboard majors_pawns = board.piece_bb(WHITE, PAWN) | board.piece_bb(BLACK, PAWN) |
                                board.piece_bb(WHITE, ROOK) | board.piece_bb(BLACK, ROOK) |
                                board.piece_bb(WHITE, QUEEN) | board.piece_bb(BLACK, QUEEN);
        if (!majors_pawns) {
            int w_minors = popcount(board.piece_bb(WHITE, KNIGHT) | board.piece_bb(WHITE, BISHOP));
            int b_minors = popcount(board.piece_bb(BLACK, KNIGHT) | board.piece_bb(BLACK, BISHOP));
            if (w_minors == 1 && b_minors == 1) {
                return WDL_DRAW;
            }
        }
        // KBP vs K: wrong-colored bishop with rook pawn and defending king controlling corner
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

int probe_score(const Board& board, int ply) {
    WDL wdl = probe_wdl(board);
    if (wdl == WDL_NONE) return SCORE_NONE;
    if (wdl == WDL_DRAW) return 0;

    // For winning/losing KPK, add small pawn-rank and king-distance progress
    // terms so search drives cleanly toward promotion without shuffling.
    int progress = 0;
    Bitboard wp = board.piece_bb(WHITE, PAWN);
    Bitboard bp = board.piece_bb(BLACK, PAWN);
    if (wp) {
        int psq = lsb(wp);
        int wk  = lsb(board.piece_bb(WHITE, KING));
        int bk  = lsb(board.piece_bb(BLACK, KING));
        int dist = std::max(std::abs(file_of(wk) - file_of(psq)),
                            std::abs(rank_of(wk) - rank_of(psq)));
        int bk_dist = std::max(std::abs(file_of(bk) - file_of(psq)),
                               std::abs(rank_of(bk) - rank_of(psq)));
        progress = rank_of(psq) * 40 - dist * 8 + bk_dist * 4;
    } else if (bp) {
        int psq = lsb(bp);
        int wk  = lsb(board.piece_bb(WHITE, KING));
        int bk  = lsb(board.piece_bb(BLACK, KING));
        int dist = std::max(std::abs(file_of(bk) - file_of(psq)),
                            std::abs(rank_of(bk) - rank_of(psq)));
        int wk_dist = std::max(std::abs(file_of(wk) - file_of(psq)),
                               std::abs(rank_of(wk) - rank_of(psq)));
        progress = (7 - rank_of(psq)) * 40 - dist * 8 + wk_dist * 4;
    }

    if (wdl == WDL_WIN)  return  (SCORE_TB_WIN - ply + progress);
    return -(SCORE_TB_WIN - ply + progress);
}

} // namespace tb
} // namespace chess
