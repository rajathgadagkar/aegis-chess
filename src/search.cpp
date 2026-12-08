#include "search.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace chess {

namespace {

constexpr int MVV_LVA[PIECE_TYPE_NB][PIECE_TYPE_NB] = {
    // victim: P, N, B, R, Q, K  |  attacker rows
    { 15, 25, 35, 45, 55, 0 }, // P
    { 14, 24, 34, 44, 54, 0 }, // N
    { 13, 23, 33, 43, 53, 0 }, // B
    { 12, 22, 32, 42, 52, 0 }, // R
    { 11, 21, 31, 41, 51, 0 }, // Q
    { 10, 20, 30, 40, 50, 0 }  // K
};

struct LMRTable {
    int table[64][64]{};
    LMRTable() {
        for (int d = 1; d < 64; ++d) {
            for (int m = 1; m < 64; ++m) {
                table[d][m] = static_cast<int>(0.75 + std::log(static_cast<double>(d)) *
                                                         std::log(static_cast<double>(m)) / 2.25);
            }
        }
    }
};

const LMRTable LMR;

constexpr int HISTORY_MAX = 16384;

} // namespace

Searcher::Searcher(size_t tt_mb) : tt_(tt_mb) {}

int64_t Searcher::elapsed_ms() const {
    auto now = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count();
}

void Searcher::check_time() {
    if (max_nodes_ > 0 && nodes_ >= max_nodes_) {
        stop_.store(true, std::memory_order_relaxed);
        return;
    }
    if (time_managed_ && elapsed_ms() >= hard_limit_ms_) {
        stop_.store(true, std::memory_order_relaxed);
    }
}

void Searcher::update_history(Color us, Move m, int bonus) {
    int clamped = std::clamp(bonus, -HISTORY_MAX, HISTORY_MAX);
    int& h = history_[us][m.from()][m.to()];
    h += clamped - (h * std::abs(clamped)) / HISTORY_MAX;
}

int Searcher::score_move(const Board& board, Move m, Move tt_move, int ply) const {
    if (m == tt_move) return 2000000;

    if (m.is_capture()) {
        PieceType attacker = type_of(board.piece_on(m.from()));
        PieceType victim = m.is_ep() ? PAWN : type_of(board.piece_on(m.to()));
        int mvv = MVV_LVA[attacker][victim] * 100;
        if (board.see_ge(m, 0)) {
            return 1000000 + mvv;
        }
        return -100000 + mvv;
    }

    if (m.is_promotion()) {
        return 900000 + static_cast<int>(m.promo_piece()) * 100;
    }

    if (ply < MAX_PLY) {
        if (m == killers_[ply][0]) return 800000;
        if (m == killers_[ply][1]) return 700000;
        if (ply > 0 && !prev_move_[ply - 1].is_null()) {
            Move pm = prev_move_[ply - 1];
            if (m == countermoves_[board.side()][pm.from()][pm.to()]) {
                return 600000;
            }
        }
    }

    return history_[board.side()][m.from()][m.to()];
}

void Searcher::pick_best_move(Move* moves, int* scores, int count, int idx) const {
    int best = idx;
    for (int i = idx + 1; i < count; ++i) {
        if (scores[i] > scores[best]) best = i;
    }
    if (best != idx) {
        std::swap(moves[idx], moves[best]);
        std::swap(scores[idx], scores[best]);
    }
}

int Searcher::quiescence(Board& board, int alpha, int beta, int ply) {
    if ((nodes_ & 2047) == 0) check_time();
    if (stop_.load(std::memory_order_relaxed)) return 0;

    ++nodes_;

    if (ply >= MAX_PLY - 1) return evaluate(board);

    int stand_pat = evaluate(board);
    if (stand_pat >= beta) return beta;
    if (stand_pat > alpha) alpha = stand_pat;

    MoveList list;
    generate_pseudo_legal(board, list, true);

    int scores[256];
    for (int i = 0; i < list.size(); ++i) {
        PieceType attacker = type_of(board.piece_on(list[i].from()));
        PieceType victim = list[i].is_ep() ? PAWN : type_of(board.piece_on(list[i].to()));
        scores[i] = MVV_LVA[attacker][victim] * 100 + (list[i].is_promotion() ? 9000 : 0);
    }

    Color us = board.side();
    for (int i = 0; i < list.size(); ++i) {
        pick_best_move(list.moves.data(), scores, list.size(), i);
        Move m = list[i];

        // SEE pruning: skip losing captures in quiescence
        if (!m.is_promotion() && !board.see_ge(m, 0)) {
            continue;
        }

        UndoState undo;
        board.make_move(m, undo);
        if (board.in_check(us)) {
            board.unmake_move(m, undo);
            continue;
        }

        int score = -quiescence(board, -beta, -alpha, ply + 1);
        board.unmake_move(m, undo);

        if (stop_.load(std::memory_order_relaxed)) return 0;

        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }

    return alpha;
}

int Searcher::negamax(Board& board, int depth, int alpha, int beta, int ply, bool allow_null) {
    pv_length_[ply] = ply;

    if ((nodes_ & 2047) == 0) check_time();
    if (stop_.load(std::memory_order_relaxed)) return 0;

    bool is_root = (ply == 0);
    bool is_pv = (beta - alpha > 1);

    if (!is_root) {
        if (board.is_repetition() || board.is_fifty_move_draw() || board.is_insufficient_material()) {
            return 0;
        }
        alpha = std::max(alpha, -SCORE_MATE + ply);
        beta  = std::min(beta,   SCORE_MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    if (ply >= MAX_PLY - 1) return evaluate(board);

    bool in_chk = board.in_check();
    if (in_chk) ++depth; // Check extension

    if (depth <= 0) {
        return quiescence(board, alpha, beta, ply);
    }

    ++nodes_;

    int orig_alpha = alpha;
    Move tt_move{};
    TTEntry tt_entry;
    bool tt_hit = tt_.probe(board.hash(), tt_entry);
    if (tt_hit) {
        tt_move = tt_entry.best_move;
        if (!is_pv && tt_entry.depth >= depth) {
            int tt_score = TranspositionTable::score_from_tt(tt_entry.score, ply);
            if (tt_entry.flag == TT_EXACT) return tt_score;
            if (tt_entry.flag == TT_LOWER && tt_score >= beta) return tt_score;
            if (tt_entry.flag == TT_UPPER && tt_score <= alpha) return tt_score;
        }
    }

    int eval = in_chk ? -SCORE_INF : evaluate(board);
    static_eval_[ply] = eval;
    bool improving = (!in_chk && ply >= 2 && static_eval_[ply - 2] != -SCORE_INF &&
                      eval > static_eval_[ply - 2]);

    // Reverse Futility Pruning (Static Null Move Pruning)
    if (!is_pv && !in_chk && depth <= 6 && std::abs(beta) < SCORE_MATE_IN_MAX) {
        int rfp_margin = (improving ? 65 : 85) * depth;
        if (eval - rfp_margin >= beta) {
            return eval;
        }
    }

    // Null-move pruning
    if (allow_null && !is_pv && !in_chk && depth >= 3 &&
        eval >= beta && board.has_non_pawn_material(board.side())) {
        int R = 2 + depth / 4 + std::min((eval - beta) / 200, 2);
        UndoState undo;
        prev_move_[ply] = Move{};
        board.make_null_move(undo);
        int score = -negamax(board, depth - 1 - R, -beta, -beta + 1, ply + 1, false);
        board.unmake_null_move(undo);

        if (stop_.load(std::memory_order_relaxed)) return 0;
        if (score >= beta && score < SCORE_MATE_IN_MAX) return beta;
    }

    MoveList list;
    generate_pseudo_legal(board, list, false);

    int scores[256];
    for (int i = 0; i < list.size(); ++i) {
        scores[i] = score_move(board, list[i], tt_move, ply);
    }

    Color us = board.side();
    Move best_move{};
    int best_score = -SCORE_INF;
    int legal_moves = 0;

    Move quiet_tried[256];
    int quiet_count = 0;

    bool can_futility_prune = (!is_pv && !in_chk && depth <= 3 &&
                               std::abs(alpha) < SCORE_MATE_IN_MAX &&
                               eval + 120 * depth <= alpha);

    for (int i = 0; i < list.size(); ++i) {
        pick_best_move(list.moves.data(), scores, list.size(), i);
        Move m = list[i];
        bool is_quiet = !m.is_capture() && !m.is_promotion();

        UndoState undo;
        board.make_move(m, undo);
        if (board.in_check(us)) {
            board.unmake_move(m, undo);
            continue;
        }
        ++legal_moves;

        bool gives_check = board.in_check();

        // Futility pruning on quiet non-checking moves
        if (can_futility_prune && legal_moves > 1 && is_quiet && !gives_check) {
            board.unmake_move(m, undo);
            continue;
        }

        prev_move_[ply] = m;

        int score;
        if (legal_moves == 1) {
            score = -negamax(board, depth - 1, -beta, -alpha, ply + 1, true);
        } else {
            // Log-formula Late Move Reductions (LMR)
            int reduction = 0;
            if (depth >= 3 && legal_moves >= 3 && is_quiet && !in_chk && !gives_check) {
                int d_idx = std::min(depth, 63);
                int m_idx = std::min(legal_moves, 63);
                reduction = LMR.table[d_idx][m_idx];
                if (is_pv) --reduction;
                if (!improving) ++reduction;
                if (m == killers_[ply][0] || m == killers_[ply][1]) --reduction;
                reduction = std::clamp(reduction, 0, depth - 2);
            }

            // Principal Variation Search (zero-window first)
            score = -negamax(board, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, true);
            if (score > alpha && reduction > 0) {
                score = -negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1, true);
            }
            if (score > alpha && score < beta) {
                score = -negamax(board, depth - 1, -beta, -alpha, ply + 1, true);
            }
        }

        board.unmake_move(m, undo);

        if (stop_.load(std::memory_order_relaxed)) return 0;

        if (score > best_score) {
            best_score = score;
            best_move = m;

            if (score > alpha) {
                alpha = score;
                pv_table_[ply][ply] = m;
                for (int next = ply + 1; next < pv_length_[ply + 1]; ++next) {
                    pv_table_[ply][next] = pv_table_[ply + 1][next];
                }
                pv_length_[ply] = pv_length_[ply + 1];

                if (alpha >= beta) {
                    if (is_quiet) {
                        if (killers_[ply][0] != m) {
                            killers_[ply][1] = killers_[ply][0];
                            killers_[ply][0] = m;
                        }
                        if (ply > 0 && !prev_move_[ply - 1].is_null()) {
                            Move pm = prev_move_[ply - 1];
                            countermoves_[us][pm.from()][pm.to()] = m;
                        }
                        int bonus = std::min(depth * depth * 16, 2048);
                        update_history(us, m, bonus);
                        for (int q = 0; q < quiet_count; ++q) {
                            update_history(us, quiet_tried[q], -bonus);
                        }
                    }
                    break;
                }
            }
        }

        if (is_quiet && quiet_count < 256) {
            quiet_tried[quiet_count++] = m;
        }
    }

    if (legal_moves == 0) {
        return in_chk ? (-SCORE_MATE + ply) : 0;
    }

    TTFlag flag = TT_EXACT;
    if (best_score <= orig_alpha) flag = TT_UPPER;
    else if (best_score >= beta)  flag = TT_LOWER;

    tt_.store(board.hash(), depth, best_score, flag, best_move, ply);
    return best_score;
}

SearchResult Searcher::search(Board& board, const SearchLimits& limits) {
    stop_.store(false, std::memory_order_relaxed);
    nodes_ = 0;
    max_nodes_ = limits.max_nodes;
    start_time_ = std::chrono::steady_clock::now();

    std::memset(killers_, 0, sizeof(killers_));
    std::memset(prev_move_, 0, sizeof(prev_move_));
    for (int i = 0; i < MAX_PLY; ++i) static_eval_[i] = -SCORE_INF;

    // Time management
    time_managed_ = false;
    hard_limit_ms_ = 0;
    soft_limit_ms_ = 0;
    if (!limits.infinite) {
        if (limits.movetime_ms > 0) {
            time_managed_ = true;
            hard_limit_ms_ = std::max<int64_t>(5, limits.movetime_ms - 10);
            soft_limit_ms_ = hard_limit_ms_;
        } else {
            int64_t my_time = (board.side() == WHITE) ? limits.wtime_ms : limits.btime_ms;
            int64_t my_inc  = (board.side() == WHITE) ? limits.winc_ms  : limits.binc_ms;
            if (my_time > 0) {
                time_managed_ = true;
                int mtg = limits.movestogo > 0 ? limits.movestogo : 30;
                int64_t base = my_time / mtg + (my_inc * 3) / 4;
                soft_limit_ms_ = std::max<int64_t>(10, std::min(base, my_time / 3));
                hard_limit_ms_ = std::max<int64_t>(15, std::min(base * 2, (my_time * 3) / 4));
            }
        }
    }

    SearchResult result;
    MoveList root_legal;
    generate_legal(board, root_legal, false);
    if (root_legal.empty()) return result;
    result.best_move = root_legal[0];

    int max_d = std::clamp(limits.max_depth, 1, MAX_PLY - 1);
    int prev_score = 0;

    for (int depth = 1; depth <= max_d; ++depth) {
        int score = 0;
        int alpha = -SCORE_INF;
        int beta  =  SCORE_INF;
        int delta = 25;

        // Aspiration windows starting at depth 4
        if (depth >= 4 && std::abs(prev_score) < SCORE_MATE_IN_MAX) {
            alpha = std::max(-SCORE_INF, prev_score - delta);
            beta  = std::min( SCORE_INF, prev_score + delta);
        }

        while (true) {
            score = negamax(board, depth, alpha, beta, 0, true);
            if (stop_.load(std::memory_order_relaxed) && depth > 1) {
                break;
            }
            if (score <= alpha) {
                alpha = std::max(-SCORE_INF, score - delta);
                delta *= 2;
                if (delta > 1000) alpha = -SCORE_INF;
            } else if (score >= beta) {
                beta = std::min(SCORE_INF, score + delta);
                delta *= 2;
                if (delta > 1000) beta = SCORE_INF;
            } else {
                break;
            }
        }

        if (stop_.load(std::memory_order_relaxed) && depth > 1) {
            break;
        }

        prev_score = score;
        result.depth = depth;
        result.score = score;
        result.nodes = nodes_;
        result.elapsed_ms = elapsed_ms();
        result.pv.clear();
        for (int i = 0; i < pv_length_[0]; ++i) {
            result.pv.push_back(pv_table_[0][i]);
        }
        if (!result.pv.empty()) {
            result.best_move = result.pv[0];
        }

        if (!limits.silent) {
            int64_t ms = std::max<int64_t>(1, result.elapsed_ms);
            uint64_t nps = (nodes_ * 1000ULL) / static_cast<uint64_t>(ms);
            std::cout << "info depth " << depth << " score ";
            if (score > SCORE_MATE_IN_MAX) {
                int mate_moves = (SCORE_MATE - score + 1) / 2;
                std::cout << "mate " << mate_moves;
            } else if (score < -SCORE_MATE_IN_MAX) {
                int mate_moves = -(SCORE_MATE + score + 1) / 2;
                std::cout << "mate " << mate_moves;
            } else {
                std::cout << "cp " << score;
            }
            std::cout << " nodes " << nodes_
                      << " nps " << nps
                      << " hashfull " << tt_.hashfull_permille()
                      << " time " << result.elapsed_ms
                      << " pv";
            for (Move pm : result.pv) {
                std::cout << ' ' << pm.to_uci();
            }
            std::cout << std::endl;
        }

        if (time_managed_ && elapsed_ms() >= soft_limit_ms_) break;
        if (std::abs(score) > SCORE_MATE_IN_MAX) break;
    }

    result.nodes = nodes_;
    result.elapsed_ms = elapsed_ms();
    return result;
}

} // namespace chess
