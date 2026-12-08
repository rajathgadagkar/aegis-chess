#include "search.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include <algorithm>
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

int Searcher::score_move(const Board& board, Move m, Move tt_move, int ply) const {
    if (m == tt_move) return 2000000;

    if (m.is_capture()) {
        PieceType attacker = type_of(board.piece_on(m.from()));
        PieceType victim = m.is_ep() ? PAWN : type_of(board.piece_on(m.to()));
        return 1000000 + MVV_LVA[attacker][victim] * 100;
    }

    if (m.is_promotion()) {
        return 900000 + static_cast<int>(m.promo_piece()) * 100;
    }

    if (ply < MAX_PLY) {
        if (m == killers_[ply][0]) return 800000;
        if (m == killers_[ply][1]) return 700000;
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
        scores[i] = score_move(board, list[i], Move{}, ply);
    }

    Color us = board.side();
    for (int i = 0; i < list.size(); ++i) {
        pick_best_move(list.moves.data(), scores, list.size(), i);
        Move m = list[i];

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
        // Mate distance pruning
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
    if (tt_.probe(board.hash(), tt_entry)) {
        tt_move = tt_entry.best_move;
        if (!is_pv && tt_entry.depth >= depth) {
            int tt_score = TranspositionTable::score_from_tt(tt_entry.score, ply);
            if (tt_entry.flag == TT_EXACT) return tt_score;
            if (tt_entry.flag == TT_LOWER && tt_score >= beta) return tt_score;
            if (tt_entry.flag == TT_UPPER && tt_score <= alpha) return tt_score;
        }
    }

    // Null-move pruning
    if (allow_null && !is_pv && !in_chk && depth >= 3 && board.has_non_pawn_material(board.side())) {
        int R = 2 + (depth >= 6 ? 1 : 0);
        UndoState undo;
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

    for (int i = 0; i < list.size(); ++i) {
        pick_best_move(list.moves.data(), scores, list.size(), i);
        Move m = list[i];

        UndoState undo;
        board.make_move(m, undo);
        if (board.in_check(us)) {
            board.unmake_move(m, undo);
            continue;
        }
        ++legal_moves;

        int score;
        if (legal_moves == 1) {
            score = -negamax(board, depth - 1, -beta, -alpha, ply + 1, true);
        } else {
            // Late Move Reductions (LMR)
            int reduction = 0;
            if (depth >= 3 && legal_moves >= 4 && !in_chk &&
                !m.is_capture() && !m.is_promotion() && !board.in_check()) {
                reduction = (legal_moves >= 10 && depth >= 5) ? 2 : 1;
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
                    if (!m.is_capture() && !m.is_promotion()) {
                        if (killers_[ply][0] != m) {
                            killers_[ply][1] = killers_[ply][0];
                            killers_[ply][0] = m;
                        }
                        int& hist = history_[us][m.from()][m.to()];
                        hist = std::min(hist + depth * depth, 500000);
                    }
                    break;
                }
            }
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
    for (int c = 0; c < COLOR_NB; ++c) {
        for (int f = 0; f < SQUARE_NB; ++f) {
            for (int t = 0; t < SQUARE_NB; ++t) {
                history_[c][f][t] /= 4;
            }
        }
    }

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

    for (int depth = 1; depth <= max_d; ++depth) {
        int score = negamax(board, depth, -SCORE_INF, SCORE_INF, 0, true);
        if (stop_.load(std::memory_order_relaxed) && depth > 1) {
            break;
        }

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
