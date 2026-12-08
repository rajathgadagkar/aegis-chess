#pragma once

#include "board.hpp"
#include "tt.hpp"
#include "types.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <vector>

namespace chess {

struct SearchLimits {
    int max_depth = 64;
    int64_t movetime_ms = 0;
    int64_t wtime_ms = 0;
    int64_t btime_ms = 0;
    int64_t winc_ms = 0;
    int64_t binc_ms = 0;
    int movestogo = 0;
    uint64_t max_nodes = 0;
    bool infinite = false;
    bool silent = false;
};

struct SearchResult {
    Move best_move{};
    int score = 0;
    int depth = 0;
    uint64_t nodes = 0;
    int64_t elapsed_ms = 0;
    std::vector<Move> pv;
};

class Searcher {
public:
    explicit Searcher(size_t tt_mb = 32);

    void resize_tt(size_t mb) { tt_.resize(mb); }
    void clear_tt() { tt_.clear(); }
    void stop() { stop_.store(true, std::memory_order_relaxed); }

    SearchResult search(Board& board, const SearchLimits& limits);

private:
    TranspositionTable tt_;
    std::atomic<bool> stop_{false};

    uint64_t nodes_ = 0;
    uint64_t max_nodes_ = 0;
    std::chrono::steady_clock::time_point start_time_;
    int64_t hard_limit_ms_ = 0;
    int64_t soft_limit_ms_ = 0;
    bool time_managed_ = false;

    Move killers_[MAX_PLY][2]{};
    int history_[COLOR_NB][SQUARE_NB][SQUARE_NB]{};
    Move countermoves_[COLOR_NB][SQUARE_NB][SQUARE_NB]{};
    Move prev_move_[MAX_PLY]{};
    int static_eval_[MAX_PLY]{};

    Move pv_table_[MAX_PLY][MAX_PLY]{};
    int pv_length_[MAX_PLY]{};

    void check_time();
    int64_t elapsed_ms() const;

    void update_history(Color us, Move m, int bonus);
    int negamax(Board& board, int depth, int alpha, int beta, int ply, bool allow_null);
    int quiescence(Board& board, int alpha, int beta, int ply);
    int score_move(const Board& board, Move m, Move tt_move, int ply) const;
    void pick_best_move(Move* moves, int* scores, int count, int idx) const;
};

} // namespace chess
