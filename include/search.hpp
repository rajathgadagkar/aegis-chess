#pragma once

#include "board.hpp"
#include "tt.hpp"
#include "types.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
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
    explicit Searcher(size_t tt_mb = 32, int num_threads = 1);

    void resize_tt(size_t mb) { tt_.resize(mb); }
    void clear_tt() { tt_.clear(); }
    void set_threads(int n);
    int threads() const { return num_threads_; }
    void stop() { stop_.store(true, std::memory_order_relaxed); }

    SearchResult search(Board& board, const SearchLimits& limits);

private:
    struct Worker {
        int id = 0;
        std::atomic<uint64_t> nodes{0};
        Move killers[MAX_PLY][2]{};
        int history[COLOR_NB][SQUARE_NB][SQUARE_NB]{};
        Move countermoves[COLOR_NB][SQUARE_NB][SQUARE_NB]{};
        Move prev_move[MAX_PLY]{};
        int static_eval[MAX_PLY]{};
        Move pv_table[MAX_PLY][MAX_PLY]{};
        int pv_length[MAX_PLY]{};
    };

    TranspositionTable tt_;
    std::atomic<bool> stop_{false};
    int num_threads_ = 1;
    std::vector<std::unique_ptr<Worker>> workers_;

    uint64_t max_nodes_ = 0;
    std::chrono::steady_clock::time_point start_time_;
    int64_t hard_limit_ms_ = 0;
    int64_t soft_limit_ms_ = 0;
    bool time_managed_ = false;

    uint64_t total_nodes() const;
    void check_time(Worker& w);
    int64_t elapsed_ms() const;

    void update_history(Worker& w, Color us, Move m, int bonus);
    int negamax(Worker& w, Board& board, int depth, int alpha, int beta, int ply, bool allow_null);
    int quiescence(Worker& w, Board& board, int alpha, int beta, int ply);
    int score_move(const Worker& w, const Board& board, Move m, Move tt_move, int ply) const;
    void pick_best_move(Move* moves, int* scores, int count, int idx) const;
    SearchResult run_worker(Worker& w, Board board, const SearchLimits& limits, bool is_main);
};

} // namespace chess
