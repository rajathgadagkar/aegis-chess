#pragma once

#include "board.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include "search_params.hpp"
#include "tt.hpp"
#include "types.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#if !defined(__EMSCRIPTEN__)
#include <thread>
#endif
#include <vector>

namespace chess {

void rebuild_lmr_table();

inline std::mutex& uci_io_mutex() {
    static std::mutex m;
    return m;
}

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
    bool ponder = false;
    bool silent = false;
    std::vector<Move> searchmoves;
};

struct PvLine {
    Move move{};
    int score = 0;
    std::vector<Move> pv;
};

struct SearchResult {
    Move best_move{};
    int score = 0;
    int depth = 0;
    uint64_t nodes = 0;
    uint64_t tb_hits = 0;
    uint64_t small_evals = 0;
    uint64_t big_evals = 0;
    int64_t elapsed_ms = 0;
    std::vector<Move> pv;
    std::vector<PvLine> multipv_lines;
};

class Searcher {
public:
    explicit Searcher(size_t tt_mb = 32, int num_threads = 1);
    ~Searcher();

    void resize_tt(size_t mb) { tt_.resize(mb); }
    void clear_tt();
    void set_threads(int n);
    int threads() const { return num_threads_; }
    void set_multipv(int n) { multipv_ = (n < 1 ? 1 : (n > 256 ? 256 : n)); }
    int multipv() const { return multipv_; }
    void set_tb_probe_depth(int d) { tb_probe_depth_ = (d < 1 ? 1 : (d > 64 ? 64 : d)); }
    void set_tb_probe_limit(int n) { tb_probe_limit_ = (n < 0 ? 0 : (n > 7 ? 7 : n)); }
    int tb_probe_limit() const { return tb_probe_limit_; }
    void set_fifty_move_rule(bool enable) { fifty_move_rule_ = enable; }
    bool fifty_move_rule() const { return fifty_move_rule_; }
    void set_move_overhead(int64_t ms) { move_overhead_ms_ = (ms < 0 ? 0 : (ms > 5000 ? 5000 : ms)); }
    int64_t move_overhead() const { return move_overhead_ms_; }
    void set_small_net_threshold(int cp) { small_net_threshold_ = (cp < 0 ? 0 : (cp > 3000 ? 3000 : cp)); }
    int small_net_threshold() const { return small_net_threshold_; }
    void arm_search(bool ponder = false);
    void ponderhit();
    void stop();
    Move probe_ponder_move(Board& board, Move best_move) const;

    SearchResult search(Board& board, const SearchLimits& limits);

private:
    struct alignas(64) Worker {
        int id = 0;
        int root_depth = 0;
        int seldepth = 0;
        bool use_nnue = false;
        bool use_small_nnue = false;
        int optimism[COLOR_NB]{};
        uint64_t local_nodes = 0;
        uint64_t local_tb_hits = 0;
        mutable uint64_t local_small_evals = 0;
        mutable uint64_t local_big_evals = 0;
        alignas(64) std::atomic<uint64_t> nodes{0};
        alignas(64) std::atomic<uint64_t> tb_hits{0};
        Move killers[MAX_PLY][2]{};
        static constexpr int LOW_PLY_SIZE = 4;
        static constexpr size_t PAWN_HIST_SIZE = 256;
        int16_t low_ply_history[LOW_PLY_SIZE][SQUARE_NB][SQUARE_NB]{};
        int16_t history[COLOR_NB][SQUARE_NB][SQUARE_NB][2][2]{};
        int16_t piece_history[PIECE_NB][SQUARE_NB]{};
        int16_t pawn_history[PAWN_HIST_SIZE][PIECE_NB][SQUARE_NB]{};
        int16_t conthist[PIECE_NB][SQUARE_NB][PIECE_NB][SQUARE_NB]{};
        int16_t cap_history[PIECE_NB][SQUARE_NB][PIECE_TYPE_NB]{};
        static constexpr size_t CORR_SIZE = 16384;
        static constexpr size_t NP_CORR_SIZE = 8192;
        static constexpr int CORR_GRAIN = 64;
        int16_t pawn_corr[COLOR_NB][CORR_SIZE]{};
        int16_t non_pawn_corr[COLOR_NB][COLOR_NB][NP_CORR_SIZE]{};
        int16_t minor_corr[COLOR_NB][NP_CORR_SIZE]{};
        int16_t major_corr[COLOR_NB][NP_CORR_SIZE]{};
        int16_t cont_corr[COLOR_NB][PIECE_NB][SQUARE_NB]{};
        int16_t cont_corr2[COLOR_NB][PIECE_NB][SQUARE_NB]{};
        Move countermoves[COLOR_NB][SQUARE_NB][SQUARE_NB]{};
        Move prev_move[MAX_PLY]{};
        Piece prev_piece[MAX_PLY]{};
        Move excluded_move[MAX_PLY]{};
        int static_eval[MAX_PLY]{};
        int double_ext[MAX_PLY]{};
        int prior_reduction[MAX_PLY]{};
        int cutoff_cnt[MAX_PLY + 2]{};
        Move pv_table[MAX_PLY][MAX_PLY]{};
        int pv_length[MAX_PLY]{};
        uint64_t root_nodes[SQUARE_NB][SQUARE_NB]{};
        std::vector<Move> root_excluded;
        std::vector<Move> root_allowed;
        nnue::AccumulatorStack nnue_stack;
        nnue::SmallAccumulatorStack small_nnue_stack;
        struct PlyScratch {
            Move quiet_tried[256];
            Move cap_tried[256];
            MoveList caps;
            int cap_scores[256];
            Move bad_caps[256];
            MoveList quiets;
            Move quiet_moves[256];
            int quiet_scores[256];
            int quiet_hists[256];
        };
        std::array<PlyScratch, MAX_PLY * 2> scratch{};
    };

    TranspositionTable tt_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> search_armed_{false};
    std::atomic<bool> pondering_{false};
    int num_threads_ = 1;
    int multipv_ = 1;
    int tb_probe_depth_ = 1;
    int tb_probe_limit_ = 7;
    bool fifty_move_rule_ = true;
    int64_t move_overhead_ms_ = 25;
    int small_net_threshold_ = 650;
    std::vector<std::unique_ptr<Worker>> workers_;
    std::vector<Move> tb_root_filter_;
    bool tb_swindle_mode_ = false;
    bool tb_fighting_draw_mode_ = false;
#if !defined(__EMSCRIPTEN__)
    void start_pool();
    void stop_pool();
    void helper_loop(int id);
    std::vector<std::thread> helper_threads_;
    std::mutex pool_mtx_;
    std::condition_variable pool_cv_;
    std::condition_variable pool_done_cv_;
    std::mutex ponder_mtx_;
    std::condition_variable ponder_cv_;
    uint64_t search_gen_ = 0;
    int active_helpers_ = 0;
    bool pool_exit_ = false;
    Board pool_board_;
    SearchLimits pool_limits_;
    std::vector<SearchResult> pool_results_;
#endif

    uint64_t max_nodes_ = 0;
    std::atomic<int64_t> start_time_ms_{0};
    int64_t hard_limit_ms_ = 0;
    int64_t soft_limit_ms_ = 0;
    bool time_managed_ = false;
    bool fixed_movetime_ = false;
    bool low_time_no_inc_ = false;

    uint64_t total_nodes() const;
    uint64_t total_tb_hits() const;
    void check_time(Worker& w);
    int64_t elapsed_ms() const;

    int raw_eval_unscaled(const Worker& w, const Board& board, int ply) const;
    int scale_eval(const Worker& w, const Board& board, int ev) const;
    int compute_corr(const Worker& w, const Board& board, int ply) const;
    int eval_node(const Worker& w, const Board& board, int ply) const;
    static void update_stat(int16_t& entry, int bonus);
    void update_quiet_histories(Worker& w, const Board& board, Move m, int ply, int bonus, Bitboard opp_threats);
    void update_cap_history(Worker& w, const Board& board, Move m, int bonus);
    int get_quiet_history(const Worker& w, const Board& board, Move m, int ply, Bitboard opp_threats) const;

    int negamax(Worker& w, Board& board, int depth, int alpha, int beta, int ply, bool allow_null, bool cut_node, bool in_chk);
    int quiescence(Worker& w, Board& board, int alpha, int beta, int ply, bool in_chk);
    void pick_best_move(Move* moves, int* scores, int count, int idx) const;
    SearchResult run_worker(Worker& w, Board board, const SearchLimits& limits, bool is_main);
};

} // namespace chess
