#include "search.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "tb.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#if !defined(__EMSCRIPTEN__)
#include <thread>
#endif

namespace chess {

namespace {

constexpr int MVV_LVA[PIECE_TYPE_NB][PIECE_TYPE_NB] = {
    { 15, 25, 35, 45, 55, 0 }, // P
    { 14, 24, 34, 44, 54, 0 }, // N
    { 13, 23, 33, 43, 53, 0 }, // B
    { 12, 22, 32, 42, 52, 0 }, // R
    { 11, 21, 31, 41, 51, 0 }, // Q
    { 10, 20, 30, 40, 50, 0 }  // K
};

constexpr int Q_PIECE_VAL[PIECE_TYPE_NB] = { 100, 325, 335, 520, 980, 0 };

constexpr int LMR_SCALE = 1024;

struct LMRTable {
    int table[64][64]{};
    void init() {
        double base_v = static_cast<double>(params::LMRBase) / 100.0;
        double div_v  = static_cast<double>(params::LMRDiv) / 100.0;
        for (int d = 1; d < 64; ++d) {
            for (int m = 1; m < 64; ++m) {
                double base = base_v + std::log(static_cast<double>(d)) *
                                       std::log(static_cast<double>(m)) / div_v;
                table[d][m] = static_cast<int>(base * LMR_SCALE);
            }
        }
    }
    LMRTable() { init(); }
};

LMRTable LMR;
constexpr int HISTORY_MAX = 16384;

struct QuietHistCtx {
    const int16_t (*hist)[SQUARE_NB][2][2];
    const int16_t (*low_ply)[SQUARE_NB];
    const int16_t (*piece_hist)[SQUARE_NB];
    const int16_t (*pawn_hist)[SQUARE_NB];
    const int16_t (*ch1)[SQUARE_NB];
    const int16_t (*ch2)[SQUARE_NB];
    const int16_t (*ch4)[SQUARE_NB];
    const int16_t (*ch6)[SQUARE_NB];
    Bitboard opp_threats;

    template <typename WorkerT>
    QuietHistCtx(const WorkerT& w, const Board& board, int ply, Bitboard threats)
        : hist(w.history[board.side()]),
          low_ply(ply < WorkerT::LOW_PLY_SIZE ? w.low_ply_history[ply] : nullptr),
          piece_hist(w.piece_history),
          pawn_hist(w.pawn_history[board.pawn_hash() & (WorkerT::PAWN_HIST_SIZE - 1)]),
          ch1((ply >= 1 && w.prev_piece[ply - 1] != NO_PIECE && !w.prev_move[ply - 1].is_null())
                  ? w.conthist[w.prev_piece[ply - 1]][w.prev_move[ply - 1].to()]
                  : nullptr),
          ch2((ply >= 2 && w.prev_piece[ply - 2] != NO_PIECE && !w.prev_move[ply - 2].is_null())
                  ? w.conthist[w.prev_piece[ply - 2]][w.prev_move[ply - 2].to()]
                  : nullptr),
          ch4((ply >= 4 && w.prev_piece[ply - 4] != NO_PIECE && !w.prev_move[ply - 4].is_null())
                  ? w.conthist[w.prev_piece[ply - 4]][w.prev_move[ply - 4].to()]
                  : nullptr),
          ch6((ply >= 6 && w.prev_piece[ply - 6] != NO_PIECE && !w.prev_move[ply - 6].is_null())
                  ? w.conthist[w.prev_piece[ply - 6]][w.prev_move[ply - 6].to()]
                  : nullptr),
          opp_threats(threats) {}

    inline int get(const Board& board, Move m) const {
        int from = m.from();
        int to = m.to();
        int f_att = (opp_threats & sq_bb(from)) ? 1 : 0;
        int t_att = (opp_threats & sq_bb(to)) ? 1 : 0;
        int h = hist[from][to][f_att][t_att];
        if (low_ply) h += low_ply[from][to] / 2;
        Piece moved = board.piece_on(from);
        if (moved != NO_PIECE) {
            h += piece_hist[moved][to] / 2;
            h += pawn_hist[moved][to] / 2;
            if (ch1) h += ch1[moved][to];
            if (ch2) h += ch2[moved][to];
            if (ch4) h += ch4[moved][to] / 2;
            if (ch6) h += ch6[moved][to] / 4;
        }
        return h;
    }
};

} // namespace

void rebuild_lmr_table() {
    LMR.init();
}

Searcher::Searcher(size_t tt_mb, int num_threads) : tt_(tt_mb) {
    set_threads(num_threads);
}

Searcher::~Searcher() {
#if !defined(__EMSCRIPTEN__)
    stop_pool();
#endif
}

#if !defined(__EMSCRIPTEN__)
void Searcher::stop_pool() {
    {
        std::lock_guard<std::mutex> lock(pool_mtx_);
        if (helper_threads_.empty()) return;
        pool_exit_ = true;
        pool_cv_.notify_all();
    }
    for (auto& t : helper_threads_) {
        if (t.joinable()) t.join();
    }
    helper_threads_.clear();
    std::lock_guard<std::mutex> lock(pool_mtx_);
    pool_exit_ = false;
}

void Searcher::start_pool() {
    stop_pool();
    pool_results_.resize(static_cast<size_t>(num_threads_));
    for (int i = 1; i < num_threads_; ++i) {
        helper_threads_.emplace_back([this, i]() { helper_loop(i); });
    }
}

void Searcher::helper_loop(int id) {
    uint64_t seen_gen = 0;
    while (true) {
        Board local_board;
        SearchLimits local_limits;
        {
            std::unique_lock<std::mutex> lock(pool_mtx_);
            pool_cv_.wait(lock, [&]() { return pool_exit_ || search_gen_ != seen_gen; });
            if (pool_exit_) return;
            seen_gen = search_gen_;
            local_board = pool_board_;
            local_limits = pool_limits_;
        }
        SearchResult res = run_worker(*workers_[static_cast<size_t>(id)], local_board, local_limits, false);
        {
            std::lock_guard<std::mutex> lock(pool_mtx_);
            pool_results_[static_cast<size_t>(id)] = std::move(res);
            if (--active_helpers_ == 0) {
                pool_done_cv_.notify_one();
            }
        }
    }
}
#endif

void Searcher::clear_tt() {
    tt_.clear();
    for (auto& w : workers_) {
        std::memset(w->low_ply_history, 0, sizeof(w->low_ply_history));
        std::memset(w->history, 0, sizeof(w->history));
        std::memset(w->piece_history, 0, sizeof(w->piece_history));
        std::memset(w->pawn_history, 0, sizeof(w->pawn_history));
        std::memset(w->conthist, 0, sizeof(w->conthist));
        std::memset(w->cap_history, 0, sizeof(w->cap_history));
        std::memset(w->pawn_corr, 0, sizeof(w->pawn_corr));
        std::memset(w->non_pawn_corr, 0, sizeof(w->non_pawn_corr));
        std::memset(w->minor_corr, 0, sizeof(w->minor_corr));
        std::memset(w->major_corr, 0, sizeof(w->major_corr));
        std::memset(w->cont_corr, 0, sizeof(w->cont_corr));
        std::memset(w->cont_corr2, 0, sizeof(w->cont_corr2));
        std::fill_n(&w->countermoves[0][0][0], COLOR_NB * SQUARE_NB * SQUARE_NB, Move{});
    }
}

void Searcher::set_threads(int n) {
#if !defined(__EMSCRIPTEN__)
    stop_pool();
#endif
    num_threads_ = std::clamp(n, 1, 64);
    workers_.clear();
    workers_.reserve(num_threads_);
    for (int i = 0; i < num_threads_; ++i) {
        auto w = std::make_unique<Worker>();
        w->id = i;
        workers_.push_back(std::move(w));
    }
#if !defined(__EMSCRIPTEN__)
    start_pool();
#endif
}

uint64_t Searcher::total_nodes() const {
    uint64_t sum = 0;
    for (const auto& w : workers_) {
        sum += w->nodes.load(std::memory_order_relaxed);
    }
    return sum;
}

uint64_t Searcher::total_tb_hits() const {
    uint64_t sum = 0;
    for (const auto& w : workers_) {
        sum += w->tb_hits.load(std::memory_order_relaxed);
    }
    return sum;
}

namespace {
int64_t steady_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
} // namespace

void Searcher::arm_search(bool ponder) {
    stop_.store(false, std::memory_order_relaxed);
    start_time_ms_.store(steady_now_ms(), std::memory_order_release);
    pondering_.store(ponder, std::memory_order_release);
    search_armed_.store(true, std::memory_order_release);
}

void Searcher::ponderhit() {
    start_time_ms_.store(steady_now_ms(), std::memory_order_release);
#if !defined(__EMSCRIPTEN__)
    {
        std::lock_guard<std::mutex> lock(ponder_mtx_);
        pondering_.store(false, std::memory_order_release);
    }
    ponder_cv_.notify_all();
#else
    pondering_.store(false, std::memory_order_release);
#endif
}

void Searcher::stop() {
    stop_.store(true, std::memory_order_relaxed);
#if !defined(__EMSCRIPTEN__)
    {
        std::lock_guard<std::mutex> lock(ponder_mtx_);
        pondering_.store(false, std::memory_order_release);
    }
    ponder_cv_.notify_all();
#else
    pondering_.store(false, std::memory_order_release);
#endif
}

Move Searcher::probe_ponder_move(Board& board, Move best_move) const {
    if (best_move.is_null()) return Move{};
    UndoState undo;
    board.make_move(best_move, undo);
    Move ponder_mv{};
    TTEntry entry;
    if (tt_.probe(board.hash(), entry) && !entry.best_move.is_null()) {
        MoveList legal;
        generate_legal(board, legal, false);
        for (int i = 0; i < legal.size(); ++i) {
            if (legal[i] == entry.best_move) {
                ponder_mv = entry.best_move;
                break;
            }
        }
    }
    board.unmake_move(best_move, undo);
    return ponder_mv;
}

int64_t Searcher::elapsed_ms() const {
    return std::max<int64_t>(0, steady_now_ms() - start_time_ms_.load(std::memory_order_acquire));
}

void Searcher::check_time(Worker& w) {
    if (w.id != 0) return;
    if (pondering_.load(std::memory_order_relaxed)) return;
    if (max_nodes_ > 0 && total_nodes() >= max_nodes_) {
        stop_.store(true, std::memory_order_relaxed);
        return;
    }
    if (time_managed_ && elapsed_ms() >= hard_limit_ms_) {
        stop_.store(true, std::memory_order_relaxed);
    }
}

int Searcher::raw_eval_unscaled(const Worker& w, const Board& board, int ply) const {
    if (!w.use_nnue) return evaluate(board);
    if (w.use_small_nnue) {
        int simple = nnue::simple_eval(board);
        if (std::abs(simple) >= small_net_threshold_) {
            int small_ev = w.small_nnue_stack.evaluate(board, ply, nnue::global_small_network());
            if (std::abs(small_ev) >= 250) {
                ++w.local_small_evals;
                return small_ev;
            }
        }
        ++w.local_big_evals;
    }
    return w.nnue_stack.evaluate(board, ply);
}

int Searcher::scale_eval(const Worker& w, const Board& board, int ev) const {
    Bitboard wn = board.piece_bb(WHITE, KNIGHT), bn = board.piece_bb(BLACK, KNIGHT);
    Bitboard wb = board.piece_bb(WHITE, BISHOP), bb = board.piece_bb(BLACK, BISHOP);
    Bitboard wr = board.piece_bb(WHITE, ROOK),   br = board.piece_bb(BLACK, ROOK);
    Bitboard wq = board.piece_bb(WHITE, QUEEN),  bq = board.piece_bb(BLACK, QUEEN);

    int material = 3 * popcount(wn | bn)
                 + 3 * popcount(wb | bb)
                 + 5 * popcount(wr | br)
                 + 9 * popcount(wq | bq);
    int opt = w.optimism[board.side()];
    ev = (ev * (768 + material * 5) + opt * (128 + material * 8)) / 1024;

    // Opposite-colored bishop pure endgame scaling, aware of passed-pawn file span.
    if (ev != 0 && (wq | bq | wr | br | wn | bn) == 0ULL && popcount(wb) == 1 && popcount(bb) == 1) {
        constexpr Bitboard LIGHT_SQ = 0x55AA55AA55AA55AAULL;
        bool w_light = (wb & LIGHT_SQ) != 0ULL;
        bool b_light = (bb & LIGHT_SQ) != 0ULL;
        if (w_light != b_light) {
            Color strong = (ev > 0) ? board.side() : ~board.side();
            Bitboard sp = board.piece_bb(strong, PAWN);
            Bitboard wp = board.piece_bb(~strong, PAWN);
            int pass_cnt = 0;
            int min_f = 8, max_f = -1;
            Bitboard tmp = sp;
            while (tmp) {
                int sq = pop_lsb(tmp);
                int f = file_of(sq);
                int r = rank_of(sq);
                Bitboard files = (FILE_A_BB << f);
                if (f > 0) files |= (FILE_A_BB << (f - 1));
                if (f < 7) files |= (FILE_A_BB << (f + 1));
                Bitboard ahead = (strong == WHITE)
                                     ? ((r < 7) ? (~0ULL << (8 * (r + 1))) : 0ULL)
                                     : ((r > 0) ? ((1ULL << (8 * r)) - 1ULL) : 0ULL);
                if ((wp & files & ahead) == 0ULL) {
                    ++pass_cnt;
                    if (f < min_f) min_f = f;
                    if (f > max_f) max_f = f;
                }
            }
            if (pass_cnt >= 2 && (max_f - min_f) >= 4) {
                // Two widely separated passed pawns (e.g. b + h) are typically winning, not drawish.
            } else if (pass_cnt <= 1) {
                ev = (ev * 5) / 10;
            } else {
                ev = (ev * 7) / 10;
            }
        }
    }

    // Insufficient mating material dampening & bare-king endgame mop-up (including KBNvK corner driving).
    if (ev != 0) {
        Color strong = (ev > 0) ? board.side() : ~board.side();
        Color weak = ~strong;
        bool has_mating_mat = true;
        if (board.piece_bb(strong, PAWN) == 0ULL &&
            board.piece_bb(strong, QUEEN) == 0ULL &&
            board.piece_bb(strong, ROOK) == 0ULL) {
            int s_n = popcount(board.piece_bb(strong, KNIGHT));
            int s_b = popcount(board.piece_bb(strong, BISHOP));
            if (s_n + s_b <= 1) {
                ev /= 8;
                has_mating_mat = false;
            } else if (s_n == 2 && s_b == 0) {
                ev /= 4;
                has_mating_mat = false;
            }
        }
        if (has_mating_mat && board.color_bb(weak) == board.piece_bb(weak, KING)) {
            bool strong_has_piece_mate = (board.piece_bb(strong, QUEEN) | board.piece_bb(strong, ROOK)) != 0ULL ||
                                         (popcount(board.piece_bb(strong, BISHOP)) >= 2) ||
                                         (popcount(board.piece_bb(strong, BISHOP)) >= 1 && popcount(board.piece_bb(strong, KNIGHT)) >= 1);
            int mopup_thresh = strong_has_piece_mate ? 120 : 300;
            if (std::abs(ev) >= mopup_thresh) {
                int wksq = board.king_sq(strong);
                int lksq = board.king_sq(weak);
                int lf = file_of(lksq), lr = rank_of(lksq);
                int wf = file_of(wksq), wr = rank_of(wksq);
                int center_md = std::max(3 - lf, lf - 4) + std::max(3 - lr, lr - 4);
                int k_dist = std::abs(wf - lf) + std::abs(wr - lr);
                int mopup = center_md * 12 + (14 - k_dist) * 5;
                if (board.piece_bb(strong, PAWN) == 0ULL &&
                    board.piece_bb(strong, QUEEN) == 0ULL &&
                    board.piece_bb(strong, ROOK) == 0ULL &&
                    popcount(board.piece_bb(strong, BISHOP)) == 1 &&
                    popcount(board.piece_bb(strong, KNIGHT)) == 1) {
                    constexpr Bitboard LIGHT_SQ = 0x55AA55AA55AA55AAULL;
                    bool light_b = (board.piece_bb(strong, BISHOP) & LIGHT_SQ) != 0ULL;
                    int c1 = light_b ? A8 : A1;
                    int c2 = light_b ? H1 : H8;
                    int d1 = std::abs(lf - file_of(c1)) + std::abs(lr - rank_of(c1));
                    int d2 = std::abs(lf - file_of(c2)) + std::abs(lr - rank_of(c2));
                    mopup += (14 - std::min(d1, d2)) * 20;
                }
                ev += (strong == board.side()) ? mopup : -mopup;
            }
        }
    }

    if (fifty_move_rule_) {
        int hmc = board.halfmove_clock();
        if (hmc >= 50) {
            ev = (ev * 3 * (100 - std::min(hmc, 100))) / 200;
        } else if (hmc >= 14) {
            ev = (ev * (200 - hmc)) / 200;
        }
    }
    return ev;
}

int Searcher::compute_corr(const Worker& w, const Board& board, int ply) const {
    Color side = board.side();
    int corr = w.pawn_corr[side][board.pawn_hash() & (Worker::CORR_SIZE - 1)] / Worker::CORR_GRAIN;
    corr += (w.non_pawn_corr[side][WHITE][board.non_pawn_hash(WHITE) & (Worker::NP_CORR_SIZE - 1)] +
             w.non_pawn_corr[side][BLACK][board.non_pawn_hash(BLACK) & (Worker::NP_CORR_SIZE - 1)]) /
            (2 * Worker::CORR_GRAIN);
    corr += (w.minor_corr[side][board.minor_hash() & (Worker::NP_CORR_SIZE - 1)] +
             w.major_corr[side][board.major_hash() & (Worker::NP_CORR_SIZE - 1)]) /
            (3 * Worker::CORR_GRAIN);
    if (ply >= 1 && w.prev_piece[ply - 1] != NO_PIECE && !w.prev_move[ply - 1].is_null()) {
        corr += w.cont_corr[side][w.prev_piece[ply - 1]][w.prev_move[ply - 1].to()] / (2 * Worker::CORR_GRAIN);
    }
    if (ply >= 2 && w.prev_piece[ply - 2] != NO_PIECE && !w.prev_move[ply - 2].is_null()) {
        corr += w.cont_corr2[side][w.prev_piece[ply - 2]][w.prev_move[ply - 2].to()] / (4 * Worker::CORR_GRAIN);
    }
    return corr;
}

int Searcher::eval_node(const Worker& w, const Board& board, int ply) const {
    return scale_eval(w, board, raw_eval_unscaled(w, board, ply));
}

void Searcher::update_stat(int16_t& entry, int bonus) {
    int clamped = std::clamp(bonus, -HISTORY_MAX, HISTORY_MAX);
    int cur = entry;
    cur += clamped - (cur * std::abs(clamped)) / HISTORY_MAX;
    entry = static_cast<int16_t>(std::clamp(cur, -HISTORY_MAX, HISTORY_MAX));
}

void Searcher::update_quiet_histories(Worker& w, const Board& board, Move m, int ply, int bonus, Bitboard opp_threats) {
    Color us = board.side();
    int f_att = (opp_threats & sq_bb(m.from())) ? 1 : 0;
    int t_att = (opp_threats & sq_bb(m.to())) ? 1 : 0;
    update_stat(w.history[us][m.from()][m.to()][f_att][t_att], bonus);
    if (ply < Worker::LOW_PLY_SIZE) {
        update_stat(w.low_ply_history[ply][m.from()][m.to()], bonus);
    }
    Piece moved = board.piece_on(m.from());
    if (moved != NO_PIECE) {
        update_stat(w.piece_history[moved][m.to()], bonus);
        update_stat(w.pawn_history[board.pawn_hash() & (Worker::PAWN_HIST_SIZE - 1)][moved][m.to()], bonus);
        if (ply >= 1 && w.prev_piece[ply - 1] != NO_PIECE && !w.prev_move[ply - 1].is_null()) {
            update_stat(w.conthist[w.prev_piece[ply - 1]][w.prev_move[ply - 1].to()][moved][m.to()], bonus);
        }
        if (ply >= 2 && w.prev_piece[ply - 2] != NO_PIECE && !w.prev_move[ply - 2].is_null()) {
            update_stat(w.conthist[w.prev_piece[ply - 2]][w.prev_move[ply - 2].to()][moved][m.to()], bonus);
        }
        if (ply >= 4 && w.prev_piece[ply - 4] != NO_PIECE && !w.prev_move[ply - 4].is_null()) {
            update_stat(w.conthist[w.prev_piece[ply - 4]][w.prev_move[ply - 4].to()][moved][m.to()], bonus / 2);
        }
        if (ply >= 6 && w.prev_piece[ply - 6] != NO_PIECE && !w.prev_move[ply - 6].is_null()) {
            update_stat(w.conthist[w.prev_piece[ply - 6]][w.prev_move[ply - 6].to()][moved][m.to()], bonus / 4);
        }
    }
}

void Searcher::update_cap_history(Worker& w, const Board& board, Move m, int bonus) {
    Piece moved = board.piece_on(m.from());
    PieceType victim = m.is_ep() ? PAWN : type_of(board.piece_on(m.to()));
    if (moved != NO_PIECE && victim < PIECE_TYPE_NB) {
        update_stat(w.cap_history[moved][m.to()][victim], bonus);
    }
}

int Searcher::get_quiet_history(const Worker& w, const Board& board, Move m, int ply, Bitboard opp_threats) const {
    int f_att = (opp_threats & sq_bb(m.from())) ? 1 : 0;
    int t_att = (opp_threats & sq_bb(m.to())) ? 1 : 0;
    int h = w.history[board.side()][m.from()][m.to()][f_att][t_att];
    if (ply < Worker::LOW_PLY_SIZE) {
        h += w.low_ply_history[ply][m.from()][m.to()] / 2;
    }
    Piece moved = board.piece_on(m.from());
    if (moved != NO_PIECE) {
        h += w.piece_history[moved][m.to()] / 2;
        h += w.pawn_history[board.pawn_hash() & (Worker::PAWN_HIST_SIZE - 1)][moved][m.to()] / 2;
        if (ply >= 1 && w.prev_piece[ply - 1] != NO_PIECE && !w.prev_move[ply - 1].is_null()) {
            h += w.conthist[w.prev_piece[ply - 1]][w.prev_move[ply - 1].to()][moved][m.to()];
        }
        if (ply >= 2 && w.prev_piece[ply - 2] != NO_PIECE && !w.prev_move[ply - 2].is_null()) {
            h += w.conthist[w.prev_piece[ply - 2]][w.prev_move[ply - 2].to()][moved][m.to()];
        }
        if (ply >= 4 && w.prev_piece[ply - 4] != NO_PIECE && !w.prev_move[ply - 4].is_null()) {
            h += w.conthist[w.prev_piece[ply - 4]][w.prev_move[ply - 4].to()][moved][m.to()] / 2;
        }
        if (ply >= 6 && w.prev_piece[ply - 6] != NO_PIECE && !w.prev_move[ply - 6].is_null()) {
            h += w.conthist[w.prev_piece[ply - 6]][w.prev_move[ply - 6].to()][moved][m.to()] / 4;
        }
    }
    return h;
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

int Searcher::quiescence(Worker& w, Board& board, int alpha, int beta, int ply, bool in_chk) {
    if (ply > w.seldepth) w.seldepth = ply;
    uint64_t ln = ++w.local_nodes;
    if ((ln & 1023) == 0) {
        w.nodes.store(ln, std::memory_order_relaxed);
        w.tb_hits.store(w.local_tb_hits, std::memory_order_relaxed);
        check_time(w);
    }
    if (stop_.load(std::memory_order_relaxed)) return 0;

    if (board.is_insufficient_material()) {
        return 0;
    }
    if (fifty_move_rule_ && board.is_fifty_move_draw()) {
        if (in_chk) {
            MoveList ev_list;
            generate_evasions(board, ev_list);
            Color us = board.side();
            bool has_legal = false;
            for (int i = 0; i < ev_list.size(); ++i) {
                UndoState u;
                board.make_move(ev_list[i], u);
                bool ok = !board.in_check(us);
                board.unmake_move(ev_list[i], u);
                if (ok) { has_legal = true; break; }
            }
            if (!has_legal) return -SCORE_MATE + ply;
        }
        return 0;
    }

    if (ply >= MAX_PLY - 1) return eval_node(w, board, ply);

    if (tb_probe_limit_ > 0 && popcount(board.all_occ()) <= std::min(tb_probe_limit_, 4)) {
        int tb_sc = tb::probe_builtin_score(board, ply);
        if (tb_sc != SCORE_NONE) {
            bool skip_tb = (tb_swindle_mode_ && (((ply & 1) == 0) ? (tb_sc < 0) : (tb_sc > 0))) ||
                           (tb_fighting_draw_mode_ && tb_sc == 0);
            if (!skip_tb) {
                ++w.local_tb_hits;
                return tb_sc;
            }
        }
    }

    int orig_alpha = alpha;
    bool is_pv = (beta - alpha > 1);

    TTEntry tt_entry;
    Move tt_move{};
    bool tt_hit = tt_.probe(board.hash(), tt_entry);
    bool tt_pv = is_pv || (tt_hit && tt_entry.pv);
    auto tt_score_blocked = [&](int sc) -> bool {
        if (tb_swindle_mode_) {
            bool is_our_tb_loss = ((ply & 1) == 0) ? (sc <= -(tb::SCORE_TB_WIN - 512)) : (sc >= (tb::SCORE_TB_WIN - 512));
            if (is_our_tb_loss) return true;
        }
        if (tb_fighting_draw_mode_ && sc == 0 && tt_entry.best_move.is_null()) {
            return true;
        }
        return false;
    };
    if (tt_hit) {
        tt_move = tt_entry.best_move;
        int tt_score = TranspositionTable::score_from_tt(tt_entry.score, ply);
        if (!is_pv && !tt_score_blocked(tt_score)) {
            if (tt_entry.flag == TT_EXACT) return tt_score;
            if (tt_entry.flag == TT_LOWER && tt_score >= beta) return tt_score;
            if (tt_entry.flag == TT_UPPER && tt_score <= alpha) return tt_score;
        }
    }

    int raw_unscaled = SCORE_NONE;
    int stand_pat = -SCORE_INF;
    int best_score = -SCORE_INF;
    if (!in_chk) {
        raw_unscaled = (tt_hit && tt_entry.eval != SCORE_NONE)
                           ? static_cast<int>(tt_entry.eval)
                           : raw_eval_unscaled(w, board, ply);
        Color side = board.side();
        int corr = compute_corr(w, board, ply);
        stand_pat = std::clamp(scale_eval(w, board, raw_unscaled) + corr, -SCORE_MATE_IN_MAX + 1, SCORE_MATE_IN_MAX - 1);
        best_score = stand_pat;
        if (tt_hit) {
            int tt_sc = TranspositionTable::score_from_tt(tt_entry.score, ply);
            if (std::abs(tt_sc) < SCORE_MATE_IN_MAX && !tt_score_blocked(tt_sc)) {
                if (tt_entry.flag == TT_EXACT ||
                    (tt_entry.flag == TT_LOWER && tt_sc > best_score) ||
                    (tt_entry.flag == TT_UPPER && tt_sc < best_score)) {
                    best_score = tt_sc;
                }
            }
        }
        if (best_score >= beta) return best_score;
        if (best_score > alpha) alpha = best_score;

        Bitboard promo_pawns = board.piece_bb(side, PAWN) & (side == WHITE ? RANK_7_BB : RANK_2_BB);
        if (!promo_pawns && stand_pat + 1050 < alpha && board.has_non_pawn_material(side)) {
            return best_score;
        }
    }

    MoveList list;
    if (in_chk) {
        generate_evasions(board, list);
    } else {
        generate_pseudo_legal(board, list, true);
    }
    if (list.empty()) {
        if (in_chk) return -SCORE_MATE + ply;
        TTFlag flag = (best_score >= beta) ? TT_LOWER : (best_score > orig_alpha ? TT_EXACT : TT_UPPER);
        tt_.store(board.hash(), 0, best_score, flag, Move{}, ply, tt_pv, raw_unscaled);
        return best_score;
    }

    int scores[256];
    if (in_chk) {
        QuietHistCtx qh_ctx(w, board, ply, 0ULL);
        for (int i = 0; i < list.size(); ++i) {
            Move lm = list[i];
            if (lm == tt_move) {
                scores[i] = 2000000;
            } else if (lm.is_capture() || lm.is_promotion()) {
                Piece moved = board.piece_on(lm.from());
                PieceType attacker = type_of(moved);
                PieceType victim = lm.is_ep() ? PAWN : (lm.is_capture() ? type_of(board.piece_on(lm.to())) : PAWN);
                int cap_h = (lm.is_capture() && moved != NO_PIECE && victim < PIECE_TYPE_NB)
                                ? w.cap_history[moved][lm.to()][victim] / 4
                                : 0;
                scores[i] = 100000 + MVV_LVA[attacker][victim] * 100 + (lm.is_promotion() ? 9000 : 0) + cap_h;
            } else {
                scores[i] = qh_ctx.get(board, lm);
            }
        }
    } else {
        for (int i = 0; i < list.size(); ++i) {
            Move lm = list[i];
            if (lm == tt_move) {
                scores[i] = 2000000;
            } else {
                Piece moved = board.piece_on(lm.from());
                PieceType attacker = type_of(moved);
                PieceType victim = lm.is_ep() ? PAWN : (lm.is_capture() ? type_of(board.piece_on(lm.to())) : PAWN);
                int cap_h = (lm.is_capture() && moved != NO_PIECE && victim < PIECE_TYPE_NB)
                                ? w.cap_history[moved][lm.to()][victim] / 4
                                : 0;
                scores[i] = 100000 + MVV_LVA[attacker][victim] * 100 + (lm.is_promotion() ? 9000 : 0) + cap_h;
            }
        }
    }

    Color us = board.side();
    Bitboard pinned = 0ULL;
    bool pinned_ready = in_chk;
    Move best_move{};
    int legal_moves = 0;

    for (int i = 0; i < list.size(); ++i) {
        pick_best_move(list.moves.data(), scores, list.size(), i);
        Move m = list[i];

        if (!in_chk) {
            if (!m.is_promotion()) {
                PieceType vic = m.is_ep() ? PAWN : type_of(board.piece_on(m.to()));
                if (vic < PIECE_TYPE_NB && stand_pat + Q_PIECE_VAL[vic] + 200 < alpha) {
                    continue;
                }
                if (!board.see_ge(m, 0)) {
                    continue;
                }
            }
        } else if (legal_moves > 0 && !m.is_capture() && !m.is_promotion() && best_score > -SCORE_MATE_IN_MAX) {
            if (legal_moves >= 4 && scores[i] < -4000) continue;
        }

        Piece moved_piece = board.piece_on(m.from());
        bool need_chk = in_chk || (type_of(moved_piece) == KING) || m.is_ep();
        if (!need_chk) {
            if (!pinned_ready) {
                pinned = board.pinned_pieces(us);
                pinned_ready = true;
            }
            need_chk = (pinned & sq_bb(m.from())) != 0;
        }

        UndoState undo;
        board.make_move(m, undo);
        if (need_chk && board.in_check(us)) {
            board.unmake_move(m, undo);
            continue;
        }
        tt_.prefetch(board.hash());
        if (w.use_nnue) w.nnue_stack.push_move(us, moved_piece, undo.captured, m, ply);
        if (w.use_small_nnue) w.small_nnue_stack.push_move(us, moved_piece, undo.captured, m, ply, nnue::global_small_network());
        ++legal_moves;

        w.prev_move[ply] = m;
        w.prev_piece[ply] = moved_piece;

        bool child_chk = board.in_check();
        int score = -quiescence(w, board, -beta, -alpha, ply + 1, child_chk);
        board.unmake_move(m, undo);

        if (stop_.load(std::memory_order_relaxed)) return 0;

        if (score > best_score) {
            best_score = score;
            best_move = m;
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) break;
            }
        }
    }

    if (in_chk && legal_moves == 0) {
        return -SCORE_MATE + ply;
    }

    TTFlag flag = (best_score >= beta) ? TT_LOWER : (best_score > orig_alpha ? TT_EXACT : TT_UPPER);
    tt_.store(board.hash(), 0, best_score, flag, best_move, ply, tt_pv, raw_unscaled);
    return best_score;
}

int Searcher::negamax(Worker& w, Board& board, int depth, int alpha, int beta, int ply, bool allow_null, bool cut_node, bool in_chk) {
    w.pv_length[ply] = ply;
    if (ply > w.seldepth) w.seldepth = ply;

    uint64_t ln = ++w.local_nodes;
    if ((ln & 1023) == 0) {
        w.nodes.store(ln, std::memory_order_relaxed);
        w.tb_hits.store(w.local_tb_hits, std::memory_order_relaxed);
        check_time(w);
    }
    if (stop_.load(std::memory_order_relaxed)) return 0;

    bool is_root = (ply == 0);
    bool is_pv = (beta - alpha > 1);
    Move excluded = w.excluded_move[ply];
    bool has_root_excl = is_root && (!w.root_excluded.empty() || !w.root_allowed.empty());
    auto is_root_excl = [&](Move mv) -> bool {
        if (!has_root_excl) return false;
        if (!w.root_allowed.empty()) {
            bool ok = false;
            for (Move am : w.root_allowed) {
                if (am == mv) { ok = true; break; }
            }
            if (!ok) return true;
        }
        for (Move em : w.root_excluded) {
            if (em == mv) return true;
        }
        return false;
    };

    if (!is_root && excluded.is_null()) {
        if (board.is_repetition(ply) || board.is_insufficient_material()) {
            return 0;
        }
        if (fifty_move_rule_ && board.is_fifty_move_draw()) {
            if (in_chk) {
                MoveList ev_list;
                generate_evasions(board, ev_list);
                Color us = board.side();
                bool has_legal = false;
                for (int i = 0; i < ev_list.size(); ++i) {
                    UndoState u;
                    board.make_move(ev_list[i], u);
                    bool ok = !board.in_check(us);
                    board.unmake_move(ev_list[i], u);
                    if (ok) { has_legal = true; break; }
                }
                if (!has_legal) return -SCORE_MATE + ply;
            }
            return 0;
        }
        int tb_limit = std::min(tb_probe_limit_, tb::max_pieces());
        if (tb_limit > 0 && depth >= tb_probe_depth_ && board.castling() == NO_CASTLING && popcount(board.all_occ()) <= tb_limit) {
            int tb_sc = tb::probe_score(board, ply);
            if (tb_sc != SCORE_NONE) {
                bool skip_tb = (tb_swindle_mode_ && (((ply & 1) == 0) ? (tb_sc < 0) : (tb_sc > 0))) ||
                               (tb_fighting_draw_mode_ && tb_sc == 0);
                if (!skip_tb) {
                    ++w.local_tb_hits;
                    TTFlag tb_flag = (tb_sc > 0) ? TT_LOWER : ((tb_sc < 0) ? TT_UPPER : TT_EXACT);
                    if (tb_flag == TT_EXACT ||
                        (tb_flag == TT_LOWER && tb_sc >= beta) ||
                        (tb_flag == TT_UPPER && tb_sc <= alpha)) {
                        tt_.store(board.hash(), std::min(depth + 6, MAX_PLY - 1), tb_sc, tb_flag, Move{}, ply);
                        return tb_sc;
                    }
                    if (is_pv) {
                        if (tb_flag == TT_LOWER && tb_sc > alpha) alpha = tb_sc;
                        else if (tb_flag == TT_UPPER && tb_sc < beta) beta = tb_sc;
                    }
                }
            }
        }
        alpha = std::max(alpha, -SCORE_MATE + ply);
        beta  = std::min(beta,   SCORE_MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    if (ply >= MAX_PLY - 1) return eval_node(w, board, ply);

    if (in_chk && excluded.is_null() && (is_pv || depth <= 3 || ply < 2 * w.root_depth)) ++depth;

    if (depth <= 0) {
        return quiescence(w, board, alpha, beta, ply, in_chk);
    }

    int orig_alpha = alpha;
    Move tt_move{};
    TTEntry tt_entry;
    bool tt_hit = excluded.is_null() && !has_root_excl && tt_.probe(board.hash(), tt_entry);
    int tt_score = 0;
    bool tt_blocked = false;
    if (tt_hit) {
        tt_move = tt_entry.best_move;
        tt_score = TranspositionTable::score_from_tt(tt_entry.score, ply);
        if (tb_swindle_mode_) {
            bool is_our_tb_loss = ((ply & 1) == 0) ? (tt_score <= -(tb::SCORE_TB_WIN - 512)) : (tt_score >= (tb::SCORE_TB_WIN - 512));
            if (is_our_tb_loss) tt_blocked = true;
        }
        if (tb_fighting_draw_mode_ && tt_score == 0 && tt_entry.best_move.is_null()) {
            tt_blocked = true;
        }
        if (!is_pv && !tt_blocked && tt_entry.depth >= depth) {
            if (tt_entry.flag == TT_EXACT) return tt_score;
            if (tt_entry.flag == TT_LOWER && tt_score >= beta) {
                if (depth >= 4 && !tt_move.is_null() && !tt_move.is_capture() && !tt_move.is_promotion()) {
                    Piece ttp = board.piece_on(tt_move.from());
                    if (ttp != NO_PIECE && color_of(ttp) == board.side()) {
                        int tt_b = std::min(8 * depth * depth + 64 * depth, 800);
                        update_stat(w.piece_history[ttp][tt_move.to()], tt_b);
                        if (ply >= 1 && w.prev_piece[ply - 1] != NO_PIECE && !w.prev_move[ply - 1].is_null()) {
                            update_stat(w.conthist[w.prev_piece[ply - 1]][w.prev_move[ply - 1].to()][ttp][tt_move.to()], tt_b);
                        }
                        if (ply >= 2 && w.prev_piece[ply - 2] != NO_PIECE && !w.prev_move[ply - 2].is_null()) {
                            update_stat(w.conthist[w.prev_piece[ply - 2]][w.prev_move[ply - 2].to()][ttp][tt_move.to()], tt_b / 2);
                        }
                    }
                }
                return tt_score;
            }
            if (tt_entry.flag == TT_UPPER && tt_score <= alpha) return tt_score;
        }
    }

    bool tt_pv = is_pv || (tt_hit && tt_entry.pv);
    bool tt_capture = !tt_move.is_null() && tt_move.is_capture();
    if (ply + 1 < MAX_PLY) w.double_ext[ply + 1] = w.double_ext[ply];
    w.cutoff_cnt[ply + 1] = 0;

    // Internal Iterative Reductions (IIR)
    if (((cut_node && depth >= 3) || depth >= 4) &&
        (tt_move.is_null() || (tt_hit && tt_entry.depth + 4 < depth)) &&
        excluded.is_null() && !in_chk) {
        --depth;
    }

    int raw_unscaled = SCORE_NONE;
    int raw_eval = -SCORE_INF;
    int static_ev = -SCORE_INF;
    int abs_corr = 0;
    if (!in_chk) {
        raw_unscaled = (tt_hit && tt_entry.eval != SCORE_NONE)
                           ? static_cast<int>(tt_entry.eval)
                           : raw_eval_unscaled(w, board, ply);
        raw_eval = scale_eval(w, board, raw_unscaled);
        int corr = compute_corr(w, board, ply);
        abs_corr = std::abs(corr);
        static_ev = std::clamp(raw_eval + corr, -SCORE_MATE_IN_MAX + 1, SCORE_MATE_IN_MAX - 1);
    }
    w.static_eval[ply] = static_ev;

    // Hindsight reduction / extension + eval-diff prior-move quiet history update
    if (!is_root && !in_chk && excluded.is_null() && ply >= 1 && w.static_eval[ply - 1] != -SCORE_INF) {
        int swing = static_ev + w.static_eval[ply - 1];
        if (w.prior_reduction[ply] >= 3 && swing < -70) {
            ++depth;
        } else if (w.prior_reduction[ply] >= 3 && swing > 160 && depth >= 2) {
            --depth;
        }
        if (!w.prev_move[ply - 1].is_null() && w.prev_piece[ply - 1] != NO_PIECE) {
            Move pm = w.prev_move[ply - 1];
            if (!pm.is_capture() && !pm.is_promotion()) {
                int ev_bonus = std::clamp(-swing * 3, -600, 600);
                Piece pp = w.prev_piece[ply - 1];
                update_stat(w.piece_history[pp][pm.to()], ev_bonus);
                if (ply >= 2 && w.prev_piece[ply - 2] != NO_PIECE && !w.prev_move[ply - 2].is_null()) {
                    update_stat(w.conthist[w.prev_piece[ply - 2]][w.prev_move[ply - 2].to()][pp][pm.to()], ev_bonus / 2);
                }
            }
        }
    }

    bool improving = false;
    bool opp_worsening = false;
    if (!in_chk) {
        if (ply >= 2 && w.static_eval[ply - 2] != -SCORE_INF) {
            improving = (static_ev > w.static_eval[ply - 2]);
        } else if (ply >= 4 && w.static_eval[ply - 4] != -SCORE_INF) {
            improving = (static_ev > w.static_eval[ply - 4]);
        }
        if (ply >= 1 && w.static_eval[ply - 1] != -SCORE_INF) {
            opp_worsening = (static_ev + w.static_eval[ply - 1] > 1);
        }
    }

    int eval = static_ev;
    if (!in_chk && tt_hit && !tt_blocked && std::abs(tt_score) < SCORE_MATE_IN_MAX) {
        if (tt_entry.flag == TT_EXACT ||
            (tt_entry.flag == TT_LOWER && tt_score > eval) ||
            (tt_entry.flag == TT_UPPER && tt_score < eval)) {
            eval = tt_score;
        }
    }

    bool mate_threat = false;
    if (excluded.is_null()) {
        // Reverse Futility Pruning (scaled by correction-history uncertainty)
        if (!is_pv && !in_chk && depth <= 8 && std::abs(beta) < SCORE_MATE_IN_MAX) {
            int rfp_margin = (improving ? params::RFPImprovingMult : params::RFPNonImprovingMult) * depth
                             - (opp_worsening ? 15 : 0)
                             + (tt_pv ? params::RFPTtPvBonus : 0)
                             + std::min(abs_corr / 3, 60);
            if (eval - rfp_margin >= beta) {
                return (eval + beta) / 2;
            }
        }

        // Razoring
        if (!is_pv && !in_chk && depth <= 3 && std::abs(alpha) < SCORE_MATE_IN_MAX) {
            if (eval + params::RazorMargin * depth < alpha) {
                int q_score = quiescence(w, board, alpha, beta, ply, false);
                if (q_score <= alpha) return q_score;
            }
        }

        // Null-move pruning with high-depth verification against zugzwang
        if (allow_null && !is_pv && !in_chk && depth >= 3 &&
            eval >= beta && static_ev >= beta - 20 * depth + 60 &&
            board.has_non_pawn_material(board.side()) &&
            !(tt_hit && tt_entry.flag == TT_UPPER && tt_score < beta)) {
            int R = 3 + depth / 3 + std::min((eval - beta) / params::NMPEvalDiv, 3) + (!improving && depth >= 4 ? 1 : 0);
            UndoState undo;
            w.prev_move[ply] = Move{};
            w.prev_piece[ply] = NO_PIECE;
            if (ply + 1 < MAX_PLY) w.prior_reduction[ply + 1] = 0;
            if (w.use_nnue) w.nnue_stack.push_null(ply);
            if (w.use_small_nnue) w.small_nnue_stack.push_null(ply);
            board.make_null_move(undo);
            int score = -negamax(w, board, depth - 1 - R, -beta, -beta + 1, ply + 1, false, !cut_node, false);
            board.unmake_null_move(undo);

            if (stop_.load(std::memory_order_relaxed)) return 0;
            if (score <= -SCORE_MATE_IN_MAX) {
                mate_threat = true;
            }
            if (score >= beta) {
                if (score >= SCORE_MATE_IN_MAX) score = beta;
                if (depth < 12) return score;
                Move saved_k0 = w.killers[ply][0];
                Move saved_k1 = w.killers[ply][1];
                int saved_cc = w.cutoff_cnt[ply + 1];
                int saved_pvl = w.pv_length[ply];
                int saved_se = w.static_eval[ply];
                int ver = negamax(w, board, depth - 1 - R, beta - 1, beta, ply, false, cut_node, false);
                w.killers[ply][0] = saved_k0;
                w.killers[ply][1] = saved_k1;
                w.cutoff_cnt[ply + 1] = saved_cc;
                w.pv_length[ply] = saved_pvl;
                w.static_eval[ply] = saved_se;
                if (stop_.load(std::memory_order_relaxed)) return 0;
                if (ver >= beta) return score;
            }
        }

        // ProbCut: shallow reduced search on good captures to prune high-confidence fail-highs
        if (!is_pv && !in_chk && depth >= 5 && std::abs(beta) < SCORE_MATE_IN_MAX) {
            int prob_beta = std::min(beta + params::ProbCutMargin + params::ProbCutNonImp * (!improving), SCORE_MATE_IN_MAX - 1);
            int prob_depth = depth - 4;
            if (prob_beta - static_ev <= 900 &&
                !(tt_hit && tt_entry.depth >= prob_depth && tt_score < prob_beta)) {
                auto& pc_sc = w.scratch[static_cast<size_t>(ply)];
                MoveList& caps = pc_sc.caps;
                generate_pseudo_legal(board, caps, true);
                int* cap_scores = pc_sc.cap_scores;
                for (int i = 0; i < caps.size(); ++i) {
                    Piece mp = board.piece_on(caps[i].from());
                    PieceType att = type_of(mp);
                    PieceType vic = caps[i].is_ep() ? PAWN : (caps[i].is_capture() ? type_of(board.piece_on(caps[i].to())) : PAWN);
                    int ch = (caps[i].is_capture() && mp != NO_PIECE && vic < PIECE_TYPE_NB)
                                 ? w.cap_history[mp][caps[i].to()][vic] / 4
                                 : 0;
                    cap_scores[i] = MVV_LVA[att][vic] * 100 + (caps[i].is_promotion() ? 9000 : 0) + ch;
                }
                Color pc_us = board.side();
                for (int i = 0; i < caps.size(); ++i) {
                    pick_best_move(caps.moves.data(), cap_scores, caps.size(), i);
                    Move cm = caps[i];
                    if (!board.see_ge(cm, prob_beta - static_ev)) continue;

                    Piece pc_moved = board.piece_on(cm.from());
                    UndoState undo;
                    board.make_move(cm, undo);
                    tt_.prefetch(board.hash());
                    if (board.in_check(pc_us)) {
                        board.unmake_move(cm, undo);
                        continue;
                    }
                    if (w.use_nnue) w.nnue_stack.push_move(pc_us, pc_moved, undo.captured, cm, ply);
                    if (w.use_small_nnue) w.small_nnue_stack.push_move(pc_us, pc_moved, undo.captured, cm, ply, nnue::global_small_network());

                    w.prev_move[ply] = cm;
                    w.prev_piece[ply] = pc_moved;
                    if (ply + 1 < MAX_PLY) w.prior_reduction[ply + 1] = 0;

                    bool pc_chk = board.in_check();
                    int score = -quiescence(w, board, -prob_beta, -prob_beta + 1, ply + 1, pc_chk);
                    if (score >= prob_beta) {
                        score = -negamax(w, board, prob_depth, -prob_beta, -prob_beta + 1, ply + 1, true, !cut_node, pc_chk);
                    }
                    board.unmake_move(cm, undo);

                    if (stop_.load(std::memory_order_relaxed)) return 0;
                    if (score >= prob_beta) {
                        tt_.store(board.hash(), prob_depth + 1, score, TT_LOWER, cm, ply, tt_pv, raw_unscaled);
                        return score;
                    }
                }
            }
        }
    }

    Color us = board.side();
    Bitboard pinned = in_chk ? ~0ULL : board.pinned_pieces(us);
    Bitboard opp_pawn_att = 0ULL;
    Bitboard opp_minor_att = 0ULL;
    Bitboard opp_rook_att = 0ULL;
    Bitboard opp_all_att = 0ULL;
    bool threats_ready = false;
    auto ensure_threats = [&]() {
        if (!threats_ready) {
            board.compute_threats(~us, opp_pawn_att, opp_minor_att, opp_rook_att, opp_all_att);
            threats_ready = true;
        }
    };
    auto lesser_threats = [&](PieceType pt) -> Bitboard {
        if (pt == KNIGHT || pt == BISHOP) return opp_pawn_att;
        if (pt == ROOK) return opp_pawn_att | opp_minor_att;
        if (pt == QUEEN) return opp_pawn_att | opp_minor_att | opp_rook_att;
        return 0ULL;
    };
    Move best_move{};
    int best_score = -SCORE_INF;
    int legal_moves = 0;

    auto& sc = w.scratch[static_cast<size_t>(ply + (excluded.is_null() ? 0 : MAX_PLY))];
    Move* quiet_tried = sc.quiet_tried;
    int quiet_count = 0;
    Move* cap_tried = sc.cap_tried;
    int cap_count = 0;

    int lmp_limit = (params::LMPBase + depth * depth) / (improving ? 1 : 2);
    bool skip_quiets = false;

    // 5-Stage MovePicker: TT -> Good Captures/Q-Promos -> Killers/Countermove -> Quiets -> Bad Captures
    enum Stage : int {
        STAGE_TT = 0,
        STAGE_GEN_CAPS,
        STAGE_GOOD_CAPS,
        STAGE_KILLERS,
        STAGE_GEN_QUIETS,
        STAGE_QUIETS,
        STAGE_BAD_CAPS,
        STAGE_DONE
    };

    Stage stage = STAGE_TT;
    Move tried_tt_move{};
    MoveList& caps = sc.caps;
    int* cap_scores = sc.cap_scores;
    int cap_idx = 0;

    Move* bad_caps = sc.bad_caps;
    int bad_cap_count = 0;
    int bad_cap_idx = 0;

    Move killer_cands[3]{};
    int killer_cand_count = 0;
    int killer_idx = 0;
    Move tried_killers[3]{};
    int tried_killer_count = 0;

    MoveList& quiets = sc.quiets;
    Move* quiet_moves = sc.quiet_moves;
    int* quiet_scores = sc.quiet_scores;
    int* quiet_hists = sc.quiet_hists;
    int quiet_len = 0;
    int quiet_idx = 0;

    auto next_move = [&](Move& out_m, int& out_score, bool& out_is_killer) -> bool {
        out_is_killer = false;
        while (stage != STAGE_DONE) {
            if (stage == STAGE_TT) {
                stage = STAGE_GEN_CAPS;
                if (!tt_move.is_null() && tt_move != excluded && !is_root_excl(tt_move) && board.is_pseudo_legal(tt_move)) {
                    tried_tt_move = tt_move;
                    out_m = tt_move;
                    out_score = 2000000;
                    return true;
                }
            } else if (stage == STAGE_GEN_CAPS) {
                if (in_chk) {
                    generate_evasions(board, caps);
                    QuietHistCtx qh_ctx(w, board, ply, 0ULL);
                    for (int k = 0; k < caps.size(); ++k) {
                        Move cm = caps[k];
                        if (cm.is_capture() || cm.is_promotion()) {
                            Piece mp = board.piece_on(cm.from());
                            PieceType att = type_of(mp);
                            PieceType vic = cm.is_ep() ? PAWN : (cm.is_capture() ? type_of(board.piece_on(cm.to())) : PAWN);
                            int cap_h = (cm.is_capture() && mp != NO_PIECE && vic < PIECE_TYPE_NB)
                                            ? w.cap_history[mp][cm.to()][vic]
                                            : 0;
                            cap_scores[k] = 1000000 + MVV_LVA[att][vic] * 100 + (cm.is_promotion() ? 9000 : 0) + cap_h;
                        } else {
                            cap_scores[k] = qh_ctx.get(board, cm);
                        }
                    }
                } else {
                    generate_pseudo_legal(board, caps, true);
                    for (int k = 0; k < caps.size(); ++k) {
                        Move cm = caps[k];
                        Piece mp = board.piece_on(cm.from());
                        PieceType att = type_of(mp);
                        PieceType vic = cm.is_ep() ? PAWN : (cm.is_capture() ? type_of(board.piece_on(cm.to())) : PAWN);
                        int cap_h = (cm.is_capture() && mp != NO_PIECE && vic < PIECE_TYPE_NB)
                                        ? w.cap_history[mp][cm.to()][vic]
                                        : 0;
                        cap_scores[k] = MVV_LVA[att][vic] * 100 + (cm.is_promotion() ? 9000 : 0) + cap_h;
                    }
                }
                cap_idx = 0;
                stage = STAGE_GOOD_CAPS;
            } else if (stage == STAGE_GOOD_CAPS) {
                while (cap_idx < caps.size()) {
                    pick_best_move(caps.moves.data(), cap_scores, caps.size(), cap_idx);
                    Move cm = caps[cap_idx];
                    int cs = cap_scores[cap_idx];
                    ++cap_idx;
                    if (cm == tried_tt_move || cm == excluded || is_root_excl(cm)) continue;
                    if (in_chk) {
                        out_m = cm;
                        out_score = cs;
                        return true;
                    }
                    int cap_see_thresh = 0;
                    if (cm.is_capture() && !cm.is_promotion()) {
                        Piece mp = board.piece_on(cm.from());
                        PieceType vic = cm.is_ep() ? PAWN : type_of(board.piece_on(cm.to()));
                        if (mp != NO_PIECE && vic < PIECE_TYPE_NB) {
                            cap_see_thresh = -w.cap_history[mp][cm.to()][vic] / 32;
                        }
                    }
                    if (cm.is_promotion() || board.see_ge(cm, cap_see_thresh)) {
                        out_m = cm;
                        out_score = 1000000 + cs;
                        return true;
                    }
                    bad_caps[bad_cap_count++] = cm;
                }
                if (in_chk) {
                    stage = STAGE_DONE;
                    continue;
                }
                // Prepare killer & countermove candidates before generating all quiets
                killer_cand_count = 0;
                if (ply < MAX_PLY) {
                    if (!w.killers[ply][0].is_null()) killer_cands[killer_cand_count++] = w.killers[ply][0];
                    if (!w.killers[ply][1].is_null()) killer_cands[killer_cand_count++] = w.killers[ply][1];
                    if (ply > 0 && !w.prev_move[ply - 1].is_null()) {
                        Move pm = w.prev_move[ply - 1];
                        Move cm = w.countermoves[us][pm.from()][pm.to()];
                        if (!cm.is_null()) killer_cands[killer_cand_count++] = cm;
                    }
                }
                killer_idx = 0;
                stage = STAGE_KILLERS;
            } else if (stage == STAGE_KILLERS) {
                if (!skip_quiets && !is_root && !is_pv && !in_chk && !mate_threat && excluded.is_null() &&
                    best_score > -SCORE_MATE_IN_MAX && depth <= 8 && legal_moves >= lmp_limit) {
                    skip_quiets = true;
                }
                if (skip_quiets) {
                    bad_cap_idx = 0;
                    stage = STAGE_BAD_CAPS;
                    continue;
                }
                while (killer_idx < killer_cand_count) {
                    Move km = killer_cands[killer_idx++];
                    if (km == tried_tt_move || km == excluded || is_root_excl(km) || km.is_capture() || km.is_promotion()) continue;
                    bool dup = false;
                    for (int t = 0; t < tried_killer_count; ++t) {
                        if (tried_killers[t] == km) { dup = true; break; }
                    }
                    if (dup) continue;
                    if (board.is_pseudo_legal(km)) {
                        tried_killers[tried_killer_count++] = km;
                        out_m = km;
                        out_score = 800000 - tried_killer_count * 100000;
                        out_is_killer = true;
                        return true;
                    }
                }
                stage = STAGE_GEN_QUIETS;
            } else if (stage == STAGE_GEN_QUIETS) {
                if (!skip_quiets && !is_root && !is_pv && !in_chk && !mate_threat && excluded.is_null() &&
                    best_score > -SCORE_MATE_IN_MAX && depth <= 8 && legal_moves >= lmp_limit) {
                    skip_quiets = true;
                }
                if (skip_quiets) {
                    bad_cap_idx = 0;
                    stage = STAGE_BAD_CAPS;
                    continue;
                }
                generate_quiets(board, quiets);
                ensure_threats();
                QuietHistCtx qh_ctx(w, board, ply, opp_all_att);
                constexpr int THREAT_BONUS[PIECE_TYPE_NB] = { 0, 2000, 2000, 3500, 5000, 0 };
                quiet_len = 0;
                for (int k = 0; k < quiets.size(); ++k) {
                    Move qm = quiets[k];
                    if (qm == tried_tt_move || qm == excluded || is_root_excl(qm)) continue;
                    bool dup = false;
                    for (int t = 0; t < tried_killer_count; ++t) {
                        if (tried_killers[t] == qm) { dup = true; break; }
                    }
                    if (dup) continue;
                    quiet_moves[quiet_len] = qm;
                    if (qm.is_promotion()) {
                        quiet_hists[quiet_len] = 0;
                        quiet_scores[quiet_len] = 500000 + static_cast<int>(qm.promo_piece()) * 100;
                    } else {
                        int qh = qh_ctx.get(board, qm);
                        quiet_hists[quiet_len] = qh;
                        int qs = qh;
                        PieceType pt = type_of(board.piece_on(qm.from()));
                        int tb = (pt < PIECE_TYPE_NB) ? THREAT_BONUS[pt] : 0;
                        if (tb > 0) {
                            Bitboard lt = lesser_threats(pt);
                            bool from_att = (lt & sq_bb(qm.from())) != 0;
                            bool to_att   = (lt & sq_bb(qm.to())) != 0;
                            if (from_att && !to_att) qs += tb;
                            else if (!from_att && to_att) qs -= tb;
                        }
                        quiet_scores[quiet_len] = qs;
                    }
                    ++quiet_len;
                }
                quiet_idx = 0;
                stage = STAGE_QUIETS;
            } else if (stage == STAGE_QUIETS) {
                if (skip_quiets) {
                    bad_cap_idx = 0;
                    stage = STAGE_BAD_CAPS;
                    continue;
                }
                if (quiet_idx < quiet_len) {
                    int best = quiet_idx;
                    for (int i = quiet_idx + 1; i < quiet_len; ++i) {
                        if (quiet_scores[i] > quiet_scores[best]) best = i;
                    }
                    if (best != quiet_idx) {
                        std::swap(quiet_moves[quiet_idx], quiet_moves[best]);
                        std::swap(quiet_scores[quiet_idx], quiet_scores[best]);
                        std::swap(quiet_hists[quiet_idx], quiet_hists[best]);
                    }
                    out_m = quiet_moves[quiet_idx];
                    out_score = quiet_scores[quiet_idx];
                    ++quiet_idx;
                    return true;
                }
                bad_cap_idx = 0;
                stage = STAGE_BAD_CAPS;
            } else if (stage == STAGE_BAD_CAPS) {
                if (bad_cap_idx < bad_cap_count) {
                    out_m = bad_caps[bad_cap_idx++];
                    out_score = -100000;
                    return true;
                }
                stage = STAGE_DONE;
            }
        }
        return false;
    };

    Move m{};
    int move_score = 0;
    bool is_killer_move = false;
    while (next_move(m, move_score, is_killer_move)) {
        bool is_quiet = !m.is_capture() && !m.is_promotion();
        int move_hist = 0;
        if (is_quiet && legal_moves > 0) {
            if (stage == STAGE_QUIETS) {
                move_hist = quiet_hists[quiet_idx - 1];
            } else {
                ensure_threats();
                move_hist = get_quiet_history(w, board, m, ply, opp_all_att);
            }
        }

        int lmr_d = std::max(0, depth - 1 - LMR.table[std::min(depth, 63)][std::min(legal_moves + 1, 63)] / LMR_SCALE);

        // Main-search LMP, History, Capture-History & SEE pruning (LMR-depth scaled)
        if (!is_root && !is_pv && !in_chk && !mate_threat && excluded.is_null() &&
            best_score > -SCORE_MATE_IN_MAX && depth <= 8 && legal_moves > 0) {
            if (is_quiet && legal_moves >= lmp_limit) {
                skip_quiets = true;
                continue;
            }
            if (is_quiet && lmr_d <= 4 && legal_moves >= 3 && move_hist < -params::HistPruneMult * (lmr_d + 1)) {
                continue;
            }
            if (m.is_capture() && !m.is_promotion() && depth <= 4 && stage == STAGE_BAD_CAPS) {
                Piece mp = board.piece_on(m.from());
                PieceType vic = m.is_ep() ? PAWN : type_of(board.piece_on(m.to()));
                if (mp != NO_PIECE && vic < PIECE_TYPE_NB &&
                    w.cap_history[mp][m.to()][vic] < -params::CapHistPruneMult * depth) {
                    continue;
                }
            }
            int see_thresh = is_quiet ? (-params::SEEQuietMult * (lmr_d + 1) * (lmr_d + 1)) : (-params::SEECapMult * depth);
            if (!m.is_promotion() && !board.see_ge(m, see_thresh)) {
                continue;
            }
        }

        Piece moved_piece = board.piece_on(m.from());
        PieceType moved_pt = type_of(moved_piece);
        PieceType cap_victim = m.is_capture() ? (m.is_ep() ? PAWN : type_of(board.piece_on(m.to()))) : NO_PIECE_TYPE;
        bool need_chk = in_chk || (moved_pt == KING) || m.is_ep() || ((pinned & sq_bb(m.from())) != 0);

        // Verify legality before Singular Extension so an illegal hash-collision TT move cannot trigger Multi-Cut.
        int extension = 0;
        if (!is_root && m == tt_move && excluded.is_null() &&
            depth >= 6 && tt_hit &&
            tt_entry.depth >= depth - 3 &&
            tt_entry.flag != TT_UPPER &&
            std::abs(tt_score) < SCORE_MATE_IN_MAX) {
            bool tt_legal = true;
            if (need_chk) {
                UndoState chk_undo;
                board.make_move(m, chk_undo);
                tt_legal = !board.in_check(us);
                board.unmake_move(m, chk_undo);
            }
            if (!tt_legal) continue;

            int s_beta = std::max(-SCORE_MATE_IN_MAX, tt_score - 2 * depth);
            int s_depth = (depth - 1) / 2;
            Move saved_k0 = w.killers[ply][0];
            Move saved_k1 = w.killers[ply][1];
            int saved_cc = w.cutoff_cnt[ply + 1];
            int saved_pvl = w.pv_length[ply];
            int saved_se = w.static_eval[ply];
            w.excluded_move[ply] = m;
            int s_score = negamax(w, board, s_depth, s_beta - 1, s_beta, ply, false, cut_node, in_chk);
            w.excluded_move[ply] = Move{};
            w.killers[ply][0] = saved_k0;
            w.killers[ply][1] = saved_k1;
            w.cutoff_cnt[ply + 1] = saved_cc;
            w.pv_length[ply] = saved_pvl;
            w.static_eval[ply] = saved_se;

            if (stop_.load(std::memory_order_relaxed)) return 0;

            if (s_score < s_beta) {
                extension = 1;
                if (!is_pv && s_score < s_beta - params::SEDoubleMargin && w.double_ext[ply] < 6) {
                    extension = (!m.is_capture() && s_score < s_beta - 220) ? 3 : 2;
                }
            } else if (s_beta >= beta) {
                return s_beta;
            } else if (tt_score >= beta) {
                extension = -2;
            } else if (cut_node) {
                extension = -2;
            } else if (tt_score <= alpha) {
                extension = -1;
            }
        }

        if (extension == 0 && !is_root && excluded.is_null() &&
            moved_pt == PAWN && depth >= 2 && ply < 2 * w.root_depth) {
            int to_r = rank_of(m.to());
            if ((us == WHITE && to_r == 6) || (us == BLACK && to_r == 1)) {
                extension = 1;
            }
        }

        UndoState undo;
        board.make_move(m, undo);
        if (need_chk && board.in_check(us)) {
            board.unmake_move(m, undo);
            continue;
        }
        ++legal_moves;

        bool gives_check = board.in_check();

        if (!is_root && !is_pv && !in_chk && !mate_threat && excluded.is_null() &&
            best_score > -SCORE_MATE_IN_MAX && legal_moves > 1 && !gives_check &&
            std::abs(alpha) < SCORE_MATE_IN_MAX) {
            if (is_quiet && lmr_d <= 6 &&
                eval + 110 - (!improving ? 30 : 0) + params::FPMargin * lmr_d + move_hist / 64 <= alpha) {
                board.unmake_move(m, undo);
                continue;
            }
            if (m.is_capture() && !m.is_promotion() && cap_victim < PIECE_TYPE_NB && moved_piece != NO_PIECE &&
                lmr_d <= 4 && eval + Q_PIECE_VAL[cap_victim] + 180 + 120 * lmr_d + w.cap_history[moved_piece][m.to()][cap_victim] / 32 <= alpha) {
                board.unmake_move(m, undo);
                continue;
            }
        }

        tt_.prefetch(board.hash());
        if (w.use_nnue) w.nnue_stack.push_move(us, moved_piece, undo.captured, m, ply);
        if (w.use_small_nnue) w.small_nnue_stack.push_move(us, moved_piece, undo.captured, m, ply, nnue::global_small_network());

        w.prev_move[ply] = m;
        w.prev_piece[ply] = moved_piece;
        if (ply + 1 < MAX_PLY) w.double_ext[ply + 1] = w.double_ext[ply] + (extension >= 2 ? 1 : 0);
        uint64_t nodes_before = is_root ? w.local_nodes : 0;

        int new_depth = depth - 1 + extension;
        int score;
        if (legal_moves == 1) {
            if (ply + 1 < MAX_PLY) w.prior_reduction[ply + 1] = 0;
            score = -negamax(w, board, new_depth, -beta, -alpha, ply + 1, true, is_pv ? false : !cut_node, gives_check);
        } else {
            int reduction = 0;
            if (depth >= 2 && legal_moves >= (is_pv ? 3 : 2) && !in_chk &&
                (!gives_check || stage == STAGE_BAD_CAPS || (is_quiet && depth >= 4 && move_hist < -1024))) {
                int d_idx = std::min(depth, 63);
                int m_idx = std::min(legal_moves, 63);
                if (is_quiet) {
                    int r = LMR.table[d_idx][m_idx];
                    if (gives_check) r -= 2 * LMR_SCALE;
                    if (tt_pv) {
                        r -= LMR_SCALE;
                        if (tt_hit && tt_score <= alpha) r += LMR_SCALE;
                    }
                    if (cut_node) r += LMR_SCALE;
                    if (!improving) r += params::LMRNonImproving;
                    if (opp_worsening) r -= 256;
                    if (mate_threat) r -= LMR_SCALE;
                    if (tt_capture) r += params::LMRTtCapture;
                    if (is_killer_move) r -= LMR_SCALE;
                    if (w.cutoff_cnt[ply + 1] > 4) r += 512;
                    if (moved_pt == PAWN) {
                        int to_r = rank_of(m.to());
                        if ((us == WHITE && to_r >= 5) || (us == BLACK && to_r <= 2)) {
                            r -= LMR_SCALE;
                        }
                    } else if (moved_pt >= KNIGHT && moved_pt <= QUEEN) {
                        Bitboard lt = lesser_threats(moved_pt);
                        bool from_att = (lt & sq_bb(m.from())) != 0;
                        bool to_att   = (lt & sq_bb(m.to())) != 0;
                        if (from_att && !to_att) r -= 512;
                        else if (!from_att && to_att) r += 512;
                    }
                    if (!is_pv && static_ev + 200 < alpha) r += 512;
                    r -= std::min(abs_corr * 4, LMR_SCALE);
                    r -= std::clamp((move_hist * LMR_SCALE) / params::LMRHistDiv, -2 * LMR_SCALE, 2 * LMR_SCALE);
                    int min_red = (!is_pv && depth >= 6 && r <= -LMR_SCALE && w.double_ext[ply] < 6 && ply < 2 * w.root_depth) ? -1 : 0;
                    reduction = std::clamp(r / LMR_SCALE, min_red, new_depth - 1);
                } else if (m.is_capture() && !m.is_promotion() && (!is_pv || stage == STAGE_BAD_CAPS) && moved_piece != NO_PIECE && cap_victim < PIECE_TYPE_NB) {
                    int cap_h = w.cap_history[moved_piece][m.to()][cap_victim];
                    int r = LMR.table[d_idx][m_idx] / 2;
                    if (gives_check) r -= LMR_SCALE;
                    if (tt_pv) r -= LMR_SCALE;
                    if (cut_node) r += LMR_SCALE;
                    if (!improving) r += LMR_SCALE / 2;
                    if (stage == STAGE_BAD_CAPS) r += LMR_SCALE;
                    r -= std::clamp((cap_h * LMR_SCALE) / params::LMRHistDiv, -LMR_SCALE, LMR_SCALE);
                    reduction = std::clamp(r / LMR_SCALE, 0, new_depth - 1);
                }
            } else if (depth >= 3 && legal_moves >= 3 && in_chk && is_quiet && !gives_check) {
                int d_idx = std::min(depth, 63);
                int m_idx = std::min(legal_moves, 63);
                int r = LMR.table[d_idx][m_idx] / 2;
                if (tt_pv) r -= LMR_SCALE / 2;
                if (cut_node) r += LMR_SCALE / 2;
                r -= std::clamp((move_hist * LMR_SCALE) / params::LMRHistDiv, -LMR_SCALE, LMR_SCALE);
                reduction = std::clamp(r / LMR_SCALE, 0, new_depth - 1);
            }

            if (ply + 1 < MAX_PLY) w.prior_reduction[ply + 1] = std::max(0, reduction);
            score = -negamax(w, board, new_depth - reduction, -alpha - 1, -alpha, ply + 1, true, true, gives_check);
            if (score > alpha && reduction > 0) {
                if (ply + 1 < MAX_PLY) w.prior_reduction[ply + 1] = 0;
                bool do_deeper = (score >= best_score + params::LMRDeeperMargin + 2 * new_depth);
                bool do_shallower = (score < best_score + new_depth);
                int re_depth = new_depth + (do_deeper ? 1 : 0) - (do_shallower ? 1 : 0);
                score = -negamax(w, board, re_depth, -alpha - 1, -alpha, ply + 1, true, !cut_node, gives_check);
                if (is_quiet && moved_piece != NO_PIECE && (score <= alpha || score >= beta)) {
                    int ch_bonus = std::clamp(140 * depth - 90, 24, 1600) * (score >= beta ? 1 : -1);
                    if (ply >= 1 && w.prev_piece[ply - 1] != NO_PIECE && !w.prev_move[ply - 1].is_null()) {
                        update_stat(w.conthist[w.prev_piece[ply - 1]][w.prev_move[ply - 1].to()][moved_piece][m.to()], ch_bonus);
                    }
                    if (ply >= 2 && w.prev_piece[ply - 2] != NO_PIECE && !w.prev_move[ply - 2].is_null()) {
                        update_stat(w.conthist[w.prev_piece[ply - 2]][w.prev_move[ply - 2].to()][moved_piece][m.to()], ch_bonus);
                    }
                    if (ply >= 4 && w.prev_piece[ply - 4] != NO_PIECE && !w.prev_move[ply - 4].is_null()) {
                        update_stat(w.conthist[w.prev_piece[ply - 4]][w.prev_move[ply - 4].to()][moved_piece][m.to()], ch_bonus / 2);
                    }
                }
            }
            if (score > alpha && score < beta) {
                if (ply + 1 < MAX_PLY) w.prior_reduction[ply + 1] = 0;
                score = -negamax(w, board, new_depth, -beta, -alpha, ply + 1, true, false, gives_check);
            }
        }

        board.unmake_move(m, undo);
        if (is_root) {
            w.root_nodes[m.from()][m.to()] += w.local_nodes - nodes_before;
        }

        if (stop_.load(std::memory_order_relaxed)) return 0;

        if (score > best_score) {
            best_score = score;
            best_move = m;

            if (score > alpha) {
                alpha = score;
                if (excluded.is_null()) {
                    w.pv_table[ply][ply] = m;
                    for (int next = ply + 1; next < w.pv_length[ply + 1]; ++next) {
                        w.pv_table[ply][next] = w.pv_table[ply + 1][next];
                    }
                    w.pv_length[ply] = w.pv_length[ply + 1];
                }

                if (alpha >= beta) {
                    ++w.cutoff_cnt[ply];
                    int h_depth = depth + (static_ev <= orig_alpha ? 1 : 0) + (best_score > beta + 100 ? 1 : 0);
                    int bonus = std::min(16 * h_depth * h_depth + 128 * h_depth, 2100);
                    int malus = std::min(14 * h_depth * h_depth + 100 * h_depth, 1600);
                    if (is_quiet) {
                        if (w.killers[ply][0] != m) {
                            w.killers[ply][1] = w.killers[ply][0];
                            w.killers[ply][0] = m;
                        }
                        if (ply > 0 && !w.prev_move[ply - 1].is_null()) {
                            Move pm = w.prev_move[ply - 1];
                            w.countermoves[us][pm.from()][pm.to()] = m;
                        }
                        ensure_threats();
                        update_quiet_histories(w, board, m, ply, bonus, opp_all_att);
                        for (int q = 0; q < quiet_count; ++q) {
                            update_quiet_histories(w, board, quiet_tried[q], ply, -malus, opp_all_att);
                        }
                    } else if (m.is_capture()) {
                        update_cap_history(w, board, m, bonus);
                        if (quiet_count > 0) {
                            ensure_threats();
                            for (int q = 0; q < quiet_count; ++q) {
                                update_quiet_histories(w, board, quiet_tried[q], ply, -malus / 2, opp_all_att);
                            }
                        }
                    }
                    for (int c = 0; c < cap_count; ++c) {
                        update_cap_history(w, board, cap_tried[c], -malus);
                    }
                    break;
                }
            }
        }

        if (is_quiet && quiet_count < 256) {
            quiet_tried[quiet_count++] = m;
        } else if (m.is_capture() && cap_count < 256) {
            cap_tried[cap_count++] = m;
        }
    }

    if (legal_moves == 0) {
        if (!excluded.is_null() || has_root_excl) return alpha;
        return in_chk ? (-SCORE_MATE + ply) : 0;
    }

    if (excluded.is_null() && !has_root_excl) {
        TTFlag flag = TT_EXACT;
        if (best_score <= orig_alpha) flag = TT_UPPER;
        else if (best_score >= beta)  flag = TT_LOWER;
        tt_.store(board.hash(), depth, best_score, flag, best_move, ply, tt_pv, raw_unscaled);

        if (flag == TT_UPPER && ply >= 1 && !w.prev_move[ply - 1].is_null() && w.prev_piece[ply - 1] != NO_PIECE) {
            Move pm = w.prev_move[ply - 1];
            if (!pm.is_capture() && !pm.is_promotion()) {
                Piece pp = w.prev_piece[ply - 1];
                int fl_bonus = std::min(8 * depth * depth + 64 * depth, 1024);
                update_stat(w.piece_history[pp][pm.to()], fl_bonus);
                if (ply >= 2 && w.prev_piece[ply - 2] != NO_PIECE && !w.prev_move[ply - 2].is_null()) {
                    update_stat(w.conthist[w.prev_piece[ply - 2]][w.prev_move[ply - 2].to()][pp][pm.to()], fl_bonus);
                }
                if (ply >= 3 && w.prev_piece[ply - 3] != NO_PIECE && !w.prev_move[ply - 3].is_null()) {
                    update_stat(w.conthist[w.prev_piece[ply - 3]][w.prev_move[ply - 3].to()][pp][pm.to()], fl_bonus / 2);
                }
            }
        }

        if (!in_chk && std::abs(best_score) < SCORE_MATE_IN_MAX &&
            (flag == TT_UPPER || best_move.is_null() || (!best_move.is_capture() && !best_move.is_promotion())) &&
            (flag == TT_EXACT ||
             (flag == TT_LOWER && best_score > static_ev) ||
             (flag == TT_UPPER && best_score < static_ev))) {
            auto update_corr = [&](int16_t& entry, int bonus) {
                int cur = entry;
                cur += bonus - (cur * std::abs(bonus)) / 16384;
                entry = static_cast<int16_t>(std::clamp(cur, -16384, 16384));
            };
            int weight = std::min(depth * depth + 2 * depth + 1, 128);
            int bonus = std::clamp(((best_score - static_ev) * weight * Worker::CORR_GRAIN) / 512, -4096, 4096);
            update_corr(w.pawn_corr[us][board.pawn_hash() & (Worker::CORR_SIZE - 1)], bonus);
            update_corr(w.non_pawn_corr[us][WHITE][board.non_pawn_hash(WHITE) & (Worker::NP_CORR_SIZE - 1)], bonus);
            update_corr(w.non_pawn_corr[us][BLACK][board.non_pawn_hash(BLACK) & (Worker::NP_CORR_SIZE - 1)], bonus);
            update_corr(w.minor_corr[us][board.minor_hash() & (Worker::NP_CORR_SIZE - 1)], bonus);
            update_corr(w.major_corr[us][board.major_hash() & (Worker::NP_CORR_SIZE - 1)], bonus);
            if (ply >= 1 && w.prev_piece[ply - 1] != NO_PIECE && !w.prev_move[ply - 1].is_null()) {
                update_corr(w.cont_corr[us][w.prev_piece[ply - 1]][w.prev_move[ply - 1].to()], bonus);
            }
            if (ply >= 2 && w.prev_piece[ply - 2] != NO_PIECE && !w.prev_move[ply - 2].is_null()) {
                update_corr(w.cont_corr2[us][w.prev_piece[ply - 2]][w.prev_move[ply - 2].to()], bonus);
            }
        }
    }

    return best_score;
}

SearchResult Searcher::run_worker(Worker& w, Board board, const SearchLimits& limits, bool is_main) {
    w.use_nnue = nnue::is_enabled();
    w.use_small_nnue = w.use_nnue && nnue::is_small_loaded();
    if (w.use_nnue) {
        w.nnue_stack.refresh(board, 0);
    }
    if (w.use_small_nnue) {
        w.small_nnue_stack.refresh(board, 0, nnue::global_small_network());
    }
    w.optimism[WHITE] = 0;
    w.optimism[BLACK] = 0;
    w.local_nodes = 0;
    w.nodes.store(0, std::memory_order_relaxed);
    w.local_tb_hits = 0;
    w.tb_hits.store(0, std::memory_order_relaxed);
    w.local_small_evals = 0;
    w.local_big_evals = 0;
    w.root_excluded.clear();
    w.root_allowed = tb_root_filter_;
    for (int p = 0; p < Worker::LOW_PLY_SIZE; ++p) {
        for (int f = 0; f < SQUARE_NB; ++f) {
            for (int t = 0; t < SQUARE_NB; ++t) {
                w.low_ply_history[p][f][t] = static_cast<int16_t>((w.low_ply_history[p][f][t] * 3) / 4);
            }
        }
    }
    std::fill_n(&w.killers[0][0], MAX_PLY * 2, Move{});
    std::fill_n(w.prev_move, MAX_PLY, Move{});
    std::fill_n(w.excluded_move, MAX_PLY, Move{});
    std::memset(w.root_nodes, 0, sizeof(w.root_nodes));
    std::memset(w.cutoff_cnt, 0, sizeof(w.cutoff_cnt));
    for (int i = 0; i < MAX_PLY; ++i) {
        w.prev_piece[i] = NO_PIECE;
        w.static_eval[i] = -SCORE_INF;
        w.double_ext[i] = 0;
        w.prior_reduction[i] = 0;
    }

    SearchResult result;
    MoveList root_legal;
    generate_legal(board, root_legal, false);
    if (root_legal.empty()) return result;
    result.best_move = !w.root_allowed.empty() ? w.root_allowed[0] : root_legal[0];

    int max_d = std::clamp(limits.max_depth, 1, MAX_PLY - 1);
    int allowed_cnt = !w.root_allowed.empty() ? static_cast<int>(w.root_allowed.size()) : root_legal.size();
    int mpv = is_main ? std::min<int>(multipv_, allowed_cnt) : 1;
    bool root_in_chk = board.in_check();
    int prev_score = 0;
    int avg_score = SCORE_NONE;
    std::vector<int> prev_scores;
    Move prev_best{};
    int best_stability = 0;

    auto emit_uci_line = [&](int d, int pv_rank, int sc, const std::vector<Move>& pv_moves) {
        uint64_t nodes_all = total_nodes();
        uint64_t tbhits_all = total_tb_hits();
        int64_t ms = std::max<int64_t>(1, elapsed_ms());
        uint64_t nps = (nodes_all * 1000ULL) / static_cast<uint64_t>(ms);
        std::lock_guard<std::mutex> io_lock(uci_io_mutex());
        std::cout << "info depth " << d << " seldepth " << std::max(d, w.seldepth);
        if (mpv > 1) {
            std::cout << " multipv " << pv_rank;
        }
        std::cout << " score ";
        if (sc > SCORE_MATE_IN_MAX) {
            int mate_moves = (SCORE_MATE - sc + 1) / 2;
            std::cout << "mate " << mate_moves;
        } else if (sc < -SCORE_MATE_IN_MAX) {
            int mate_moves = -(SCORE_MATE + sc + 1) / 2;
            std::cout << "mate " << mate_moves;
        } else {
            std::cout << "cp " << sc;
        }
        std::cout << " nodes " << nodes_all
                  << " nps " << nps
                  << " hashfull " << tt_.hashfull_permille()
                  << " tbhits " << tbhits_all
                  << " time " << elapsed_ms()
                  << " pv";
        for (Move pm : pv_moves) {
            std::cout << ' ' << pm.to_uci();
        }
        std::cout << std::endl;
    };

    static constexpr int SKIP_SIZE[20]  = { 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4 };
    static constexpr int SKIP_PHASE[20] = { 0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7 };

    for (int depth = 1; depth <= max_d; ++depth) {
        int search_depth = depth;
        if (!is_main && depth > 1 && depth < max_d) {
            int tidx = (w.id - 1) % 20;
            if (((depth + SKIP_PHASE[tidx]) / SKIP_SIZE[tidx]) % 2 != 0) {
                continue;
            }
        }
        w.root_depth = search_depth;
        w.seldepth = 0;
        if (avg_score != SCORE_NONE && std::abs(avg_score) < SCORE_MATE_IN_MAX) {
            int opt = (100 * avg_score) / (std::abs(avg_score) + 120);
            w.optimism[board.side()] = opt;
            w.optimism[~board.side()] = -opt;
        } else {
            w.optimism[WHITE] = 0;
            w.optimism[BLACK] = 0;
        }

        int score = 0;
        if (mpv == 1) {
            w.root_excluded.clear();
            int alpha = -SCORE_INF;
            int beta  =  SCORE_INF;
            int delta = params::AspDelta + (w.id % 3) * 8;

            if (search_depth >= 4 && std::abs(prev_score) < SCORE_MATE_IN_MAX) {
                alpha = std::max(-SCORE_INF, prev_score - delta);
                beta  = std::min( SCORE_INF, prev_score + delta);
            }

            int asp_depth = search_depth;
            bool failed_low = false;
            Move partial_best{};
            int partial_score = -SCORE_INF;
            std::vector<Move> partial_pv;
            while (true) {
                score = negamax(w, board, asp_depth, alpha, beta, 0, true, false, root_in_chk);
                if (stop_.load(std::memory_order_relaxed) && depth > 1) {
                    if (!partial_best.is_null()) {
                        result.best_move = partial_best;
                        result.score = partial_score;
                        result.pv = partial_pv;
                        result.multipv_lines.clear();
                        result.multipv_lines.push_back({result.best_move, result.score, result.pv});
                    } else if (!failed_low && w.pv_length[0] > 0 && !w.pv_table[0][0].is_null() &&
                               w.pv_table[0][0] != result.best_move) {
                        result.best_move = w.pv_table[0][0];
                        result.pv.assign(w.pv_table[0], w.pv_table[0] + w.pv_length[0]);
                        result.multipv_lines.clear();
                        result.multipv_lines.push_back({result.best_move, result.score, result.pv});
                    }
                    break;
                }
                if (score <= alpha) {
                    failed_low = true;
                    beta = (alpha + beta) / 2;
                    alpha = std::max(-SCORE_INF, score - delta);
                    asp_depth = search_depth;
                    delta += delta / 2 + 5;
                    if (delta > 1000) alpha = -SCORE_INF;
                } else if (score >= beta) {
                    if (w.pv_length[0] > 0 && !w.pv_table[0][0].is_null()) {
                        partial_best = w.pv_table[0][0];
                        partial_score = score;
                        partial_pv.assign(w.pv_table[0], w.pv_table[0] + w.pv_length[0]);
                    }
                    beta = std::min(SCORE_INF, score + delta);
                    if (asp_depth > std::max(1, search_depth - 2) && std::abs(score) < SCORE_MATE_IN_MAX) --asp_depth;
                    delta += delta / 2 + 5;
                    if (delta > 1000) beta = SCORE_INF;
                } else {
                    break;
                }
            }

            if (stop_.load(std::memory_order_relaxed) && depth > 1) {
                break;
            }

            result.depth = search_depth;
            result.score = score;
            result.pv.clear();
            for (int i = 0; i < w.pv_length[0]; ++i) {
                result.pv.push_back(w.pv_table[0][i]);
            }
            if (!result.pv.empty()) {
                result.best_move = result.pv[0];
            }
            result.multipv_lines.clear();
            result.multipv_lines.push_back({result.best_move, score, result.pv});

            w.nodes.store(w.local_nodes, std::memory_order_relaxed);
            w.tb_hits.store(w.local_tb_hits, std::memory_order_relaxed);
            if (is_main && !limits.silent) {
                emit_uci_line(search_depth, 1, score, result.pv);
            }
        } else {
            w.root_excluded.clear();
            std::vector<PvLine> depth_lines;
            depth_lines.reserve(static_cast<size_t>(mpv));
            bool aborted_mid_depth = false;

            for (int pv_idx = 0; pv_idx < mpv; ++pv_idx) {
                int alpha = -SCORE_INF;
                int beta  =  SCORE_INF;
                int delta = params::AspDelta + 8;
                if (search_depth >= 4 && pv_idx < static_cast<int>(prev_scores.size()) &&
                    std::abs(prev_scores[static_cast<size_t>(pv_idx)]) < SCORE_MATE_IN_MAX) {
                    int ps = prev_scores[static_cast<size_t>(pv_idx)];
                    alpha = std::max(-SCORE_INF, ps - delta);
                    beta  = std::min( SCORE_INF, ps + delta);
                }

                int pv_score = 0;
                int asp_depth = search_depth;
                while (true) {
                    pv_score = negamax(w, board, asp_depth, alpha, beta, 0, true, false, root_in_chk);
                    if (stop_.load(std::memory_order_relaxed) && depth > 1) {
                        aborted_mid_depth = true;
                        break;
                    }
                    if (pv_score <= alpha) {
                        beta = (alpha + beta) / 2;
                        alpha = std::max(-SCORE_INF, pv_score - delta);
                        asp_depth = search_depth;
                        delta += delta / 2 + 5;
                        if (delta > 1000) alpha = -SCORE_INF;
                    } else if (pv_score >= beta) {
                        beta = std::min(SCORE_INF, pv_score + delta);
                        if (asp_depth > std::max(1, search_depth - 2) && std::abs(pv_score) < SCORE_MATE_IN_MAX) --asp_depth;
                        delta += delta / 2 + 5;
                        if (delta > 1000) beta = SCORE_INF;
                    } else {
                        break;
                    }
                }
                if (aborted_mid_depth) break;

                PvLine line;
                line.score = pv_score;
                for (int i = 0; i < w.pv_length[0]; ++i) {
                    line.pv.push_back(w.pv_table[0][i]);
                }
                if (!line.pv.empty()) {
                    line.move = line.pv[0];
                } else {
                    for (int k = 0; k < root_legal.size(); ++k) {
                        bool seen = false;
                        for (Move em : w.root_excluded) {
                            if (em == root_legal[k]) { seen = true; break; }
                        }
                        if (!seen) {
                            line.move = root_legal[k];
                            line.pv.push_back(root_legal[k]);
                            break;
                        }
                    }
                }
                if (!line.move.is_null()) {
                    w.root_excluded.push_back(line.move);
                    depth_lines.push_back(std::move(line));
                }
            }
            w.root_excluded.clear();

            if (aborted_mid_depth) break;
            if (depth_lines.empty()) break;

            std::stable_sort(depth_lines.begin(), depth_lines.end(),
                             [](const PvLine& a, const PvLine& b) { return a.score > b.score; });

            prev_scores.resize(depth_lines.size());
            for (size_t i = 0; i < depth_lines.size(); ++i) {
                prev_scores[i] = depth_lines[i].score;
            }
            score = depth_lines[0].score;
            result.depth = search_depth;
            result.score = score;
            result.best_move = depth_lines[0].move;
            result.pv = depth_lines[0].pv;
            result.multipv_lines = depth_lines;

            w.nodes.store(w.local_nodes, std::memory_order_relaxed);
            w.tb_hits.store(w.local_tb_hits, std::memory_order_relaxed);
            if (is_main && !limits.silent) {
                for (size_t i = 0; i < result.multipv_lines.size(); ++i) {
                    emit_uci_line(search_depth, static_cast<int>(i + 1),
                                  result.multipv_lines[i].score, result.multipv_lines[i].pv);
                }
            }
        }

        int score_drop = prev_score - score;
        int avg_drop = (avg_score != SCORE_NONE && std::abs(score) < SCORE_MATE_IN_MAX) ? (avg_score - score) : 0;
        int falling = std::max(score_drop, avg_drop);
        prev_score = score;
        if (std::abs(score) < SCORE_MATE_IN_MAX) {
            avg_score = (avg_score == SCORE_NONE) ? score : (avg_score + score) / 2;
        }
        if (result.best_move == prev_best) {
            ++best_stability;
        } else {
            prev_best = result.best_move;
            best_stability = 0;
        }

        if (is_main && !pondering_.load(std::memory_order_relaxed)) {
            if (time_managed_) {
                if (root_legal.size() == 1 && !fixed_movetime_ && depth >= 4) {
                    break;
                }
                int64_t dyn_soft = soft_limit_ms_;
                if (!fixed_movetime_ && depth >= 6) {
                    uint64_t total_w = w.local_nodes;
                    uint64_t best_w = w.root_nodes[result.best_move.from()][result.best_move.to()];
                    double best_frac = total_w > 0 ? static_cast<double>(best_w) / static_cast<double>(total_w) : 0.5;
                    double node_tm = std::clamp((1.52 - best_frac) * 1.35, 0.55, 1.85);
                    static constexpr double STAB_SCALE[7] = { 1.35, 1.15, 1.00, 0.92, 0.85, 0.80, 0.75 };
                    double stab_tm = STAB_SCALE[std::min(best_stability, 6)];
                    double eval_tm = (falling >= 12) ? std::min(1.65, 1.08 + (falling - 12) * 0.012) : 1.0;
                    double factor = std::clamp(node_tm * stab_tm * eval_tm, 0.45, 2.20);
                    if (low_time_no_inc_ && factor > 1.0) {
                        factor = 1.0;
                    }
                    dyn_soft = std::clamp(static_cast<int64_t>(soft_limit_ms_ * factor),
                                          int64_t{1}, hard_limit_ms_);
                }
                if (elapsed_ms() >= dyn_soft) break;
            }
            if (mpv == 1 && score > SCORE_MATE_IN_MAX) break;
        }
    }

#if !defined(__EMSCRIPTEN__)
    if (is_main && pondering_.load(std::memory_order_acquire) && !stop_.load(std::memory_order_relaxed)) {
        std::unique_lock<std::mutex> lock(ponder_mtx_);
        ponder_cv_.wait(lock, [&]() {
            return !pondering_.load(std::memory_order_acquire) || stop_.load(std::memory_order_relaxed);
        });
    }
#endif

    w.nodes.store(w.local_nodes, std::memory_order_relaxed);
    w.tb_hits.store(w.local_tb_hits, std::memory_order_relaxed);
    return result;
}

SearchResult Searcher::search(Board& board, const SearchLimits& limits) {
    tt_.new_search();
    if (!search_armed_.exchange(false, std::memory_order_acq_rel)) {
        stop_.store(false, std::memory_order_relaxed);
        start_time_ms_.store(steady_now_ms(), std::memory_order_release);
        pondering_.store(limits.ponder, std::memory_order_release);
    }
    max_nodes_ = limits.max_nodes;
    tb_root_filter_.clear();
    tb_swindle_mode_ = false;
    tb_fighting_draw_mode_ = false;

    // Root tablebase probing:
    // - Pure win (WDL_WIN) or forced single drawing move: instant optimal DTZ move for single-PV timed search.
    // - Draw / Cursed Win / Blessed Loss with 2+ optimal moves: Fighting Draw Mode (restrict root moves to
    //   only TB-verified drawing moves and search with NNUE skipping flat 0 TB cutoffs to maximize pressure).
    // - Pure loss (WDL_LOSS): Swindle Mode (search all moves with NNUE skipping losing TB cutoffs to fight).
    int tb_limit = std::min(tb_probe_limit_, tb::max_pieces());
    if (tb_limit > 0 && board.castling() == NO_CASTLING && popcount(board.all_occ()) <= tb_limit) {
        std::vector<tb::RootMove> ranked;
        bool has_dtz = false;
        if (tb::rank_root_moves(board, ranked, has_dtz) && !ranked.empty()) {
            tb::WDL best_wdl = ranked[0].wdl;
            if (best_wdl == tb::WDL_LOSS) {
                tb_swindle_mode_ = true;
            } else {
                std::vector<Move> optimal;
                for (const auto& rm : ranked) {
                    if (rm.wdl == best_wdl) optimal.push_back(rm.move);
                }
                bool is_draw_class = (best_wdl == tb::WDL_DRAW ||
                                      best_wdl == tb::WDL_CURSED_WIN ||
                                      best_wdl == tb::WDL_BLESSED_LOSS);
                bool use_fighting_draw = is_draw_class && optimal.size() >= 2;
                if (use_fighting_draw) {
                    tb_fighting_draw_mode_ = true;
                }
                bool instant_tb = has_dtz && (ranked[0].dtz >= 0 || optimal.size() == 1);
                if (!use_fighting_draw && limits.searchmoves.empty() && !limits.infinite && !limits.ponder && multipv_ == 1 && instant_tb) {
                    SearchResult tb_res;
                    tb_res.best_move = ranked[0].move;
                    tb_res.score = ranked[0].score;
                    tb_res.depth = 1;
                    tb_res.nodes = 1;
                    tb_res.tb_hits = 1;
                    tb_res.elapsed_ms = 0;
                    tb_res.pv.push_back(ranked[0].move);
                    tb_res.multipv_lines.push_back({ranked[0].move, ranked[0].score, tb_res.pv});
                    if (!limits.silent) {
                        std::lock_guard<std::mutex> io_lock(uci_io_mutex());
                        std::cout << "info depth 1 seldepth 1 score ";
                        if (tb_res.score > SCORE_MATE_IN_MAX) {
                            std::cout << "mate " << ((SCORE_MATE - tb_res.score + 1) / 2);
                        } else if (tb_res.score < -SCORE_MATE_IN_MAX) {
                            std::cout << "mate " << (-(SCORE_MATE + tb_res.score + 1) / 2);
                        } else {
                            std::cout << "cp " << tb_res.score;
                        }
                        std::cout << " nodes 1 nps 1000 hashfull " << tt_.hashfull_permille()
                                  << " tbhits 1 time 0 pv " << tb_res.best_move.to_uci() << std::endl;
                    }
                    return tb_res;
                }
                if (static_cast<int>(optimal.size()) >= multipv_) {
                    tb_root_filter_ = std::move(optimal);
                }
            }
        }
    }

    if (!limits.searchmoves.empty()) {
        if (tb_root_filter_.empty()) {
            tb_root_filter_ = limits.searchmoves;
        } else {
            std::vector<Move> inter;
            for (Move sm : limits.searchmoves) {
                for (Move tm : tb_root_filter_) {
                    if (sm == tm) { inter.push_back(sm); break; }
                }
            }
            tb_root_filter_ = inter.empty() ? limits.searchmoves : std::move(inter);
        }
    }

    time_managed_ = false;
    fixed_movetime_ = false;
    low_time_no_inc_ = false;
    hard_limit_ms_ = 0;
    soft_limit_ms_ = 0;
    if (!limits.infinite) {
        if (limits.movetime_ms > 0) {
            time_managed_ = true;
            fixed_movetime_ = true;
            hard_limit_ms_ = std::max<int64_t>(1, limits.movetime_ms - move_overhead_ms_);
            soft_limit_ms_ = hard_limit_ms_;
        } else {
            int64_t my_time = (board.side() == WHITE) ? limits.wtime_ms : limits.btime_ms;
            int64_t my_inc  = (board.side() == WHITE) ? limits.winc_ms  : limits.binc_ms;
            if (my_time > 0) {
                time_managed_ = true;
                int64_t avail = std::max<int64_t>(1, my_time - move_overhead_ms_);
                int game_ply = std::max(0, (board.fullmove_number() - 1) * 2 + (board.side() == BLACK ? 1 : 0));
                int mtg = limits.movestogo > 0
                              ? limits.movestogo
                              : (my_inc == 0 ? std::clamp(44 - game_ply / 12, 28, 44)
                                             : std::clamp(32 - game_ply / 10, 20, 32));
                low_time_no_inc_ = (my_inc == 0 && avail < 4000);
                int64_t base = avail / mtg + (my_inc * 3) / 4;
                soft_limit_ms_ = std::clamp(base, int64_t{1}, std::max<int64_t>(1, avail / 4));
                hard_limit_ms_ = std::clamp(base * 2, soft_limit_ms_, std::max<int64_t>(1, avail / 2));
            }
        }
    }

    std::vector<SearchResult> results(num_threads_);
#if !defined(__EMSCRIPTEN__)
    if (num_threads_ > 1) {
        std::lock_guard<std::mutex> lock(pool_mtx_);
        pool_board_ = board;
        pool_limits_ = limits;
        active_helpers_ = num_threads_ - 1;
        ++search_gen_;
        pool_cv_.notify_all();
    }
#endif

    results[0] = run_worker(*workers_[0], board, limits, true);

    stop_.store(true, std::memory_order_relaxed);
#if !defined(__EMSCRIPTEN__)
    if (num_threads_ > 1) {
        std::unique_lock<std::mutex> lock(pool_mtx_);
        pool_done_cv_.wait(lock, [&]() { return active_helpers_ == 0; });
        for (int i = 1; i < num_threads_; ++i) {
            results[static_cast<size_t>(i)] = std::move(pool_results_[static_cast<size_t>(i)]);
        }
    }
#endif

    int best_idx = 0;
    if (num_threads_ > 1 && multipv_ == 1) {
        int min_score = SCORE_INF;
        int mate_idx = -1;
        for (int i = 0; i < num_threads_; ++i) {
            if (results[i].best_move.is_null() || results[i].depth <= 0) continue;
            if (results[i].score > SCORE_MATE_IN_MAX) {
                if (mate_idx == -1 || results[i].score > results[mate_idx].score) {
                    mate_idx = i;
                }
            }
            if (results[i].score < min_score) min_score = results[i].score;
        }
        if (mate_idx != -1) {
            best_idx = mate_idx;
        } else if (min_score < SCORE_INF) {
            int64_t best_vote = -1;
            for (int i = 0; i < num_threads_; ++i) {
                if (results[i].best_move.is_null() || results[i].depth <= 0 || results[i].depth < results[0].depth) continue;
                Move cand = results[i].best_move;
                int64_t vote = 0;
                for (int j = 0; j < num_threads_; ++j) {
                    if (results[j].best_move == cand && results[j].depth > 0) {
                        vote += static_cast<int64_t>(results[j].score - min_score + 14) * results[j].depth;
                    }
                }
                if (vote > best_vote ||
                    (vote == best_vote && results[i].depth > results[best_idx].depth)) {
                    best_vote = vote;
                    best_idx = i;
                }
            }
        }
    }

    SearchResult result = std::move(results[best_idx]);
    result.nodes = total_nodes();
    result.tb_hits = total_tb_hits();
    uint64_t se = 0, be = 0;
    for (const auto& wk : workers_) {
        se += wk->local_small_evals;
        be += wk->local_big_evals;
    }
    result.small_evals = se;
    result.big_evals = be;
    result.elapsed_ms = elapsed_ms();
    return result;
}

} // namespace chess
