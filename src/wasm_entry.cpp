#include "bitboard.hpp"
#include "board.hpp"
#include "nnue.hpp"
#include "search.hpp"
#include "tb.hpp"
#include "uci.hpp"
#include "zobrist.hpp"

#include <cstring>
#include <memory>
#include <sstream>
#include <string>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define AEGIS_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define AEGIS_EXPORT extern "C"
#endif

namespace {

std::unique_ptr<chess::Searcher> g_searcher;
std::string g_last_result;
bool g_initialized = false;

} // namespace

AEGIS_EXPORT int aegis_init(int tt_mb) {
    if (!g_initialized) {
        chess::attacks::init();
        chess::zobrist::init();
        chess::tb::init();
        g_initialized = true;
    }
    int mb = (tt_mb >= 4 && tt_mb <= 256) ? tt_mb : 16;
    g_searcher = std::make_unique<chess::Searcher>(static_cast<size_t>(mb), 1);
    return 1;
}

AEGIS_EXPORT int aegis_load_nnue(const char* path) {
    if (!path || !*path) return 0;
    if (chess::nnue::load_network(path, true)) {
        chess::nnue::set_enabled(true);
        return 1;
    }
    return 0;
}

AEGIS_EXPORT int aegis_nnue_active() {
    return chess::nnue::is_enabled() ? 1 : 0;
}

AEGIS_EXPORT const char* aegis_version() {
    return chess::UCIEngine::ENGINE_VERSION;
}

AEGIS_EXPORT void aegis_set_rule50(int enabled) {
    if (g_searcher) {
        g_searcher->set_fifty_move_rule(enabled != 0);
    }
}

AEGIS_EXPORT void aegis_set_multipv(int n) {
    if (g_searcher) {
        g_searcher->set_multipv(n);
    }
}

AEGIS_EXPORT void aegis_clear_tt() {
    if (g_searcher) {
        g_searcher->clear_tt();
    }
}

AEGIS_EXPORT const char* aegis_search(const char* fen, int max_depth, int movetime_ms,
                                      int wtime_ms, int btime_ms, int winc_ms, int binc_ms) {
    if (!g_initialized || !g_searcher) {
        aegis_init(16);
    }

    chess::Board board;
    if (!fen || !board.set_fen(fen)) {
        g_last_result = "none|0|0|0|0|";
        return g_last_result.c_str();
    }

    chess::SearchLimits limits;
    limits.max_depth   = (max_depth > 0 && max_depth <= 64) ? max_depth : 64;
    limits.movetime_ms = movetime_ms > 0 ? movetime_ms : 0;
    limits.wtime_ms    = wtime_ms > 0 ? wtime_ms : 0;
    limits.btime_ms    = btime_ms > 0 ? btime_ms : 0;
    limits.winc_ms     = winc_ms > 0 ? winc_ms : 0;
    limits.binc_ms     = binc_ms > 0 ? binc_ms : 0;
    limits.infinite    = false;
    limits.silent      = false;

    chess::SearchResult res = g_searcher->search(board, limits);

    int out_score = res.score;
    if (out_score > chess::SCORE_MATE_IN_MAX) {
        int ply_to_mate = chess::SCORE_MATE - out_score;
        out_score = 30000 - ply_to_mate;
    } else if (out_score < -chess::SCORE_MATE_IN_MAX) {
        int ply_to_mate = chess::SCORE_MATE + out_score;
        out_score = -(30000 - ply_to_mate);
    }

    std::ostringstream oss;
    oss << (res.best_move.is_null() ? std::string("none") : res.best_move.to_uci())
        << '|' << out_score
        << '|' << res.depth
        << '|' << res.nodes
        << '|' << res.elapsed_ms
        << '|';
    for (size_t i = 0; i < res.pv.size(); ++i) {
        if (i > 0) oss << ' ';
        oss << res.pv[i].to_uci();
    }
    g_last_result = oss.str();
    return g_last_result.c_str();
}
