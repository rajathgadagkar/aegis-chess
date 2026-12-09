#pragma once

#include "board.hpp"
#include "types.hpp"
#include <cstdint>
#include <string>

namespace chess {
namespace tb {

enum WDL : int8_t {
    WDL_NONE = -2,
    WDL_LOSS = -1,
    WDL_DRAW =  0,
    WDL_WIN  =  1
};

constexpr int SCORE_TB_WIN = 20000;

// Initialize the built-in exact retrograde-analyzed KPK bitbase (< 5 ms).
void init();
bool is_initialized();

// Configure optional external tablebase directory (SyzygyPath UCI option).
bool set_path(const std::string& path);
const std::string& path();
int loaded_tables();

// Probe exact WDL for KPK (and trivial 3-piece / 4-piece endgames).
// Returns WDL from side-to-move's perspective, or WDL_NONE if not covered.
WDL probe_wdl(const Board& board);

// Exact KPK bitbase query (white has the pawn, white_to_move, wk, bk, psq in 0..63).
// Returns true if White wins, false if Draw.
bool probe_kpk_white(Color stm, int wk, int bk, int psq);

// Returns a search-ready TB score (positive for win, 0 for draw, negative for loss)
// or SCORE_NONE if the position is not in the tablebase.
int probe_score(const Board& board, int ply);

} // namespace tb
} // namespace chess
