#pragma once

#include "board.hpp"
#include "types.hpp"
#include <cstdint>
#include <string>

namespace chess {
namespace tb {

enum WDL : int8_t {
    WDL_NONE         = -3,
    WDL_LOSS         = -2,
    WDL_BLESSED_LOSS = -1,
    WDL_DRAW         =  0,
    WDL_CURSED_WIN   =  1,
    WDL_WIN          =  2
};

constexpr int SCORE_TB_WIN = 20000;

// Initialize the built-in exact retrograde-analyzed KPK bitbase (< 5 ms).
void init();
bool is_initialized();

// Configure optional external Syzygy tablebase directory (supports ':' or ';' separated paths).
// Scans and indexes 3/4/5-piece .rtbw (WDL) and .rtbz (DTZ) files.
bool set_path(const std::string& path);
const std::string& path();
int loaded_tables();
int max_pieces();
void set_rule50(bool enable);
bool rule50();

// Probe exact WDL (built-in 2/3/4-piece + disk 3/4/5-piece Syzygy .rtbw).
// Returns WDL from side-to-move's perspective, or WDL_NONE if not covered.
WDL probe_wdl(const Board& board);

// Probe exact DTZ (distance-to-zeroing in plies) from disk .rtbz tables.
// Sets *out_wdl if non-null. Returns -1 if not available.
int probe_dtz(const Board& board, WDL* out_wdl = nullptr);

// Root DTZ move selection (uses disk .rtbz/.rtbw when available, or built-in KPK).
// Respects 50-move rule and picks optimal WDL + minimal DTZ move.
// Returns true if a tablebase root move was selected.
bool probe_root_dtz(const Board& board, Move& best_move, int& score);

// Exact KPK bitbase query (white has the pawn, white_to_move, wk, bk, psq in 0..63).
// Returns true if White wins, false if Draw.
bool probe_kpk_white(Color stm, int wk, int bk, int psq);

// Returns a search-ready TB score (positive for win, 0 for draw, negative for loss)
// or SCORE_NONE if the position is not in the tablebase.
int probe_score(const Board& board, int ply);

// Helper for unit tests: compute canonical Syzygy table name (e.g. "KQvK", "KRvKP").
std::string canonical_table_name(const Board& board, bool* out_mirror = nullptr);

} // namespace tb
} // namespace chess
