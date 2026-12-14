#pragma once

#include "board.hpp"
#include "types.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace chess {
namespace tb {

constexpr int MAX_PIECES = 7;

enum WDL : int8_t {
    WDL_NONE         = -3,
    WDL_LOSS         = -2,
    WDL_BLESSED_LOSS = -1,
    WDL_DRAW         =  0,
    WDL_CURSED_WIN   =  1,
    WDL_WIN          =  2
};

constexpr int SCORE_TB_WIN = 20000;

struct RootMove {
    Move move{};
    WDL wdl = WDL_NONE;
    int dtz = -1;
    int rank = 0;
    int score = 0;
};

// Initialize the built-in exact retrograde-analyzed KPK bitbase (< 5 ms)
// and Syzygy combinatorial lookup tables (3..7 pieces).
void init();
bool is_initialized();

// Configure optional external Syzygy tablebase directory (supports ':' or ';' separated paths).
// Scans and indexes 3..7-piece .rtbw (WDL) and .rtbz (DTZ) files using memory-mapped I/O.
bool set_path(const std::string& path);
const std::string& path();
int loaded_tables();
int max_pieces();
void set_rule50(bool enable);
bool rule50();

// Probe exact WDL (built-in 2/3/4-piece + disk 3..7-piece Syzygy .rtbw).
// Returns WDL from side-to-move's perspective, or WDL_NONE if not covered.
WDL probe_wdl(const Board& board);

// Probe exact DTZ (distance-to-zeroing in plies, >= 0) from disk .rtbz tables.
// Sets *out_wdl if non-null. Returns -1 if not available.
int probe_dtz(const Board& board, WDL* out_wdl = nullptr);

// Rank all legal root moves using DTZ (when available) or WDL-only fallback.
// Populates out_moves sorted descending by rank; sets has_dtz if DTZ/KPK was used.
bool rank_root_moves(const Board& board, std::vector<RootMove>& out_moves, bool& has_dtz);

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

// Fast RAM-only built-in TB probe (2/3/4-piece KPK & theoretical draws) for quiescence.
int probe_builtin_score(const Board& board, int ply);

// Helper for unit tests: compute canonical Syzygy table name (e.g. "KQvK", "KRvKP", "KQRBvKR").
std::string canonical_table_name(const Board& board, bool* out_mirror = nullptr);

} // namespace tb
} // namespace chess
