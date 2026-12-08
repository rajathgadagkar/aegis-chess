#pragma once

#include "board.hpp"

namespace chess {

// Returns static evaluation in centipawns from the perspective of board.side().
int evaluate(const Board& board);

} // namespace chess
