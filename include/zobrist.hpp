#pragma once

#include "types.hpp"

namespace chess::zobrist {

extern Key PIECE_KEYS[PIECE_NB][SQUARE_NB];
extern Key SIDE_KEY;
extern Key CASTLE_KEYS[16];
extern Key EP_KEYS[8];

void init();

} // namespace chess::zobrist
