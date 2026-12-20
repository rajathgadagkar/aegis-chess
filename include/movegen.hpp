#pragma once

#include "board.hpp"
#include "types.hpp"
#include <array>
#include <cassert>
#include <cstdint>

namespace chess {

struct MoveList {
    std::array<Move, 256> moves{};
    int count = 0;

    void push(Move m) {
        assert(count < 256);
        moves[count++] = m;
    }
    Move& operator[](int i) { return moves[i]; }
    const Move& operator[](int i) const { return moves[i]; }
    int size() const { return count; }
    bool empty() const { return count == 0; }
};

void generate_pseudo_legal(const Board& board, MoveList& list, bool captures_only = false);
void generate_quiets(const Board& board, MoveList& list);
void generate_evasions(const Board& board, MoveList& list);
void generate_legal(Board& board, MoveList& list, bool captures_only = false);

uint64_t perft(Board& board, int depth);
uint64_t perft_divide(Board& board, int depth);

} // namespace chess
