#pragma once

#include "board.hpp"
#include "types.hpp"
#include <array>
#include <cstdint>
#include <string>

namespace chess {
namespace nnue {

constexpr int INPUT_SIZE  = 768; // 2 perspectives * 6 piece types * 64 squares
constexpr int HIDDEN_SIZE = 128; // L1 size per perspective: (768 -> 128)x2 -> 1
constexpr int QA          = 255; // Feature transformer quantization
constexpr int QB          = 64;  // Output layer quantization
constexpr int SCALE       = 400; // Centipawn output scale

struct alignas(64) Accumulator {
    int16_t white[HIDDEN_SIZE];
    int16_t black[HIDDEN_SIZE];
};

struct alignas(64) Network {
    int16_t ft_weights[INPUT_SIZE * HIDDEN_SIZE]{};
    int16_t ft_biases[HIDDEN_SIZE]{};
    int16_t out_weights[2 * HIDDEN_SIZE]{};
    int32_t out_bias = 0;
    bool loaded = false;
};

// Feature index for a piece on sq from perspective persp (WHITE or BLACK).
inline int feature_index(Color persp, Piece p, int sq) {
    int rel_color = (color_of(p) == persp) ? 0 : 1;
    int rel_sq    = (persp == WHITE) ? sq : (sq ^ 56);
    return rel_color * 384 + static_cast<int>(type_of(p)) * 64 + rel_sq;
}

// Global active network and UCI toggle state.
bool load_network(const std::string& path);
bool save_network(const std::string& path, const Network& net);
bool is_loaded();
bool is_enabled();
void set_enabled(bool enabled);
const std::string& loaded_path();
const Network& global_network();

// Direct non-incremental evaluation (for tests, 'd' command, or standalone eval).
int evaluate_direct(const Board& board, const Network& net);
int evaluate_direct(const Board& board);

// Evaluate from an already-updated accumulator.
int evaluate_accumulator(const Accumulator& acc, Color stm, const Network& net);

// Per-worker incremental accumulator stack (zero lock contention for Lazy SMP).
class AccumulatorStack {
public:
    void refresh(const Board& board, int ply, const Network& net);
    void refresh(const Board& board, int ply = 0) { refresh(board, ply, global_network()); }

    // Call BEFORE board.make_move(m, undo) so piece_on(from) and piece_on(to) are intact.
    void push_move(const Board& before_board, Move m, int ply, const Network& net);
    void push_move(const Board& before_board, Move m, int ply) {
        push_move(before_board, m, ply, global_network());
    }

    void push_null(int ply);

    int evaluate(Color stm, int ply, const Network& net) const {
        return evaluate_accumulator(stack_[ply], stm, net);
    }
    int evaluate(Color stm, int ply) const {
        return evaluate_accumulator(stack_[ply], stm, global_network());
    }

    const Accumulator& at(int ply) const { return stack_[ply]; }

private:
    std::array<Accumulator, MAX_PLY + 2> stack_{};
};

} // namespace nnue
} // namespace chess
