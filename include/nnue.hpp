#pragma once

#include "board.hpp"
#include "types.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <string>

namespace chess {
namespace nnue {

constexpr int KING_BUCKETS    = 4;   // 0: back-rank KS, 1: back-rank QS, 2: ranks 3-4, 3: ranks 5-8
constexpr int BASE_INPUT_SIZE = 768; // 2 perspectives * 6 piece types * 64 squares
constexpr int INPUT_SIZE      = KING_BUCKETS * BASE_INPUT_SIZE; // 3072 king-bucketed features
constexpr int HIDDEN_SIZE     = 256; // L1 size per perspective: (4x768 -> 256)x2 -> 8
constexpr int OUTPUT_BUCKETS  = 8;   // Material-phase output heads by piece count
constexpr int QA              = 255; // Feature transformer quantization
constexpr int QB              = 64;  // Output layer quantization
constexpr int SCALE           = 400; // Centipawn output scale

// Map total piece count (2..32) to output bucket (0..OUTPUT_BUCKETS-1).
inline int output_bucket(int piece_count) {
    return std::clamp((piece_count - 2) / 4, 0, OUTPUT_BUCKETS - 1);
}

// Map perspective's king square to one of 4 horizontally-mirrored king buckets:
// 0: uncastled/center (d1-e2), 1: castled/flank (a1-c2 & f1-h2), 2: ranks 3-4, 3: ranks 5-8.
inline int king_bucket(Color persp, int king_sq) {
    const int rel_ksq = (persp == WHITE) ? king_sq : (king_sq ^ 56);
    const int r  = rel_ksq >> 3;
    const int f  = rel_ksq & 7;
    const int mf = (f < 4) ? (f ^ 7) : f; // mirrored file in 4..7
    if (r <= 1) return (mf >= 5) ? 1 : 0;
    if (r <= 3) return 2;
    return 3;
}

// Horizontal mirror XOR mask (7 if king is on files a-d and network uses mirroring, else 0).
inline int king_mirror_mask(int king_sq, bool mirrored) {
    return (mirrored && ((king_sq & 7) < 4)) ? 7 : 0;
}

// Combined bucket + mirror state index (0..7) for Finny table indexing and refresh detection.
inline int king_state(Color persp, int king_sq, bool mirrored) {
    return (king_bucket(persp, king_sq) << 1) | (king_mirror_mask(king_sq, mirrored) ? 1 : 0);
}

// Base 768-feature index (with optional horizontal mirroring).
inline int base_feature_index(Color persp, int mirror_mask, Piece p, int sq) {
    int rel_color = (color_of(p) == persp) ? 0 : 1;
    int rel_sq    = ((persp == WHITE) ? sq : (sq ^ 56)) ^ mirror_mask;
    return rel_color * 384 + static_cast<int>(type_of(p)) * 64 + rel_sq;
}

// King-bucketed feature index (0..3071) for a piece on sq from perspective persp.
inline int feature_index(Color persp, int kb, int mirror_mask, Piece p, int sq) {
    return kb * BASE_INPUT_SIZE + base_feature_index(persp, mirror_mask, p, sq);
}

struct alignas(64) Accumulator {
    int16_t white[HIDDEN_SIZE];
    int16_t black[HIDDEN_SIZE];
    uint8_t white_ks = 0; // (kb << 1) | mirror_bit
    uint8_t black_ks = 0;
};

struct alignas(64) Network {
    int16_t ft_weights[INPUT_SIZE * HIDDEN_SIZE]{};
    int16_t ft_biases[HIDDEN_SIZE]{};
    int16_t out_weights[OUTPUT_BUCKETS][2 * HIDDEN_SIZE]{};
    int32_t out_bias[OUTPUT_BUCKETS]{};
    bool mirrored = true; // true for AEGISNN3 (horizontally mirrored), false for legacy AEGISNN1/2
    bool loaded = false;
};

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

// Evaluate from an already-updated accumulator and total piece count.
int evaluate_accumulator(const Accumulator& acc, Color stm, int piece_count, const Network& net);

// Per-worker lazy incremental accumulator stack with per-bucket Finny tables (zero lock contention).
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

    int evaluate(const Board& board, int ply, const Network& net) const {
        materialize(ply, board, net);
        return evaluate_accumulator(stack_[ply], board.side(), popcount(board.all_occ()), net);
    }
    int evaluate(const Board& board, int ply) const {
        return evaluate(board, ply, global_network());
    }

    const Accumulator& at(const Board& board, int ply, const Network& net) const {
        materialize(ply, board, net);
        return stack_[ply];
    }
    const Accumulator& at(const Board& board, int ply) const {
        return at(board, ply, global_network());
    }

private:
    struct alignas(64) FinnyEntry {
        int16_t acc[HIDDEN_SIZE]{};
        Bitboard pieces[12]{};
        bool valid = false;
    };

    struct DirtyMove {
        bool dirty = false;
        bool is_null = false;
        bool has_sub2 = false;
        bool has_add2 = false;
        bool refresh_w = false;
        bool refresh_b = false;
        uint8_t white_ks = 0;
        uint8_t black_ks = 0;
        Piece sub1_p = NO_PIECE;
        Piece add1_p = NO_PIECE;
        Piece sub2_p = NO_PIECE;
        Piece add2_p = NO_PIECE;
        int8_t sub1_sq = 0;
        int8_t add1_sq = 0;
        int8_t sub2_sq = 0;
        int8_t add2_sq = 0;
    };

    void ensure_finny_net(const Network& net) const;
    void refresh_perspective(Color persp, int ks, const Board& board,
                             int16_t* dst, const Network& net) const;
    void materialize(int ply, const Board& board, const Network& net) const;

    mutable std::array<Accumulator, MAX_PLY + 2> stack_{};
    mutable std::array<DirtyMove, MAX_PLY + 2> dirty_{};
    mutable FinnyEntry finny_[2][KING_BUCKETS * 2]{};
    mutable const Network* finny_net_ = nullptr;
};

} // namespace nnue
} // namespace chess
