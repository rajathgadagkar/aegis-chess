#pragma once

#include "bitboard.hpp"
#include "board.hpp"
#include "types.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace chess {
namespace nnue {

constexpr int KING_BUCKETS      = 32;   // Up to 32 horizontally-mirrored king buckets (supports 4, 8, 16, and 32)
constexpr int BASE_INPUT_SIZE   = 768;  // 2 perspectives * 6 piece types * 64 squares
constexpr int INPUT_SIZE        = KING_BUCKETS * BASE_INPUT_SIZE; // 24576 max king-bucketed features
constexpr int HIDDEN_SIZE       = 2048; // Max L0/FT size per perspective (supports up to 2048)
constexpr int SMALL_HIDDEN_SIZE = 512;  // Max L0/FT size for Dual-Net SmallNet (128, 256, or 512)
constexpr int OUTPUT_BUCKETS    = 8;    // Material-phase output heads by piece count
constexpr int L1_SIZE           = 16;   // Default hidden layer width for 2-layer AEGISNN5 networks
constexpr int MAX_L1_SIZE       = 32;   // Max hidden layer width for AEGISNN5/AEGISNN6 networks (16 or 32)
constexpr int QA                = 255;  // Feature transformer quantization
constexpr int QB                = 64;   // Output / hidden layer weight quantization
constexpr int Q_ACT             = 127;  // Pairwise & L1 activation quantization ((255*255)>>9 = 127)
constexpr int Q_PSQT            = 1024; // PSQT weight quantization for AEGISNN6 dual-head nets
constexpr int SCALE             = 400;  // Centipawn output scale

// Map total piece count (2..32) to output bucket (0..OUTPUT_BUCKETS-1).
inline int output_bucket(int piece_count) {
    return std::clamp((piece_count - 2) / 4, 0, OUTPUT_BUCKETS - 1);
}

// Fast (~5 ns) material-difference pre-gate for Stockfish-style Dual-Net routing (STM perspective, cp).
inline int simple_eval(const Board& board) {
    int white_mat = 100 * popcount(board.piece_bb(WHITE, PAWN))
                  + 320 * popcount(board.piece_bb(WHITE, KNIGHT))
                  + 330 * popcount(board.piece_bb(WHITE, BISHOP))
                  + 500 * popcount(board.piece_bb(WHITE, ROOK))
                  + 950 * popcount(board.piece_bb(WHITE, QUEEN));
    int black_mat = 100 * popcount(board.piece_bb(BLACK, PAWN))
                  + 320 * popcount(board.piece_bb(BLACK, KNIGHT))
                  + 330 * popcount(board.piece_bb(BLACK, BISHOP))
                  + 500 * popcount(board.piece_bb(BLACK, ROOK))
                  + 950 * popcount(board.piece_bb(BLACK, QUEEN));
    int diff = white_mat - black_mat;
    return (board.side() == WHITE) ? diff : -diff;
}

// 8-bucket horizontally-mirrored king layout (used by legacy 4- and 8-bucket AEGISNN3 nets).
inline int king_bucket_8(Color persp, int king_sq) {
    const int rel_ksq = (persp == WHITE) ? king_sq : (king_sq ^ 56);
    const int r  = rel_ksq >> 3;
    const int f  = rel_ksq & 7;
    const int mf = (f < 4) ? (f ^ 7) : f; // mirrored file in 4..7
    if (r <= 1) {
        if (mf == 4) return r;            // 0 (rank 1 center), 1 (rank 2 center)
        return (mf == 5) ? 2 : 3;         // 2 (f/c flank), 3 (g/h/a/b corner)
    }
    if (r == 2) return 4;
    if (r == 3) return 5;
    if (r <= 5) return 6;
    return 7;
}

// 16-bucket horizontally-mirrored king layout:
// Ranks 1-2 give every mirrored square (e/f/g/h x rank 1/2) its own bucket (0..7);
// Ranks 3, 4, 5-6, 7-8 split inner (e/f) vs outer (g/h) files (8..15).
inline int king_bucket_16(Color persp, int king_sq) {
    const int rel_ksq = (persp == WHITE) ? king_sq : (king_sq ^ 56);
    const int r  = rel_ksq >> 3;
    const int f  = rel_ksq & 7;
    const int mf = (f < 4) ? (f ^ 7) : f; // mirrored file in 4..7
    if (r == 0) return mf - 4;            // 0..3: e1/f1/g1/h1 (mirrored d1/c1/b1/a1)
    if (r == 1) return 4 + (mf - 4);      // 4..7: e2/f2/g2/h2 (mirrored d2/c2/b2/a2)
    const int outer = (mf >= 6) ? 1 : 0;
    if (r == 2) return 8 + outer;         // 8..9
    if (r == 3) return 10 + outer;        // 10..11
    if (r <= 5) return 12 + outer;        // 12..13
    return 14 + outer;                    // 14..15
}

// 32-bucket horizontally-mirrored king layout:
// Every mirrored king square (e/f/g/h x ranks 1..8) gets its own dedicated bucket (0..31).
inline int king_bucket_32(Color persp, int king_sq) {
    const int rel_ksq = (persp == WHITE) ? king_sq : (king_sq ^ 56);
    const int r  = rel_ksq >> 3;
    const int f  = rel_ksq & 7;
    const int mf = (f < 4) ? (f ^ 7) : f; // mirrored file in 4..7
    return r * 4 + (mf - 4);              // 0..31
}

inline int king_bucket(Color persp, int king_sq, uint8_t num_kb = KING_BUCKETS) {
    if (num_kb == 32) return king_bucket_32(persp, king_sq);
    if (num_kb == 16) return king_bucket_16(persp, king_sq);
    int b8 = king_bucket_8(persp, king_sq);
    return (num_kb == 4) ? (b8 >> 1) : b8;
}

// Horizontal mirror XOR mask (7 if king is on files a-d and network uses mirroring, else 0).
inline int king_mirror_mask(int king_sq, bool mirrored) {
    return (mirrored && ((king_sq & 7) < 4)) ? 7 : 0;
}

// Combined bucket + mirror state index (0..63) for Finny table indexing and refresh detection.
inline int king_state(Color persp, int king_sq, bool mirrored, uint8_t num_kb = KING_BUCKETS) {
    return (king_bucket(persp, king_sq, num_kb) << 1) | (king_mirror_mask(king_sq, mirrored) ? 1 : 0);
}

// Base 768-feature index (with optional horizontal mirroring).
inline int base_feature_index(Color persp, int mirror_mask, Piece p, int sq) {
    int rel_color = (color_of(p) == persp) ? 0 : 1;
    int rel_sq    = ((persp == WHITE) ? sq : (sq ^ 56)) ^ mirror_mask;
    return rel_color * 384 + static_cast<int>(type_of(p)) * 64 + rel_sq;
}

// King-bucketed feature index for a piece on sq from perspective persp.
inline int feature_index(Color persp, int kb, int mirror_mask, Piece p, int sq) {
    return kb * BASE_INPUT_SIZE + base_feature_index(persp, mirror_mask, p, sq);
}

template <int MaxHidden>
struct alignas(64) AccumulatorT {
    int16_t white[MaxHidden];
    int16_t black[MaxHidden];
    alignas(32) int32_t psqt_white[OUTPUT_BUCKETS]{};
    alignas(32) int32_t psqt_black[OUTPUT_BUCKETS]{};
    uint8_t white_ks = 0; // (kb << 1) | mirror_bit
    uint8_t black_ks = 0;
};

using Accumulator      = AccumulatorT<HIDDEN_SIZE>;
using SmallAccumulator = AccumulatorT<SMALL_HIDDEN_SIZE>;

struct alignas(64) Network {
    // Dynamically allocated to exact (num_king_buckets * BASE_INPUT_SIZE * active_hidden)
    // so Dual-Net (2048 BigNet + 128 SmallNet) stays lean in RAM (~51 MB total, 0 B when unloaded).
    std::vector<int16_t> ft_weights;
    alignas(64) int16_t ft_biases[HIDDEN_SIZE]{};
    alignas(64) int16_t out_weights[OUTPUT_BUCKETS][2 * HIDDEN_SIZE]{};
    int32_t out_bias[OUTPUT_BUCKETS]{};
    // 2-layer AEGISNN5/6 head: (H pairwise activations) -> L1 (16 or 32) SCReLU -> 1 + direct skip (+ PSQT)
    alignas(64) int8_t  l1_weights[OUTPUT_BUCKETS][MAX_L1_SIZE][HIDDEN_SIZE]{};
    // Pre-transposed L1 weights in contiguous 16-byte strips for WASM SIMD matmul:
    // l1_weights_t[bucket][strip][j * 16 + k] == l1_weights[bucket][j][strip * 16 + k]
    alignas(64) int8_t  l1_weights_t[OUTPUT_BUCKETS][HIDDEN_SIZE / 16][MAX_L1_SIZE * 16]{};
    // Pre-transposed L1 weights in 4-byte chunk blocks for sparse NNZ NEON/AVX2 matmul:
    // l1_weights_4[bucket][chunk][j * 4 + k] == l1_weights[bucket][j][chunk * 4 + k]
    alignas(64) int8_t  l1_weights_4[OUTPUT_BUCKETS][HIDDEN_SIZE / 4][MAX_L1_SIZE * 4]{};
    alignas(64) int32_t l1_biases[OUTPUT_BUCKETS][MAX_L1_SIZE]{};
    alignas(64) int16_t l2_weights[OUTPUT_BUCKETS][MAX_L1_SIZE]{};
    alignas(64) int16_t skip_weights[OUTPUT_BUCKETS][HIDDEN_SIZE]{};
    alignas(64) int16_t psqt_weights[INPUT_SIZE][OUTPUT_BUCKETS]{};
    int active_hidden = HIDDEN_SIZE; // Compacted active L0 width (multiple of 32, <= HIDDEN_SIZE)
    int active_l1 = L1_SIZE;         // Active L1 hidden width (16 or 32) for AEGISNN5/6
    uint8_t num_king_buckets = 8;    // Active king buckets (4, 8, 16, or 32)
    bool mirrored = true;            // true for AEGISNN3/4/5/6 (horizontally mirrored), false for legacy AEGISNN1/2
    bool pairwise = false;           // true for AEGISNN4 pairwise (u0 * u1) single-layer output
    bool deep_l1 = false;            // true for AEGISNN5/6 2-layer pairwise + L1 SCReLU + skip
    bool has_psqt = false;           // true for AEGISNN6 dual-head (with 8-bucket PSQT accumulator)
    bool fast_screlu_safe = false;   // true when max |out_weights| <= 127 (exact int16->int32 NEON fast path)
    bool loaded = false;
    uint64_t generation = 0;         // Monotonic counter incremented on load to invalidate Finny caches
};

// Pre-transpose AEGISNN5/6 L1 weights into 16-byte strips for NEON/WASM matmul inference.
void prepare_l1_weights(Network& net);

// Global active BigNet and UCI toggle state.
bool load_network(const std::string& path, bool compact = true);
bool save_network(const std::string& path, const Network& net);
bool is_loaded();
bool is_enabled();
void set_enabled(bool enabled);
const std::string& loaded_path();
const Network& global_network();

// Global Dual-Net SmallNet state (optional fast evaluation path for decided positions).
bool load_small_network(const std::string& path, bool compact = true);
void clear_small_network();
bool is_small_loaded();
const std::string& loaded_small_path();
const Network& global_small_network();

// Direct non-incremental evaluation (for tests, 'd' command, or standalone eval).
int evaluate_direct(const Board& board, const Network& net);
int evaluate_direct(const Board& board);
int evaluate_direct_small(const Board& board);

// Evaluate from raw accumulator buffers and total piece count.
int evaluate_accumulator_raw(const int16_t* white, const int16_t* black,
                             const int32_t* psqt_white, const int32_t* psqt_black,
                             Color stm, int piece_count, const Network& net);

template <int MaxHidden>
inline int evaluate_accumulator(const AccumulatorT<MaxHidden>& acc, Color stm, int piece_count, const Network& net) {
    return evaluate_accumulator_raw(acc.white, acc.black, acc.psqt_white, acc.psqt_black, stm, piece_count, net);
}

// Per-worker lazy incremental accumulator stack with per-bucket Finny tables (zero lock contention).
template <int MaxHidden>
class AccumulatorStackT {
public:
    using AccType = AccumulatorT<MaxHidden>;

    void refresh(const Board& board, int ply, const Network& net);
    void refresh(const Board& board, int ply = 0) { refresh(board, ply, global_network()); }

    // Call BEFORE board.make_move(m, undo) so piece_on(from) and piece_on(to) are intact,
    // OR call the explicit overload after make_move using moved_piece and undo.captured.
    void push_move(Color us, Piece moving, Piece captured, Move m, int ply, const Network& net);
    void push_move(Color us, Piece moving, Piece captured, Move m, int ply) {
        push_move(us, moving, captured, m, ply, global_network());
    }
    void push_move(const Board& before_board, Move m, int ply, const Network& net);
    void push_move(const Board& before_board, Move m, int ply) {
        push_move(before_board, m, ply, global_network());
    }

    void push_null(int ply);

    int evaluate(const Board& board, int ply, const Network& net) const {
        materialize(ply, board, net);
        return evaluate_accumulator(stack_[acc_idx_[ply]], board.side(), popcount(board.all_occ()), net);
    }
    int evaluate(const Board& board, int ply) const {
        return evaluate(board, ply, global_network());
    }

    const AccType& at(const Board& board, int ply, const Network& net) const {
        materialize(ply, board, net);
        return stack_[acc_idx_[ply]];
    }
    const AccType& at(const Board& board, int ply) const {
        return at(board, ply, global_network());
    }

private:
    struct alignas(64) FinnyEntry {
        int16_t acc[MaxHidden]{};
        alignas(32) int32_t psqt[OUTPUT_BUCKETS]{};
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
                             int16_t* dst, int32_t* psqt_dst, const Network& net) const;
    void materialize(int ply, const Board& board, const Network& net) const;

    mutable std::array<AccType, MAX_PLY + 2> stack_{};
    mutable std::array<int, MAX_PLY + 2> acc_idx_{};
    mutable std::array<DirtyMove, MAX_PLY + 2> dirty_{};
    mutable FinnyEntry finny_[2][KING_BUCKETS * 2]{};
    mutable const Network* finny_net_ = nullptr;
    mutable uint64_t finny_gen_ = 0;
};

using AccumulatorStack      = AccumulatorStackT<HIDDEN_SIZE>;
using SmallAccumulatorStack = AccumulatorStackT<SMALL_HIDDEN_SIZE>;

} // namespace nnue
} // namespace chess
