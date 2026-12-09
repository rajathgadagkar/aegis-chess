#include "nnue.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>

namespace chess {
namespace nnue {

namespace {

constexpr char MAGIC[8] = {'A', 'E', 'G', 'I', 'S', 'N', 'N', '1'};

Network g_net;
bool g_enabled = false;
std::string g_path;

inline void add_feature(Accumulator& acc, Piece p, int sq, const Network& net) {
    const int w_idx = feature_index(WHITE, p, sq) * HIDDEN_SIZE;
    const int b_idx = feature_index(BLACK, p, sq) * HIDDEN_SIZE;
    const int16_t* w_weights = net.ft_weights + w_idx;
    const int16_t* b_weights = net.ft_weights + b_idx;
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        acc.white[i] = static_cast<int16_t>(acc.white[i] + w_weights[i]);
        acc.black[i] = static_cast<int16_t>(acc.black[i] + b_weights[i]);
    }
}

inline void sub_feature(Accumulator& acc, Piece p, int sq, const Network& net) {
    const int w_idx = feature_index(WHITE, p, sq) * HIDDEN_SIZE;
    const int b_idx = feature_index(BLACK, p, sq) * HIDDEN_SIZE;
    const int16_t* w_weights = net.ft_weights + w_idx;
    const int16_t* b_weights = net.ft_weights + b_idx;
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        acc.white[i] = static_cast<int16_t>(acc.white[i] - w_weights[i]);
        acc.black[i] = static_cast<int16_t>(acc.black[i] - b_weights[i]);
    }
}

inline void move_feature(const Accumulator& src, Accumulator& dst,
                         Piece sub_p, int sub_sq,
                         Piece add_p, int add_sq,
                         const Network& net) {
    const int16_t* w_sub = net.ft_weights + feature_index(WHITE, sub_p, sub_sq) * HIDDEN_SIZE;
    const int16_t* w_add = net.ft_weights + feature_index(WHITE, add_p, add_sq) * HIDDEN_SIZE;
    const int16_t* b_sub = net.ft_weights + feature_index(BLACK, sub_p, sub_sq) * HIDDEN_SIZE;
    const int16_t* b_add = net.ft_weights + feature_index(BLACK, add_p, add_sq) * HIDDEN_SIZE;
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        dst.white[i] = static_cast<int16_t>(src.white[i] - w_sub[i] + w_add[i]);
        dst.black[i] = static_cast<int16_t>(src.black[i] - b_sub[i] + b_add[i]);
    }
}

inline void capture_feature(const Accumulator& src, Accumulator& dst,
                            Piece sub1_p, int sub1_sq,
                            Piece sub2_p, int sub2_sq,
                            Piece add_p, int add_sq,
                            const Network& net) {
    const int16_t* w_s1 = net.ft_weights + feature_index(WHITE, sub1_p, sub1_sq) * HIDDEN_SIZE;
    const int16_t* w_s2 = net.ft_weights + feature_index(WHITE, sub2_p, sub2_sq) * HIDDEN_SIZE;
    const int16_t* w_ad = net.ft_weights + feature_index(WHITE, add_p, add_sq) * HIDDEN_SIZE;
    const int16_t* b_s1 = net.ft_weights + feature_index(BLACK, sub1_p, sub1_sq) * HIDDEN_SIZE;
    const int16_t* b_s2 = net.ft_weights + feature_index(BLACK, sub2_p, sub2_sq) * HIDDEN_SIZE;
    const int16_t* b_ad = net.ft_weights + feature_index(BLACK, add_p, add_sq) * HIDDEN_SIZE;
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        dst.white[i] = static_cast<int16_t>(src.white[i] - w_s1[i] - w_s2[i] + w_ad[i]);
        dst.black[i] = static_cast<int16_t>(src.black[i] - b_s1[i] - b_s2[i] + b_ad[i]);
    }
}

} // namespace

bool load_network(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;

    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, MAGIC, 8) != 0) return false;

    uint32_t in_sz = 0, hid_sz = 0;
    in.read(reinterpret_cast<char*>(&in_sz), sizeof(in_sz));
    in.read(reinterpret_cast<char*>(&hid_sz), sizeof(hid_sz));
    if (!in || in_sz != INPUT_SIZE || hid_sz != HIDDEN_SIZE) return false;

    Network tmp;
    in.read(reinterpret_cast<char*>(tmp.ft_weights), sizeof(tmp.ft_weights));
    in.read(reinterpret_cast<char*>(tmp.ft_biases), sizeof(tmp.ft_biases));
    in.read(reinterpret_cast<char*>(tmp.out_weights), sizeof(tmp.out_weights));
    in.read(reinterpret_cast<char*>(&tmp.out_bias), sizeof(tmp.out_bias));
    if (!in) return false;

    tmp.loaded = true;
    g_net = tmp;
    g_path = path;
    return true;
}

bool save_network(const std::string& path, const Network& net) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;

    uint32_t in_sz = INPUT_SIZE;
    uint32_t hid_sz = HIDDEN_SIZE;
    out.write(MAGIC, 8);
    out.write(reinterpret_cast<const char*>(&in_sz), sizeof(in_sz));
    out.write(reinterpret_cast<const char*>(&hid_sz), sizeof(hid_sz));
    out.write(reinterpret_cast<const char*>(net.ft_weights), sizeof(net.ft_weights));
    out.write(reinterpret_cast<const char*>(net.ft_biases), sizeof(net.ft_biases));
    out.write(reinterpret_cast<const char*>(net.out_weights), sizeof(net.out_weights));
    out.write(reinterpret_cast<const char*>(&net.out_bias), sizeof(net.out_bias));
    return static_cast<bool>(out);
}

bool is_loaded() { return g_net.loaded; }
bool is_enabled() { return g_enabled && g_net.loaded; }
void set_enabled(bool enabled) { g_enabled = enabled; }
const std::string& loaded_path() { return g_path; }
const Network& global_network() { return g_net; }

int evaluate_accumulator(const Accumulator& acc, Color stm, const Network& net) {
    const int16_t* us   = (stm == WHITE) ? acc.white : acc.black;
    const int16_t* them = (stm == WHITE) ? acc.black : acc.white;
    const int16_t* w_us   = net.out_weights;
    const int16_t* w_them = net.out_weights + HIDDEN_SIZE;

    int64_t sum = 0;
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        int32_t vu = std::clamp<int32_t>(us[i], 0, QA);
        int32_t vt = std::clamp<int32_t>(them[i], 0, QA);
        sum += static_cast<int64_t>(vu * vu) * w_us[i];
        sum += static_cast<int64_t>(vt * vt) * w_them[i];
    }

    int64_t out = (sum / QA + net.out_bias) * SCALE / (QA * QB);
    return static_cast<int>(std::clamp<int64_t>(out, -SCORE_MATE_IN_MAX + 1, SCORE_MATE_IN_MAX - 1));
}

int evaluate_direct(const Board& board, const Network& net) {
    Accumulator acc;
    std::memcpy(acc.white, net.ft_biases, sizeof(acc.white));
    std::memcpy(acc.black, net.ft_biases, sizeof(acc.black));

    Bitboard occ = board.all_occ();
    while (occ) {
        int sq = pop_lsb(occ);
        add_feature(acc, board.piece_on(sq), sq, net);
    }
    return evaluate_accumulator(acc, board.side(), net);
}

int evaluate_direct(const Board& board) {
    return evaluate_direct(board, g_net);
}

void AccumulatorStack::refresh(const Board& board, int ply, const Network& net) {
    Accumulator& acc = stack_[ply];
    std::memcpy(acc.white, net.ft_biases, sizeof(acc.white));
    std::memcpy(acc.black, net.ft_biases, sizeof(acc.black));

    Bitboard occ = board.all_occ();
    while (occ) {
        int sq = pop_lsb(occ);
        add_feature(acc, board.piece_on(sq), sq, net);
    }
}

void AccumulatorStack::push_null(int ply) {
    stack_[ply + 1] = stack_[ply];
}

void AccumulatorStack::push_move(const Board& before_board, Move m, int ply, const Network& net) {
    const Accumulator& src = stack_[ply];
    Accumulator& dst = stack_[ply + 1];

    const int from = m.from();
    const int to   = m.to();
    const uint16_t flag = m.flag();
    const Color us = before_board.side();
    const Piece moving = before_board.piece_on(from);

    if (flag == KING_CASTLE) {
        const Piece rook = make_piece(us, ROOK);
        const int r_from = (us == WHITE) ? H1 : H8;
        const int r_to   = (us == WHITE) ? F1 : F8;
        move_feature(src, dst, moving, from, moving, to, net);
        sub_feature(dst, rook, r_from, net);
        add_feature(dst, rook, r_to, net);
        return;
    }

    if (flag == QUEEN_CASTLE) {
        const Piece rook = make_piece(us, ROOK);
        const int r_from = (us == WHITE) ? A1 : A8;
        const int r_to   = (us == WHITE) ? D1 : D8;
        move_feature(src, dst, moving, from, moving, to, net);
        sub_feature(dst, rook, r_from, net);
        add_feature(dst, rook, r_to, net);
        return;
    }

    if (flag == EP_CAPTURE) {
        const int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
        const Piece cap_pawn = make_piece(~us, PAWN);
        capture_feature(src, dst, moving, from, cap_pawn, cap_sq, moving, to, net);
        return;
    }

    const Piece placed = m.is_promotion() ? make_piece(us, m.promo_piece()) : moving;
    if (m.is_capture()) {
        const Piece captured = before_board.piece_on(to);
        capture_feature(src, dst, moving, from, captured, to, placed, to, net);
    } else {
        move_feature(src, dst, moving, from, placed, to, net);
    }
}

} // namespace nnue
} // namespace chess
