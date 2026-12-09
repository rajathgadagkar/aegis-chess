#pragma once

#include <cstdint>
#include <string>

namespace chess {

using Bitboard = uint64_t;
using Key = uint64_t;

enum Color : int { WHITE = 0, BLACK = 1, COLOR_NB = 2 };

constexpr Color operator~(Color c) { return static_cast<Color>(c ^ 1); }

enum PieceType : int {
    PAWN = 0,
    KNIGHT = 1,
    BISHOP = 2,
    ROOK = 3,
    QUEEN = 4,
    KING = 5,
    PIECE_TYPE_NB = 6,
    NO_PIECE_TYPE = 6
};

enum Piece : int {
    W_PAWN = 0, W_KNIGHT = 1, W_BISHOP = 2, W_ROOK = 3, W_QUEEN = 4, W_KING = 5,
    B_PAWN = 6, B_KNIGHT = 7, B_BISHOP = 8, B_ROOK = 9, B_QUEEN = 10, B_KING = 11,
    PIECE_NB = 12,
    NO_PIECE = 12
};

constexpr Piece make_piece(Color c, PieceType pt) {
    return static_cast<Piece>(c * 6 + pt);
}

constexpr PieceType type_of(Piece p) {
    return p == NO_PIECE ? NO_PIECE_TYPE : static_cast<PieceType>(p % 6);
}

constexpr Color color_of(Piece p) {
    return static_cast<Color>(p / 6);
}

enum Square : int {
    A1, B1, C1, D1, E1, F1, G1, H1,
    A2, B2, C2, D2, E2, F2, G2, H2,
    A3, B3, C3, D3, E3, F3, G3, H3,
    A4, B4, C4, D4, E4, F4, G4, H4,
    A5, B5, C5, D5, E5, F5, G5, H5,
    A6, B6, C6, D6, E6, F6, G6, H6,
    A7, B7, C7, D7, E7, F7, G7, H7,
    A8, B8, C8, D8, E8, F8, G8, H8,
    SQUARE_NB = 64,
    NO_SQ = 64
};

constexpr int file_of(int sq) { return sq & 7; }
constexpr int rank_of(int sq) { return sq >> 3; }
constexpr int make_square(int file, int rank) { return (rank << 3) | file; }

enum CastlingRight : uint8_t {
    NO_CASTLING = 0,
    WHITE_OO  = 1,
    WHITE_OOO = 2,
    BLACK_OO  = 4,
    BLACK_OOO = 8,
    ALL_CASTLING = 15
};

enum MoveFlag : uint16_t {
    QUIET            = 0,
    DOUBLE_PAWN_PUSH = 1,
    KING_CASTLE      = 2,
    QUEEN_CASTLE     = 3,
    CAPTURE          = 4,
    EP_CAPTURE       = 5,
    PROMO_N          = 8,
    PROMO_B          = 9,
    PROMO_R          = 10,
    PROMO_Q          = 11,
    PROMO_CAPTURE_N  = 12,
    PROMO_CAPTURE_B  = 13,
    PROMO_CAPTURE_R  = 14,
    PROMO_CAPTURE_Q  = 15
};

// Compact 16-bit move encoding:
// bits 0..5:   from square (0..63)
// bits 6..11:  to square (0..63)
// bits 12..15: MoveFlag (0..15)
struct Move {
    uint16_t data = 0;

    constexpr Move() = default;
    constexpr explicit Move(uint16_t d) : data(d) {}
    constexpr Move(int from, int to, uint16_t flag = QUIET)
        : data(static_cast<uint16_t>((from & 63) | ((to & 63) << 6) | ((flag & 15) << 12))) {}

    constexpr int from() const { return data & 63; }
    constexpr int to() const { return (data >> 6) & 63; }
    constexpr uint16_t flag() const { return (data >> 12) & 15; }

    constexpr bool is_null() const { return data == 0; }
    constexpr bool is_capture() const { return (flag() & 4) != 0; }
    constexpr bool is_promotion() const { return (flag() & 8) != 0; }
    constexpr bool is_ep() const { return flag() == EP_CAPTURE; }
    constexpr bool is_castle() const { return flag() == KING_CASTLE || flag() == QUEEN_CASTLE; }

    constexpr PieceType promo_piece() const {
        return static_cast<PieceType>((flag() & 3) + 1); // KNIGHT..QUEEN
    }

    constexpr bool operator==(const Move& o) const { return data == o.data; }
    constexpr bool operator!=(const Move& o) const { return data != o.data; }

    std::string to_uci() const {
        if (is_null()) return "0000";
        std::string s;
        s.reserve(5);
        s.push_back(static_cast<char>('a' + file_of(from())));
        s.push_back(static_cast<char>('1' + rank_of(from())));
        s.push_back(static_cast<char>('a' + file_of(to())));
        s.push_back(static_cast<char>('1' + rank_of(to())));
        if (is_promotion()) {
            constexpr char promos[4] = {'n', 'b', 'r', 'q'};
            s.push_back(promos[flag() & 3]);
        }
        return s;
    }
};

constexpr int SCORE_INF  = 32000;
constexpr int SCORE_NONE = 32001;
constexpr int SCORE_MATE = 30000;
constexpr int SCORE_MATE_IN_MAX = 29000;
constexpr int MAX_PLY = 128;

} // namespace chess
