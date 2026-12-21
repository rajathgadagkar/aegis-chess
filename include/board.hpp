#pragma once

#include "bitboard.hpp"
#include "types.hpp"
#include <array>
#include <string>

namespace chess {

struct UndoState {
    Piece captured = NO_PIECE;
    uint8_t castling = NO_CASTLING;
    int ep_square = NO_SQ;
    int halfmove_clock = 0;
    Key hash = 0;
    Key pawn_hash = 0;
    Key non_pawn_hash[COLOR_NB]{};
    Key minor_hash = 0;
    Key major_hash = 0;
};

class Board {
public:
    static constexpr const char* STARTPOS_FEN =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    Board();

    bool set_fen(const std::string& fen);
    std::string to_fen() const;
    std::string pretty() const;

    void make_move(Move m, UndoState& undo);
    void unmake_move(Move m, const UndoState& undo);

    void make_null_move(UndoState& undo);
    void unmake_null_move(const UndoState& undo);

    bool is_square_attacked(int sq, Color by) const;
    Bitboard attackers_to(int sq, Bitboard occ) const;
    Bitboard pinned_pieces(Color us) const;
    Bitboard pawn_attacks_bb(Color c) const;
    void compute_threats(Color by, Bitboard& pawn_att, Bitboard& minor_att,
                         Bitboard& rook_att, Bitboard& all_att) const;
    bool see_ge(Move m, int threshold = 0) const;
    bool is_pseudo_legal(Move m) const;
    bool in_check(Color c) const;
    bool in_check() const { return in_check(side_); }

    // ply = distance from the search root. A position repeated once *inside* the search tree
    // (back < ply) is scored as a draw; a position that only repeats game history needs two
    // earlier occurrences (true threefold). Default (no argument) keeps the legacy 'any repeat' rule.
    bool is_repetition(int ply = 0x3fffffff) const;
    bool is_fifty_move_draw() const { return halfmove_clock_ >= 100; }
    bool is_insufficient_material() const;
    bool has_non_pawn_material(Color c) const;

    Bitboard piece_bb(Piece p) const { return pieces_[p]; }
    Bitboard piece_bb(Color c, PieceType pt) const { return pieces_[make_piece(c, pt)]; }
    Bitboard color_bb(Color c) const { return occ_[c]; }
    Bitboard all_occ() const { return occ_[WHITE] | occ_[BLACK]; }
    Piece piece_on(int sq) const { return mailbox_[sq]; }

    Color side() const { return side_; }
    uint8_t castling() const { return castling_; }
    int ep_square() const { return ep_square_; }
    int halfmove_clock() const { return halfmove_clock_; }
    int fullmove_number() const { return fullmove_number_; }
    Key hash() const { return hash_; }
    Key pawn_hash() const { return pawn_hash_; }
    Key non_pawn_hash(Color c) const { return non_pawn_hash_[c]; }
    Key minor_hash() const { return minor_hash_; }
    Key major_hash() const { return major_hash_; }
    int king_sq(Color c) const { return lsb(pieces_[make_piece(c, KING)]); }

private:
    std::array<Bitboard, PIECE_NB> pieces_{};
    std::array<Bitboard, COLOR_NB> occ_{};
    std::array<Piece, SQUARE_NB> mailbox_{};

    Color side_ = WHITE;
    uint8_t castling_ = NO_CASTLING;
    int ep_square_ = NO_SQ;
    int halfmove_clock_ = 0;
    int fullmove_number_ = 1;
    Key hash_ = 0;
    Key pawn_hash_ = 0;
    Key non_pawn_hash_[COLOR_NB]{};
    Key minor_hash_ = 0;
    Key major_hash_ = 0;

    static constexpr int MAX_HISTORY = 2048;
    std::array<Key, MAX_HISTORY> history_{};
    int history_len_ = 0;

    void clear();
    void put_piece(Piece p, int sq);
    void remove_piece(Piece p, int sq);
    void move_piece(Piece p, int from, int to);
    inline void put_piece_nohash(Piece p, int sq) {
        Bitboard b = sq_bb(sq);
        pieces_[p] |= b;
        occ_[color_of(p)] |= b;
        mailbox_[sq] = p;
    }
    inline void remove_piece_nohash(Piece p, int sq) {
        Bitboard b = sq_bb(sq);
        pieces_[p] ^= b;
        occ_[color_of(p)] ^= b;
        mailbox_[sq] = NO_PIECE;
    }
    inline void move_piece_nohash(Piece p, int from, int to) {
        Bitboard from_to = sq_bb(from) | sq_bb(to);
        pieces_[p] ^= from_to;
        occ_[color_of(p)] ^= from_to;
        mailbox_[from] = NO_PIECE;
        mailbox_[to] = p;
    }
    Key compute_hash() const;
};

} // namespace chess
