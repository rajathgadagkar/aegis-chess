#include "board.hpp"
#include "zobrist.hpp"
#include <algorithm>
#include <cctype>
#include <sstream>

namespace chess {

namespace {

constexpr uint8_t CASTLING_MASK[SQUARE_NB] = {
    13, 15, 15, 15, 12, 15, 15, 14,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
     7, 15, 15, 15,  3, 15, 15, 11
};

Piece char_to_piece(char c) {
    switch (c) {
        case 'P': return W_PAWN;
        case 'N': return W_KNIGHT;
        case 'B': return W_BISHOP;
        case 'R': return W_ROOK;
        case 'Q': return W_QUEEN;
        case 'K': return W_KING;
        case 'p': return B_PAWN;
        case 'n': return B_KNIGHT;
        case 'b': return B_BISHOP;
        case 'r': return B_ROOK;
        case 'q': return B_QUEEN;
        case 'k': return B_KING;
        default:  return NO_PIECE;
    }
}

char piece_to_char(Piece p) {
    constexpr char chars[13] = {
        'P', 'N', 'B', 'R', 'Q', 'K',
        'p', 'n', 'b', 'r', 'q', 'k', '.'
    };
    return chars[p];
}

} // namespace

Board::Board() {
    set_fen(STARTPOS_FEN);
}

void Board::clear() {
    pieces_.fill(0);
    occ_.fill(0);
    mailbox_.fill(NO_PIECE);
    side_ = WHITE;
    castling_ = NO_CASTLING;
    ep_square_ = NO_SQ;
    halfmove_clock_ = 0;
    fullmove_number_ = 1;
    hash_ = 0;
    pawn_hash_ = 0;
    non_pawn_hash_[WHITE] = 0;
    non_pawn_hash_[BLACK] = 0;
    minor_hash_ = 0;
    major_hash_ = 0;
    history_len_ = 0;
}

void Board::put_piece(Piece p, int sq) {
    Bitboard b = sq_bb(sq);
    pieces_[p] |= b;
    occ_[color_of(p)] |= b;
    mailbox_[sq] = p;
    Key k = zobrist::PIECE_KEYS[p][sq];
    hash_ ^= k;
    PieceType pt = type_of(p);
    if (pt == PAWN) {
        pawn_hash_ ^= k;
    } else {
        non_pawn_hash_[color_of(p)] ^= k;
        if (pt == KNIGHT || pt == BISHOP || pt == KING) minor_hash_ ^= k;
        if (pt == ROOK   || pt == QUEEN  || pt == KING) major_hash_ ^= k;
    }
}

void Board::remove_piece(Piece p, int sq) {
    Bitboard b = sq_bb(sq);
    pieces_[p] ^= b;
    occ_[color_of(p)] ^= b;
    mailbox_[sq] = NO_PIECE;
    Key k = zobrist::PIECE_KEYS[p][sq];
    hash_ ^= k;
    PieceType pt = type_of(p);
    if (pt == PAWN) {
        pawn_hash_ ^= k;
    } else {
        non_pawn_hash_[color_of(p)] ^= k;
        if (pt == KNIGHT || pt == BISHOP || pt == KING) minor_hash_ ^= k;
        if (pt == ROOK   || pt == QUEEN  || pt == KING) major_hash_ ^= k;
    }
}

void Board::move_piece(Piece p, int from, int to) {
    Bitboard from_to = sq_bb(from) | sq_bb(to);
    pieces_[p] ^= from_to;
    occ_[color_of(p)] ^= from_to;
    mailbox_[from] = NO_PIECE;
    mailbox_[to] = p;
    Key delta = zobrist::PIECE_KEYS[p][from] ^ zobrist::PIECE_KEYS[p][to];
    hash_ ^= delta;
    PieceType pt = type_of(p);
    if (pt == PAWN) {
        pawn_hash_ ^= delta;
    } else {
        non_pawn_hash_[color_of(p)] ^= delta;
        if (pt == KNIGHT || pt == BISHOP || pt == KING) minor_hash_ ^= delta;
        if (pt == ROOK   || pt == QUEEN  || pt == KING) major_hash_ ^= delta;
    }
}

Key Board::compute_hash() const {
    Key h = 0;
    for (int sq = 0; sq < SQUARE_NB; ++sq) {
        if (mailbox_[sq] != NO_PIECE) {
            h ^= zobrist::PIECE_KEYS[mailbox_[sq]][sq];
        }
    }
    if (side_ == BLACK) h ^= zobrist::SIDE_KEY;
    h ^= zobrist::CASTLE_KEYS[castling_];
    if (ep_square_ != NO_SQ) h ^= zobrist::EP_KEYS[file_of(ep_square_)];
    return h;
}

bool Board::set_fen(const std::string& fen) {
    Board tmp(*this);
    tmp.clear();
    std::istringstream iss(fen);
    std::string board_part, side_part, castle_part, ep_part;
    if (!(iss >> board_part >> side_part >> castle_part >> ep_part)) {
        return false;
    }

    int rank = 7;
    int file = 0;
    for (char c : board_part) {
        if (c == '/') {
            if (file != 8 || rank == 0) return false;
            --rank;
            file = 0;
        } else if (c >= '1' && c <= '8') {
            file += (c - '0');
            if (file > 8) return false;
        } else {
            Piece p = char_to_piece(c);
            if (p == NO_PIECE || rank < 0 || file >= 8) return false;
            if ((p == W_PAWN || p == B_PAWN) && (rank == 0 || rank == 7)) return false;
            tmp.put_piece(p, make_square(file, rank));
            ++file;
        }
    }
    if (rank != 0 || file != 8) return false;

    if (popcount(tmp.piece_bb(WHITE, KING)) != 1 || popcount(tmp.piece_bb(BLACK, KING)) != 1) {
        return false;
    }

    if (side_part == "w") tmp.side_ = WHITE;
    else if (side_part == "b") tmp.side_ = BLACK;
    else return false;

    tmp.castling_ = NO_CASTLING;
    if (castle_part != "-") {
        for (char c : castle_part) {
            uint8_t bit = NO_CASTLING;
            if (c == 'K') bit = WHITE_OO;
            else if (c == 'Q') bit = WHITE_OOO;
            else if (c == 'k') bit = BLACK_OO;
            else if (c == 'q') bit = BLACK_OOO;
            else return false;
            if (tmp.castling_ & bit) return false;
            tmp.castling_ |= bit;
        }
    }

    if (ep_part != "-") {
        if (ep_part.size() != 2) return false;
        int ef = ep_part[0] - 'a';
        int er = ep_part[1] - '1';
        int expected_rank = (tmp.side_ == WHITE) ? 5 : 2;
        if (ef < 0 || ef >= 8 || er != expected_rank) return false;
        tmp.ep_square_ = make_square(ef, er);
        // Keep hashing consistent with make_move(): drop an ep square nobody can capture on.
        const Color mover = ~tmp.side_;
        if (!(attacks::PAWN_ATTACKS[mover][tmp.ep_square_] & tmp.piece_bb(tmp.side_, PAWN))) {
            tmp.ep_square_ = NO_SQ;
        }
    }

    auto parse_nonneg_int = [](const std::string& s, int& out) -> bool {
        if (s.empty()) return false;
        int val = 0;
        for (char c : s) {
            if (c < '0' || c > '9') return false;
            if (val > 1000000) return false;
            val = val * 10 + (c - '0');
        }
        out = val;
        return true;
    };

    std::string half_str, full_str;
    if (iss >> half_str) {
        if (!parse_nonneg_int(half_str, tmp.halfmove_clock_)) return false;
        if (iss >> full_str) {
            if (!parse_nonneg_int(full_str, tmp.fullmove_number_) || tmp.fullmove_number_ < 1) {
                return false;
            }
        } else {
            tmp.fullmove_number_ = 1;
        }
    } else {
        tmp.halfmove_clock_ = 0;
        tmp.fullmove_number_ = 1;
    }

    tmp.hash_ = tmp.compute_hash();
    tmp.history_[0] = tmp.hash_;
    tmp.history_len_ = 1;
    *this = tmp;
    return true;
}

std::string Board::to_fen() const {
    std::ostringstream oss;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            Piece p = mailbox_[make_square(f, r)];
            if (p == NO_PIECE) {
                ++empty;
            } else {
                if (empty > 0) {
                    oss << empty;
                    empty = 0;
                }
                oss << piece_to_char(p);
            }
        }
        if (empty > 0) oss << empty;
        if (r > 0) oss << '/';
    }
    oss << ' ' << (side_ == WHITE ? 'w' : 'b') << ' ';
    if (castling_ == NO_CASTLING) {
        oss << '-';
    } else {
        if (castling_ & WHITE_OO)  oss << 'K';
        if (castling_ & WHITE_OOO) oss << 'Q';
        if (castling_ & BLACK_OO)  oss << 'k';
        if (castling_ & BLACK_OOO) oss << 'q';
    }
    oss << ' ';
    if (ep_square_ == NO_SQ) {
        oss << '-';
    } else {
        oss << static_cast<char>('a' + file_of(ep_square_))
            << static_cast<char>('1' + rank_of(ep_square_));
    }
    oss << ' ' << halfmove_clock_ << ' ' << fullmove_number_;
    return oss.str();
}

std::string Board::pretty() const {
    std::ostringstream oss;
    oss << "\n  +---+---+---+---+---+---+---+---+\n";
    for (int r = 7; r >= 0; --r) {
        oss << (r + 1) << " |";
        for (int f = 0; f < 8; ++f) {
            Piece p = mailbox_[make_square(f, r)];
            oss << ' ' << (p == NO_PIECE ? ' ' : piece_to_char(p)) << " |";
        }
        oss << "\n  +---+---+---+---+---+---+---+---+\n";
    }
    oss << "    a   b   c   d   e   f   g   h\n\n";
    oss << "FEN: " << to_fen() << "\n";
    oss << "Key: 0x" << std::hex << hash_ << std::dec << "\n";
    return oss.str();
}

void Board::make_move(Move m, UndoState& undo) {
    undo.captured = NO_PIECE;
    undo.castling = castling_;
    undo.ep_square = ep_square_;
    undo.halfmove_clock = halfmove_clock_;
    undo.hash = hash_;
    undo.pawn_hash = pawn_hash_;
    undo.non_pawn_hash[WHITE] = non_pawn_hash_[WHITE];
    undo.non_pawn_hash[BLACK] = non_pawn_hash_[BLACK];
    undo.minor_hash = minor_hash_;
    undo.major_hash = major_hash_;

    if (ep_square_ != NO_SQ) {
        hash_ ^= zobrist::EP_KEYS[file_of(ep_square_)];
        ep_square_ = NO_SQ;
    }

    int from = m.from();
    int to = m.to();
    uint16_t flag = m.flag();
    Color us = side_;
    Color them = ~us;
    Piece moving = mailbox_[from];

    ++halfmove_clock_;
    if (type_of(moving) == PAWN) halfmove_clock_ = 0;

    if (flag == EP_CAPTURE) {
        int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
        Piece cap_pawn = make_piece(them, PAWN);
        undo.captured = cap_pawn;
        remove_piece(cap_pawn, cap_sq);
        move_piece(moving, from, to);
        halfmove_clock_ = 0;
    } else {
        if (m.is_capture()) {
            undo.captured = mailbox_[to];
            remove_piece(undo.captured, to);
            halfmove_clock_ = 0;
        }

        if (m.is_promotion()) {
            remove_piece(moving, from);
            put_piece(make_piece(us, m.promo_piece()), to);
        } else {
            move_piece(moving, from, to);
        }

        if (flag == DOUBLE_PAWN_PUSH) {
            const int ep = (us == WHITE) ? (from + 8) : (from - 8);
            if (attacks::PAWN_ATTACKS[us][ep] & piece_bb(them, PAWN)) {
                ep_square_ = ep;
                hash_ ^= zobrist::EP_KEYS[file_of(ep_square_)];
            }
        } else if (flag == KING_CASTLE) {
            if (us == WHITE) move_piece(W_ROOK, H1, F1);
            else             move_piece(B_ROOK, H8, F8);
        } else if (flag == QUEEN_CASTLE) {
            if (us == WHITE) move_piece(W_ROOK, A1, D1);
            else             move_piece(B_ROOK, A8, D8);
        }
    }

    hash_ ^= zobrist::CASTLE_KEYS[castling_];
    castling_ &= CASTLING_MASK[from] & CASTLING_MASK[to];
    hash_ ^= zobrist::CASTLE_KEYS[castling_];

    side_ = them;
    hash_ ^= zobrist::SIDE_KEY;
    if (us == BLACK) ++fullmove_number_;

    if (history_len_ < MAX_HISTORY) history_[history_len_] = hash_;
    ++history_len_;
}

void Board::unmake_move(Move m, const UndoState& undo) {
    --history_len_;

    side_ = ~side_;
    Color us = side_;
    if (us == BLACK) --fullmove_number_;

    int from = m.from();
    int to = m.to();
    uint16_t flag = m.flag();

    if (flag == KING_CASTLE) {
        if (us == WHITE) move_piece_nohash(W_ROOK, F1, H1);
        else             move_piece_nohash(B_ROOK, F8, H8);
    } else if (flag == QUEEN_CASTLE) {
        if (us == WHITE) move_piece_nohash(W_ROOK, D1, A1);
        else             move_piece_nohash(B_ROOK, D8, A8);
    }

    if (m.is_promotion()) {
        remove_piece_nohash(mailbox_[to], to);
        put_piece_nohash(make_piece(us, PAWN), from);
    } else {
        move_piece_nohash(mailbox_[to], to, from);
    }

    if (flag == EP_CAPTURE) {
        int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
        put_piece_nohash(undo.captured, cap_sq);
    } else if (undo.captured != NO_PIECE) {
        put_piece_nohash(undo.captured, to);
    }

    castling_ = undo.castling;
    ep_square_ = undo.ep_square;
    halfmove_clock_ = undo.halfmove_clock;
    hash_ = undo.hash;
    pawn_hash_ = undo.pawn_hash;
    non_pawn_hash_[WHITE] = undo.non_pawn_hash[WHITE];
    non_pawn_hash_[BLACK] = undo.non_pawn_hash[BLACK];
    minor_hash_ = undo.minor_hash;
    major_hash_ = undo.major_hash;
}

void Board::make_null_move(UndoState& undo) {
    undo.captured = NO_PIECE;
    undo.castling = castling_;
    undo.ep_square = ep_square_;
    undo.halfmove_clock = halfmove_clock_;
    undo.hash = hash_;

    if (ep_square_ != NO_SQ) {
        hash_ ^= zobrist::EP_KEYS[file_of(ep_square_)];
        ep_square_ = NO_SQ;
    }

    side_ = ~side_;
    hash_ ^= zobrist::SIDE_KEY;
    ++halfmove_clock_;
    if (history_len_ < MAX_HISTORY) history_[history_len_] = hash_;
    ++history_len_;
}

void Board::unmake_null_move(const UndoState& undo) {
    --history_len_;
    side_ = ~side_;
    castling_ = undo.castling;
    ep_square_ = undo.ep_square;
    halfmove_clock_ = undo.halfmove_clock;
    hash_ = undo.hash;
}

bool Board::is_square_attacked(int sq, Color by) const {
    if (attacks::PAWN_ATTACKS[~by][sq] & piece_bb(by, PAWN)) return true;
    if (attacks::KNIGHT_ATTACKS[sq] & piece_bb(by, KNIGHT)) return true;
    if (attacks::KING_ATTACKS[sq] & piece_bb(by, KING)) return true;

    Bitboard occ = all_occ();
    Bitboard diag = piece_bb(by, BISHOP) | piece_bb(by, QUEEN);
    if (diag && (attacks::bishop_attacks(sq, occ) & diag)) return true;

    Bitboard orth = piece_bb(by, ROOK) | piece_bb(by, QUEEN);
    if (orth && (attacks::rook_attacks(sq, occ) & orth)) return true;

    return false;
}

Bitboard Board::attackers_to(int sq, Bitboard occ) const {
    Bitboard att = 0;
    att |= attacks::PAWN_ATTACKS[BLACK][sq] & piece_bb(WHITE, PAWN);
    att |= attacks::PAWN_ATTACKS[WHITE][sq] & piece_bb(BLACK, PAWN);
    att |= attacks::KNIGHT_ATTACKS[sq] & (piece_bb(WHITE, KNIGHT) | piece_bb(BLACK, KNIGHT));
    att |= attacks::KING_ATTACKS[sq] & (piece_bb(WHITE, KING) | piece_bb(BLACK, KING));

    Bitboard diag = piece_bb(WHITE, BISHOP) | piece_bb(BLACK, BISHOP) |
                    piece_bb(WHITE, QUEEN)  | piece_bb(BLACK, QUEEN);
    att |= attacks::bishop_attacks(sq, occ) & diag;

    Bitboard orth = piece_bb(WHITE, ROOK)   | piece_bb(BLACK, ROOK) |
                    piece_bb(WHITE, QUEEN)  | piece_bb(BLACK, QUEEN);
    att |= attacks::rook_attacks(sq, occ) & orth;

    return att & occ;
}

Bitboard Board::pinned_pieces(Color us) const {
    const int ksq = king_sq(us);
    const Color them = ~us;
    const Bitboard occ = all_occ();
    const Bitboard own = occ_[us];
    Bitboard pinned = 0;

    const Bitboard diag_enemies = piece_bb(them, BISHOP) | piece_bb(them, QUEEN);
    if (diag_enemies) {
        const Bitboard b_att = attacks::bishop_attacks(ksq, occ);
        const Bitboard b_blockers = b_att & own;
        if (b_blockers) {
            Bitboard pinners = (attacks::bishop_attacks(ksq, occ ^ b_blockers) ^ b_att) & diag_enemies;
            while (pinners) {
                int psq = pop_lsb(pinners);
                pinned |= attacks::BETWEEN_BB[ksq][psq] & b_blockers;
            }
        }
    }

    const Bitboard orth_enemies = piece_bb(them, ROOK) | piece_bb(them, QUEEN);
    if (orth_enemies) {
        const Bitboard r_att = attacks::rook_attacks(ksq, occ);
        const Bitboard r_blockers = r_att & own;
        if (r_blockers) {
            Bitboard pinners = (attacks::rook_attacks(ksq, occ ^ r_blockers) ^ r_att) & orth_enemies;
            while (pinners) {
                int psq = pop_lsb(pinners);
                pinned |= attacks::BETWEEN_BB[ksq][psq] & r_blockers;
            }
        }
    }

    return pinned;
}

Bitboard Board::pawn_attacks_bb(Color c) const {
    const Bitboard pawns = piece_bb(c, PAWN);
    if (c == WHITE) {
        return ((pawns & ~FILE_A_BB) << 7) | ((pawns & ~FILE_H_BB) << 9);
    }
    return ((pawns & ~FILE_A_BB) >> 9) | ((pawns & ~FILE_H_BB) >> 7);
}

void Board::compute_threats(Color by, Bitboard& pawn_att, Bitboard& minor_att,
                            Bitboard& rook_att, Bitboard& all_att) const {
    const Bitboard occ = all_occ();
    pawn_att = pawn_attacks_bb(by);
    minor_att = 0;
    Bitboard knights = piece_bb(by, KNIGHT);
    while (knights) minor_att |= attacks::KNIGHT_ATTACKS[pop_lsb(knights)];
    Bitboard bishops = piece_bb(by, BISHOP);
    while (bishops) minor_att |= attacks::bishop_attacks(pop_lsb(bishops), occ);
    rook_att = 0;
    Bitboard rooks = piece_bb(by, ROOK);
    while (rooks) rook_att |= attacks::rook_attacks(pop_lsb(rooks), occ);
    Bitboard queen_att = 0;
    Bitboard queens = piece_bb(by, QUEEN);
    while (queens) queen_att |= attacks::queen_attacks(pop_lsb(queens), occ);
    all_att = pawn_att | minor_att | rook_att | queen_att | attacks::KING_ATTACKS[king_sq(by)];
}

bool Board::see_ge(Move m, int threshold) const {
    constexpr int SEE_VAL[7] = { 100, 320, 330, 500, 900, 20000, 0 };

    int from = m.from();
    int to = m.to();

    PieceType next_victim = m.is_promotion() ? m.promo_piece() : type_of(mailbox_[from]);
    int balance = 0;
    if (m.is_ep()) {
        balance = SEE_VAL[PAWN];
    } else if (m.is_capture()) {
        balance = SEE_VAL[type_of(mailbox_[to])];
    }
    if (m.is_promotion()) {
        balance += SEE_VAL[m.promo_piece()] - SEE_VAL[PAWN];
    }
    balance -= threshold;
    if (balance < 0) return false;

    balance -= SEE_VAL[next_victim];
    if (balance >= 0) return true;

    Bitboard occ = all_occ() ^ sq_bb(from) ^ sq_bb(to);
    if (m.is_ep()) {
        int cap_sq = (side_ == WHITE) ? (to - 8) : (to + 8);
        occ ^= sq_bb(cap_sq);
    }

    Bitboard diag = piece_bb(WHITE, BISHOP) | piece_bb(BLACK, BISHOP) |
                    piece_bb(WHITE, QUEEN)  | piece_bb(BLACK, QUEEN);
    Bitboard orth = piece_bb(WHITE, ROOK)   | piece_bb(BLACK, ROOK) |
                    piece_bb(WHITE, QUEEN)  | piece_bb(BLACK, QUEEN);

    Bitboard attackers = attackers_to(to, occ);
    Color stm = ~side_;

    while (true) {
        Bitboard my_att = attackers & color_bb(stm);
        if (!my_att) break;

        PieceType pt = PAWN;
        Bitboard subset = 0;
        for (int p = PAWN; p <= KING; ++p) {
            subset = my_att & piece_bb(stm, static_cast<PieceType>(p));
            if (subset) {
                pt = static_cast<PieceType>(p);
                break;
            }
        }

        int sq = lsb(subset);
        occ ^= sq_bb(sq);

        if (pt == PAWN || pt == BISHOP || pt == QUEEN) {
            attackers |= attacks::bishop_attacks(to, occ) & diag;
        }
        if (pt == ROOK || pt == QUEEN) {
            attackers |= attacks::rook_attacks(to, occ) & orth;
        }
        attackers &= occ;

        stm = ~stm;
        balance = -balance - 1 - SEE_VAL[pt];
        if (balance >= 0) {
            if (pt == KING && (attackers & color_bb(stm))) {
                stm = ~stm;
            }
            break;
        }
    }

    return stm != side_;
}

bool Board::in_check(Color c) const {
    return is_square_attacked(king_sq(c), ~c);
}

bool Board::is_repetition(int ply) const {
    const int end = std::min(halfmove_clock_, history_len_ - 1);
    int seen = 0;
    for (int back = 4; back <= end; back += 2) {   // shortest real cycle is 4 plies
        const int idx = history_len_ - 1 - back;
        if (idx < MAX_HISTORY && history_[idx] == hash_) {
            if (back < ply) return true;           // repeated inside the search tree
            if (++seen >= 2) return true;          // third occurrence overall
        }
    }
    return false;
}

bool Board::is_insufficient_material() const {
    if (piece_bb(WHITE, PAWN) || piece_bb(BLACK, PAWN)) return false;
    if (piece_bb(WHITE, ROOK) || piece_bb(BLACK, ROOK)) return false;
    if (piece_bb(WHITE, QUEEN) || piece_bb(BLACK, QUEEN)) return false;

    Bitboard wb = piece_bb(WHITE, BISHOP);
    Bitboard bb = piece_bb(BLACK, BISHOP);
    int w_minors = popcount(piece_bb(WHITE, KNIGHT) | wb);
    int b_minors = popcount(piece_bb(BLACK, KNIGHT) | bb);
    if (w_minors + b_minors <= 1) return true;
    if (w_minors == 1 && b_minors == 1 && wb && bb) {
        constexpr Bitboard LIGHT_SQ = 0x55AA55AA55AA55AAULL;
        bool w_light = (wb & LIGHT_SQ) != 0ULL;
        bool b_light = (bb & LIGHT_SQ) != 0ULL;
        if (w_light == b_light) return true;
    }
    return false;
}

bool Board::has_non_pawn_material(Color c) const {
    return (piece_bb(c, KNIGHT) | piece_bb(c, BISHOP) |
            piece_bb(c, ROOK) | piece_bb(c, QUEEN)) != 0;
}

bool Board::is_pseudo_legal(Move m) const {
    if (m.is_null()) return false;
    const int from = m.from();
    const int to = m.to();
    const uint16_t flag = m.flag();

    const Piece p = mailbox_[from];
    if (p == NO_PIECE || color_of(p) != side_) return false;
    const PieceType pt = type_of(p);
    const Piece target = mailbox_[to];
    const Color them = ~side_;

    if (flag == EP_CAPTURE) {
        if (pt != PAWN || to != ep_square_ || target != NO_PIECE) return false;
        if ((attacks::PAWN_ATTACKS[side_][from] & sq_bb(to)) == 0) return false;
        int cap_sq = (side_ == WHITE) ? (to - 8) : (to + 8);
        return mailbox_[cap_sq] == make_piece(them, PAWN);
    }

    if (flag == KING_CASTLE) {
        if (pt != KING) return false;
        if (side_ == WHITE) {
            return from == E1 && to == G1 && (castling_ & WHITE_OO) &&
                   mailbox_[F1] == NO_PIECE && mailbox_[G1] == NO_PIECE &&
                   mailbox_[H1] == W_ROOK &&
                   !is_square_attacked(E1, BLACK) && !is_square_attacked(F1, BLACK) &&
                   !is_square_attacked(G1, BLACK);
        }
        return from == E8 && to == G8 && (castling_ & BLACK_OO) &&
               mailbox_[F8] == NO_PIECE && mailbox_[G8] == NO_PIECE &&
               mailbox_[H8] == B_ROOK &&
               !is_square_attacked(E8, WHITE) && !is_square_attacked(F8, WHITE) &&
               !is_square_attacked(G8, WHITE);
    }

    if (flag == QUEEN_CASTLE) {
        if (pt != KING) return false;
        if (side_ == WHITE) {
            return from == E1 && to == C1 && (castling_ & WHITE_OOO) &&
                   mailbox_[D1] == NO_PIECE && mailbox_[C1] == NO_PIECE &&
                   mailbox_[B1] == NO_PIECE && mailbox_[A1] == W_ROOK &&
                   !is_square_attacked(E1, BLACK) && !is_square_attacked(D1, BLACK) &&
                   !is_square_attacked(C1, BLACK);
        }
        return from == E8 && to == C8 && (castling_ & BLACK_OOO) &&
               mailbox_[D8] == NO_PIECE && mailbox_[C8] == NO_PIECE &&
               mailbox_[B8] == NO_PIECE && mailbox_[A8] == B_ROOK &&
               !is_square_attacked(E8, WHITE) && !is_square_attacked(D8, WHITE) &&
               !is_square_attacked(C8, WHITE);
    }

    if (m.is_capture()) {
        if (target == NO_PIECE || color_of(target) != them || type_of(target) == KING) return false;
    } else {
        if (target != NO_PIECE) return false;
    }

    if (pt == PAWN) {
        const int promo_rank = (side_ == WHITE) ? 7 : 0;
        if (m.is_promotion() != (rank_of(to) == promo_rank)) return false;
        if (flag == DOUBLE_PAWN_PUSH) {
            const int start_rank = (side_ == WHITE) ? 1 : 6;
            const int step = (side_ == WHITE) ? 8 : -8;
            return rank_of(from) == start_rank && to == from + 2 * step &&
                   mailbox_[from + step] == NO_PIECE;
        }
        if (m.is_capture()) {
            return (attacks::PAWN_ATTACKS[side_][from] & sq_bb(to)) != 0;
        }
        const int step = (side_ == WHITE) ? 8 : -8;
        return to == from + step;
    }

    if (flag == DOUBLE_PAWN_PUSH || m.is_promotion()) return false;

    const Bitboard occ = all_occ();
    Bitboard att = 0;
    switch (pt) {
        case KNIGHT: att = attacks::KNIGHT_ATTACKS[from]; break;
        case BISHOP: att = attacks::bishop_attacks(from, occ); break;
        case ROOK:   att = attacks::rook_attacks(from, occ); break;
        case QUEEN:  att = attacks::queen_attacks(from, occ); break;
        case KING:   att = attacks::KING_ATTACKS[from]; break;
        default:     return false;
    }
    return (att & sq_bb(to)) != 0;
}

} // namespace chess
