#include "book.hpp"
#include "movegen.hpp"
#include "polyglot_keys.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>

namespace chess {

namespace {

constexpr char BOOK_MAGIC[8] = {'A', 'E', 'G', 'I', 'S', 'B', 'K', '1'};

inline uint64_t read_be64(const uint8_t* p) {
    return (static_cast<uint64_t>(p[0]) << 56) |
           (static_cast<uint64_t>(p[1]) << 48) |
           (static_cast<uint64_t>(p[2]) << 40) |
           (static_cast<uint64_t>(p[3]) << 32) |
           (static_cast<uint64_t>(p[4]) << 24) |
           (static_cast<uint64_t>(p[5]) << 16) |
           (static_cast<uint64_t>(p[6]) << 8)  |
           (static_cast<uint64_t>(p[7]));
}

inline uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8)  |
           (static_cast<uint32_t>(p[3]));
}

inline uint16_t read_be16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}

inline void write_be64(uint8_t* p, uint64_t v) {
    for (int i = 7; i >= 0; --i) { p[i] = static_cast<uint8_t>(v & 0xFF); v >>= 8; }
}

inline void write_be32(uint8_t* p, uint32_t v) {
    for (int i = 3; i >= 0; --i) { p[i] = static_cast<uint8_t>(v & 0xFF); v >>= 8; }
}

inline void write_be16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>((v >> 8) & 0xFF);
    p[1] = static_cast<uint8_t>(v & 0xFF);
}

} // namespace

uint64_t OpeningBook::polyglot_hash(const Board& board) {
    uint64_t h = 0ULL;

    // 1. Piece squares (0..767): 64 * polyglot_piece + sq
    // Polyglot piece order: bP=0, wP=1, bN=2, wN=3, bB=4, wB=5, bR=6, wR=7, bQ=8, wQ=9, bK=10, wK=11
    for (int pt = PAWN; pt <= KING; ++pt) {
        Bitboard bp = board.piece_bb(BLACK, static_cast<PieceType>(pt));
        int b_off = 64 * (2 * pt);
        while (bp) {
            int sq = pop_lsb(bp);
            h ^= POLYGLOT_RANDOM[b_off + sq];
        }
        Bitboard wp = board.piece_bb(WHITE, static_cast<PieceType>(pt));
        int w_off = 64 * (2 * pt + 1);
        while (wp) {
            int sq = pop_lsb(wp);
            h ^= POLYGLOT_RANDOM[w_off + sq];
        }
    }

    // 2. Castling rights (768..771)
    uint8_t cr = board.castling();
    if (cr & WHITE_OO)  h ^= POLYGLOT_RANDOM[768];
    if (cr & WHITE_OOO) h ^= POLYGLOT_RANDOM[769];
    if (cr & BLACK_OO)  h ^= POLYGLOT_RANDOM[770];
    if (cr & BLACK_OOO) h ^= POLYGLOT_RANDOM[771];

    // 3. En passant file (772..779): only hashed if an opposing pawn stands adjacent to the pushed pawn
    int ep = board.ep_square();
    if (ep != NO_SQ) {
        int ep_file = file_of(ep);
        Color us = board.side();
        int pawn_rank = (us == WHITE) ? 4 : 3; // 0-indexed: rank 5 for White, rank 4 for Black
        Bitboard our_pawns = board.piece_bb(us, PAWN);
        bool has_ep_capturer = false;
        if (ep_file > 0 && (our_pawns & sq_bb(make_square(ep_file - 1, pawn_rank)))) has_ep_capturer = true;
        if (ep_file < 7 && (our_pawns & sq_bb(make_square(ep_file + 1, pawn_rank)))) has_ep_capturer = true;
        if (has_ep_capturer) {
            h ^= POLYGLOT_RANDOM[772 + ep_file];
        }
    }

    // 4. Side to move (780): hashed when White to move
    if (board.side() == WHITE) {
        h ^= POLYGLOT_RANDOM[780];
    }

    return h;
}

uint16_t OpeningBook::encode_polyglot_move(const Board& /*board*/, Move m) {
    int from = m.from();
    int to   = m.to();
    if (m.flag() == KING_CASTLE) {
        to = (from == E1) ? H1 : H8;
    } else if (m.flag() == QUEEN_CASTLE) {
        to = (from == E1) ? A1 : A8;
    }
    uint16_t promo = 0;
    if (m.is_promotion()) {
        switch (m.promo_piece()) {
            case KNIGHT: promo = 1; break;
            case BISHOP: promo = 2; break;
            case ROOK:   promo = 3; break;
            case QUEEN:  promo = 4; break;
            default:     promo = 0; break;
        }
    }
    return static_cast<uint16_t>((promo << 12) | ((from & 63) << 6) | (to & 63));
}

Move OpeningBook::decode_polyglot_move(const Board& board, uint16_t bits) {
    int to    = bits & 63;
    int from  = (bits >> 6) & 63;
    int promo = (bits >> 12) & 7;

    // Polyglot castling convention: king captures own rook square
    Piece p = board.piece_on(from);
    if (type_of(p) == KING) {
        if (from == E1 && to == H1) to = G1;
        else if (from == E1 && to == A1) to = C1;
        else if (from == E8 && to == H8) to = G8;
        else if (from == E8 && to == A8) to = C8;
    }

    Board copy = board;
    MoveList legal;
    generate_legal(copy, legal, false);
    for (int i = 0; i < legal.size(); ++i) {
        Move lm = legal[i];
        if (lm.from() != from || lm.to() != to) continue;
        if (promo == 0 && !lm.is_promotion()) return lm;
        if (promo != 0 && lm.is_promotion()) {
            PieceType want = QUEEN;
            if (promo == 1) want = KNIGHT;
            else if (promo == 2) want = BISHOP;
            else if (promo == 3) want = ROOK;
            else if (promo == 4) want = QUEEN;
            if (lm.promo_piece() == want) return lm;
        }
    }
    return Move{};
}

void OpeningBook::add_line_to(std::unordered_map<Key, std::vector<BookEntry>>& map,
                              const std::vector<std::string>& uci_moves, uint16_t weight,
                              std::unordered_map<uint64_t, std::vector<BookEntry>>* poly_map) {
    Board b;
    b.set_fen(Board::STARTPOS_FEN);

    auto merge_entry = [](std::vector<BookEntry>& vec, Move found, uint16_t w) {
        for (auto& e : vec) {
            if (e.move == found) {
                e.weight = static_cast<uint16_t>(std::min<int>(60000, e.weight + w));
                return;
            }
        }
        vec.push_back({found, w});
    };

    for (const auto& mv_str : uci_moves) {
        MoveList legal;
        generate_legal(b, legal, false);
        Move found{};
        for (int i = 0; i < legal.size(); ++i) {
            if (legal[i].to_uci() == mv_str) {
                found = legal[i];
                break;
            }
        }
        if (found.is_null()) break;

        merge_entry(map[b.hash()], found, weight);
        if (poly_map) {
            merge_entry((*poly_map)[polyglot_hash(b)], found, weight);
        }

        UndoState undo;
        b.make_move(found, undo);
    }
}

void OpeningBook::add_line(const std::vector<std::string>& uci_moves, uint16_t weight) {
    add_line_to(entries_, uci_moves, weight, &poly_entries_);
}

void OpeningBook::init() {
    if (initialized_) return;
    entries_.clear();
    poly_entries_.clear();

    struct LineSpec {
        uint16_t weight;
        std::vector<std::string> moves;
    };

    // High-strength, deep GM & correspondence-grade repertoire (16-24 ply)
    // covering mainlines, critical sidelines, and sharp refutations of online gambits.
    const std::vector<LineSpec> lines = {
        // ---- 1. e4 e5: Ruy Lopez (Berlin, Marshall, Anti-Marshall, Closed, Breyer, Chigorin, Zaitsev, Archangel, Open, Exchange, Schliemann) ----
        {30, {"e2e4","e7e5","g1f3","b8c6","f1b5","g8f6","e1g1","f6e4","d2d4","e4d6","b5c6","d7c6","d4e5","d6f5","d1d8","e8d8","h2h3","d8e8","b1c3","h7h6"}},
        {26, {"e2e4","e7e5","g1f3","b8c6","f1b5","g8f6","d2d3","f8c5","c2c3","e8g8","e1g1","d7d6","h2h3","a7a6","b5a4","c5a7","f1e1","h7h6","b1d2","f8e8"}},
        {24, {"e2e4","e7e5","g1f3","b8c6","f1b5","g8f6","e1g1","f6e4","f1e1","e4d6","f3e5","f8e7","b5f1","c6e5","e1e5","e8g8","d2d4","e7f6","e5e1","f8e8"}},
        {24, {"e2e4","e7e5","g1f3","b8c6","f1b5","g8f6","d2d3","f8c5","b5c6","d7c6","b1d2","c8e6","e1g1","f6d7","d2b3","c5d6","d3d4","e8g8"}},
        {26, {"e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5a4","g8f6","e1g1","f8e7","f1e1","b7b5","a4b3","e8g8","c2c3","d7d5","e4d5","f6d5","f3e5","c6e5","e1e5","c7c6"}},
        {24, {"e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5a4","g8f6","e1g1","f8e7","f1e1","b7b5","a4b3","e8g8","a2a4","c8b7","d2d3","d7d6","b1d2","d8d7"}},
        {22, {"e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5a4","g8f6","e1g1","f8e7","f1e1","b7b5","a4b3","e8g8","h2h3","c8b7","d2d3","d7d6","a2a3","d8d7"}},
        {20, {"e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5a4","g8f6","e1g1","f8e7","f1e1","b7b5","a4b3","d7d6","c2c3","e8g8","h2h3","c6a5","b3c2","c7c5","d2d4","d8c7"}},
        {20, {"e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5a4","g8f6","e1g1","f8e7","f1e1","b7b5","a4b3","d7d6","c2c3","e8g8","h2h3","c6b8","d2d4","b8d7","b1d2","c8b7"}},
        {18, {"e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5a4","g8f6","e1g1","f8e7","f1e1","b7b5","a4b3","d7d6","c2c3","e8g8","h2h3","c8b7","d2d4","f8e8","b1d2","e7f8"}},
        {18, {"e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5a4","g8f6","e1g1","b7b5","a4b3","f8c5","a2a4","a8b8","c2c3","d7d6","d2d4","c5b6","a4b5","a6b5"}},
        {16, {"e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5a4","g8f6","e1g1","f6e4","d2d4","b7b5","a4b3","d7d5","d4e5","c8e6","c2c3","f8e7","b1d2","e8g8"}},
        {14, {"e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5c6","d7c6","e1g1","f7f6","d2d4","e5d4","f3d4","c6c5","d4b3","d8d1","f1d1","c8d7"}},
        {14, {"e2e4","e7e5","g1f3","b8c6","f1b5","f7f5","b1c3","f5e4","c3e4","d7d5","f3e5","d5e4","e5c6","d8g5","d1e2","g8f6","f2f4","g5f4"}},
        {12, {"e2e4","e7e5","g1f3","b8c6","f1b5","d7d6","d2d4","c8d7","b1c3","g8f6","e1g1","f8e7","f1e1","e5d4","f3d4","e8g8"}},

        // ---- 1. e4 e5: Italian Game (Giuoco Pianissimo, Two Knights, Evans, Fried Liver/Polerio) ----
        {26, {"e2e4","e7e5","g1f3","b8c6","f1c4","f8c5","c2c3","g8f6","d2d3","d7d6","e1g1","a7a6","a2a4","e8g8","h2h3","h7h6","f1e1","c5a7","b1d2","f8e8"}},
        {24, {"e2e4","e7e5","g1f3","b8c6","f1c4","f8c5","c2c3","g8f6","d2d3","a7a6","e1g1","d7d6","f1e1","c5a7","h2h3","e8g8","b1d2","h7h6","c4b3","f8e8"}},
        {22, {"e2e4","e7e5","g1f3","b8c6","f1c4","g8f6","d2d3","f8c5","c2c3","d7d6","e1g1","a7a6","c4b3","c5a7","b1d2","e8g8","h2h3","h7h6","f1e1","f8e8"}},
        {18, {"e2e4","e7e5","g1f3","b8c6","f1c4","g8f6","d2d3","f8e7","e1g1","e8g8","f1e1","d7d6","a2a4","c8e6","b1d2","d8d7","c2c3","a8e8"}},
        {16, {"e2e4","e7e5","g1f3","b8c6","f1c4","g8f6","f3g5","d7d5","e4d5","c6a5","c4b5","c7c6","d5c6","b7c6","b5e2","h7h6","g5f3","e5e4","f3e5","f8d6"}},
        {14, {"e2e4","e7e5","g1f3","b8c6","f1c4","f8c5","b2b4","c5b4","c2c3","b4a5","d2d4","e5d4","e1g1","g8e7","c3d4","d7d5","e4d5","e7d5"}},
        {14, {"e2e4","e7e5","g1f3","b8c6","f1c4","f8c5","d2d3","g8f6","b1c3","d7d6","c1g5","h7h6","g5h4","a7a6","a2a3","c5a7"}},

        // ---- 1. e4 e5: Scotch, Petrov, Four Knights, Vienna, King's Gambit, Philidor, Stafford/Latvian Refutations ----
        {18, {"e2e4","e7e5","g1f3","b8c6","d2d4","e5d4","f3d4","g8f6","d4c6","b7c6","e4e5","d8e7","d1e2","f6d5","c2c4","c8a6","b2b3","g7g6","f2f4","f8g7"}},
        {16, {"e2e4","e7e5","g1f3","b8c6","d2d4","e5d4","f3d4","f8c5","c1e3","d8f6","c2c3","g8e7","f1c4","c6e5","c4e2","d7d5","e1g1","e8g8"}},
        {14, {"e2e4","e7e5","g1f3","b8c6","d2d4","e5d4","f1c4","g8f6","e1g1","f6e4","f1e1","d7d5","c4d5","d8d5","b1c3","d5a5","c3e4","c8e6"}},
        {22, {"e2e4","e7e5","g1f3","g8f6","f3e5","d7d6","e5f3","f6e4","d2d4","d6d5","f1d3","f8d6","e1g1","e8g8","c2c4","c7c6","f1e1","c8f5","d1b3","d8d7"}},
        {18, {"e2e4","e7e5","g1f3","g8f6","f3e5","d7d6","e5f3","f6e4","d1e2","d8e7","d2d3","e4f6","c1g5","e7e2","f1e2","f8e7","b1c3","c7c6"}},
        {16, {"e2e4","e7e5","g1f3","g8f6","d2d4","f6e4","f1d3","d7d5","f3e5","b8d7","e5d7","c8d7","e1g1","f8d6","c2c4","c7c6","b1c3","e4c3","b2c3","e8g8"}},
        {14, {"e2e4","e7e5","g1f3","g8f6","f3e5","b8c6","e5c6","d7c6","d2d3","f8c5","f1e2","h7h5","c2c3","f6g4","d3d4","d8h4","g2g3","h4f6"}},
        {14, {"e2e4","e7e5","g1f3","b8c6","b1c3","g8f6","f1b5","f8b4","e1g1","e8g8","d2d3","d7d6","c1g5","b4c3","b2c3","d8e7","f1e1","c6d8"}},
        {14, {"e2e4","e7e5","b1c3","g8f6","f2f4","d7d5","f4e5","f6e4","g1f3","f8e7","d2d4","e8g8","f1d3","f7f5","e5f6","e7f6","e1g1","b8c6"}},
        {14, {"e2e4","e7e5","b1c3","g8f6","f1c4","f6e4","d1h5","e4d6","c4b3","b8c6","c3b5","g7g6","h5f3","f7f5","f3d5","d8e7","b5c7","e8d8","c7a8","b7b6"}},
        {14, {"e2e4","e7e5","f2f4","e5f4","g1f3","d7d5","e4d5","g8f6","f1b5","c7c6","d5c6","b7c6","b5c4","f6d5","e1g1","f8d6","b1c3","e8g8"}},
        {12, {"e2e4","e7e5","g1f3","d7d6","d2d4","g8f6","b1c3","b8d7","f1c4","f8e7","e1g1","e8g8","a2a4","c7c6","h2h3","e5d4","f3d4","d7c5"}},
        {12, {"e2e4","e7e5","g1f3","f7f5","f3e5","d8f6","d2d4","d7d6","e5c4","f5e4","b1c3","f6g6","f2f3","e4f3","d1f3","g8f6","f1d3","g6g4"}},

        // ---- 1. e4 c5: Sicilian (Najdorf, Sveshnikov, Rossolimo, Moscow, Classical, Dragon, Taimanov, Kan, Accelerated Dragon, Alapin, Closed, Smith-Morra, Grand Prix, Kalashnikov) ----
        {28, {"e2e4","c7c5","g1f3","d7d6","d2d4","c5d4","f3d4","g8f6","b1c3","a7a6","c1g5","e7e6","f2f4","f8e7","d1f3","d8c7","e1c1","b8d7","g2g4","b7b5"}},
        {26, {"e2e4","c7c5","g1f3","d7d6","d2d4","c5d4","f3d4","g8f6","b1c3","a7a6","c1e3","e7e5","d4b3","c8e6","f2f3","f8e7","d1d2","e8g8","e1c1","b8d7"}},
        {24, {"e2e4","c7c5","g1f3","d7d6","d2d4","c5d4","f3d4","g8f6","b1c3","a7a6","f1e2","e7e5","d4b3","f8e7","e1g1","e8g8","c1e3","c8e6","d1d2","b8d7"}},
        {22, {"e2e4","c7c5","g1f3","d7d6","d2d4","c5d4","f3d4","g8f6","b1c3","a7a6","h2h3","e7e5","d4e2","f8e7","g2g4","e8g8","f1g2","b7b5","e1g1","c8b7"}},
        {20, {"e2e4","c7c5","g1f3","d7d6","d2d4","c5d4","f3d4","g8f6","b1c3","a7a6","a2a4","e7e5","d4f3","f8e7","f1c4","e8g8","e1g1","c8e6","d1e2","b8c6"}},
        {20, {"e2e4","c7c5","g1f3","d7d6","d2d4","c5d4","f3d4","g8f6","b1c3","a7a6","f1g5","e7e6","f2f4","h7h6","g5h4","d8b6","d1d2","b6b2","a1b1","b2a3"}},
        {24, {"e2e4","c7c5","g1f3","b8c6","d2d4","c5d4","f3d4","g8f6","b1c3","e7e5","d4b5","d7d6","c1g5","a7a6","b5a3","b7b5","c3d5","f8e7","g5f6","e7f6"}},
        {22, {"e2e4","c7c5","g1f3","b8c6","f1b5","g7g6","b5c6","d7c6","d2d3","f8g7","h2h3","g8f6","b1c3","e8g8","c1e3","b7b6","d1d2","e7e5"}},
        {22, {"e2e4","c7c5","g1f3","b8c6","f1b5","e7e6","e1g1","g8e7","f1e1","a7a6","b5f1","d7d5","e4d5","e7d5","d2d4","f8e7","c2c4","d5f6"}},
        {20, {"e2e4","c7c5","g1f3","d7d6","f1b5","c8d7","b5d7","d8d7","e1g1","g8f6","f1e1","b8c6","c2c3","e7e6","d2d4","c5d4","c3d4","d6d5"}},
        {18, {"e2e4","c7c5","g1f3","d7d6","d2d4","c5d4","f3d4","g8f6","b1c3","b8c6","c1g5","e7e6","d1d2","a7a6","e1c1","c8d7","f2f3","f8e7"}},
        {18, {"e2e4","c7c5","g1f3","d7d6","d2d4","c5d4","f3d4","g8f6","b1c3","g7g6","c1e3","f8g7","f2f3","e8g8","d1d2","b8c6","f1c4","c8d7","e1c1","a8c8"}},
        {18, {"e2e4","c7c5","g1f3","e7e6","d2d4","c5d4","f3d4","b8c6","b1c3","d8c7","c1e3","a7a6","f1e2","g8f6","e1g1","f8b4","c3a4","f8e7"}},
        {18, {"e2e4","c7c5","g1f3","e7e6","d2d4","c5d4","f3d4","b8c6","b1c3","d8c7","c1e3","a7a6","f1d3","g8f6","e1g1","c6e5","h2h3","f8c5"}},
        {16, {"e2e4","c7c5","g1f3","e7e6","d2d4","c5d4","f3d4","a7a6","f1d3","f8c5","d4b3","c5a7","e1g1","b8c6","d1e2","g8e7","c1e3","d7d6"}},
        {16, {"e2e4","c7c5","g1f3","b8c6","d2d4","c5d4","f3d4","g7g6","c2c4","f8g7","c1e3","g8f6","b1c3","e8g8","f1e2","d7d6","e1g1","c8d7"}},
        {16, {"e2e4","c7c5","g1f3","b8c6","d2d4","c5d4","f3d4","e7e5","d4b5","d7d6","c2c4","f8e7","b1c3","a7a6","b5a3","f7f5","e4f5","c8f5"}},
        {16, {"e2e4","c7c5","c2c3","g8f6","e4e5","f6d5","d2d4","c5d4","g1f3","b8c6","c3d4","d7d6","f1c4","d5b6","c4b5","d6e5","f3e5","c8d7"}},
        {14, {"e2e4","c7c5","c2c3","d7d5","e4d5","d8d5","d2d4","g8f6","g1f3","e7e6","f1d3","b8c6","e1g1","c5d4","c3d4","f8e7","b1c3","d5d6"}},
        {14, {"e2e4","c7c5","b1c3","b8c6","f1b5","c6d4","g1f3","g7g6","e1g1","f8g7","f3d4","c5d4","c3e2","a7a6","b5a4","e7e6","d2d3","g8e7"}},
        {14, {"e2e4","c7c5","b1c3","b8c6","f2f4","g7g6","g1f3","f8g7","f1b5","c6d4","e1g1","e7e6","d2d3","g8e7","f3d4","c5d4","c3e2","e8g8"}},
        {14, {"e2e4","c7c5","d2d4","c5d4","c2c3","g8f6","e4e5","f6d5","g1f3","b8c6","c3d4","d7d6","f1c4","d5b6","c4b5","d6e5","f3e5","c8d7"}},

        // ---- 1. e4 e6 / c6 / d6 / g6 / d5 / Nf6 / Nc6: French, Caro-Kann, Pirc, Modern, Scandinavian, Alekhine, Nimzowitsch ----
        {22, {"e2e4","e7e6","d2d4","d7d5","b1c3","g8f6","e4e5","f6d7","f2f4","c7c5","g1f3","b8c6","c1e3","a7a6","d1d2","b7b5","a2a3","c5d4","f3d4","c6d4"}},
        {22, {"e2e4","e7e6","d2d4","d7d5","b1c3","f8b4","e4e5","c7c5","a2a3","b4c3","b2c3","g8e7","d1g4","e8g8","f1d3","b8c6","g4h5","e7g6","g1f3","d8c7"}},
        {20, {"e2e4","e7e6","d2d4","d7d5","b1d2","g8f6","e4e5","f6d7","f1d3","c7c5","c2c3","b8c6","g1e2","c5d4","c3d4","f7f6","e5f6","d7f6","e1g1","f8d6"}},
        {18, {"e2e4","e7e6","d2d4","d7d5","b1d2","c7c5","e4d5","d8d5","g1f3","c5d4","f1c4","d5d6","e1g1","g8f6","d2b3","b8c6","b3d4","c6d4","f3d4","a7a6"}},
        {16, {"e2e4","e7e6","d2d4","d7d5","e4e5","c7c5","c2c3","b8c6","g1f3","d8b6","a2a3","c5c4","b1d2","c8d7","f1e2","f7f6","e1g1","f6e5"}},
        {14, {"e2e4","e7e6","d2d4","d7d5","e4d5","e6d5","g1f3","g8f6","f1d3","f8d6","e1g1","e8g8","c1g5","c8g4","b1d2","b8d7","c2c3","c7c6"}},
        {14, {"e2e4","e7e6","d2d4","d7d5","b1c3","d5e4","c3e4","b8d7","g1f3","g8f6","e4f6","d7f6","f1d3","c7c5","d4c5","f8c5","e1g1","e8g8"}},
        {22, {"e2e4","c7c6","d2d4","d7d5","b1c3","d5e4","c3e4","c8f5","e4g3","f5g6","h2h4","h7h6","g1f3","b8d7","h4h5","g6h7","f1d3","h7d3","d1d3","e7e6"}},
        {22, {"e2e4","c7c6","d2d4","d7d5","e4e5","c8f5","g1f3","e7e6","f1e2","c6c5","c1e3","c5d4","f3d4","g8e7","e1g1","b8c6","f2f4","c6d4","e3d4","e7c6"}},
        {20, {"e2e4","c7c6","d2d4","d7d5","e4e5","c8f5","h2h4","h7h5","c2c4","e7e6","b1c3","g8e7","g1e2","d5c4","e2g3","f5d3","f1d3","c4d3"}},
        {18, {"e2e4","c7c6","d2d4","d7d5","b1c3","d5e4","c3e4","g8f6","e4f6","e7f6","c2c3","f8d6","f1d3","e8g8","d1c2","f8e8","g1e2","h7h5"}},
        {16, {"e2e4","c7c6","d2d4","d7d5","e4d5","c6d5","f1d3","b8c6","c2c3","g8f6","c1f4","c8g4","d1b3","d8d7","b1d2","e7e6","g1f3","f8d6"}},
        {16, {"e2e4","c7c6","d2d4","d7d5","e4d5","c6d5","c2c4","g8f6","b1c3","b8c6","g1f3","c8g4","c4d5","f6d5","d1b3","g4f3","g2f3","e7e6"}},
        {16, {"e2e4","c7c6","g1f3","d7d5","b1c3","c8g4","h2h3","g4f3","d1f3","e7e6","d2d3","g8f6","g2g3","f8b4","c1d2","d5d4","c3b1","b4d2"}},
        {14, {"e2e4","c7c6","d2d4","d7d5","f2f3","e7e6","b1c3","g8f6","c1f4","f8b4","d1d3","b7b6","g1e2","c8a6","d3e3","e8g8"}},
        {14, {"e2e4","d7d6","d2d4","g8f6","b1c3","g7g6","f2f4","f8g7","g1f3","e8g8","f1d3","b8a6","e1g1","c7c5","d4d5","a6c7","a2a4","e7e6"}},
        {14, {"e2e4","g7g6","d2d4","f8g7","b1c3","d7d6","c1e3","a7a6","d1d2","b7b5","f2f3","b8d7","h2h4","h7h5","g1h3","c8b7"}},
        {14, {"e2e4","d7d5","e4d5","d8d5","b1c3","d5a5","d2d4","g8f6","g1f3","c7c6","f1c4","c8f5","c1d2","e7e6","d1e2","f8b4","e1c1","b8d7"}},
        {12, {"e2e4","d7d5","e4d5","g8f6","d2d4","f6d5","g1f3","g7g6","f1e2","f8g7","e1g1","e8g8","f1e1","b8c6","c2c3","e7e5"}},
        {12, {"e2e4","g8f6","e4e5","f6d5","d2d4","d7d6","g1f3","g7g6","f1c4","d5b6","c4b3","f8g7","e1g1","e8g8","a2a4","a7a5"}},
        {12, {"e2e4","b8c6","d2d4","d7d5","e4e5","c8f5","c2c3","e7e6","g1f3","f7f6","f1b5","d8d7","e1g1","g8e7"}},

        // ---- 1. d4 d5: QGD (Ragozin, Vienna, Exchange, Tartakower, Semi-Tarrasch, Lasker, Harrwitz), Slav, Semi-Slav, QGA, Catalan ----
        {28, {"d2d4","d7d5","c2c4","e7e6","b1c3","g8f6","c4d5","e6d5","c1g5","c7c6","e2e3","c8f5","d1f3","f5g6","g5f6","d8f6","f3f6","g7f6","h2h4","h7h5"}},
        {26, {"d2d4","d7d5","c2c4","e7e6","g1f3","g8f6","b1c3","f8b4","c4d5","e6d5","c1g5","h7h6","g5h4","c7c5","e2e3","e8g8","d4c5","b8d7","a1c1","d7c5"}},
        {24, {"d2d4","d7d5","c2c4","e7e6","g1f3","g8f6","b1c3","d5c4","e2e4","f8b4","f1c4","f6e4","e1g1","e4c3","b2c3","b4e7","f3e5","e8g8","d1g4","b8c6"}},
        {24, {"d2d4","d7d5","c2c4","e7e6","g1f3","g8f6","b1c3","f8e7","c1f4","e8g8","e2e3","c7c5","d4c5","f8c5","a2a3","b8c6","d1c2","d8a5","a1d1","f8e8"}},
        {20, {"d2d4","d7d5","c2c4","e7e6","b1c3","g8f6","c1g5","f8e7","e2e3","e8g8","g1f3","h7h6","g5h4","b7b6","c4d5","f6d5","h4e7","d8e7","c3d5","e6d5"}},
        {20, {"d2d4","d7d5","c2c4","e7e6","g1f3","g8f6","b1c3","c7c5","c4d5","f6d5","e2e4","d5c3","b2c3","c5d4","c3d4","f8b4","c1d2","b4d2","d1d2","e8g8"}},
        {18, {"d2d4","d7d5","c2c4","e7e6","b1c3","g8f6","c1g5","f8e7","e2e3","e8g8","g1f3","h7h6","g5h4","f6e4","h4e7","d8e7","a1c1","c7c6","f1d3","e4c3"}},
        {24, {"d2d4","d7d5","c2c4","c7c6","g1f3","g8f6","b1c3","d5c4","a2a4","c8f5","e2e3","e7e6","f1c4","f8b4","e1g1","e8g8","d1e2","b8d7","e3e4","f5g6"}},
        {20, {"d2d4","d7d5","c2c4","c7c6","g1f3","g8f6","b1c3","e7e6","e2e3","b8d7","f1d3","d5c4","d3c4","b7b5","c4d3","c8b7","e1g1","a7a6","e3e4","c6c5"}},
        {18, {"d2d4","d7d5","c2c4","c7c6","g1f3","g8f6","b1c3","e7e6","c1g5","d5c4","e2e4","b7b5","e4e5","h7h6","g5h4","g7g5","f3g5","h6g5","h4g5","b8d7"}},
        {18, {"d2d4","d7d5","c2c4","c7c6","g1f3","g8f6","b1c3","e7e6","c1g5","h7h6","g5h4","d5c4","e2e4","g7g5","h4g3","b7b5","f1e2","c8b7","e1g1","b8d7"}},
        {16, {"d2d4","d7d5","c2c4","c7c6","g1f3","g8f6","e2e3","c8f5","b1c3","e7e6","f3h4","f5g6","h4g6","h7g6","f1e2","b8d7","e1g1","f8d6"}},
        {16, {"d2d4","d7d5","c2c4","d5c4","g1f3","g8f6","e2e3","e7e6","f1c4","c7c5","e1g1","a7a6","d1e2","b7b5","c4b3","c8b7","f1d1","b8d7"}},
        {14, {"d2d4","d7d5","c2c4","e7e5","d4e5","d5d4","g1f3","b8c6","g2g3","c8g4","f1g2","d8d7","e1g1","e8c8","d1b3","g8e7"}},
        {26, {"d2d4","g8f6","c2c4","e7e6","g1f3","d7d5","g2g3","f8e7","f1g2","e8g8","e1g1","d5c4","d1c2","a7a6","c2c4","b7b5","c4c2","c8b7","c1d2","b8c6"}},
        {24, {"d2d4","g8f6","c2c4","e7e6","g1f3","d7d5","g2g3","d5c4","f1g2","a7a6","e1g1","b8c6","e2e3","a8b8","f3d2","e6e5","g2c6","b7c6","d4e5","f6g4"}},
        {20, {"d2d4","g8f6","c2c4","e7e6","g1f3","d7d5","g2g3","f8b4","c1d2","b4e7","f1g2","e8g8","e1g1","c7c6","d1c2","b7b6","f1d1","c8b7","d2f4","b8d7"}},
        {18, {"d2d4","g8f6","c2c4","e7e6","g1f3","d7d5","g2g3","c7c6","f1g2","d5c4","e1g1","b8d7","a2a4","f8e7","b1d2","c4c3","b2c3","e8g8"}},

        // ---- 1. d4 Nf6: Nimzo-Indian, Queen's Indian, Bogo-Indian, Grunfeld, King's Indian, Benoni, Benko, Budapest ----
        {26, {"d2d4","g8f6","c2c4","e7e6","b1c3","f8b4","e2e3","e8g8","f1d3","d7d5","g1f3","c7c5","e1g1","d5c4","d3c4","c5d4","e3d4","b7b6","c1g5","c8b7"}},
        {24, {"d2d4","g8f6","c2c4","e7e6","b1c3","f8b4","d1c2","e8g8","a2a3","b4c3","c2c3","d7d5","g1f3","d5c4","c3c4","b7b6","c1g5","c8a6","c4a4","h7h6"}},
        {20, {"d2d4","g8f6","c2c4","e7e6","b1c3","f8b4","g1f3","d7d5","c4d5","e6d5","c1g5","h7h6","g5h4","e8g8","e2e3","c8f5","d1b3","b4c3","b2c3","b8d7"}},
        {18, {"d2d4","g8f6","c2c4","e7e6","b1c3","f8b4","f2f3","d7d5","a2a3","b4c3","b2c3","c7c5","c4d5","f6d5","d4c5","d8a5","e2e4","d5e7","c1e3","e8g8"}},
        {18, {"d2d4","g8f6","c2c4","e7e6","b1c3","f8b4","e2e3","c7c5","g1e2","c5d4","e3d4","d7d5","c4c5","f6e4","c1d2","e4d2","d1d2","a7a5"}},
        {18, {"d2d4","g8f6","c2c4","e7e6","g1f3","b7b6","g2g3","c8a6","b2b3","f8b4","c1d2","b4e7","f1g2","c7c6","e1g1","d7d5","f3e5","f6d7"}},
        {16, {"d2d4","g8f6","c2c4","e7e6","g1f3","f8b4","c1d2","d8e7","g2g3","b8c6","f1g2","b4d2","b1d2","d7d6","e1g1","e8g8","e2e4","e6e5"}},
        {26, {"d2d4","g8f6","c2c4","g7g6","b1c3","d7d5","c4d5","f6d5","e2e4","d5c3","b2c3","f8g7","g1f3","c7c5","a1b1","e8g8","f1e2","c5d4","c3d4","d8a5"}},
        {22, {"d2d4","g8f6","c2c4","g7g6","b1c3","d7d5","c4d5","f6d5","e2e4","d5c3","b2c3","f8g7","f1c4","c7c5","g1e2","b8c6","c1e3","e8g8","e1g1","c8g4"}},
        {20, {"d2d4","g8f6","c2c4","g7g6","b1c3","d7d5","g1f3","f8g7","d1b3","d5c4","b3c4","e8g8","e2e4","a7a6","f1e2","b7b5","c4b3","c7c5","d4c5","c8e6"}},
        {18, {"d2d4","g8f6","c2c4","g7g6","g2g3","f8g7","f1g2","d7d5","c4d5","f6d5","g1f3","e8g8","e1g1","c7c5","e2e4","d5b6","d4d5","e7e6"}},
        {24, {"d2d4","g8f6","c2c4","g7g6","b1c3","f8g7","e2e4","d7d6","g1f3","e8g8","f1e2","e7e5","e1g1","b8c6","d4d5","c6e7","f3e1","f6d7","c1e3","f7f5"}},
        {20, {"d2d4","g8f6","c2c4","g7g6","b1c3","f8g7","e2e4","d7d6","h2h3","e8g8","c1e3","e7e5","d4d5","a7a5","g2g4","b8a6","g1e2","a6c5","e2g3","c7c6"}},
        {18, {"d2d4","g8f6","c2c4","g7g6","g1f3","f8g7","g2g3","e8g8","f1g2","d7d6","e1g1","b8c6","b1c3","a7a6","h2h3","a8b8","e2e4","b7b5"}},
        {18, {"d2d4","g8f6","c2c4","g7g6","b1c3","f8g7","e2e4","d7d6","f2f3","e8g8","c1e3","e7e5","g1e2","c7c6","d1d2","b8d7","d4d5","c6d5","c4d5","a7a6"}},
        {16, {"d2d4","g8f6","c2c4","c7c5","d4d5","e7e6","b1c3","e6d5","c4d5","d7d6","e2e4","g7g6","g1f3","f8g7","h2h3","e8g8","f1d3","b7b5"}},
        {14, {"d2d4","g8f6","c2c4","c7c5","d4d5","b7b5","c4b5","a7a6","b5a6","g7g6","b1c3","c8a6","e2e4","a6f1","e1f1","d7d6","g2g3","f8g7"}},
        {14, {"d2d4","g8f6","c2c4","e7e5","d4e5","f6g4","c1f4","b8c6","g1f3","f8b4","b1d2","d8e7","a2a3","g4e5","f3e5","c6e5","e2e3","b4d2","d1d2","d7d6"}},

        // ---- 1. d4 sidelines: London, Jobava London, Trompowsky, Torre, Dutch (Leningrad/Stonewall), Englund Refutation ----
        {18, {"d2d4","d7d5","c1f4","g8f6","e2e3","c7c5","c2c3","b8c6","b1d2","e7e6","g1f3","f8d6","f4g3","e8g8","f1d3","b7b6","e1g1","c8b7"}},
        {16, {"d2d4","g8f6","c1f4","d7d5","e2e3","c7c5","g1f3","b8c6","b1d2","c8f5","d4c5","e7e6","f3d4","f8c5","d4f5","e6f5","f1d3","g7g6"}},
        {16, {"d2d4","d7d5","b1c3","g8f6","c1f4","c7c5","e2e3","a7a6","g1f3","b8c6","d4c5","c8g4","h2h3","g4f3","d1f3","e7e5","f4g5","f8c5"}},
        {16, {"d2d4","g8f6","c1g5","f6e4","g5f4","c7c5","f2f3","d8a5","c2c3","e4f6","d4d5","d7d6","e2e4","g7g6","b1a3","f8g7","a3c4","a5d8"}},
        {14, {"d2d4","g8f6","g1f3","e7e6","c1g5","h7h6","g5h4","c7c5","e2e3","f8e7","b1d2","b7b6","c2c3","c8b7","f1d3","d7d6"}},
        {14, {"d2d4","f7f5","g2g3","g8f6","f1g2","g7g6","g1f3","f8g7","e1g1","e8g8","c2c4","d7d6","b1c3","d8e8","d4d5","a7a5"}},
        {14, {"d2d4","f7f5","g2g3","g8f6","f1g2","e7e6","g1f3","d7d5","e1g1","f8d6","c2c4","c7c6","b2b3","d8e7","c1b2","e8g8"}},
        {14, {"d2d4","e7e5","d4e5","b8c6","g1f3","d8e7","c1f4","e7b4","f4d2","b4b2","b1c3","f8b4","a1b1","b2a3","b1b3","a3a5","a2a3","b4c3","d2c3","a5c5"}},

        // ---- 1. c4 & 1. Nf3 & 1. f4: English (Reversed Sicilian, Four Knights, Symmetrical, Hedgehog, Mikenas), Reti, KIA, Bird ----
        {24, {"c2c4","e7e5","b1c3","g8f6","g1f3","b8c6","g2g3","d7d5","c4d5","f6d5","f1g2","d5b6","e1g1","f8e7","a2a3","e8g8","b2b4","c8e6","d2d3","f7f6"}},
        {22, {"c2c4","e7e5","b1c3","g8f6","g1f3","b8c6","g2g3","f8b4","f1g2","e8g8","e1g1","e5e4","f3g5","b4c3","b2c3","f8e8","f2f3","e4f3","g5f3","d7d5"}},
        {20, {"c2c4","e7e5","g2g3","g8f6","f1g2","c7c6","g1f3","e5e4","f3d4","d7d5","c4d5","d8d5","d4c2","f8c5","b1c3","d5e5","d2d4","e4d3","d1d3","e8g8"}},
        {18, {"c2c4","c7c5","g1f3","g8f6","b1c3","b8c6","g2g3","d7d5","c4d5","f6d5","f1g2","d5c7","e1g1","e7e5","d2d3","f8e7","f3d2","c8d7"}},
        {18, {"c2c4","c7c5","g1f3","g8f6","b1c3","e7e6","g2g3","b7b6","f1g2","c8b7","e1g1","f8e7","d2d4","c5d4","d1d4","d7d6","f1d1","a7a6"}},
        {18, {"c2c4","g8f6","b1c3","e7e6","e2e4","d7d5","e4e5","d5d4","e5f6","d4c3","b2c3","d8f6","d2d4","c7c5","g1f3","h7h6","f1d3","c5d4","c3d4","f8b4"}},
        {16, {"c2c4","e7e6","g1f3","d7d5","g2g3","g8f6","f1g2","f8e7","e1g1","e8g8","b2b3","c7c5","c1b2","b8c6","e2e3","b7b6"}},
        {20, {"g1f3","d7d5","g2g3","g8f6","f1g2","e7e6","e1g1","f8e7","d2d3","e8g8","b1d2","c7c5","e2e4","b8c6","f1e1","b7b5","e4e5","f6d7"}},
        {18, {"g1f3","d7d5","c2c4","d5d4","b2b4","f7f6","e2e3","e7e5","c4c5","a7a5","d1a4","c8d7","f1b5","b8c6","e3d4","e5d4"}},
        {18, {"g1f3","g8f6","c2c4","g7g6","b1c3","d7d5","c4d5","f6d5","d1a4","c8d7","a4h4","d5c3","d2c3","f8g7","c1h6","e8g8"}},
        {16, {"g1f3","d7d5","g2g3","c7c6","f1g2","c8g4","e1g1","b8d7","d2d3","e7e6","b1d2","f8d6","e2e4","g8f6","h2h3","g4h5"}},
        {14, {"f2f4","d7d5","g1f3","g8f6","e2e3","g7g6","f1e2","f8g7","e1g1","e8g8","d2d3","c7c5","d1e1","b8c6"}}
    };

    for (const auto& line : lines) {
        add_line(line.moves, line.weight);
    }
    initialized_ = true;
}

void OpeningBook::clear_external() {
    ext_records_.clear();
    ext_entries_.clear();
    ext_path_.clear();
    ext_is_polyglot_ = false;
    ext_disk_polyglot_ = false;
    ext_disk_count_ = 0;
}

bool OpeningBook::load_file(const std::string& path) {
    if (path.empty() || path == "<empty>") {
        clear_external();
        return true;
    }

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    std::streamsize file_size = in.tellg();
    in.seekg(0, std::ios::beg);

    // 1. Check AEGISBK1 binary book format
    if (file_size >= 24) {
        char magic[8]{};
        in.read(magic, 8);
        if (in && std::memcmp(magic, BOOK_MAGIC, 8) == 0) {
            std::vector<BinaryBookRecord> recs;
            uint8_t buf[16];
            while (in.read(reinterpret_cast<char*>(buf), 16)) {
                BinaryBookRecord r;
                r.key       = read_be64(buf);
                r.move_bits = read_be16(buf + 8);
                r.weight    = read_be16(buf + 10);
                r.learn     = read_be32(buf + 12);
                recs.push_back(r);
            }
            if (recs.empty()) return false;
            std::sort(recs.begin(), recs.end(), [](const BinaryBookRecord& a, const BinaryBookRecord& b) {
                return (a.key != b.key) ? (a.key < b.key) : (a.weight > b.weight);
            });
            ext_records_ = std::move(recs);
            ext_entries_.clear();
            ext_path_ = path;
            ext_is_polyglot_ = false;
            ext_disk_polyglot_ = false;
            ext_disk_count_ = 0;
            return true;
        }
        in.seekg(0, std::ios::beg);
    }

    // 2. Check standard Polyglot .bin format (headerless, 16-byte big-endian sorted records)
    if (file_size >= 16 && (file_size % 16) == 0) {
        size_t n_recs = static_cast<size_t>(file_size / 16);
        constexpr std::streamsize DISK_THRESHOLD_BYTES = 4 * 1024 * 1024; // 4 MB

        if (file_size > DISK_THRESHOLD_BYTES) {
            // Large Polyglot .bin (e.g., Cerebellum3Merge.bin): validate sampled records and
            // keep on disk for O(log N) seekg binary search (0 MB RAM, <1 ms load).
            uint8_t buf[16];
            bool looks_polyglot = true;
            uint64_t prev_key = 0;
            bool has_nonzero_weight = false;
            constexpr size_t SAMPLES = 64;
            for (size_t s = 0; s < SAMPLES; ++s) {
                size_t idx = (s * (n_recs - 1)) / (SAMPLES - 1);
                in.seekg(static_cast<std::streamoff>(idx) * 16, std::ios::beg);
                if (!in.read(reinterpret_cast<char*>(buf), 16)) {
                    looks_polyglot = false;
                    break;
                }
                uint64_t k = read_be64(buf);
                uint16_t mb = read_be16(buf + 8);
                uint16_t wt = read_be16(buf + 10);
                if (s > 0 && k < prev_key) {
                    looks_polyglot = false;
                    break;
                }
                int promo = (mb >> 12) & 7;
                if ((mb >> 15) != 0 || promo > 4) {
                    looks_polyglot = false;
                    break;
                }
                if (wt > 0) has_nonzero_weight = true;
                prev_key = k;
            }
            if (looks_polyglot && has_nonzero_weight) {
                ext_records_.clear();
                ext_entries_.clear();
                ext_path_ = path;
                ext_is_polyglot_ = true;
                ext_disk_polyglot_ = true;
                ext_disk_count_ = n_recs;
                return true;
            }
            in.clear();
            in.seekg(0, std::ios::beg);
        } else {
            std::vector<BinaryBookRecord> recs;
            recs.reserve(n_recs);
            uint8_t buf[16];
            bool looks_polyglot = true;
            uint64_t prev_key = 0;
            bool has_nonzero_weight = false;
            while (in.read(reinterpret_cast<char*>(buf), 16)) {
                BinaryBookRecord r;
                r.key       = read_be64(buf);
                r.move_bits = read_be16(buf + 8);
                r.weight    = read_be16(buf + 10);
                r.learn     = read_be32(buf + 12);
                if (!recs.empty() && r.key < prev_key) {
                    looks_polyglot = false;
                    break;
                }
                int promo = (r.move_bits >> 12) & 7;
                if ((r.move_bits >> 15) != 0 || promo > 4) {
                    looks_polyglot = false;
                    break;
                }
                if (r.weight > 0) has_nonzero_weight = true;
                prev_key = r.key;
                recs.push_back(r);
            }
            if (looks_polyglot && !recs.empty() && has_nonzero_weight) {
                ext_records_ = std::move(recs);
                ext_entries_.clear();
                ext_path_ = path;
                ext_is_polyglot_ = true;
                ext_disk_polyglot_ = false;
                ext_disk_count_ = 0;
                return true;
            }
        }
    }

    // 3. Fallback: plain-text UCI repertoire file (lines of: "e2e4 e7e5 g1f3 b8c6 | 20")
    std::ifstream tin(path);
    if (!tin) return false;
    std::unordered_map<Key, std::vector<BookEntry>> parsed;
    std::string line;
    while (std::getline(tin, line)) {
        if (line.empty() || line[0] == '#') continue;
        uint16_t weight = 10;
        size_t bar = line.find('|');
        if (bar != std::string::npos) {
            try {
                weight = static_cast<uint16_t>(std::clamp(std::stoi(line.substr(bar + 1)), 1, 60000));
            } catch (...) {
                weight = 10;
            }
            line = line.substr(0, bar);
        }
        std::istringstream iss(line);
        std::vector<std::string> moves;
        std::string tok;
        while (iss >> tok) moves.push_back(tok);
        if (!moves.empty()) {
            add_line_to(parsed, moves, weight);
        }
    }
    if (parsed.empty()) return false;
    ext_entries_ = std::move(parsed);
    ext_records_.clear();
    ext_path_ = path;
    ext_is_polyglot_ = false;
    ext_disk_polyglot_ = false;
    ext_disk_count_ = 0;
    return true;
}

bool OpeningBook::save_binary(const std::string& path) const {
    std::vector<BinaryBookRecord> recs;
    if (!ext_records_.empty() && !ext_is_polyglot_) {
        recs = ext_records_;
    } else {
        const auto& src = !ext_entries_.empty() ? ext_entries_ : entries_;
        Board dummy;
        for (const auto& kv : src) {
            for (const auto& e : kv.second) {
                BinaryBookRecord r;
                r.key       = kv.first;
                r.move_bits = encode_polyglot_move(dummy, e.move);
                r.weight    = e.weight;
                r.learn     = 0;
                recs.push_back(r);
            }
        }
    }
    std::sort(recs.begin(), recs.end(), [](const BinaryBookRecord& a, const BinaryBookRecord& b) {
        return (a.key != b.key) ? (a.key < b.key) : (a.weight > b.weight);
    });

    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(BOOK_MAGIC, 8);
    uint8_t buf[16];
    for (const auto& r : recs) {
        write_be64(buf, r.key);
        write_be16(buf + 8, r.move_bits);
        write_be16(buf + 10, r.weight);
        write_be32(buf + 12, r.learn);
        out.write(reinterpret_cast<const char*>(buf), 16);
    }
    return static_cast<bool>(out);
}

bool OpeningBook::save_polyglot(const std::string& path) const {
    std::vector<BinaryBookRecord> recs;
    if (!ext_records_.empty() && ext_is_polyglot_) {
        recs = ext_records_;
    } else {
        Board dummy;
        for (const auto& kv : poly_entries_) {
            for (const auto& e : kv.second) {
                BinaryBookRecord r;
                r.key       = kv.first;
                r.move_bits = encode_polyglot_move(dummy, e.move);
                r.weight    = e.weight;
                r.learn     = 0;
                recs.push_back(r);
            }
        }
    }
    std::sort(recs.begin(), recs.end(), [](const BinaryBookRecord& a, const BinaryBookRecord& b) {
        return (a.key != b.key) ? (a.key < b.key) : (a.weight > b.weight);
    });

    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    uint8_t buf[16];
    for (const auto& r : recs) {
        write_be64(buf, r.key);
        write_be16(buf + 8, r.move_bits);
        write_be16(buf + 10, r.weight);
        write_be32(buf + 12, r.learn);
        out.write(reinterpret_cast<const char*>(buf), 16);
    }
    return static_cast<bool>(out);
}

Move OpeningBook::select_from_candidates(const Board& board, const std::vector<BookEntry>& vec,
                                         bool best_only) const {
    if (vec.empty()) return Move{};
    Board copy = board;
    MoveList legal;
    generate_legal(copy, legal, false);

    std::vector<BookEntry> valid;
    valid.reserve(vec.size());
    uint16_t max_w = 0;
    for (const auto& e : vec) {
        if (e.weight == 0) continue;
        for (int i = 0; i < legal.size(); ++i) {
            if (legal[i] == e.move) {
                valid.push_back(e);
                if (e.weight > max_w) max_w = e.weight;
                break;
            }
        }
    }
    if (valid.empty() || max_w == 0) return Move{};

    if (best_only || valid.size() == 1) {
        auto best = std::max_element(valid.begin(), valid.end(),
                                     [](const BookEntry& a, const BookEntry& b) {
                                         return a.weight < b.weight;
                                     });
        return best->move;
    }

    // Quality-filtered temperature sampling:
    // Drop low-weight sidelines (< 25% of top move weight) and sharpen weights by w^1.5
    // so mainlines are strongly favored while preserving healthy theoretical variety.
    uint16_t min_w = static_cast<uint16_t>(std::max<int>(1, max_w / 4));
    std::vector<std::pair<Move, double>> filtered;
    filtered.reserve(valid.size());
    double total = 0.0;
    for (const auto& e : valid) {
        if (e.weight < min_w) continue;
        double sw = static_cast<double>(e.weight) * std::sqrt(static_cast<double>(e.weight));
        filtered.push_back({e.move, sw});
        total += sw;
    }
    if (filtered.empty() || total <= 0.0) return valid[0].move;

    thread_local std::mt19937_64 rng(std::random_device{}());
    std::uniform_real_distribution<double> dist(0.0, total);
    double pick = dist(rng);
    double acc = 0.0;
    for (const auto& kv : filtered) {
        acc += kv.second;
        if (pick <= acc) return kv.first;
    }
    return filtered.back().first;
}

Move OpeningBook::probe(const Board& board, bool best_only) const {
    // 1a. Probe large external Polyglot .bin book on disk via O(log N) binary search (0 MB RAM)
    if (ext_disk_polyglot_ && ext_disk_count_ > 0) {
        std::ifstream in(ext_path_, std::ios::binary);
        if (in) {
            uint64_t key = polyglot_hash(board);
            size_t lo = 0;
            size_t hi = ext_disk_count_;
            uint8_t buf[16];
            while (lo < hi) {
                size_t mid = lo + (hi - lo) / 2;
                in.seekg(static_cast<std::streamoff>(mid) * 16, std::ios::beg);
                if (!in.read(reinterpret_cast<char*>(buf), 16)) break;
                uint64_t mid_key = read_be64(buf);
                if (mid_key < key) lo = mid + 1;
                else hi = mid;
            }
            if (lo < ext_disk_count_) {
                in.clear();
                in.seekg(static_cast<std::streamoff>(lo) * 16, std::ios::beg);
                std::vector<BookEntry> cands;
                for (size_t idx = lo; idx < ext_disk_count_ && cands.size() < 256; ++idx) {
                    if (!in.read(reinterpret_cast<char*>(buf), 16)) break;
                    uint64_t rk = read_be64(buf);
                    if (rk != key) break;
                    uint16_t mb = read_be16(buf + 8);
                    uint16_t wt = read_be16(buf + 10);
                    Move m = decode_polyglot_move(board, mb);
                    if (!m.is_null() && wt > 0) {
                        cands.push_back({m, wt});
                    }
                }
                if (!cands.empty()) {
                    return select_from_candidates(board, cands, best_only);
                }
            }
        }
    }

    // 1b. Probe in-RAM external sorted binary book via O(log N) lower_bound
    if (!ext_records_.empty()) {
        uint64_t key = ext_is_polyglot_ ? polyglot_hash(board) : board.hash();
        auto it = std::lower_bound(ext_records_.begin(), ext_records_.end(), key,
                                   [](const BinaryBookRecord& r, uint64_t k) {
                                       return r.key < k;
                                   });
        if (it != ext_records_.end() && it->key == key) {
            std::vector<BookEntry> cands;
            for (; it != ext_records_.end() && it->key == key; ++it) {
                Move m = decode_polyglot_move(board, it->move_bits);
                if (!m.is_null() && it->weight > 0) {
                    cands.push_back({m, it->weight});
                }
            }
            if (!cands.empty()) {
                return select_from_candidates(board, cands, best_only);
            }
        }
    }

    // 2. Probe external text book if loaded
    Key key = board.hash();
    if (!ext_entries_.empty()) {
        auto it = ext_entries_.find(key);
        if (it != ext_entries_.end() && !it->second.empty()) {
            return select_from_candidates(board, it->second, best_only);
        }
    }

    // 3. Fallback to built-in GM book
    if (!initialized_) return Move{};
    auto it = entries_.find(key);
    if (it == entries_.end() || it->second.empty()) return Move{};
    return select_from_candidates(board, it->second, best_only);
}

} // namespace chess
