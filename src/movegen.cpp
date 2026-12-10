#include "movegen.hpp"
#include <iostream>

namespace chess {

namespace {

inline void push_promotions(MoveList& list, int from, int to, bool capture) {
    if (capture) {
        list.push(Move(from, to, PROMO_CAPTURE_Q));
        list.push(Move(from, to, PROMO_CAPTURE_R));
        list.push(Move(from, to, PROMO_CAPTURE_B));
        list.push(Move(from, to, PROMO_CAPTURE_N));
    } else {
        list.push(Move(from, to, PROMO_Q));
        list.push(Move(from, to, PROMO_R));
        list.push(Move(from, to, PROMO_B));
        list.push(Move(from, to, PROMO_N));
    }
}

} // namespace

void generate_pseudo_legal(const Board& board, MoveList& list, bool captures_only) {
    list.count = 0;

    Color us = board.side();
    Color them = ~us;
    Bitboard us_occ = board.color_bb(us);
    Bitboard them_occ = board.color_bb(them);
    Bitboard all_occ = us_occ | them_occ;
    Bitboard empty = ~all_occ;

    // 1. Pawns
    Bitboard pawns = board.piece_bb(us, PAWN);
    if (us == WHITE) {
        if (!captures_only) {
            Bitboard single_push = (pawns << 8) & empty;
            Bitboard promo_push = single_push & RANK_8_BB;
            Bitboard quiet_push = single_push & ~RANK_8_BB;
            Bitboard double_push = ((quiet_push & RANK_3_BB) << 8) & empty;

            while (quiet_push) {
                int to = pop_lsb(quiet_push);
                list.push(Move(to - 8, to, QUIET));
            }
            while (double_push) {
                int to = pop_lsb(double_push);
                list.push(Move(to - 16, to, DOUBLE_PAWN_PUSH));
            }
            while (promo_push) {
                int to = pop_lsb(promo_push);
                push_promotions(list, to - 8, to, false);
            }
        } else {
            // Include queen promotions in quiescence/captures_only
            Bitboard promo_push = ((pawns << 8) & empty) & RANK_8_BB;
            while (promo_push) {
                int to = pop_lsb(promo_push);
                list.push(Move(to - 8, to, PROMO_Q));
            }
        }

        Bitboard cap_left = ((pawns & ~FILE_A_BB) << 7) & them_occ;
        Bitboard cap_right = ((pawns & ~FILE_H_BB) << 9) & them_occ;
        while (cap_left) {
            int to = pop_lsb(cap_left);
            if (rank_of(to) == 7) push_promotions(list, to - 7, to, true);
            else list.push(Move(to - 7, to, CAPTURE));
        }
        while (cap_right) {
            int to = pop_lsb(cap_right);
            if (rank_of(to) == 7) push_promotions(list, to - 9, to, true);
            else list.push(Move(to - 9, to, CAPTURE));
        }

        if (board.ep_square() != NO_SQ) {
            int ep = board.ep_square();
            Bitboard ep_attackers = attacks::PAWN_ATTACKS[BLACK][ep] & pawns;
            while (ep_attackers) {
                int from = pop_lsb(ep_attackers);
                list.push(Move(from, ep, EP_CAPTURE));
            }
        }
    } else {
        constexpr Bitboard RANK_6_BB = RANK_1_BB << 40;
        if (!captures_only) {
            Bitboard single_push = (pawns >> 8) & empty;
            Bitboard promo_push = single_push & RANK_1_BB;
            Bitboard quiet_push = single_push & ~RANK_1_BB;
            Bitboard double_push = ((quiet_push & RANK_6_BB) >> 8) & empty;

            while (quiet_push) {
                int to = pop_lsb(quiet_push);
                list.push(Move(to + 8, to, QUIET));
            }
            while (double_push) {
                int to = pop_lsb(double_push);
                list.push(Move(to + 16, to, DOUBLE_PAWN_PUSH));
            }
            while (promo_push) {
                int to = pop_lsb(promo_push);
                push_promotions(list, to + 8, to, false);
            }
        } else {
            Bitboard promo_push = ((pawns >> 8) & empty) & RANK_1_BB;
            while (promo_push) {
                int to = pop_lsb(promo_push);
                list.push(Move(to + 8, to, PROMO_Q));
            }
        }

        Bitboard cap_left = ((pawns & ~FILE_A_BB) >> 9) & them_occ;
        Bitboard cap_right = ((pawns & ~FILE_H_BB) >> 7) & them_occ;
        while (cap_left) {
            int to = pop_lsb(cap_left);
            if (rank_of(to) == 0) push_promotions(list, to + 9, to, true);
            else list.push(Move(to + 9, to, CAPTURE));
        }
        while (cap_right) {
            int to = pop_lsb(cap_right);
            if (rank_of(to) == 0) push_promotions(list, to + 7, to, true);
            else list.push(Move(to + 7, to, CAPTURE));
        }

        if (board.ep_square() != NO_SQ) {
            int ep = board.ep_square();
            Bitboard ep_attackers = attacks::PAWN_ATTACKS[WHITE][ep] & pawns;
            while (ep_attackers) {
                int from = pop_lsb(ep_attackers);
                list.push(Move(from, ep, EP_CAPTURE));
            }
        }
    }

    Bitboard target_mask = captures_only ? them_occ : ~us_occ;

    // 2. Knights
    Bitboard knights = board.piece_bb(us, KNIGHT);
    while (knights) {
        int from = pop_lsb(knights);
        Bitboard att = attacks::KNIGHT_ATTACKS[from] & target_mask;
        while (att) {
            int to = pop_lsb(att);
            bool cap = (sq_bb(to) & them_occ) != 0;
            list.push(Move(from, to, cap ? CAPTURE : QUIET));
        }
    }

    // 3. Bishops
    Bitboard bishops = board.piece_bb(us, BISHOP);
    while (bishops) {
        int from = pop_lsb(bishops);
        Bitboard att = attacks::bishop_attacks(from, all_occ) & target_mask;
        while (att) {
            int to = pop_lsb(att);
            bool cap = (sq_bb(to) & them_occ) != 0;
            list.push(Move(from, to, cap ? CAPTURE : QUIET));
        }
    }

    // 4. Rooks
    Bitboard rooks = board.piece_bb(us, ROOK);
    while (rooks) {
        int from = pop_lsb(rooks);
        Bitboard att = attacks::rook_attacks(from, all_occ) & target_mask;
        while (att) {
            int to = pop_lsb(att);
            bool cap = (sq_bb(to) & them_occ) != 0;
            list.push(Move(from, to, cap ? CAPTURE : QUIET));
        }
    }

    // 5. Queens
    Bitboard queens = board.piece_bb(us, QUEEN);
    while (queens) {
        int from = pop_lsb(queens);
        Bitboard att = attacks::queen_attacks(from, all_occ) & target_mask;
        while (att) {
            int to = pop_lsb(att);
            bool cap = (sq_bb(to) & them_occ) != 0;
            list.push(Move(from, to, cap ? CAPTURE : QUIET));
        }
    }

    // 6. King
    int ksq = board.king_sq(us);
    Bitboard king_att = attacks::KING_ATTACKS[ksq] & target_mask;
    while (king_att) {
        int to = pop_lsb(king_att);
        bool cap = (sq_bb(to) & them_occ) != 0;
        list.push(Move(ksq, to, cap ? CAPTURE : QUIET));
    }

    // 7. Castling
    if (!captures_only) {
        uint8_t cr = board.castling();
        if (us == WHITE) {
            if ((cr & WHITE_OO) &&
                !(all_occ & (sq_bb(F1) | sq_bb(G1))) &&
                !board.is_square_attacked(E1, BLACK) &&
                !board.is_square_attacked(F1, BLACK) &&
                !board.is_square_attacked(G1, BLACK)) {
                list.push(Move(E1, G1, KING_CASTLE));
            }
            if ((cr & WHITE_OOO) &&
                !(all_occ & (sq_bb(D1) | sq_bb(C1) | sq_bb(B1))) &&
                !board.is_square_attacked(E1, BLACK) &&
                !board.is_square_attacked(D1, BLACK) &&
                !board.is_square_attacked(C1, BLACK)) {
                list.push(Move(E1, C1, QUEEN_CASTLE));
            }
        } else {
            if ((cr & BLACK_OO) &&
                !(all_occ & (sq_bb(F8) | sq_bb(G8))) &&
                !board.is_square_attacked(E8, WHITE) &&
                !board.is_square_attacked(F8, WHITE) &&
                !board.is_square_attacked(G8, WHITE)) {
                list.push(Move(E8, G8, KING_CASTLE));
            }
            if ((cr & BLACK_OOO) &&
                !(all_occ & (sq_bb(D8) | sq_bb(C8) | sq_bb(B8))) &&
                !board.is_square_attacked(E8, WHITE) &&
                !board.is_square_attacked(D8, WHITE) &&
                !board.is_square_attacked(C8, WHITE)) {
                list.push(Move(E8, C8, QUEEN_CASTLE));
            }
        }
    }
}

void generate_quiets(const Board& board, MoveList& list) {
    list.count = 0;

    Color us = board.side();
    Bitboard all_occ = board.all_occ();
    Bitboard empty = ~all_occ;

    // 1. Quiet pawn pushes + non-capture underpromotions (PROMO_Q is generated in captures_only)
    Bitboard pawns = board.piece_bb(us, PAWN);
    if (us == WHITE) {
        Bitboard single_push = (pawns << 8) & empty;
        Bitboard promo_push = single_push & RANK_8_BB;
        Bitboard quiet_push = single_push & ~RANK_8_BB;
        Bitboard double_push = ((quiet_push & RANK_3_BB) << 8) & empty;

        while (quiet_push) {
            int to = pop_lsb(quiet_push);
            list.push(Move(to - 8, to, QUIET));
        }
        while (double_push) {
            int to = pop_lsb(double_push);
            list.push(Move(to - 16, to, DOUBLE_PAWN_PUSH));
        }
        while (promo_push) {
            int to = pop_lsb(promo_push);
            list.push(Move(to - 8, to, PROMO_R));
            list.push(Move(to - 8, to, PROMO_B));
            list.push(Move(to - 8, to, PROMO_N));
        }
    } else {
        constexpr Bitboard RANK_6_BB = RANK_1_BB << 40;
        Bitboard single_push = (pawns >> 8) & empty;
        Bitboard promo_push = single_push & RANK_1_BB;
        Bitboard quiet_push = single_push & ~RANK_1_BB;
        Bitboard double_push = ((quiet_push & RANK_6_BB) >> 8) & empty;

        while (quiet_push) {
            int to = pop_lsb(quiet_push);
            list.push(Move(to + 8, to, QUIET));
        }
        while (double_push) {
            int to = pop_lsb(double_push);
            list.push(Move(to + 16, to, DOUBLE_PAWN_PUSH));
        }
        while (promo_push) {
            int to = pop_lsb(promo_push);
            list.push(Move(to + 8, to, PROMO_R));
            list.push(Move(to + 8, to, PROMO_B));
            list.push(Move(to + 8, to, PROMO_N));
        }
    }

    // 2. Knights
    Bitboard knights = board.piece_bb(us, KNIGHT);
    while (knights) {
        int from = pop_lsb(knights);
        Bitboard att = attacks::KNIGHT_ATTACKS[from] & empty;
        while (att) {
            list.push(Move(from, pop_lsb(att), QUIET));
        }
    }

    // 3. Bishops
    Bitboard bishops = board.piece_bb(us, BISHOP);
    while (bishops) {
        int from = pop_lsb(bishops);
        Bitboard att = attacks::bishop_attacks(from, all_occ) & empty;
        while (att) {
            list.push(Move(from, pop_lsb(att), QUIET));
        }
    }

    // 4. Rooks
    Bitboard rooks = board.piece_bb(us, ROOK);
    while (rooks) {
        int from = pop_lsb(rooks);
        Bitboard att = attacks::rook_attacks(from, all_occ) & empty;
        while (att) {
            list.push(Move(from, pop_lsb(att), QUIET));
        }
    }

    // 5. Queens
    Bitboard queens = board.piece_bb(us, QUEEN);
    while (queens) {
        int from = pop_lsb(queens);
        Bitboard att = attacks::queen_attacks(from, all_occ) & empty;
        while (att) {
            list.push(Move(from, pop_lsb(att), QUIET));
        }
    }

    // 6. King
    int ksq = board.king_sq(us);
    Bitboard king_att = attacks::KING_ATTACKS[ksq] & empty;
    while (king_att) {
        list.push(Move(ksq, pop_lsb(king_att), QUIET));
    }

    // 7. Castling
    uint8_t cr = board.castling();
    if (us == WHITE) {
        if ((cr & WHITE_OO) &&
            !(all_occ & (sq_bb(F1) | sq_bb(G1))) &&
            !board.is_square_attacked(E1, BLACK) &&
            !board.is_square_attacked(F1, BLACK) &&
            !board.is_square_attacked(G1, BLACK)) {
            list.push(Move(E1, G1, KING_CASTLE));
        }
        if ((cr & WHITE_OOO) &&
            !(all_occ & (sq_bb(D1) | sq_bb(C1) | sq_bb(B1))) &&
            !board.is_square_attacked(E1, BLACK) &&
            !board.is_square_attacked(D1, BLACK) &&
            !board.is_square_attacked(C1, BLACK)) {
            list.push(Move(E1, C1, QUEEN_CASTLE));
        }
    } else {
        if ((cr & BLACK_OO) &&
            !(all_occ & (sq_bb(F8) | sq_bb(G8))) &&
            !board.is_square_attacked(E8, WHITE) &&
            !board.is_square_attacked(F8, WHITE) &&
            !board.is_square_attacked(G8, WHITE)) {
            list.push(Move(E8, G8, KING_CASTLE));
        }
        if ((cr & BLACK_OOO) &&
            !(all_occ & (sq_bb(D8) | sq_bb(C8) | sq_bb(B8))) &&
            !board.is_square_attacked(E8, WHITE) &&
            !board.is_square_attacked(D8, WHITE) &&
            !board.is_square_attacked(C8, WHITE)) {
            list.push(Move(E8, C8, QUEEN_CASTLE));
        }
    }
}

void generate_evasions(const Board& board, MoveList& list) {
    list.count = 0;

    Color us = board.side();
    Color them = ~us;
    int ksq = board.king_sq(us);
    Bitboard us_occ = board.color_bb(us);
    Bitboard them_occ = board.color_bb(them);
    Bitboard all_occ = us_occ | them_occ;
    Bitboard occ_no_king = all_occ ^ sq_bb(ksq);

    // 1. Legal king evasions (filter out attacked destination squares using occupancy without our king)
    Bitboard king_moves = attacks::KING_ATTACKS[ksq] & ~us_occ;
    while (king_moves) {
        int to = pop_lsb(king_moves);
        if ((board.attackers_to(to, occ_no_king) & them_occ) == 0) {
            bool cap = (sq_bb(to) & them_occ) != 0;
            list.push(Move(ksq, to, cap ? CAPTURE : QUIET));
        }
    }

    // 2. Find checking pieces; if double check, only king evasions are possible
    Bitboard checkers = board.attackers_to(ksq, all_occ) & them_occ;
    if (!checkers || (checkers & (checkers - 1))) {
        return;
    }

    // 3. Single check: non-king pieces can either capture the checker or interpose on BETWEEN_BB
    int checker_sq = lsb(checkers);
    Bitboard block_mask = attacks::BETWEEN_BB[ksq][checker_sq];
    Bitboard target_mask = block_mask | checkers;
    Bitboard empty = ~all_occ;

    // 3a. Pawns
    Bitboard pawns = board.piece_bb(us, PAWN);
    if (us == WHITE) {
        Bitboard single_push = (pawns << 8) & empty;
        Bitboard push_evade = single_push & block_mask;
        Bitboard promo_push = push_evade & RANK_8_BB;
        Bitboard quiet_push = push_evade & ~RANK_8_BB;
        Bitboard double_push = (((single_push & RANK_3_BB) << 8) & empty) & block_mask;

        while (quiet_push) {
            int to = pop_lsb(quiet_push);
            list.push(Move(to - 8, to, QUIET));
        }
        while (double_push) {
            int to = pop_lsb(double_push);
            list.push(Move(to - 16, to, DOUBLE_PAWN_PUSH));
        }
        while (promo_push) {
            int to = pop_lsb(promo_push);
            push_promotions(list, to - 8, to, false);
        }

        Bitboard cap_left = ((pawns & ~FILE_A_BB) << 7) & checkers;
        Bitboard cap_right = ((pawns & ~FILE_H_BB) << 9) & checkers;
        while (cap_left) {
            int to = pop_lsb(cap_left);
            if (rank_of(to) == 7) push_promotions(list, to - 7, to, true);
            else list.push(Move(to - 7, to, CAPTURE));
        }
        while (cap_right) {
            int to = pop_lsb(cap_right);
            if (rank_of(to) == 7) push_promotions(list, to - 9, to, true);
            else list.push(Move(to - 9, to, CAPTURE));
        }

        if (board.ep_square() != NO_SQ) {
            int ep = board.ep_square();
            if (checker_sq == ep - 8 || (sq_bb(ep) & block_mask)) {
                Bitboard ep_attackers = attacks::PAWN_ATTACKS[BLACK][ep] & pawns;
                while (ep_attackers) {
                    int from = pop_lsb(ep_attackers);
                    list.push(Move(from, ep, EP_CAPTURE));
                }
            }
        }
    } else {
        Bitboard single_push = (pawns >> 8) & empty;
        Bitboard push_evade = single_push & block_mask;
        Bitboard promo_push = push_evade & RANK_1_BB;
        Bitboard quiet_push = push_evade & ~RANK_1_BB;
        Bitboard double_push = (((single_push & RANK_6_BB) >> 8) & empty) & block_mask;

        while (quiet_push) {
            int to = pop_lsb(quiet_push);
            list.push(Move(to + 8, to, QUIET));
        }
        while (double_push) {
            int to = pop_lsb(double_push);
            list.push(Move(to + 16, to, DOUBLE_PAWN_PUSH));
        }
        while (promo_push) {
            int to = pop_lsb(promo_push);
            push_promotions(list, to + 8, to, false);
        }

        Bitboard cap_left = ((pawns & ~FILE_A_BB) >> 9) & checkers;
        Bitboard cap_right = ((pawns & ~FILE_H_BB) >> 7) & checkers;
        while (cap_left) {
            int to = pop_lsb(cap_left);
            if (rank_of(to) == 0) push_promotions(list, to + 9, to, true);
            else list.push(Move(to + 9, to, CAPTURE));
        }
        while (cap_right) {
            int to = pop_lsb(cap_right);
            if (rank_of(to) == 0) push_promotions(list, to + 7, to, true);
            else list.push(Move(to + 7, to, CAPTURE));
        }

        if (board.ep_square() != NO_SQ) {
            int ep = board.ep_square();
            if (checker_sq == ep + 8 || (sq_bb(ep) & block_mask)) {
                Bitboard ep_attackers = attacks::PAWN_ATTACKS[WHITE][ep] & pawns;
                while (ep_attackers) {
                    int from = pop_lsb(ep_attackers);
                    list.push(Move(from, ep, EP_CAPTURE));
                }
            }
        }
    }

    // 3b. Knights
    Bitboard knights = board.piece_bb(us, KNIGHT);
    while (knights) {
        int from = pop_lsb(knights);
        Bitboard att = attacks::KNIGHT_ATTACKS[from] & target_mask;
        while (att) {
            int to = pop_lsb(att);
            bool cap = (sq_bb(to) & them_occ) != 0;
            list.push(Move(from, to, cap ? CAPTURE : QUIET));
        }
    }

    // 3c. Bishops
    Bitboard bishops = board.piece_bb(us, BISHOP);
    while (bishops) {
        int from = pop_lsb(bishops);
        Bitboard att = attacks::bishop_attacks(from, all_occ) & target_mask;
        while (att) {
            int to = pop_lsb(att);
            bool cap = (sq_bb(to) & them_occ) != 0;
            list.push(Move(from, to, cap ? CAPTURE : QUIET));
        }
    }

    // 3d. Rooks
    Bitboard rooks = board.piece_bb(us, ROOK);
    while (rooks) {
        int from = pop_lsb(rooks);
        Bitboard att = attacks::rook_attacks(from, all_occ) & target_mask;
        while (att) {
            int to = pop_lsb(att);
            bool cap = (sq_bb(to) & them_occ) != 0;
            list.push(Move(from, to, cap ? CAPTURE : QUIET));
        }
    }

    // 3e. Queens
    Bitboard queens = board.piece_bb(us, QUEEN);
    while (queens) {
        int from = pop_lsb(queens);
        Bitboard att = attacks::queen_attacks(from, all_occ) & target_mask;
        while (att) {
            int to = pop_lsb(att);
            bool cap = (sq_bb(to) & them_occ) != 0;
            list.push(Move(from, to, cap ? CAPTURE : QUIET));
        }
    }
}

void generate_legal(Board& board, MoveList& list, bool captures_only) {
    MoveList pseudo;
    generate_pseudo_legal(board, pseudo, captures_only);
    list.count = 0;

    Color us = board.side();
    for (int i = 0; i < pseudo.size(); ++i) {
        UndoState undo;
        board.make_move(pseudo[i], undo);
        if (!board.in_check(us)) {
            list.push(pseudo[i]);
        }
        board.unmake_move(pseudo[i], undo);
    }
}

uint64_t perft(Board& board, int depth) {
    if (depth == 0) return 1ULL;

    MoveList list;
    generate_pseudo_legal(board, list, false);

    uint64_t nodes = 0;
    Color us = board.side();
    for (int i = 0; i < list.size(); ++i) {
        UndoState undo;
        board.make_move(list[i], undo);
        if (!board.in_check(us)) {
            nodes += (depth == 1) ? 1ULL : perft(board, depth - 1);
        }
        board.unmake_move(list[i], undo);
    }
    return nodes;
}

uint64_t perft_divide(Board& board, int depth) {
    MoveList list;
    generate_legal(board, list, false);
    uint64_t total = 0;
    for (int i = 0; i < list.size(); ++i) {
        UndoState undo;
        board.make_move(list[i], undo);
        uint64_t n = (depth <= 1) ? 1ULL : perft(board, depth - 1);
        board.unmake_move(list[i], undo);
        std::cout << list[i].to_uci() << ": " << n << "\n";
        total += n;
    }
    std::cout << "\nNodes searched: " << total << "\n";
    return total;
}

} // namespace chess
