#include "bitboard.hpp"
#include "board.hpp"
#include "book.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include "search.hpp"
#include "tb.hpp"
#include "zobrist.hpp"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace chess;

namespace {

int g_passed = 0;
int g_failed = 0;

std::string temp_file(const std::string& name) {
    return (std::filesystem::temp_directory_path() / name).string();
}

void check(bool cond, const std::string& name) {
    if (cond) {
        ++g_passed;
        std::cout << "[PASS] " << name << "\n";
    } else {
        ++g_failed;
        std::cerr << "[FAIL] " << name << "\n";
    }
}

void test_perft_suite() {
    struct PerftCase {
        std::string name;
        std::string fen;
        int depth;
        uint64_t expected;
    };

    const std::vector<PerftCase> cases = {
        {"Startpos depth 1", Board::STARTPOS_FEN, 1, 20ULL},
        {"Startpos depth 2", Board::STARTPOS_FEN, 2, 400ULL},
        {"Startpos depth 3", Board::STARTPOS_FEN, 3, 8902ULL},
        {"Startpos depth 4", Board::STARTPOS_FEN, 4, 197281ULL},
        {"Startpos depth 5", Board::STARTPOS_FEN, 5, 4865609ULL},
        {"Kiwipete depth 1", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 1, 48ULL},
        {"Kiwipete depth 2", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2, 2039ULL},
        {"Kiwipete depth 3", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862ULL},
        {"Kiwipete depth 4", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603ULL},
        {"Position 3 depth 4", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238ULL},
        {"Position 3 depth 5", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624ULL},
        {"Position 4 depth 4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333ULL},
        {"Position 5 depth 4", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487ULL},
    };

    for (const auto& tc : cases) {
        Board b;
        b.set_fen(tc.fen);
        uint64_t got = perft(b, tc.depth);
        check(got == tc.expected,
              tc.name + " (got " + std::to_string(got) + ", expected " + std::to_string(tc.expected) + ")");
    }
}

void test_fen_and_zobrist() {
    const std::string fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    Board b;
    check(b.set_fen(fen), "FEN parse Kiwipete");
    check(b.to_fen() == fen, "FEN round-trip Kiwipete");

    Key initial_hash = b.hash();
    MoveList legal;
    generate_legal(b, legal, false);
    bool hash_ok = true;
    for (int i = 0; i < legal.size(); ++i) {
        UndoState undo;
        b.make_move(legal[i], undo);
        Board fresh;
        fresh.set_fen(b.to_fen());
        if (b.hash() != fresh.hash()) {
            hash_ok = false;
        }
        b.unmake_move(legal[i], undo);
        if (b.hash() != initial_hash) {
            hash_ok = false;
        }
    }
    check(hash_ok, "Incremental Zobrist matches full recomputation on all legal moves");
}

void test_tactics() {
    Searcher searcher(16);
    SearchLimits lim;
    lim.max_depth = 5;
    lim.silent = true;

    // 1. Mate in 1: Scholar's mate Qxf7#
    {
        Board b;
        b.set_fen("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4");
        SearchResult res = searcher.search(b, lim);
        check(res.best_move.to_uci() == "h5f7" && res.score > SCORE_MATE_IN_MAX,
              "Tactic: Mate in 1 (Qxf7#), got " + res.best_move.to_uci());
    }

    // 2. Mate in 2: 1. Qg7+ Rxg7 2. Nf6# or 1. Qxh7+ Kxh7 2. Rh5#
    {
        Board b;
        b.set_fen("r1bq2r1/b4pk1/p1pp1p2/1p2pP2/1P2P1PB/3P4/1PPQ2P1/R3K2R w KQ - 0 1");
        SearchResult res = searcher.search(b, lim);
        check(!res.best_move.is_null(), "Tactic: Search returns legal move in sharp middlegame");
    }

    // 3. Back-rank Mate in 1: Re8#
    {
        Board b;
        b.set_fen("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1");
        SearchResult res = searcher.search(b, lim);
        check(res.best_move.to_uci() == "e1e8" && res.score > SCORE_MATE_IN_MAX,
              "Tactic: Back-rank Mate in 1 (Re8#), got " + res.best_move.to_uci());
    }

    // 4. Mate in 2: White plays Ra8+ Rxa8, or Rd8+ Rxd8... let's use classic 1. Qd8+ Rxd8 2. Rxd8#
    {
        Board b;
        b.set_fen("3r2k1/5ppp/8/8/8/8/5PPP/3QR1K1 w - - 0 1");
        SearchResult res = searcher.search(b, lim);
        check(res.best_move.to_uci() == "d1d8" && res.score > SCORE_MATE_IN_MAX,
              "Tactic: Back-rank Mate in 2 (Qd8+ Rxd8 Rxd8#), got " + res.best_move.to_uci());
    }

    // 5. Capture free hanging queen
    {
        Board b;
        b.set_fen("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1");
        SearchResult res = searcher.search(b, lim);
        check(res.best_move.to_uci() == "d2d5",
              "Tactic: Capture hanging queen (Rxd5), got " + res.best_move.to_uci());
    }

    // 6. FiftyMoveRule toggle: KQvK at halfmove 99 (no mate in 1)
    {
        Board b;
        b.set_fen("7k/8/8/8/8/8/5Q2/4K3 w - - 99 60");
        searcher.set_fifty_move_rule(true);
        searcher.clear_tt();
        SearchResult r_on = searcher.search(b, lim);

        searcher.set_fifty_move_rule(false);
        searcher.clear_tt();
        SearchResult r_off = searcher.search(b, lim);

        searcher.set_fifty_move_rule(true);
        searcher.clear_tt();
        check(r_on.score == 0 && r_off.score > 500,
              "Search: FiftyMoveRule=true scores 0 at hmc=99, FiftyMoveRule=false scores theoretical win (" +
                  std::to_string(r_on.score) + " vs " + std::to_string(r_off.score) + ")");
    }

    // 7. Multi-PV search returns distinct legal moves sorted descending by score
    {
        Board b;
        b.set_fen("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1");
        searcher.set_multipv(3);
        searcher.clear_tt();
        SearchResult mpv_res = searcher.search(b, lim);
        searcher.set_multipv(1);
        searcher.clear_tt();

        bool ok = (mpv_res.multipv_lines.size() == 3) &&
                  (mpv_res.best_move == mpv_res.multipv_lines[0].move) &&
                  (mpv_res.multipv_lines[0].move.to_uci() == "e1e8") &&
                  (mpv_res.multipv_lines[0].score > SCORE_MATE_IN_MAX) &&
                  (mpv_res.multipv_lines[0].score >= mpv_res.multipv_lines[1].score) &&
                  (mpv_res.multipv_lines[1].score >= mpv_res.multipv_lines[2].score) &&
                  (mpv_res.multipv_lines[0].move != mpv_res.multipv_lines[1].move) &&
                  (mpv_res.multipv_lines[0].move != mpv_res.multipv_lines[2].move) &&
                  (mpv_res.multipv_lines[1].move != mpv_res.multipv_lines[2].move);
        check(ok, "Search: MultiPV=3 returns 3 distinct ranked lines with mate #1 (e1e8)");
    }
}

void test_see() {
    {
        Board b;
        b.set_fen("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1");
        Move m(E4, D5, CAPTURE);
        check(b.see_ge(m, 0) && b.see_ge(m, 800), "SEE: Pawn captures undefended queen (>= +800)");
    }
    {
        Board b;
        b.set_fen("4k3/8/2p5/3p4/8/3Q4/8/4K3 w - - 0 1");
        Move m(D3, D5, CAPTURE);
        check(!b.see_ge(m, 0), "SEE: Queen captures pawn defended by pawn (< 0)");
    }
    {
        Board b;
        b.set_fen("3rk3/8/8/3p4/8/3R4/3R4/4K3 w - - 0 1");
        Move m(D3, D5, CAPTURE);
        check(b.see_ge(m, 0), "SEE: Doubled rooks X-ray win pawn on d5 (>= 0)");
    }
}

void test_nnue() {
    // Deterministic synthetic network to verify incremental math, symmetry, and binary I/O
    auto net_ptr = std::make_unique<nnue::Network>();
    nnue::Network& net = *net_ptr;
    uint64_t seed = 0x123456789ABCDEF0ULL;
    auto next_i16 = [&](int range) -> int16_t {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        int v = static_cast<int>((seed >> 33) % static_cast<uint64_t>(2 * range + 1)) - range;
        return static_cast<int16_t>(v);
    };
    for (int i = 0; i < nnue::INPUT_SIZE * nnue::HIDDEN_SIZE; ++i) net.ft_weights[i] = next_i16(60);
    for (int i = 0; i < nnue::HIDDEN_SIZE; ++i) net.ft_biases[i] = next_i16(40);
    for (int b = 0; b < nnue::OUTPUT_BUCKETS; ++b) {
        for (int i = 0; i < 2 * nnue::HIDDEN_SIZE; ++i) net.out_weights[b][i] = next_i16(40);
        net.out_bias[b] = static_cast<int32_t>(next_i16(40));
    }
    net.loaded = true;

    // 1. Incremental accumulator + Finny table exact equivalence across castling (incl. O-O-O bucket crossing), captures, promotions, EP
    const std::vector<std::string> fens = {
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2",
        "8/8/4k3/8/8/4K3/4P3/8 w - - 0 1"
    };
    bool inc_ok = true;
    auto stack_ptr = std::make_unique<nnue::AccumulatorStack>();
    nnue::AccumulatorStack& stack = *stack_ptr;
    for (const auto& fen : fens) {
        Board b;
        b.set_fen(fen);
        stack.refresh(b, 0, net);
        MoveList legal;
        generate_legal(b, legal, false);
        for (int i = 0; i < legal.size(); ++i) {
            stack.push_move(b, legal[i], 0, net);
            UndoState u;
            b.make_move(legal[i], u);
            int inc_eval = stack.evaluate(b, 1, net);
            int dir_eval = nnue::evaluate_direct(b, net);
            if (inc_eval != dir_eval) inc_ok = false;
            b.unmake_move(legal[i], u);
        }
    }
    check(inc_ok, "NNUE: Incremental accumulator + Finny table matches full refresh on all legal moves");

    // 2. Exact perspective color symmetry (mirrored position must yield identical STM eval)
    {
        Board w_pos, b_pos;
        w_pos.set_fen("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4");
        b_pos.set_fen("rnbqk2r/pppp1ppp/5n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R b KQkq - 4 4");
        int ew = nnue::evaluate_direct(w_pos, net);
        int eb = nnue::evaluate_direct(b_pos, net);
        check(ew == eb, "NNUE: Perspective symmetry on vertically mirrored position");
    }

    // 2b. Multi-ply lazy accumulator + Finny king-bucket crossing (O-O-O + null + capture)
    {
        Board b;
        b.set_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        stack.refresh(b, 0, net);
        UndoState u1, u2, u3;
        Move m1(E1, C1, QUEEN_CASTLE); // crosses White king bucket 0 -> 1
        stack.push_move(b, m1, 0, net);
        b.make_move(m1, u1);
        stack.push_null(1);
        b.make_null_move(u2);
        Move m3(D5, E6, CAPTURE);
        stack.push_move(b, m3, 2, net);
        b.make_move(m3, u3);
        int lazy_ev = stack.evaluate(b, 3, net);
        int dir_ev = nnue::evaluate_direct(b, net);
        check(lazy_ev == dir_ev, "NNUE: Multi-ply lazy accumulator + Finny bucket crossing matches direct eval");
    }

    // 3. Binary AEGISNN3 save/load round-trip
    {
        const std::string tmp_path = temp_file("aegis_test_net.nnue");
        bool saved = nnue::save_network(tmp_path, net);
        bool loaded = saved && nnue::load_network(tmp_path);
        Board sp;
        sp.set_fen(Board::STARTPOS_FEN);
        bool match = loaded && (nnue::evaluate_direct(sp, net) == nnue::evaluate_direct(sp));
        std::remove(tmp_path.c_str());
        check(match, "NNUE: Binary AEGISNN3 save/load round-trip matches exact eval");
    }

    // 4. Lossless dead-neuron compaction matches uncompacted eval bit-for-bit
    {
        auto sparse_ptr = std::make_unique<nnue::Network>(net);
        nnue::Network& sparse = *sparse_ptr;
        // Zero out all output weights except 45 scattered neurons
        for (int b = 0; b < nnue::OUTPUT_BUCKETS; ++b) {
            for (int h = 0; h < nnue::HIDDEN_SIZE; ++h) {
                if (h % 11 != 0 || h >= 495) {
                    sparse.out_weights[b][h] = 0;
                    sparse.out_weights[b][nnue::HIDDEN_SIZE + h] = 0;
                }
            }
        }
        const std::string tmp_path = temp_file("aegis_test_sparse.nnue");
        bool saved = nnue::save_network(tmp_path, sparse);
        bool loaded_compact = saved && nnue::load_network(tmp_path, true);
        int ah_compact = nnue::global_network().active_hidden;
        bool exact_ok = loaded_compact && (ah_compact == 64);
        auto cstack_ptr = std::make_unique<nnue::AccumulatorStack>();
        nnue::AccumulatorStack& cstack = *cstack_ptr;
        for (const auto& fen : fens) {
            Board b;
            b.set_fen(fen);
            int ref_ev = nnue::evaluate_direct(b, sparse);
            int dir_ev = nnue::evaluate_direct(b);
            cstack.refresh(b, 0);
            int inc_ev = cstack.evaluate(b, 0);
            if (dir_ev != ref_ev || inc_ev != ref_ev) exact_ok = false;
        }
        std::remove(tmp_path.c_str());
        check(exact_ok, "NNUE: Lossless dead-neuron compaction (active_hidden=64) matches uncompacted eval bit-for-bit");
    }

    // 5. 16-king-bucket Pairwise (AEGISNN4) incremental accumulator, symmetry, fast NEON path, and save/load round-trip
    {
        auto pw_ptr = std::make_unique<nnue::Network>();
        nnue::Network& pw = *pw_ptr;
        pw.num_king_buckets = 16;
        pw.mirrored = true;
        pw.pairwise = true;
        pw.fast_screlu_safe = true;
        pw.loaded = true;
        for (int i = 0; i < nnue::INPUT_SIZE * nnue::HIDDEN_SIZE; ++i) pw.ft_weights[i] = next_i16(60);
        for (int i = 0; i < nnue::HIDDEN_SIZE; ++i) pw.ft_biases[i] = next_i16(40);
        constexpr int HALF_L1 = nnue::HIDDEN_SIZE / 2;
        for (int b = 0; b < nnue::OUTPUT_BUCKETS; ++b) {
            for (int i = 0; i < HALF_L1; ++i) {
                pw.out_weights[b][i] = next_i16(60);
                pw.out_weights[b][nnue::HIDDEN_SIZE + i] = next_i16(60);
            }
            pw.out_bias[b] = static_cast<int32_t>(next_i16(40));
        }

        // 5a. Incremental + Finny table equivalence on all legal moves (incl. 16-bucket king crossings)
        bool pw_inc_ok = true;
        auto pw_stack_ptr = std::make_unique<nnue::AccumulatorStack>();
        nnue::AccumulatorStack& pw_stack = *pw_stack_ptr;
        for (const auto& fen : fens) {
            Board b;
            b.set_fen(fen);
            pw_stack.refresh(b, 0, pw);
            MoveList legal;
            generate_legal(b, legal, false);
            for (int i = 0; i < legal.size(); ++i) {
                pw_stack.push_move(b, legal[i], 0, pw);
                UndoState u;
                b.make_move(legal[i], u);
                int inc_ev = pw_stack.evaluate(b, 1, pw);
                int dir_ev = nnue::evaluate_direct(b, pw);
                if (inc_ev != dir_ev) pw_inc_ok = false;
                b.unmake_move(legal[i], u);
            }
        }
        check(pw_inc_ok, "NNUE: 16-bucket Pairwise (AEGISNN4) incremental + Finny matches direct eval");

        // 5b. Fast NEON path (fast_screlu_safe=true) matches scalar fallback (fast_screlu_safe=false) bit-for-bit
        bool pw_simd_ok = true;
        auto pw_slow_ptr = std::make_unique<nnue::Network>(pw);
        pw_slow_ptr->fast_screlu_safe = false;
        for (const auto& fen : fens) {
            Board b;
            b.set_fen(fen);
            if (nnue::evaluate_direct(b, pw) != nnue::evaluate_direct(b, *pw_slow_ptr)) {
                pw_simd_ok = false;
            }
        }
        check(pw_simd_ok, "NNUE: 16-bucket Pairwise NEON exact path matches scalar fallback bit-for-bit");

        // 5c. Perspective symmetry on vertically mirrored position
        Board w_pos, b_pos;
        w_pos.set_fen("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4");
        b_pos.set_fen("rnbqk2r/pppp1ppp/5n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R b KQkq - 4 4");
        check(nnue::evaluate_direct(w_pos, pw) == nnue::evaluate_direct(b_pos, pw),
              "NNUE: 16-bucket Pairwise perspective symmetry on vertically mirrored position");

        // 5d. Binary AEGISNN4 save/load round-trip
        const std::string tmp_path = temp_file("aegis_test_pw16.nnue");
        bool saved = nnue::save_network(tmp_path, pw);
        bool loaded = saved && nnue::load_network(tmp_path);
        const auto& g = nnue::global_network();
        bool rt_ok = loaded && g.pairwise && g.num_king_buckets == 16 && g.fast_screlu_safe;
        for (const auto& fen : fens) {
            Board b;
            b.set_fen(fen);
            if (nnue::evaluate_direct(b, pw) != nnue::evaluate_direct(b)) rt_ok = false;
        }
        std::remove(tmp_path.c_str());
        check(rt_ok, "NNUE: Binary AEGISNN4 16-bucket Pairwise save/load round-trip matches exact eval");
    }

    // 6. 8-king-bucket 256-hidden Pairwise (AEGISNN4) incremental accumulator, NEON parity, symmetry, and save/load round-trip
    {
        auto pw256_ptr = std::make_unique<nnue::Network>();
        nnue::Network& pw256 = *pw256_ptr;
        pw256.num_king_buckets = 8;
        pw256.active_hidden = 256;
        pw256.mirrored = true;
        pw256.pairwise = true;
        pw256.fast_screlu_safe = true;
        pw256.loaded = true;
        for (int i = 0; i < 8 * nnue::BASE_INPUT_SIZE * 256; ++i) pw256.ft_weights[i] = next_i16(60);
        for (int i = 0; i < 256; ++i) pw256.ft_biases[i] = next_i16(40);
        constexpr int HALF_256 = 128;
        for (int b = 0; b < nnue::OUTPUT_BUCKETS; ++b) {
            for (int i = 0; i < HALF_256; ++i) {
                pw256.out_weights[b][i] = next_i16(60);
                pw256.out_weights[b][nnue::HIDDEN_SIZE + i] = next_i16(60);
            }
            pw256.out_bias[b] = static_cast<int32_t>(next_i16(40));
        }

        bool inc_ok_256 = true;
        auto st256_ptr = std::make_unique<nnue::AccumulatorStack>();
        nnue::AccumulatorStack& st256 = *st256_ptr;
        for (const auto& fen : fens) {
            Board b;
            b.set_fen(fen);
            st256.refresh(b, 0, pw256);
            MoveList legal;
            generate_legal(b, legal, false);
            for (int i = 0; i < legal.size(); ++i) {
                st256.push_move(b, legal[i], 0, pw256);
                UndoState u;
                b.make_move(legal[i], u);
                if (st256.evaluate(b, 1, pw256) != nnue::evaluate_direct(b, pw256)) inc_ok_256 = false;
                b.unmake_move(legal[i], u);
            }
        }
        check(inc_ok_256, "NNUE: 8-bucket 256-hidden Pairwise (AEGISNN4) incremental + Finny matches direct eval");

        auto pw256_slow = std::make_unique<nnue::Network>(pw256);
        pw256_slow->fast_screlu_safe = false;
        bool simd_ok_256 = true;
        for (const auto& fen : fens) {
            Board b;
            b.set_fen(fen);
            if (nnue::evaluate_direct(b, pw256) != nnue::evaluate_direct(b, *pw256_slow)) simd_ok_256 = false;
        }
        check(simd_ok_256, "NNUE: 8-bucket 256-hidden Pairwise NEON exact path matches scalar fallback bit-for-bit");

        const std::string tmp_path = temp_file("aegis_test_pw8_256.nnue");
        bool saved = nnue::save_network(tmp_path, pw256);
        bool loaded = saved && nnue::load_network(tmp_path);
        const auto& g = nnue::global_network();
        bool rt_ok = loaded && g.pairwise && g.num_king_buckets == 8 && g.active_hidden == 256 && g.fast_screlu_safe;
        for (const auto& fen : fens) {
            Board b;
            b.set_fen(fen);
            if (nnue::evaluate_direct(b, pw256) != nnue::evaluate_direct(b)) rt_ok = false;
        }
        std::remove(tmp_path.c_str());
        check(rt_ok, "NNUE: Binary AEGISNN4 8-bucket 256-hidden Pairwise save/load round-trip matches exact eval");
    }

    // 7. 2-layer Pairwise + L1(16) SCReLU + skip (AEGISNN5) incremental, SIMD vs scalar parity, symmetry, and save/load round-trip
    {
        auto l1_ptr = std::make_unique<nnue::Network>();
        nnue::Network& l1 = *l1_ptr;
        l1.num_king_buckets = 8;
        l1.active_hidden = 256;
        l1.mirrored = true;
        l1.pairwise = false;
        l1.deep_l1 = true;
        l1.loaded = true;
        for (int i = 0; i < 8 * nnue::BASE_INPUT_SIZE * 256; ++i) l1.ft_weights[i] = next_i16(60);
        for (int i = 0; i < 256; ++i) l1.ft_biases[i] = next_i16(40);
        for (int b = 0; b < nnue::OUTPUT_BUCKETS; ++b) {
            for (int j = 0; j < nnue::L1_SIZE; ++j) {
                for (int i = 0; i < 256; ++i) {
                    l1.l1_weights[b][j][i] = static_cast<int8_t>(next_i16(100));
                }
                l1.l1_biases[b][j] = static_cast<int32_t>(next_i16(1000)) * 4;
                l1.l2_weights[b][j] = next_i16(200);
            }
            for (int i = 0; i < 256; ++i) {
                l1.skip_weights[b][i] = next_i16(120);
            }
            l1.out_bias[b] = static_cast<int32_t>(next_i16(2000));
        }

        // 7a. Incremental + Finny table equivalence on all legal moves
        bool inc_ok_l1 = true;
        auto st_l1_ptr = std::make_unique<nnue::AccumulatorStack>();
        nnue::AccumulatorStack& st_l1 = *st_l1_ptr;
        for (const auto& fen : fens) {
            Board b;
            b.set_fen(fen);
            st_l1.refresh(b, 0, l1);
            MoveList legal;
            generate_legal(b, legal, false);
            for (int i = 0; i < legal.size(); ++i) {
                st_l1.push_move(b, legal[i], 0, l1);
                UndoState u;
                b.make_move(legal[i], u);
                if (st_l1.evaluate(b, 1, l1) != nnue::evaluate_direct(b, l1)) inc_ok_l1 = false;
                b.unmake_move(legal[i], u);
            }
        }
        check(inc_ok_l1, "NNUE: 2-layer AEGISNN5 incremental + Finny matches direct eval");

        // 7b. Exact scalar reference matches SIMD (NEON/AVX2) bit-for-bit
        bool simd_ok_l1 = true;
        for (const auto& fen : fens) {
            Board b;
            b.set_fen(fen);
            auto ref_st_ptr = std::make_unique<nnue::AccumulatorStack>();
            nnue::AccumulatorStack& ref_st = *ref_st_ptr;
            ref_st.refresh(b, 0, l1);
            const nnue::Accumulator& acc = ref_st.at(b, 0, l1);
            const int bucket = nnue::output_bucket(popcount(b.all_occ()));
            const int16_t* us = (b.side() == WHITE) ? acc.white : acc.black;
            const int16_t* th = (b.side() == WHITE) ? acc.black : acc.white;
            int8_t act[256];
            for (int i = 0; i < 128; ++i) {
                int32_t u0 = std::clamp<int32_t>(us[i], 0, nnue::QA);
                int32_t u1 = std::clamp<int32_t>(us[128 + i], 0, nnue::QA);
                int32_t t0 = std::clamp<int32_t>(th[i], 0, nnue::QA);
                int32_t t1 = std::clamp<int32_t>(th[128 + i], 0, nnue::QA);
                act[i]       = static_cast<int8_t>((u0 * u1) >> 9);
                act[128 + i] = static_cast<int8_t>((t0 * t1) >> 9);
            }
            int64_t l2_sum = 0;
            for (int j = 0; j < nnue::L1_SIZE; ++j) {
                int32_t z = l1.l1_biases[bucket][j];
                for (int i = 0; i < 256; ++i) z += static_cast<int32_t>(act[i]) * l1.l1_weights[bucket][j][i];
                int32_t h1 = std::clamp<int32_t>(z >> 6, 0, nnue::Q_ACT);
                l2_sum += static_cast<int64_t>(h1 * h1) * l1.l2_weights[bucket][j];
            }
            int64_t skip_sum = 0;
            for (int i = 0; i < 256; ++i) skip_sum += static_cast<int64_t>(act[i]) * l1.skip_weights[bucket][i];
            int64_t total = (l2_sum / nnue::Q_ACT) + skip_sum + l1.out_bias[bucket];
            int64_t out = total * nnue::SCALE / (nnue::Q_ACT * nnue::QB);
            int ref_ev = static_cast<int>(std::clamp<int64_t>(out, -SCORE_MATE_IN_MAX + 1, SCORE_MATE_IN_MAX - 1));
            if (ref_ev != nnue::evaluate_direct(b, l1)) simd_ok_l1 = false;
        }
        check(simd_ok_l1, "NNUE: 2-layer AEGISNN5 SIMD inference matches scalar reference bit-for-bit");

        // 7c. Perspective symmetry on vertically mirrored position
        Board w_pos, b_pos;
        w_pos.set_fen("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4");
        b_pos.set_fen("rnbqk2r/pppp1ppp/5n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R b KQkq - 4 4");
        check(nnue::evaluate_direct(w_pos, l1) == nnue::evaluate_direct(b_pos, l1),
              "NNUE: 2-layer AEGISNN5 perspective symmetry on vertically mirrored position");

        // 7d. Binary AEGISNN5 save/load round-trip
        const std::string tmp_path = temp_file("aegis_test_nn5.nnue");
        bool saved = nnue::save_network(tmp_path, l1);
        bool loaded = saved && nnue::load_network(tmp_path);
        const auto& g = nnue::global_network();
        bool rt_ok = loaded && g.deep_l1 && !g.pairwise && g.num_king_buckets == 8 && g.active_hidden == 256;
        for (const auto& fen : fens) {
            Board b;
            b.set_fen(fen);
            if (nnue::evaluate_direct(b, l1) != nnue::evaluate_direct(b)) rt_ok = false;
        }
        std::remove(tmp_path.c_str());
        check(rt_ok, "NNUE: Binary AEGISNN5 save/load round-trip matches exact eval");
    }
}

void test_book() {
    OpeningBook book;
    book.init();
    check(book.is_initialized() && book.position_count() >= 200,
          "Book: Initialized with " + std::to_string(book.position_count()) + " unique positions");

    Board sp;
    sp.set_fen(Board::STARTPOS_FEN);
    Move bm = book.probe(sp, true);
    MoveList legal;
    generate_legal(sp, legal, false);
    bool is_legal = false;
    for (int i = 0; i < legal.size(); ++i) {
        if (legal[i] == bm) is_legal = true;
    }
    check(!bm.is_null() && is_legal, "Book: Startpos probe returns legal move (" + bm.to_uci() + ")");

    // Binary AEGISBK1 export & external binary load round-trip
    {
        const std::string bin_path = temp_file("aegis_test_book.bin");
        bool saved = book.save_binary(bin_path);
        OpeningBook ext_book;
        bool loaded = saved && ext_book.load_file(bin_path);
        Move ext_bm = ext_book.probe(sp, true);
        std::remove(bin_path.c_str());
        check(loaded && ext_book.has_external() && !ext_bm.is_null() && ext_bm == bm,
              "Book: Binary AEGISBK1 save/load round-trip matches best move");
    }

    // Polyglot 15-bit castling & promotion encode/decode
    {
        Board cb;
        cb.set_fen("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1");
        Move oo(E1, G1, KING_CASTLE);
        uint16_t bits = OpeningBook::encode_polyglot_move(cb, oo);
        Move dec = OpeningBook::decode_polyglot_move(cb, bits);
        check(dec == oo, "Book: Polyglot 15-bit castling encode/decode (e1g1 <-> e1h1)");

        Board pb;
        pb.set_fen("k7/4P3/8/8/8/8/8/4K3 w - - 0 1");
        Move promo(E7, E8, PROMO_Q);
        uint16_t pbits = OpeningBook::encode_polyglot_move(pb, promo);
        Move pdec = OpeningBook::decode_polyglot_move(pb, pbits);
        check(pdec == promo, "Book: Polyglot 15-bit promotion encode/decode (e7e8q)");
    }

    // Plain-text UCI repertoire file loading
    {
        const std::string txt_path = temp_file("aegis_test_book.txt");
        { std::ofstream out(txt_path); out << "# Custom repertoire\ne2e4 e7e5 g1f3 b8c6 | 100\n"; }
        OpeningBook txt_book;
        bool loaded = txt_book.load_file(txt_path);
        Board pos;
        pos.set_fen(Board::STARTPOS_FEN);
        Move m1 = txt_book.probe(pos, true);
        std::remove(txt_path.c_str());
        check(loaded && txt_book.has_external() && m1.to_uci() == "e2e4",
              "Book: Plain-text UCI repertoire file loads and probes e2e4");
    }
}

void test_tb() {
    check(tb::is_initialized(), "TB: Exact KPK bitbase initialized");

    // 1. Classic winning KPK (White King ahead of pawn on 6th rank)
    {
        Board b;
        b.set_fen("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1");
        check(tb::probe_wdl(b) == tb::WDL_WIN, "TB: KPK White win (Ke6, Pe5 vs Ke8, WTM)");
        b.set_fen("4k3/8/4K3/4P3/8/8/8/8 b - - 0 1");
        check(tb::probe_wdl(b) == tb::WDL_LOSS, "TB: KPK Black loss (Ke6, Pe5 vs Ke8, BTM)");
    }

    // 2. Classic drawn KPK (White pawn on 6th, White to move -> stalemate draw)
    {
        Board b;
        b.set_fen("4k3/8/4P3/4K3/8/8/8/8 w - - 0 1");
        check(tb::probe_wdl(b) == tb::WDL_DRAW, "TB: KPK theoretical draw (Ke5, Pe6 vs Ke8, WTM)");
    }

    // 3. Rook-pawn draw (Black king in corner)
    {
        Board b;
        b.set_fen("7k/8/8/8/8/8/7P/7K w - - 0 1");
        check(tb::probe_wdl(b) == tb::WDL_DRAW, "TB: KPK rook-pawn draw (Kh1, Ph2 vs Kh8)");
    }

    // 4. Black-pawn symmetry (Black King ahead of pawn on 3rd rank)
    {
        Board b;
        b.set_fen("8/8/8/8/4p3/4k3/8/4K3 b - - 0 1");
        check(tb::probe_wdl(b) == tb::WDL_WIN, "TB: KPK Black-pawn symmetry win (Ke3, pe4 vs Ke1, BTM)");
    }

    // 5. Trivial 3-piece & 4-piece draws (KN vs K, KB vs KN, wrong-bishop KBPK)
    {
        Board b;
        b.set_fen("4k3/8/8/8/8/8/4N3/4K3 w - - 0 1");
        check(tb::probe_wdl(b) == tb::WDL_DRAW, "TB: Trivial 3-piece draw (KN vs K)");

        b.set_fen("4k3/8/8/8/3n4/8/4B3/4K3 w - - 0 1");
        check(tb::probe_wdl(b) == tb::WDL_DRAW, "TB: Trivial 4-piece draw (KB vs KN)");

        // Wrong-colored bishop (light-squared bishop on c4) + h-pawn (h8 is dark) with Black king on h8
        b.set_fen("7k/7P/8/8/2B5/8/8/4K3 w - - 0 1");
        check(tb::probe_wdl(b) == tb::WDL_DRAW, "TB: KBPK wrong-colored bishop rook-pawn draw");

        // Same-colored bishop (dark-squared bishop on d4) + h-pawn (h8 is dark) is NOT a trivial draw
        b.set_fen("6k1/7P/8/8/3B4/8/8/4K3 w - - 0 1");
        check(tb::probe_wdl(b) == tb::WDL_NONE, "TB: KBPK same-colored bishop is not falsely drawn");
    }

    // 6. Search uses TB to find the exact winning move in a KPK opposition position
    {
        Searcher searcher(8);
        SearchLimits lim;
        lim.max_depth = 4;
        lim.silent = true;
        Board b;
        // White K e5, P e4, Black K e7, White to move -> must play Kd5/Kf5 (not e5?)
        b.set_fen("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1");
        SearchResult res = searcher.search(b, lim);
        check(!res.best_move.is_null() && res.score > tb::SCORE_TB_WIN - 500,
              "TB: Search returns exact TB win score in KPK (" + res.best_move.to_uci() + ")");
    }

    // 7. Syzygy canonical table names (3/4/5-piece) & root DTZ probe
    {
        Board b3, b4, b5;
        b3.set_fen("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1");
        b4.set_fen("4k3/4p3/8/8/8/8/4R3/4K3 w - - 0 1");
        b5.set_fen("4k3/3r4/8/8/8/8/3QR3/4K3 w - - 0 1");
        check(tb::canonical_table_name(b3) == "KQvK" &&
              tb::canonical_table_name(b4) == "KRvKP" &&
              tb::canonical_table_name(b5) == "KQRvKR",
              "TB: Canonical Syzygy table names for 3/4/5-piece positions");

        Board kpk;
        kpk.set_fen("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1");
        Move rmove{};
        int rscore = 0;
        bool ok = tb::probe_root_dtz(kpk, rmove, rscore);
        check(ok && !rmove.is_null() && rscore > tb::SCORE_TB_WIN - 500,
              "TB: Root DTZ probe selects winning KPK move (" + rmove.to_uci() + ")");
    }
}

void test_pseudo_legal() {
    const std::vector<std::string> fens = {
        Board::STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2"
    };
    bool all_gen_ok = true;
    for (const auto& fen : fens) {
        Board b;
        b.set_fen(fen);
        MoveList pl;
        generate_pseudo_legal(b, pl, false);
        for (int i = 0; i < pl.size(); ++i) {
            if (!b.is_pseudo_legal(pl[i])) all_gen_ok = false;
        }
    }
    check(all_gen_ok, "Board: is_pseudo_legal accepts all generated moves across complex positions");

    Board sp;
    sp.set_fen(Board::STARTPOS_FEN);
    bool rejects_bad = !sp.is_pseudo_legal(Move{}) &&
                       !sp.is_pseudo_legal(Move(E1, G1, KING_CASTLE)) &&
                       !sp.is_pseudo_legal(Move(E2, E5, QUIET)) &&
                       !sp.is_pseudo_legal(Move(E7, E5, DOUBLE_PAWN_PUSH)) &&
                       !sp.is_pseudo_legal(Move(D1, D5, QUIET));
    check(rejects_bad, "Board: is_pseudo_legal rejects null, wrong-side, blocked, and illegal TT moves");

    bool partition_ok = true;
    for (const auto& fen : fens) {
        Board b;
        b.set_fen(fen);
        MoveList all, caps, quiets;
        generate_pseudo_legal(b, all, false);
        generate_pseudo_legal(b, caps, true);
        generate_quiets(b, quiets);
        if (caps.size() + quiets.size() != all.size()) {
            partition_ok = false;
            continue;
        }
        for (int i = 0; i < all.size(); ++i) {
            int found = 0;
            for (int j = 0; j < caps.size(); ++j) if (caps[j] == all[i]) ++found;
            for (int j = 0; j < quiets.size(); ++j) if (quiets[j] == all[i]) ++found;
            if (found != 1) partition_ok = false;
        }
    }
    check(partition_ok, "Movegen: captures + generate_quiets is an exact partition of all pseudo-legal moves");

    // Check-evasion move generator equivalence against generate_legal across tricky check types
    const std::vector<std::string> check_fens = {
        "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1",                                       // single rook check
        "4k3/8/8/2b5/8/5N2/4P3/4K2R w - - 0 1",                                  // single bishop check (block + capture + king)
        "4k3/8/8/8/8/3n4/4P3/4K3 w - - 0 1",                                     // knight check
        "4k3/8/8/8/1b6/8/4r3/4K3 w - - 0 1",                                     // double check (bishop + rook)
        "8/8/8/2k5/3pP3/8/8/4K3 b - e3 0 1",                                     // EP capture of checking pawn
        "8/8/8/1k6/3pP3/8/8/5Q2 b - e3 0 1",                                     // EP block of discovered queen check
        "3rk3/2P5/8/8/8/8/8/3K4 w - - 0 1",                                      // promotion capture of checking rook
        "4k3/3P4/8/8/8/8/8/r3K3 w - - 0 1",                                      // rank check with pawn
        "r1bqk1nr/pppp1Qpp/2n5/2b1p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4",    // checkmate (0 legal evasions)
        "4r1k1/5ppp/8/8/8/1B6/4RPPP/4K3 b - - 0 1"                               // bishop check with pinned pieces
    };
    bool ev_ok = true;
    for (const auto& fen : check_fens) {
        Board b;
        b.set_fen(fen);
        if (!b.in_check()) continue;
        MoveList legal, ev_raw, ev_legal;
        generate_legal(b, legal, false);
        generate_evasions(b, ev_raw);
        Color us = b.side();
        for (int i = 0; i < ev_raw.size(); ++i) {
            UndoState u;
            b.make_move(ev_raw[i], u);
            if (!b.in_check(us)) ev_legal.push(ev_raw[i]);
            b.unmake_move(ev_raw[i], u);
        }
        if (ev_legal.size() != legal.size()) {
            ev_ok = false;
            continue;
        }
        for (int i = 0; i < legal.size(); ++i) {
            int found = 0;
            for (int j = 0; j < ev_legal.size(); ++j) {
                if (ev_legal[j] == legal[i]) ++found;
            }
            if (found != 1) ev_ok = false;
        }
    }
    check(ev_ok, "Movegen: generate_evasions matches generate_legal on all in-check positions");
}

} // namespace

int main() {
    attacks::init();
    zobrist::init();
    tb::init();

    std::cout << "=== AegisChess Test Suite ===\n";
    test_fen_and_zobrist();
    test_perft_suite();
    test_pseudo_legal();
    test_see();
    test_nnue();
    test_book();
    test_tb();
    test_tactics();

    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed.\n";
    return g_failed == 0 ? 0 : 1;
}
