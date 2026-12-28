#include "bitboard.hpp"
#include "board.hpp"
#include "book.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include "search.hpp"
#include "tb.hpp"
#include "uci.hpp"
#include "zobrist.hpp"
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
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
    net.ft_weights.assign(static_cast<size_t>(nnue::INPUT_SIZE) * nnue::HIDDEN_SIZE, 0);
    for (int i = 0; i < nnue::INPUT_SIZE * nnue::HIDDEN_SIZE; ++i) net.ft_weights[i] = next_i16(60);
    for (int i = 0; i < nnue::HIDDEN_SIZE; ++i) net.ft_biases[i] = next_i16(40);
    for (int b = 0; b < nnue::OUTPUT_BUCKETS; ++b) {
        for (int i = 0; i < 2 * nnue::HIDDEN_SIZE; ++i) net.out_weights[b][i] = next_i16(40);
        net.out_bias[b] = static_cast<int32_t>(next_i16(40));
    }
    net.fast_screlu_safe = true;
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
        pw.ft_weights.assign(static_cast<size_t>(nnue::INPUT_SIZE) * nnue::HIDDEN_SIZE, 0);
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
        pw256.ft_weights.assign(static_cast<size_t>(8) * nnue::BASE_INPUT_SIZE * 256, 0);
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
        l1.ft_weights.assign(static_cast<size_t>(8) * nnue::BASE_INPUT_SIZE * 256, 0);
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
        nnue::prepare_l1_weights(l1);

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

    // 8. 16-king-bucket 768-hidden 2-layer Pairwise + L1(16) SCReLU + skip (AEGISNN5)
    {
        auto l1_768_ptr = std::make_unique<nnue::Network>();
        nnue::Network& l1 = *l1_768_ptr;
        l1.num_king_buckets = 16;
        l1.active_hidden = 768;
        l1.mirrored = true;
        l1.pairwise = false;
        l1.deep_l1 = true;
        l1.loaded = true;
        l1.ft_weights.assign(static_cast<size_t>(16) * nnue::BASE_INPUT_SIZE * 768, 0);
        for (int i = 0; i < 16 * nnue::BASE_INPUT_SIZE * 768; ++i) l1.ft_weights[i] = next_i16(60);
        for (int i = 0; i < 768; ++i) l1.ft_biases[i] = next_i16(40);
        for (int b = 0; b < nnue::OUTPUT_BUCKETS; ++b) {
            for (int j = 0; j < nnue::L1_SIZE; ++j) {
                for (int i = 0; i < 768; ++i) {
                    l1.l1_weights[b][j][i] = static_cast<int8_t>(next_i16(100));
                }
                l1.l1_biases[b][j] = static_cast<int32_t>(next_i16(1000)) * 4;
                l1.l2_weights[b][j] = next_i16(200);
            }
            for (int i = 0; i < 768; ++i) {
                l1.skip_weights[b][i] = next_i16(120);
            }
            l1.out_bias[b] = static_cast<int32_t>(next_i16(2000));
        }
        nnue::prepare_l1_weights(l1);

        // 8a. Incremental + Finny table equivalence across 16-bucket king crossings
        bool inc_ok_768 = true;
        auto st_768_ptr = std::make_unique<nnue::AccumulatorStack>();
        nnue::AccumulatorStack& st_768 = *st_768_ptr;
        for (const auto& fen : fens) {
            Board b;
            b.set_fen(fen);
            st_768.refresh(b, 0, l1);
            MoveList legal;
            generate_legal(b, legal, false);
            for (int i = 0; i < legal.size(); ++i) {
                st_768.push_move(b, legal[i], 0, l1);
                UndoState u;
                b.make_move(legal[i], u);
                if (st_768.evaluate(b, 1, l1) != nnue::evaluate_direct(b, l1)) inc_ok_768 = false;
                b.unmake_move(legal[i], u);
            }
        }
        check(inc_ok_768, "NNUE: 16-bucket 768-hidden AEGISNN5 incremental + Finny matches direct eval");

        // 8b. Exact scalar reference matches SIMD (NEON/AVX2) bit-for-bit
        bool simd_ok_768 = true;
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
            int8_t act[768];
            for (int i = 0; i < 384; ++i) {
                int32_t u0 = std::clamp<int32_t>(us[i], 0, nnue::QA);
                int32_t u1 = std::clamp<int32_t>(us[384 + i], 0, nnue::QA);
                int32_t t0 = std::clamp<int32_t>(th[i], 0, nnue::QA);
                int32_t t1 = std::clamp<int32_t>(th[384 + i], 0, nnue::QA);
                act[i]       = static_cast<int8_t>((u0 * u1) >> 9);
                act[384 + i] = static_cast<int8_t>((t0 * t1) >> 9);
            }
            int64_t l2_sum = 0;
            for (int j = 0; j < nnue::L1_SIZE; ++j) {
                int32_t z = l1.l1_biases[bucket][j];
                for (int i = 0; i < 768; ++i) z += static_cast<int32_t>(act[i]) * l1.l1_weights[bucket][j][i];
                int32_t h1 = std::clamp<int32_t>(z >> 6, 0, nnue::Q_ACT);
                l2_sum += static_cast<int64_t>(h1 * h1) * l1.l2_weights[bucket][j];
            }
            int64_t skip_sum = 0;
            for (int i = 0; i < 768; ++i) skip_sum += static_cast<int64_t>(act[i]) * l1.skip_weights[bucket][i];
            int64_t total = (l2_sum / nnue::Q_ACT) + skip_sum + l1.out_bias[bucket];
            int64_t out = total * nnue::SCALE / (nnue::Q_ACT * nnue::QB);
            int ref_ev = static_cast<int>(std::clamp<int64_t>(out, -SCORE_MATE_IN_MAX + 1, SCORE_MATE_IN_MAX - 1));
            if (ref_ev != nnue::evaluate_direct(b, l1)) simd_ok_768 = false;
        }
        check(simd_ok_768, "NNUE: 16-bucket 768-hidden AEGISNN5 SIMD inference matches scalar reference bit-for-bit");

        // 8c. Binary AEGISNN5 16kb x 768 save/load round-trip
        const std::string tmp_path = temp_file("aegis_test_nn5_16kb_768.nnue");
        bool saved = nnue::save_network(tmp_path, l1);
        bool loaded = saved && nnue::load_network(tmp_path);
        const auto& g = nnue::global_network();
        bool rt_ok = loaded && g.deep_l1 && !g.pairwise && g.num_king_buckets == 16 && g.active_hidden == 768;
        for (const auto& fen : fens) {
            Board b;
            b.set_fen(fen);
            if (nnue::evaluate_direct(b, l1) != nnue::evaluate_direct(b)) rt_ok = false;
        }
        std::remove(tmp_path.c_str());
        check(rt_ok, "NNUE: Binary AEGISNN5 16-bucket 768-hidden save/load round-trip matches exact eval");
    }

    // 9. 16-king-bucket 512-hidden 2-layer Pairwise + L1(32) SCReLU + skip + 8-bucket PSQT (AEGISNN6)
    {
        auto v6_ptr = std::make_unique<nnue::Network>();
        nnue::Network& v6 = *v6_ptr;
        v6.num_king_buckets = 16;
        v6.active_hidden = 512;
        v6.active_l1 = 32;
        v6.mirrored = true;
        v6.pairwise = false;
        v6.deep_l1 = true;
        v6.has_psqt = true;
        v6.loaded = true;
        v6.ft_weights.assign(static_cast<size_t>(16) * nnue::BASE_INPUT_SIZE * 512, 0);
        for (int i = 0; i < 16 * nnue::BASE_INPUT_SIZE * 512; ++i) v6.ft_weights[i] = next_i16(60);
        for (int i = 0; i < 512; ++i) v6.ft_biases[i] = next_i16(40);
        for (int f = 0; f < 16 * nnue::BASE_INPUT_SIZE; ++f) {
            for (int b = 0; b < nnue::OUTPUT_BUCKETS; ++b) {
                v6.psqt_weights[f][b] = next_i16(400);
            }
        }
        for (int b = 0; b < nnue::OUTPUT_BUCKETS; ++b) {
            for (int j = 0; j < 32; ++j) {
                for (int i = 0; i < 512; ++i) {
                    v6.l1_weights[b][j][i] = static_cast<int8_t>(next_i16(100));
                }
                v6.l1_biases[b][j] = static_cast<int32_t>(next_i16(1000)) * 4;
                v6.l2_weights[b][j] = next_i16(200);
            }
            for (int i = 0; i < 512; ++i) {
                v6.skip_weights[b][i] = next_i16(120);
            }
            v6.out_bias[b] = static_cast<int32_t>(next_i16(2000));
        }
        nnue::prepare_l1_weights(v6);

        // 9a. Incremental + Finny table equivalence across 16-bucket king crossings, captures, promotions, EP
        bool inc_ok_v6 = true;
        auto st_v6_ptr = std::make_unique<nnue::AccumulatorStack>();
        nnue::AccumulatorStack& st_v6 = *st_v6_ptr;
        for (const auto& fen : fens) {
            Board b;
            b.set_fen(fen);
            st_v6.refresh(b, 0, v6);
            MoveList legal;
            generate_legal(b, legal, false);
            for (int i = 0; i < legal.size(); ++i) {
                st_v6.push_move(b, legal[i], 0, v6);
                UndoState u;
                b.make_move(legal[i], u);
                if (st_v6.evaluate(b, 1, v6) != nnue::evaluate_direct(b, v6)) inc_ok_v6 = false;
                b.unmake_move(legal[i], u);
            }
        }
        check(inc_ok_v6, "NNUE: 16-bucket 512-hidden L1(32)+PSQT (AEGISNN6) incremental + Finny matches direct eval");

        // 9b. Exact scalar reference matches SIMD (NEON/AVX2) bit-for-bit (including PSQT + L1=32)
        bool simd_ok_v6 = true;
        for (const auto& fen : fens) {
            Board b;
            b.set_fen(fen);
            auto ref_st_ptr = std::make_unique<nnue::AccumulatorStack>();
            nnue::AccumulatorStack& ref_st = *ref_st_ptr;
            ref_st.refresh(b, 0, v6);
            const nnue::Accumulator& acc = ref_st.at(b, 0, v6);
            const int bucket = nnue::output_bucket(popcount(b.all_occ()));
            const int16_t* us = (b.side() == WHITE) ? acc.white : acc.black;
            const int16_t* th = (b.side() == WHITE) ? acc.black : acc.white;
            const int32_t* psqt_us = (b.side() == WHITE) ? acc.psqt_white : acc.psqt_black;
            const int32_t* psqt_th = (b.side() == WHITE) ? acc.psqt_black : acc.psqt_white;
            int8_t act[512];
            for (int i = 0; i < 256; ++i) {
                int32_t u0 = std::clamp<int32_t>(us[i], 0, nnue::QA);
                int32_t u1 = std::clamp<int32_t>(us[256 + i], 0, nnue::QA);
                int32_t t0 = std::clamp<int32_t>(th[i], 0, nnue::QA);
                int32_t t1 = std::clamp<int32_t>(th[256 + i], 0, nnue::QA);
                act[i]       = static_cast<int8_t>((u0 * u1) >> 9);
                act[256 + i] = static_cast<int8_t>((t0 * t1) >> 9);
            }
            int64_t l2_sum = 0;
            for (int j = 0; j < 32; ++j) {
                int32_t z = v6.l1_biases[bucket][j];
                for (int i = 0; i < 512; ++i) z += static_cast<int32_t>(act[i]) * v6.l1_weights[bucket][j][i];
                int32_t h1 = std::clamp<int32_t>(z >> 6, 0, nnue::Q_ACT);
                l2_sum += static_cast<int64_t>(h1 * h1) * v6.l2_weights[bucket][j];
            }
            int64_t skip_sum = 0;
            for (int i = 0; i < 512; ++i) skip_sum += static_cast<int64_t>(act[i]) * v6.skip_weights[bucket][i];
            int64_t psqt_scaled =
                (static_cast<int64_t>(psqt_us[bucket] - psqt_th[bucket]) * (nnue::Q_ACT * nnue::QB)) /
                (2 * nnue::Q_PSQT);
            int64_t total = (l2_sum / nnue::Q_ACT) + skip_sum + v6.out_bias[bucket] + psqt_scaled;
            int64_t out = total * nnue::SCALE / (nnue::Q_ACT * nnue::QB);
            int ref_ev = static_cast<int>(std::clamp<int64_t>(out, -SCORE_MATE_IN_MAX + 1, SCORE_MATE_IN_MAX - 1));
            if (ref_ev != nnue::evaluate_direct(b, v6)) simd_ok_v6 = false;
        }
        check(simd_ok_v6, "NNUE: 16-bucket 512-hidden L1(32)+PSQT (AEGISNN6) SIMD matches scalar reference bit-for-bit");

        // 9c. Perspective symmetry on vertically mirrored position
        Board w_pos, b_pos;
        w_pos.set_fen("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4");
        b_pos.set_fen("rnbqk2r/pppp1ppp/5n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R b KQkq - 4 4");
        check(nnue::evaluate_direct(w_pos, v6) == nnue::evaluate_direct(b_pos, v6),
              "NNUE: 16-bucket 512-hidden L1(32)+PSQT (AEGISNN6) perspective symmetry on vertically mirrored position");

        // 9d. Binary AEGISNN6 save/load round-trip
        const std::string tmp_path = temp_file("aegis_test_nn6_16kb_512_32_psqt.nnue");
        bool saved = nnue::save_network(tmp_path, v6);
        bool loaded = saved && nnue::load_network(tmp_path);
        const auto& g = nnue::global_network();
        bool rt_ok = loaded && g.deep_l1 && g.has_psqt && !g.pairwise &&
                     g.num_king_buckets == 16 && g.active_hidden == 512 && g.active_l1 == 32;
        for (const auto& fen : fens) {
            Board b;
            b.set_fen(fen);
            if (nnue::evaluate_direct(b, v6) != nnue::evaluate_direct(b)) rt_ok = false;
        }
        std::remove(tmp_path.c_str());
        check(rt_ok, "NNUE: Binary AEGISNN6 save/load round-trip matches exact eval");
    }

    // 10. Stockfish-style Dual-Net NNUE (BigNet 1536 + SmallNet 256 + simple_eval routing)
    {
        Board eq_b, up_q_w, up_q_b;
        eq_b.set_fen(Board::STARTPOS_FEN);
        up_q_w.set_fen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        up_q_b.set_fen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1");
        bool se_ok = (nnue::simple_eval(eq_b) == 0) &&
                     (nnue::simple_eval(up_q_w) >= 850) &&
                     (nnue::simple_eval(up_q_b) <= -850);
        check(se_ok, "NNUE Dual-Net: simple_eval returns 0 on equal material and +/-900+ when up/down a Queen");

        auto sn_ptr = std::make_unique<nnue::Network>();
        nnue::Network& sn = *sn_ptr;
        sn.num_king_buckets = 16;
        sn.active_hidden = 256;
        sn.mirrored = true;
        sn.pairwise = true;
        sn.fast_screlu_safe = true;
        sn.loaded = true;
        sn.ft_weights.assign(static_cast<size_t>(16) * nnue::BASE_INPUT_SIZE * 256, 0);
        for (int i = 0; i < 16 * nnue::BASE_INPUT_SIZE * 256; ++i) sn.ft_weights[i] = next_i16(60);
        for (int i = 0; i < 256; ++i) sn.ft_biases[i] = next_i16(40);
        for (int b = 0; b < nnue::OUTPUT_BUCKETS; ++b) {
            for (int i = 0; i < 128; ++i) {
                sn.out_weights[b][i] = next_i16(60);
                sn.out_weights[b][nnue::HIDDEN_SIZE + i] = next_i16(60);
            }
            sn.out_bias[b] = static_cast<int32_t>(next_i16(40));
        }

        const std::string sn_path = temp_file("aegis_test_smallnet_256.nnue");
        bool saved = nnue::save_network(sn_path, sn);
        bool loaded = saved && nnue::load_small_network(sn_path);
        bool small_inc_ok = loaded && nnue::is_small_loaded() && (nnue::global_small_network().active_hidden == 256);
        auto sstack_ptr = std::make_unique<nnue::SmallAccumulatorStack>();
        nnue::SmallAccumulatorStack& sstack = *sstack_ptr;
        if (small_inc_ok) {
            for (const auto& fen : fens) {
                Board b;
                b.set_fen(fen);
                sstack.refresh(b, 0, nnue::global_small_network());
                MoveList legal;
                generate_legal(b, legal, false);
                for (int i = 0; i < legal.size(); ++i) {
                    sstack.push_move(b, legal[i], 0, nnue::global_small_network());
                    UndoState u;
                    b.make_move(legal[i], u);
                    int inc_ev = sstack.evaluate(b, 1, nnue::global_small_network());
                    int dir_ev = nnue::evaluate_direct_small(b);
                    if (inc_ev != dir_ev) small_inc_ok = false;
                    b.unmake_move(legal[i], u);
                }
            }
        }
        check(small_inc_ok, "NNUE Dual-Net: SmallAccumulatorStack (256pw) matches evaluate_direct_small across all moves");

        Searcher dual_searcher(8);
        dual_searcher.set_small_net_threshold(300);
        SearchLimits dlim;
        dlim.max_depth = 5;
        dlim.silent = true;
        SearchResult dres = dual_searcher.search(up_q_w, dlim);
        nnue::clear_small_network();
        std::remove(sn_path.c_str());
        check(!dres.best_move.is_null() && dres.nodes > 0 && !nnue::is_small_loaded(),
              "NNUE Dual-Net: Searcher routes unbalanced positions via SmallNet and clear_small_network() unloads cleanly");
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

    // Standard Polyglot Zobrist hash verification (official test vectors)
    {
        Board b;
        b.set_fen(Board::STARTPOS_FEN);
        uint64_t h0 = OpeningBook::polyglot_hash(b);
        UndoState u1, u2, u3, u4, u5;
        b.make_move(Move(E2, E4, DOUBLE_PAWN_PUSH), u1);
        uint64_t h1 = OpeningBook::polyglot_hash(b);
        b.make_move(Move(D7, D5, DOUBLE_PAWN_PUSH), u2);
        uint64_t h2 = OpeningBook::polyglot_hash(b);
        b.make_move(Move(E4, E5, QUIET), u3);
        uint64_t h3 = OpeningBook::polyglot_hash(b);
        b.make_move(Move(F7, F5, DOUBLE_PAWN_PUSH), u4);
        uint64_t h4 = OpeningBook::polyglot_hash(b);
        b.make_move(Move(E1, E2, QUIET), u5);
        uint64_t h5 = OpeningBook::polyglot_hash(b);
        bool pg_ok = (h0 == 0x463b96181691fc9cULL) &&
                     (h1 == 0x823c9b50fd114196ULL) &&
                     (h2 == 0x0756b94461c50fb0ULL) &&
                     (h4 == 0x22a48b5a8e47ff78ULL) &&
                     (h5 == 0x652a607ca3f242c1ULL);
        (void)h3;
        check(pg_ok, "Book: Standard Polyglot Zobrist hashes match all 5 official test vectors");
    }

    // Standard Polyglot .bin export & load round-trip
    {
        const std::string pg_path = temp_file("aegis_test_polyglot.bin");
        bool saved = book.save_polyglot(pg_path);
        OpeningBook pg_book;
        bool loaded = saved && pg_book.load_file(pg_path);
        Board pos;
        pos.set_fen(Board::STARTPOS_FEN);
        Move pg_bm = pg_book.probe(pos, true);
        std::remove(pg_path.c_str());
        check(loaded && pg_book.has_external() && pg_book.is_external_polyglot() &&
              !pg_bm.is_null() && pg_bm == bm,
              "Book: Standard Polyglot .bin save/load round-trip matches best move");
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

    // 7. Syzygy canonical table names (3/4/5/6/7-piece + color mirroring) & root DTZ probe
    {
        Board b3, b4, b5, b6, b6m, b7, b7p;
        b3.set_fen("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1");
        b4.set_fen("4k3/4p3/8/8/8/8/4R3/4K3 w - - 0 1");
        b5.set_fen("4k3/3r4/8/8/8/8/3QR3/4K3 w - - 0 1");
        b6.set_fen("4k3/3r4/8/8/8/2B5/3QR3/4K3 w - - 0 1");
        b6m.set_fen("4k3/3qr3/2b5/8/8/8/3R4/4K3 w - - 0 1");
        b7.set_fen("4k3/3rp3/8/8/8/2B5/3QR3/4K3 w - - 0 1");
        b7p.set_fen("4k3/3rp3/8/8/8/3PP3/3R4/4K3 w - - 0 1");
        bool mirror6 = false;
        std::string n6m = tb::canonical_table_name(b6m, &mirror6);
        check(tb::canonical_table_name(b3) == "KQvK" &&
              tb::canonical_table_name(b4) == "KRvKP" &&
              tb::canonical_table_name(b5) == "KQRvKR" &&
              tb::canonical_table_name(b6) == "KQRBvKR" &&
              n6m == "KQRBvKR" && mirror6 &&
              tb::canonical_table_name(b7) == "KQRBvKRP" &&
              tb::canonical_table_name(b7p) == "KRPPvKRP",
              "TB: Canonical Syzygy table names for 3..7-piece positions & color mirroring");

        Board kpk;
        kpk.set_fen("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1");
        Move rmove{};
        int rscore = 0;
        bool ok = tb::probe_root_dtz(kpk, rmove, rscore);
        check(ok && !rmove.is_null() && rscore > tb::SCORE_TB_WIN - 500,
              "TB: Root DTZ probe selects winning KPK move (" + rmove.to_uci() + ")");
    }

    // 8. Synthetic Syzygy 3/4/6/7-piece .rtbw & .rtbz binary validation (mmap + Re-Pair/Huffman + 8/16-bit DTZ maps)
    {
        namespace fs = std::filesystem;
        fs::path tb_dir = fs::temp_directory_path() / "aegis_v47_syzygy_test";
        std::error_code ec;
        fs::remove_all(tb_dir, ec);
        fs::create_directories(tb_dir, ec);

        auto write_bytes = [](const fs::path& p, const std::vector<uint8_t>& buf) {
            std::ofstream out(p, std::ios::binary);
            out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        };
        auto push_u16_le = [](std::vector<uint8_t>& v, uint16_t x) {
            v.push_back(static_cast<uint8_t>(x & 0xff));
            v.push_back(static_cast<uint8_t>((x >> 8) & 0xff));
        };
        auto push_u32_le = [](std::vector<uint8_t>& v, uint32_t x) {
            v.push_back(static_cast<uint8_t>(x & 0xff));
            v.push_back(static_cast<uint8_t>((x >> 8) & 0xff));
            v.push_back(static_cast<uint8_t>((x >> 16) & 0xff));
            v.push_back(static_cast<uint8_t>((x >> 24) & 0xff));
        };

        // 8a. 3-piece KQvK.rtbw (enc_type=0, split=true, const WTM=4 WIN, BTM=0 LOSS)
        {
            std::vector<uint8_t> f = {0x71, 0xe8, 0x23, 0x5d, 0x01};
            f.push_back(0x00); // order: wtm=0, btm=0
            // pieces: W_K=6, B_K=14, W_Q=5 (same in low and high nibbles)
            f.push_back(static_cast<uint8_t>(6 | (6 << 4)));
            f.push_back(static_cast<uint8_t>(14 | (14 << 4)));
            f.push_back(static_cast<uint8_t>(5 | (5 << 4)));
            // off=9 -> pad 1 byte to even (10)
            f.push_back(0x00);
            // Pairs header side 0 (WTM): const=4 (WIN)
            f.push_back(0x80);
            f.push_back(4);
            // Pairs header side 1 (BTM): const=0 (LOSS)
            f.push_back(0x80);
            f.push_back(0);
            while (f.size() < 16) f.push_back(0);
            write_bytes(tb_dir / "KQvK.rtbw", f);
        }

        // 8b. 3-piece KQvK.rtbz (enc_type=0, 8-bit DTZ map, WTM stored, raw=0 -> map[0]=5 -> dtz = 1 + 5*2 = 11)
        {
            std::vector<uint8_t> f = {0xd7, 0x66, 0x0c, 0x5d, 0x00};
            f.push_back(0x00); // order=0
            f.push_back(6);
            f.push_back(14);
            f.push_back(5);
            f.push_back(0x00); // pad to even
            // Pairs header: flags = 0x80 (const) | 0x02 (has_map), bside=0 (WTM), PA_FLAGS not set -> res *= 2
            f.push_back(0x82);
            f.push_back(0x00);
            // 8-bit DTZ map for 4 WDL slots: slot 0 (WIN) = [5], slot 1 (LOSS) = [7], slot 2 (CWIN) = [1], slot 3 (BLOSS) = [1]
            f.push_back(1); f.push_back(5);
            f.push_back(1); f.push_back(7);
            f.push_back(1); f.push_back(1);
            f.push_back(1); f.push_back(1);
            while (f.size() < 24) f.push_back(0);
            write_bytes(tb_dir / "KQvK.rtbz", f);
        }

        // 8c. 4-piece KQQvK.rtbw (enc_type=2, real Huffman + 14-level Re-Pair compressed bitstream)
        {
            std::vector<uint8_t> f = {0x71, 0xe8, 0x23, 0x5d, 0x01};
            f.push_back(0x00); // order: wtm=0, btm=0
            // pieces: W_K=6, B_K=14, W_Q=5, W_Q=5
            f.push_back(static_cast<uint8_t>(6 | (6 << 4)));
            f.push_back(static_cast<uint8_t>(14 | (14 << 4)));
            f.push_back(static_cast<uint8_t>(5 | (5 << 4)));
            f.push_back(static_cast<uint8_t>(5 | (5 << 4)));
            // off = 10 (even)
            // Side 0 (WTM): compressed Re-Pair tree producing alternating WIN(4) / DRAW(2)
            // tb_size = 462 * C(62,2) = 873,642; idx_bits = 14 -> num_indices = 54
            f.push_back(0x00); // flags (non-const)
            f.push_back(6);    // block_shift = 6 -> block_size = 64
            f.push_back(14);   // idx_bits = 14
            f.push_back(0);    // extra blocks = 0
            push_u32_le(f, 1); // real_num_blocks = 1
            f.push_back(1);    // max_len = 1
            f.push_back(1);    // min_len = 1
            push_u16_le(f, 15); // offset[0] = 15 (root sym 15 has length 16384)
            push_u16_le(f, 16); // num_syms = 16
            auto push_sym = [&](uint16_t s1, uint16_t s2) {
                f.push_back(static_cast<uint8_t>(s1 & 0xff));
                f.push_back(static_cast<uint8_t>(((s1 >> 8) & 0x0f) | ((s2 & 0x0f) << 4)));
                f.push_back(static_cast<uint8_t>((s2 >> 4) & 0xff));
            };
            push_sym(4, 0x0fff); // sym 0: leaf WIN (4), len 1
            push_sym(2, 0x0fff); // sym 1: leaf DRAW (2), len 1
            push_sym(0, 1);      // sym 2: [WIN, DRAW], len 2
            for (uint16_t s = 3; s <= 15; ++s) {
                push_sym(static_cast<uint16_t>(s - 1), static_cast<uint16_t>(s - 1));
            }
            // Side 1 (BTM): const=0 (LOSS)
            f.push_back(0x80);
            f.push_back(0);
            // Index table for Side 0: 54 entries of (block=0, offset=8192)
            for (int i = 0; i < 54; ++i) {
                push_u32_le(f, 0);
                push_u16_le(f, 8192);
            }
            // Size table for Side 0: 1 entry of 16383 (bsz = 16384)
            push_u16_le(f, 16383);
            // 64-byte align before data block
            while (f.size() % 64 != 0) f.push_back(0);
            // 64-byte data block: all 0 bits -> decodes sym 15 (offset 15 + 0)
            for (int i = 0; i < 64; ++i) f.push_back(0);
            write_bytes(tb_dir / "KQQvK.rtbw", f);
        }

        // 8d. 6-piece KQRBvKR.rtbw (const WIN/LOSS) + KQRBvKR.rtbz (16-bit WIDE DTZ map, flags & 16)
        {
            std::vector<uint8_t> fw = {0x71, 0xe8, 0x23, 0x5d, 0x01, 0x00};
            uint8_t pcs[6] = {6, 14, 5, 4, 3, 12}; // WK, BK, WQ, WR, WB, BR
            for (uint8_t p : pcs) fw.push_back(static_cast<uint8_t>(p | (p << 4)));
            fw.push_back(0x80); fw.push_back(4); // WTM = WIN
            fw.push_back(0x80); fw.push_back(0); // BTM = LOSS
            write_bytes(tb_dir / "KQRBvKR.rtbw", fw);

            std::vector<uint8_t> fz = {0xd7, 0x66, 0x0c, 0x5d, 0x00, 0x00};
            for (uint8_t p : pcs) fz.push_back(p);
            // flags = 0x80 (const) | 0x02 (has_map) | 0x10 (16-bit wide map) | 0x04 (PA_FLAGS[WIN] -> no *2)
            fz.push_back(0x96);
            fz.push_back(0x00);
            // 16-bit wide DTZ map (4 slots): slot 0 (WIN) = [312], others = [1]
            push_u16_le(fz, 1); push_u16_le(fz, 312);
            push_u16_le(fz, 1); push_u16_le(fz, 1);
            push_u16_le(fz, 1); push_u16_le(fz, 1);
            push_u16_le(fz, 1); push_u16_le(fz, 1);
            write_bytes(tb_dir / "KQRBvKR.rtbz", fz);
        }

        // 8e. 7-piece pawnful KQRBvKRP.rtbw (4 files, has_pawns=true, verifies max_pieces()==7)
        {
            std::vector<uint8_t> f = {0x71, 0xe8, 0x23, 0x5d, 0x03}; // split=1, files=4
            // 7 pieces: B_P(9) first (leading pawn), then WK(6), BK(14), WQ(5), WR(4), WB(3), BR(12)
            uint8_t pcs[7] = {9, 6, 14, 5, 4, 3, 12};
            for (int file = 0; file < 4; ++file) {
                f.push_back(0x00); // order0: wtm=0, btm=0
                for (uint8_t p : pcs) f.push_back(static_cast<uint8_t>(p | (p << 4)));
                if (f.size() & 1) f.push_back(0);
            }
            // 4 files x 2 sides = 8 const pairs headers
            for (int file = 0; file < 4; ++file) {
                f.push_back(0x80); f.push_back(4); // WTM = WIN
                f.push_back(0x80); f.push_back(0); // BTM = LOSS
            }
            write_bytes(tb_dir / "KQRBvKRP.rtbw", f);
        }

        bool loaded_ok = tb::set_path(tb_dir.string());
        check(loaded_ok && tb::loaded_tables() == 6 && tb::max_pieces() == 7,
              "TB: Synthetic 3..7-piece Syzygy directory loaded via mmap (max_pieces=7)");

        // Verify 3-piece KQvK WDL + color-mirrored KvKQ + 8-bit DTZ + root DTZ
        {
            Board kqvk_w, kqvk_b, kvkq_b;
            kqvk_w.set_fen("7k/8/6K1/8/8/8/5Q2/8 w - - 0 1");
            kqvk_b.set_fen("7k/8/6K1/8/8/8/5Q2/8 b - - 0 1");
            kvkq_b.set_fen("7K/8/6k1/8/8/8/5q2/8 b - - 0 1");
            tb::WDL w1 = tb::probe_wdl(kqvk_w);
            tb::WDL w2 = tb::probe_wdl(kqvk_b);
            tb::WDL w3 = tb::probe_wdl(kvkq_b);
            tb::WDL dwdl = tb::WDL_NONE;
            int dtz = tb::probe_dtz(kqvk_w, &dwdl);
            Move rm{};
            int rsc = 0;
            bool root_ok = tb::probe_root_dtz(kqvk_w, rm, rsc);
            check(w1 == tb::WDL_WIN && w2 == tb::WDL_LOSS && w3 == tb::WDL_WIN &&
                  dwdl == tb::WDL_WIN && dtz == 11 && root_ok && !rm.is_null(),
                  "TB: Synthetic KQvK (.rtbw/.rtbz) probes WDL, color-mirror, 8-bit DTZ (11), and root move");
        }

        // Verify 4-piece KQQvK compressed Re-Pair + Huffman decompression (enc_type=2)
        {
            Board kqq1, kqq2;
            kqq1.set_fen("7k/8/8/8/8/8/1Q6/K1Q5 w - - 0 1");
            kqq2.set_fen("6k1/8/8/8/8/8/1Q6/K1Q5 w - - 0 1");
            tb::WDL r1 = tb::probe_wdl(kqq1);
            tb::WDL r2 = tb::probe_wdl(kqq2);
            check((r1 == tb::WDL_WIN || r1 == tb::WDL_DRAW) &&
                  (r2 == tb::WDL_WIN || r2 == tb::WDL_DRAW) &&
                  (r1 != r2),
                  "TB: Compressed Re-Pair/Huffman 4-piece KQQvK (enc_type=2) decodes distinct WDL entries");
        }

        // Verify 6-piece KQRBvKR WDL + 16-bit wide DTZ map (dtz = 1 + 312 = 313)
        {
            Board b6;
            b6.set_fen("7k/r7/8/8/8/1B6/3QR3/4K3 w - - 0 1");
            tb::WDL w6 = tb::probe_wdl(b6);
            tb::WDL d6w = tb::WDL_NONE;
            int dtz6 = tb::probe_dtz(b6, &d6w);
            check(w6 == tb::WDL_WIN && d6w == tb::WDL_WIN && dtz6 == 313,
                  "TB: 6-piece KQRBvKR (.rtbw + 16-bit wide .rtbz) probes WDL=WIN and DTZ=313");
        }

        // Verify 7-piece pawnful KQRBvKRP across pawn files
        {
            Board b7;
            b7.set_fen("r6k/3p4/8/8/8/1B6/2Q1R3/4K3 w - - 0 1");
            tb::WDL w7 = tb::probe_wdl(b7);
            check(w7 == tb::WDL_WIN, "TB: 7-piece pawnful KQRBvKRP (.rtbw) probes WDL=WIN");
        }

        tb::set_path("");
        fs::remove_all(tb_dir, ec);
    }

    // 9. Search integration: SyzygyProbeLimit, tbhits tracking, and MultiPV root TB filtering
    {
        Searcher searcher(8);
        SearchLimits lim;
        lim.max_depth = 5;
        lim.silent = true;

        Board kpk;
        kpk.set_fen("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1");

        // MultiPV=2 forces full search (instead of instant single-PV root return) so tbhits accumulate
        searcher.set_multipv(2);
        searcher.set_tb_probe_limit(0);
        searcher.clear_tt();
        SearchResult r_off = searcher.search(kpk, lim);

        searcher.set_tb_probe_limit(7);
        searcher.clear_tt();
        SearchResult r_on = searcher.search(kpk, lim);

        searcher.set_multipv(1);
        searcher.clear_tt();
        check(r_off.tb_hits == 0 && r_on.tb_hits > 0 &&
              r_on.multipv_lines.size() == 2 &&
              r_on.multipv_lines[0].score > tb::SCORE_TB_WIN - 500,
              "TB: Search SyzygyProbeLimit (0 vs 7), tbhits tracking (" +
                  std::to_string(r_on.tb_hits) + "), and MultiPV root filtering");
    }

    // 10. Losing-TB Swindle Mode: search normally instead of returning an instant blind DTZ loss
    {
        Searcher searcher(8);
        SearchLimits lim;
        lim.max_depth = 5;
        lim.silent = true;

        // Pre-populate TT from a 4-piece position that transitions into KPK (testing TT pollution resistance)
        Board pre;
        pre.set_fen("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1");
        searcher.set_multipv(2);
        searcher.search(pre, lim);
        searcher.set_multipv(1);

        Board kpk_loss;
        kpk_loss.set_fen("4k3/8/4K3/4P3/8/8/8/8 b - - 0 1");
        // Do NOT clear_tt() here: Swindle Mode must ignore any stale TB-loss TT entries
        SearchResult r_loss = searcher.search(kpk_loss, lim);
        check(!r_loss.best_move.is_null() && r_loss.depth >= 5 && r_loss.nodes > 1 &&
              r_loss.score > -tb::SCORE_TB_WIN + 500,
              "TB: Swindle Mode searches losing TB position to full depth without TT pollution (" +
                  std::to_string(r_loss.depth) + " ply, score " + std::to_string(r_loss.score) + ")");
    }

    // 11. Fighting Draw Mode & searchmoves: searches among TB-verified drawing moves when 2+ exist
    {
        Searcher searcher(8);
        SearchLimits lim;
        lim.max_depth = 5;
        lim.silent = true;

        Board kpk_draw;
        kpk_draw.set_fen("7k/8/8/8/8/8/7P/7K w - - 0 1");
        SearchResult r_draw = searcher.search(kpk_draw, lim);
        check(!r_draw.best_move.is_null() && r_draw.depth >= 5 && r_draw.nodes > 1,
              "TB: Fighting Draw Mode searches drawn TB position with 2+ optimal moves (" +
                  r_draw.best_move.to_uci() + ", depth " + std::to_string(r_draw.depth) + ")");

        // Insufficient mating material dampening (KB vs KP: White has 0 pawns and 1 bishop, cannot win)
        Board kb_kp;
        kb_kp.set_fen("4k3/8/8/4p3/8/8/4B3/4K3 w - - 0 1");
        searcher.clear_tt();
        SearchResult r_kb = searcher.search(kb_kp, lim);
        check(r_kb.score < 120,
              "Endgame: Insufficient mating material dampens KB vs KP positive eval (" +
                  std::to_string(r_kb.score) + " cp)");

        // Root DTZ 3-fold repetition guard: winning KPK demotes a repeating move below non-repeating win
        Board rep_kpk;
        rep_kpk.set_fen("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1");
        UndoState u1, u2, u3, u4;
        rep_kpk.make_move(Move(E6, D6, QUIET), u1);
        rep_kpk.make_move(Move(E8, D8, QUIET), u2);
        rep_kpk.make_move(Move(D6, E6, QUIET), u3);
        rep_kpk.make_move(Move(D8, E8, QUIET), u4);
        std::vector<tb::RootMove> ranked_rep;
        bool has_dtz_rep = false;
        bool rep_ok = tb::rank_root_moves(rep_kpk, ranked_rep, has_dtz_rep) &&
                      !ranked_rep.empty() && ranked_rep[0].move.to_uci() != "e6d6";
        check(rep_ok, "TB: Root DTZ repetition guard avoids repeating winning move (picked " +
                  (ranked_rep.empty() ? std::string("none") : ranked_rep[0].move.to_uci()) + ")");

        // Explicit searchmoves restriction must only pick from allowed list
        Board sp;
        sp.set_fen(Board::STARTPOS_FEN);
        SearchLimits sm_lim;
        sm_lim.max_depth = 4;
        sm_lim.silent = true;
        sm_lim.searchmoves.push_back(Move(A2, A3, QUIET));
        sm_lim.searchmoves.push_back(Move(H2, H3, QUIET));
        SearchResult r_sm = searcher.search(sp, sm_lim);
        std::string sm_uci = r_sm.best_move.to_uci();
        check(sm_uci == "a2a3" || sm_uci == "h2h3",
              "UCI: searchmoves restricts root search strictly to allowed moves (" + sm_uci + ")");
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

void test_smp_and_uci() {
    // 1. Threads=4 Lazy SMP concurrent TT probe/store
    {
        Searcher smp(16, 4);
        Board b;
        b.set_fen("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 0 5");
        SearchLimits lim;
        lim.max_depth = 7;
        lim.silent = true;
        SearchResult r1 = smp.search(b, lim);
        SearchResult r2 = smp.search(b, lim);
        MoveList legal;
        generate_legal(b, legal, false);
        bool legal1 = false, legal2 = false;
        for (int i = 0; i < legal.size(); ++i) {
            if (legal[i] == r1.best_move) legal1 = true;
            if (legal[i] == r2.best_move) legal2 = true;
        }
        check(legal1 && legal2 && r1.depth >= 7 && r2.depth >= 7 && r1.nodes > 0 && r2.nodes > 0,
              "SMP: Threads=4 Lazy SMP completes concurrent TT search cleanly");
    }

    // 2. Non-blocking UCI go infinite + isready + stop
    {
        UCIEngine uci;
        uci.handle_command("setoption name OwnBook value false");
        uci.handle_command("position startpos moves e2e4 e7e5");
        auto t0 = std::chrono::steady_clock::now();
        uci.handle_command("go infinite");
        auto go_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::steady_clock::now() - t0).count();
        uci.handle_command("isready");
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        uci.handle_command("stop");

        // Immediate go infinite -> stop race test
        uci.handle_command("go infinite");
        uci.handle_command("stop");
        check(go_ms < 250, "UCI: go infinite returns immediately without blocking stdin (" + std::to_string(go_ms) + " ms)");
    }

    // 3. UCI Ponder protocol: option advertisement, bestmove ... ponder ..., go ponder + ponderhit, go ponder + stop
    {
        UCIEngine uci;
        uci.handle_command("setoption name OwnBook value false");

        // 3a. uci advertises Ponder option
        std::ostringstream cap_uci;
        {
            std::streambuf* old = std::cout.rdbuf(cap_uci.rdbuf());
            uci.handle_command("uci");
            std::cout.rdbuf(old);
        }
        check(cap_uci.str().find("option name Ponder type check default false") != std::string::npos,
              "UCI: advertises Ponder check option");

        // 3b. Normal search emits bestmove <m> ponder <p>
        std::ostringstream cap_bm;
        {
            std::streambuf* old = std::cout.rdbuf(cap_bm.rdbuf());
            uci.handle_command("position startpos moves e2e4 e7e5 g1f3");
            uci.handle_command("go depth 5");
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            uci.handle_command("stop");
            std::cout.rdbuf(old);
        }
        std::string bm_out = cap_bm.str();
        check(bm_out.find("bestmove ") != std::string::npos && bm_out.find(" ponder ") != std::string::npos,
              "UCI: normal search emits bestmove with ponder move");

        // 3c. go ponder + ponderhit does not emit bestmove before ponderhit, then completes cleanly
        std::ostringstream cap_ph;
        bool early_bm = false;
        {
            std::streambuf* old = std::cout.rdbuf(cap_ph.rdbuf());
            uci.handle_command("position startpos moves e2e4 e7e5 g1f3 b8c6");
            uci.handle_command("go ponder movetime 80");
            std::this_thread::sleep_for(std::chrono::milliseconds(120));
            {
                std::lock_guard<std::mutex> io_lock(uci_io_mutex());
                early_bm = (cap_ph.str().find("bestmove ") != std::string::npos);
            }
            uci.handle_command("ponderhit");
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            uci.handle_command("stop");
            std::cout.rdbuf(old);
        }
        check(!early_bm && cap_ph.str().find("bestmove ") != std::string::npos,
              "UCI: go ponder waits past movetime until ponderhit, then emits bestmove");

        // 3d. go ponder on forced mate-in-1 must NOT emit bestmove until stop arrives
        std::ostringstream cap_mate;
        bool mate_early = false;
        {
            std::streambuf* old = std::cout.rdbuf(cap_mate.rdbuf());
            uci.handle_command("position fen 6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1");
            uci.handle_command("go ponder wtime 5000 btime 5000");
            std::this_thread::sleep_for(std::chrono::milliseconds(80));
            {
                std::lock_guard<std::mutex> io_lock(uci_io_mutex());
                mate_early = (cap_mate.str().find("bestmove ") != std::string::npos);
            }
            uci.handle_command("stop");
            std::cout.rdbuf(old);
        }
        check(!mate_early && cap_mate.str().find("bestmove e1e8") != std::string::npos,
              "UCI: go ponder on mate-in-1 holds bestmove until stop arrives");
    }
}

void test_regression_fixes() {
    // 1. KB vs KB insufficient material (same-colored bishops = draw, opposite-colored = not dead)
    {
        Board same_light, same_dark, opp_color;
        same_light.set_fen("4k3/8/8/3b4/8/8/4B3/4K3 w - - 0 1");  // d5 & e2 are both light squares
        same_dark.set_fen("4k3/8/8/2b5/8/8/3B4/4K3 w - - 0 1");   // c5 & d2 are both dark squares
        opp_color.set_fen("4k3/8/8/3b4/8/8/3B4/4K3 w - - 0 1");   // d5 (light) vs d2 (dark)
        check(same_light.is_insufficient_material() && same_dark.is_insufficient_material() && !opp_color.is_insufficient_material(),
              "Board: KB vs KB same-colored bishops is insufficient material, opposite-colored is not");
    }

    // 2. Long-game history (>1024 plies) repetition check safety
    {
        Board b;
        b.set_fen("4k3/8/8/8/8/8/8/4K2R w K - 0 1");
        std::vector<UndoState> undos(1200);
        Move moves[4] = {Move(H1, G1, QUIET), Move(E8, D8, QUIET), Move(G1, H1, QUIET), Move(D8, E8, QUIET)};
        bool rep_seen = false;
        for (int i = 0; i < 1200; ++i) {
            b.make_move(moves[i & 3], undos[i]);
            if (i >= 4 && b.is_repetition()) rep_seen = true;
        }
        for (int i = 1199; i >= 0; --i) {
            b.unmake_move(moves[i & 3], undos[i]);
        }
        check(rep_seen && !b.is_repetition(), "Board: is_repetition() handles >1024 ply history safely without overflow");
    }

    // 3. UCI info output includes seldepth
    {
        Searcher searcher(8);
        Board b;
        b.set_fen(Board::STARTPOS_FEN);
        SearchLimits lim;
        lim.max_depth = 4;
        lim.silent = false;

        std::ostringstream cap;
        std::streambuf* old_buf = std::cout.rdbuf(cap.rdbuf());
        searcher.search(b, lim);
        std::cout.rdbuf(old_buf);

        std::string out = cap.str();
        check(out.find("info depth ") != std::string::npos && out.find(" seldepth ") != std::string::npos,
              "UCI: info output emits seldepth alongside depth");
    }

    // 4. Malformed UCI integer options do not throw/crash
    {
        UCIEngine uci;
        bool safe = true;
        try {
            uci.handle_command("setoption name Hash value not_a_number");
            uci.handle_command("setoption name Threads value 999999999999999999");
            uci.handle_command("setoption name MultiPV value abc");
            uci.handle_command("setoption name SyzygyProbeDepth value xyz");
            uci.handle_command("setoption name SyzygyProbeLimit value !!");
            uci.handle_command("setoption name Move Overhead value oops");
        } catch (...) {
            safe = false;
        }
        check(safe, "UCI: Malformed integer setoption values are safely ignored without crashing");
    }

    // 5. Runtime NNUE reload invalidates Finny table cache
    {
        auto net_a = std::make_unique<nnue::Network>();
        auto net_b = std::make_unique<nnue::Network>();
        net_a->num_king_buckets = 8;
        net_a->mirrored = true;
        net_a->loaded = true;
        net_a->ft_weights.assign(static_cast<size_t>(8) * nnue::BASE_INPUT_SIZE * nnue::HIDDEN_SIZE, 0);
        net_b->num_king_buckets = 8;
        net_b->mirrored = true;
        net_b->loaded = true;
        net_b->ft_weights.assign(static_cast<size_t>(8) * nnue::BASE_INPUT_SIZE * nnue::HIDDEN_SIZE, 0);
        for (int i = 0; i < nnue::HIDDEN_SIZE; ++i) {
            net_a->ft_biases[i] = 30;
            net_b->ft_biases[i] = 90;
        }
        for (int b = 0; b < nnue::OUTPUT_BUCKETS; ++b) {
            for (int i = 0; i < nnue::HIDDEN_SIZE; ++i) {
                net_a->out_weights[b][i] = 4;
                net_b->out_weights[b][i] = -6;
            }
        }
        const std::string p_a = temp_file("aegis_reload_a.nnue");
        const std::string p_b = temp_file("aegis_reload_b.nnue");
        bool ok_io = nnue::save_network(p_a, *net_a) && nnue::save_network(p_b, *net_b);
        auto st = std::make_unique<nnue::AccumulatorStack>();
        Board sp;
        sp.set_fen(Board::STARTPOS_FEN);
        bool reload_ok = ok_io && nnue::load_network(p_a);
        if (reload_ok) {
            st->refresh(sp, 0);
            int ev_a = st->evaluate(sp, 0);
            reload_ok = (ev_a == nnue::evaluate_direct(sp)) && nnue::load_network(p_b);
            if (reload_ok) {
                st->refresh(sp, 0);
                int ev_b = st->evaluate(sp, 0);
                reload_ok = (ev_b == nnue::evaluate_direct(sp)) && (ev_b != ev_a);
            }
        }
        std::remove(p_a.c_str());
        std::remove(p_b.c_str());
        check(reload_ok, "NNUE: Runtime load_network() invalidates Finny table cache across network reloads");
    }

    // 6. Multi-threaded MultiPV=3 preserves all 3 lines and consistent best_move
    {
        Searcher smp_mpv(16, 4);
        smp_mpv.set_multipv(3);
        Board b;
        b.set_fen("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1");
        SearchLimits lim;
        lim.max_depth = 5;
        lim.silent = true;
        SearchResult res = smp_mpv.search(b, lim);
        bool ok = (res.multipv_lines.size() == 3) &&
                  (res.best_move == res.multipv_lines[0].move) &&
                  (res.multipv_lines[0].move.to_uci() == "e1e8");
        check(ok, "SMP: Threads=4 with MultiPV=3 preserves all 3 lines and consistent bestmove");
    }

    // 7. TT TB-win ply normalization & same-key best_move backfill
    {
        int ply_sc = tb::SCORE_TB_WIN - 12;
        int stored = TranspositionTable::score_to_tt(ply_sc, 12);
        int restored = TranspositionTable::score_from_tt(stored, 5);
        bool tb_norm_ok = (stored == tb::SCORE_TB_WIN) && (restored == tb::SCORE_TB_WIN - 5);

        TranspositionTable tt(1);
        Key k = 0xCAFEBABE12345678ULL;
        tt.store(k, 10, 42, TT_UPPER, Move{}, 0);
        tt.store(k, 8, 55, TT_LOWER, Move(E2, E4, DOUBLE_PAWN_PUSH), 0);
        TTEntry e{};
        bool bf_ok = tt.probe(k, e) && e.depth == 10 && e.score == 42 && e.flag == TT_UPPER &&
                     e.best_move == Move(E2, E4, DOUBLE_PAWN_PUSH);
        check(tb_norm_ok && bf_ok, "TT: TB score ply normalization and same-key best_move backfill work cleanly");
    }

    // 8. KPK at halfmove_clock=70 must not falsely demote winning king moves to Cursed Win
    {
        Board kpk_hmc;
        kpk_hmc.set_fen("4k3/8/4K3/4P3/8/8/8/8 w - - 70 60");
        std::vector<tb::RootMove> ranked;
        bool has_dtz = false;
        bool ok = tb::rank_root_moves(kpk_hmc, ranked, has_dtz) &&
                  !ranked.empty() && ranked[0].wdl == tb::WDL_WIN &&
                  ranked[0].score > tb::SCORE_TB_WIN - 500;
        check(ok, "Endgame: Built-in KPK at hmc=70 preserves WDL_WIN without false rule-50 demotion");
    }

    // 9. Checkmate delivered on halfmove_clock=99 -> 100 takes precedence over 50-move draw
    {
        Searcher searcher(8);
        searcher.set_fifty_move_rule(true);
        Board b;
        b.set_fen("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 99 60");
        SearchLimits lim;
        lim.max_depth = 4;
        lim.silent = true;
        SearchResult res = searcher.search(b, lim);
        check(res.best_move.to_uci() == "e1e8" && res.score > SCORE_MATE_IN_MAX,
              "Endgame: Checkmate on ply 100 (Re8#) overrides 50-move draw (" +
                  res.best_move.to_uci() + ", score " + std::to_string(res.score) + ")");
    }

    // 10. Bare-king KBNvK mop-up prefers driving enemy king toward the bishop-colored corner
    {
        bool prev_nnue = nnue::is_enabled();
        nnue::set_enabled(false);
        Searcher searcher(8);
        SearchLimits lim;
        lim.max_depth = 2;
        lim.silent = true;
        // Light-squared bishop on d5: a8 is light (mating corner), h8 is dark (wrong corner)
        Board right_corner, wrong_corner;
        right_corner.set_fen("k7/8/2K5/3B4/4N3/8/8/8 w - - 0 1");
        wrong_corner.set_fen("7k/8/5K2/3B4/4N3/8/8/8 w - - 0 1");
        SearchResult r_good = searcher.search(right_corner, lim);
        searcher.clear_tt();
        SearchResult r_bad = searcher.search(wrong_corner, lim);
        nnue::set_enabled(prev_nnue);
        check(r_good.score > r_bad.score + 50,
              "Endgame: KBNvK mop-up prefers bishop-colored corner (" +
                  std::to_string(r_good.score) + " vs " + std::to_string(r_bad.score) + ")");
    }

    // 11. Built-in KPK on 7th rank promotes safely to Queen instead of shuffling king
    {
        Searcher searcher(8);
        SearchLimits lim;
        lim.max_depth = 6;
        lim.silent = true;
        Board kpk7;
        kpk7.set_fen("k7/4P3/4K3/8/8/8/8/8 w - - 0 1");
        SearchResult res = searcher.search(kpk7, lim);
        check(res.best_move.to_uci() == "e7e8q" && res.score > tb::SCORE_TB_WIN - 500,
              "Endgame: Built-in KPK 7th-rank promotes to Queen (" + res.best_move.to_uci() + ")");
    }

    // 12. Transactional FEN parsing & strict validation (invalid FEN leaves board untouched)
    {
        Board b;
        b.set_fen(Board::STARTPOS_FEN);
        const std::string orig_fen = b.to_fen();
        const Key orig_hash = b.hash();

        bool rejected_all =
            !b.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQ1BNR w KQkq - 0 1") && // missing White king
            !b.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBKKBNR w KQkq - 0 1") && // two White kings
            !b.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkx - 0 1") && // invalid castling char
            !b.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KK - 0 1") &&   // duplicate castling char
            !b.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - e3 0 1") &&   // wrong EP rank for WTM
            !b.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b - e6 0 1") &&   // wrong EP rank for BTM
            !b.set_fen("Pnbqkbnr/pppppppp/8/8/8/8/1PPPPPPP/RNBQKBNR w - - 0 1") &&    // pawn on rank 8
            !b.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - -1 1") &&   // negative halfmove
            !b.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 0") &&    // fullmove < 1
            !b.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - abc 1");    // non-numeric halfmove

        bool unchanged = (b.to_fen() == orig_fen) && (b.hash() == orig_hash);
        check(rejected_all && unchanged,
              "Board: Transactional set_fen rejects malformed FENs and preserves previous board state");
    }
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
    test_smp_and_uci();
    test_regression_fixes();

    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed.\n";
    return g_failed == 0 ? 0 : 1;
}
