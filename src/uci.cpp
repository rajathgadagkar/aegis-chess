#include "uci.hpp"
#include "bitboard.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include "tb.hpp"
#include "zobrist.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <sstream>
#include <vector>

namespace chess {

UCIEngine::UCIEngine() {
    attacks::init();
    zobrist::init();
    tb::init();
    board_.set_fen(Board::STARTPOS_FEN);
    book_.init();
    if (nnue::load_network("networks/aegis-v4.nnue") ||
        nnue::load_network("networks/aegis-v3.nnue") ||
        nnue::load_network("networks/aegis-v1.nnue")) {
        nnue::set_enabled(true);
    }
}

bool UCIEngine::apply_uci_move(const std::string& move_str) {
    MoveList legal;
    generate_legal(board_, legal, false);
    for (int i = 0; i < legal.size(); ++i) {
        if (legal[i].to_uci() == move_str) {
            UndoState undo;
            board_.make_move(legal[i], undo);
            return true;
        }
    }
    return false;
}

void UCIEngine::handle_position(const std::string& args) {
    std::istringstream iss(args);
    std::string token;
    if (!(iss >> token)) return;

    if (token == "startpos") {
        board_.set_fen(Board::STARTPOS_FEN);
        iss >> token; // possibly "moves"
    } else if (token == "fen") {
        std::string fen;
        while (iss >> token && token != "moves") {
            if (!fen.empty()) fen += ' ';
            fen += token;
        }
        board_.set_fen(fen);
    }

    if (token == "moves") {
        std::string mv;
        while (iss >> mv) {
            apply_uci_move(mv);
        }
    }
}

void UCIEngine::handle_go(const std::string& args) {
    std::istringstream iss(args);
    std::string token;
    SearchLimits limits;
    bool depth_specified = false;

    while (iss >> token) {
        if (token == "perft") {
            int depth = 1;
            iss >> depth;
            auto t0 = std::chrono::steady_clock::now();
            uint64_t nodes = perft_divide(board_, depth);
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
            uint64_t nps = (nodes * 1000ULL) / static_cast<uint64_t>(std::max<int64_t>(1, ms));
            std::cout << "Time: " << ms << " ms (" << nps << " nps)\n";
            return;
        } else if (token == "depth") {
            iss >> limits.max_depth;
            depth_specified = true;
        } else if (token == "movetime") {
            iss >> limits.movetime_ms;
        } else if (token == "wtime") {
            iss >> limits.wtime_ms;
        } else if (token == "btime") {
            iss >> limits.btime_ms;
        } else if (token == "winc") {
            iss >> limits.winc_ms;
        } else if (token == "binc") {
            iss >> limits.binc_ms;
        } else if (token == "movestogo") {
            iss >> limits.movestogo;
        } else if (token == "nodes") {
            iss >> limits.max_nodes;
        } else if (token == "infinite") {
            limits.infinite = true;
        }
    }

    if (own_book_ && !depth_specified && limits.max_nodes == 0 && !limits.infinite) {
        Move bm = book_.probe(board_, book_best_move_);
        if (!bm.is_null()) {
            std::cout << "info string book move\n"
                      << "bestmove " << bm.to_uci() << std::endl;
            return;
        }
    }

    if (!depth_specified && limits.movetime_ms == 0 && limits.wtime_ms == 0 &&
        limits.btime_ms == 0 && limits.max_nodes == 0 && !limits.infinite) {
        limits.max_depth = 6;
    }

    SearchResult res = searcher_.search(board_, limits);
    std::cout << "bestmove " << res.best_move.to_uci() << std::endl;
}

void UCIEngine::handle_setoption(const std::string& args) {
    std::istringstream iss(args);
    std::string token, name, value;
    bool reading_name = false;
    bool reading_value = false;
    while (iss >> token) {
        if (token == "name") {
            reading_name = true;
            reading_value = false;
        } else if (token == "value") {
            reading_name = false;
            reading_value = true;
        } else if (reading_name) {
            if (!name.empty()) name += ' ';
            name += token;
        } else if (reading_value) {
            if (!value.empty()) value += ' ';
            value += token;
        }
    }
    if (name == "Hash" && !value.empty()) {
        size_t mb = static_cast<size_t>(std::clamp(std::stoi(value), 1, 1024));
        searcher_.resize_tt(mb);
    } else if (name == "Threads" && !value.empty()) {
        int t = std::clamp(std::stoi(value), 1, 64);
        searcher_.set_threads(t);
    } else if (name == "UseNNUE" && !value.empty()) {
        bool en = (value == "true" || value == "True" || value == "1");
        nnue::set_enabled(en);
        searcher_.clear_tt();
    } else if (name == "EvalFile" && !value.empty()) {
        if (nnue::load_network(value)) {
            nnue::set_enabled(true);
            searcher_.clear_tt();
        } else {
            std::cout << "info string Failed to load NNUE file: " << value << std::endl;
        }
    } else if (name == "OwnBook" && !value.empty()) {
        own_book_ = (value == "true" || value == "True" || value == "1");
    } else if (name == "BookBestMove" && !value.empty()) {
        book_best_move_ = (value == "true" || value == "True" || value == "1");
    } else if (name == "BookFile") {
        if (value.empty() || value == "<empty>") {
            book_.clear_external();
        } else if (book_.load_file(value)) {
            std::cout << "info string Loaded opening book: " << value
                      << " (" << book_.external_entry_count() << " entries)" << std::endl;
        } else {
            std::cout << "info string Failed to load opening book: " << value << std::endl;
        }
    } else if (name == "SyzygyPath") {
        tb::set_path(value == "<empty>" ? "" : value);
        if (!tb::path().empty()) {
            std::cout << "info string Tablebase path set: " << tb::path()
                      << " (" << tb::loaded_tables() << " external tables + built-in KPK bitbase)" << std::endl;
        }
    } else if (name == "SyzygyProbeDepth" && !value.empty()) {
        searcher_.set_tb_probe_depth(std::clamp(std::stoi(value), 1, 64));
    } else if (name == "FiftyMoveRule" && !value.empty()) {
        bool en = (value == "true" || value == "True" || value == "1");
        searcher_.set_fifty_move_rule(en);
        tb::set_rule50(en);
        searcher_.clear_tt();
    }
}

void UCIEngine::handle_bench() {
    static const std::vector<std::string> BENCH_FENS = {
        Board::STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8"
    };

    searcher_.clear_tt();
    uint64_t total_nodes = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (const auto& fen : BENCH_FENS) {
        Board b;
        b.set_fen(fen);
        SearchLimits lim;
        lim.max_depth = 6;
        lim.silent = true;
        SearchResult r = searcher_.search(b, lim);
        total_nodes += r.nodes;
    }

    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
    uint64_t nps = (total_nodes * 1000ULL) / static_cast<uint64_t>(std::max<int64_t>(1, ms));
    std::cout << total_nodes << " nodes " << nps << " nps (" << ms << " ms)" << std::endl;
}

void UCIEngine::handle_command(const std::string& line) {
    std::istringstream iss(line);
    std::string cmd;
    if (!(iss >> cmd)) return;

    std::string rest;
    std::getline(iss, rest);

    if (cmd == "uci") {
        std::cout << "id name " << ENGINE_NAME << " " << ENGINE_VERSION << "\n"
                  << "id author " << ENGINE_AUTHOR << "\n"
                  << "option name Hash type spin default 32 min 1 max 1024\n"
                  << "option name Threads type spin default 1 min 1 max 64\n"
                  << "option name UseNNUE type check default true\n"
                  << "option name EvalFile type string default networks/aegis-v4.nnue\n"
                  << "option name OwnBook type check default true\n"
                  << "option name BookBestMove type check default false\n"
                  << "option name BookFile type string default <empty>\n"
                  << "option name SyzygyPath type string default <empty>\n"
                  << "option name SyzygyProbeDepth type spin default 1 min 1 max 64\n"
                  << "option name FiftyMoveRule type check default true\n"
                  << "uciok" << std::endl;
    } else if (cmd == "isready") {
        std::cout << "readyok" << std::endl;
    } else if (cmd == "ucinewgame") {
        searcher_.clear_tt();
        board_.set_fen(Board::STARTPOS_FEN);
    } else if (cmd == "position") {
        handle_position(rest);
    } else if (cmd == "go") {
        handle_go(rest);
    } else if (cmd == "setoption") {
        handle_setoption(rest);
    } else if (cmd == "stop") {
        searcher_.stop();
    } else if (cmd == "d") {
        std::cout << board_.pretty() << "Static eval (HCE): " << evaluate(board_) << " cp";
        if (nnue::is_loaded()) {
            std::cout << " | NNUE: " << nnue::evaluate_direct(board_) << " cp"
                      << (nnue::is_enabled() ? " [active]" : " [loaded]");
        }
        tb::WDL wdl = tb::probe_wdl(board_);
        if (wdl != tb::WDL_NONE) {
            std::cout << " | TB: " << (wdl == tb::WDL_WIN ? "WIN" : (wdl == tb::WDL_LOSS ? "LOSS" : "DRAW"));
        }
        std::cout << "\n";
    } else if (cmd == "bench") {
        handle_bench();
    }
}

void UCIEngine::loop() {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "quit") break;
        handle_command(line);
    }
}

} // namespace chess
