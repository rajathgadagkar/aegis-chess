#include "uci.hpp"
#include "bitboard.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include "tb.hpp"
#include "zobrist.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <vector>

namespace chess {

namespace {

bool parse_int_safe(const std::string& s, int& out) {
    try {
        size_t pos = 0;
        int v = std::stoi(s, &pos);
        if (pos == 0) return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

std::string g_exe_dir;

// Resolve a relative resource path: try the working directory first, then the binary's directory.
std::string resolve_resource(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (path.empty() || fs::path(path).is_absolute() || fs::exists(path, ec)) return path;
    if (!g_exe_dir.empty()) {
        fs::path alt = fs::path(g_exe_dir) / path;
        if (fs::exists(alt, ec)) return alt.string();
    }
    return path;
}

} // namespace

void UCIEngine::set_exe_dir(const char* argv0) {
    if (!argv0 || !*argv0) return;
    std::filesystem::path p(argv0);
    if (!p.has_parent_path()) return;
    g_exe_dir = p.parent_path().string();
}

UCIEngine::UCIEngine() {
    attacks::init();
    zobrist::init();
    tb::init();
    board_.set_fen(Board::STARTPOS_FEN);
    book_.init();
    if (!book_.load_file(resolve_resource("books/Cerebellum3Merge.bin"))) {
        book_.load_file(resolve_resource("books/aegis-book.bin"));
    }
    bool net_ok = false;
    for (const char* name : {"aegis-v14", "aegis-v13", "aegis-v12", "aegis-v11", "aegis-v10", "aegis-v9", "aegis-v8",
                             "aegis-v7", "aegis-v6", "aegis-v5", "aegis-v4", "aegis-v3", "aegis-v1"}) {
        if (nnue::load_network(resolve_resource(std::string("networks/") + name + ".nnue"))) {
            net_ok = true;
            break;
        }
    }
    if (net_ok) {
        nnue::set_enabled(true);
    } else {
        std::cerr << "WARNING: no NNUE network found (looked in ./networks and next to the binary); "
                     "falling back to the much weaker handcrafted eval." << std::endl;
    }
}

UCIEngine::~UCIEngine() {
    stop_and_join();
}

void UCIEngine::join_search() {
#if !defined(__EMSCRIPTEN__)
    if (search_thread_.joinable()) {
        search_thread_.join();
    }
#endif
}

void UCIEngine::stop_and_join() {
    searcher_.stop();
    join_search();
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
    stop_and_join();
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
        if (!board_.set_fen(fen)) {
            return;
        }
    } else {
        return;
    }

    if (token == "moves") {
        std::string mv;
        while (iss >> mv) {
            if (!apply_uci_move(mv)) {
                break;
            }
        }
    }
}

void UCIEngine::handle_go(const std::string& args) {
    stop_and_join();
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
        } else if (token == "ponder") {
            limits.ponder = true;
        } else if (token == "searchmoves") {
            MoveList legal;
            generate_legal(board_, legal, false);
            std::string mv_str;
            while (iss >> mv_str) {
                for (int i = 0; i < legal.size(); ++i) {
                    if (legal[i].to_uci() == mv_str) {
                        if (std::find(limits.searchmoves.begin(), limits.searchmoves.end(), legal[i]) ==
                            limits.searchmoves.end()) {
                            limits.searchmoves.push_back(legal[i]);
                        }
                        break;
                    }
                }
            }
        }
    }

    if (own_book_ && !depth_specified && limits.max_nodes == 0 && !limits.infinite && !limits.ponder &&
        limits.searchmoves.empty() && board_.fullmove_number() <= book_depth_) {
        Move bm = book_.probe(board_, book_best_move_);
        if (!bm.is_null()) {
            std::cout << "info string book move\n"
                      << "bestmove " << bm.to_uci() << std::endl;
            return;
        }
    }

    if (!depth_specified && limits.movetime_ms == 0 && limits.wtime_ms == 0 &&
        limits.btime_ms == 0 && limits.max_nodes == 0 && !limits.infinite && !limits.ponder) {
        limits.max_depth = 6;
    }

    auto format_bestmove = [&](Board& b, const SearchResult& res) -> std::string {
        std::string out = "bestmove " + res.best_move.to_uci();
        Move pm{};
        if (res.pv.size() >= 2 && !res.pv[1].is_null()) {
            pm = res.pv[1];
        } else if (!res.best_move.is_null()) {
            pm = searcher_.probe_ponder_move(b, res.best_move);
        }
        if (!pm.is_null()) {
            out += " ponder " + pm.to_uci();
        }
        return out;
    };

#if !defined(__EMSCRIPTEN__)
    searcher_.arm_search(limits.ponder);
    Board search_board = board_;
    search_thread_ = std::thread([this, search_board, limits, format_bestmove]() mutable {
        SearchResult res = searcher_.search(search_board, limits);
        std::string line = format_bestmove(search_board, res);
        std::lock_guard<std::mutex> io_lock(uci_io_mutex());
        std::cout << line << std::endl;
    });
#else
    SearchResult res = searcher_.search(board_, limits);
    std::cout << format_bestmove(board_, res) << std::endl;
#endif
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
    int parsed = 0;
    if (name == "Clear Hash") {
        searcher_.clear_tt();
    } else if (name == "Hash" && parse_int_safe(value, parsed)) {
        size_t mb = static_cast<size_t>(std::clamp(parsed, 1, 65536));
        searcher_.resize_tt(mb);
    } else if (name == "Threads" && parse_int_safe(value, parsed)) {
        int t = std::clamp(parsed, 1, 64);
        searcher_.set_threads(t);
    } else if (name == "MultiPV" && parse_int_safe(value, parsed)) {
        int mpv = std::clamp(parsed, 1, 256);
        searcher_.set_multipv(mpv);
    } else if (name == "UseNNUE" && !value.empty()) {
        bool en = (value == "true" || value == "True" || value == "1");
        nnue::set_enabled(en);
        searcher_.clear_tt();
    } else if (name == "EvalFile" && !value.empty()) {
        if (nnue::load_network(resolve_resource(value))) {
            nnue::set_enabled(true);
            searcher_.clear_tt();
        } else {
            std::cout << "info string Failed to load NNUE file: " << value << std::endl;
        }
    } else if (name == "EvalFileSmall") {
        if (value.empty() || value == "<empty>") {
            nnue::clear_small_network();
            searcher_.clear_tt();
        } else if (nnue::load_small_network(resolve_resource(value))) {
            searcher_.clear_tt();
        } else {
            std::cout << "info string Failed to load small NNUE file: " << value << std::endl;
        }
    } else if (name == "SmallNetThreshold" && parse_int_safe(value, parsed)) {
        searcher_.set_small_net_threshold(std::clamp(parsed, 0, 3000));
        searcher_.clear_tt();
    } else if (name == "OwnBook" && !value.empty()) {
        own_book_ = (value == "true" || value == "True" || value == "1");
    } else if (name == "BookBestMove" && !value.empty()) {
        book_best_move_ = (value == "true" || value == "True" || value == "1");
    } else if (name == "BookDepth" && parse_int_safe(value, parsed)) {
        book_depth_ = std::clamp(parsed, 1, 100);
    } else if (name == "BookFile") {
        if (value.empty() || value == "<empty>") {
            book_.clear_external();
        } else if (book_.load_file(resolve_resource(value))) {
            std::cout << "info string Loaded opening book: " << value
                      << " (" << book_.external_entry_count() << " entries)" << std::endl;
        } else {
            std::cout << "info string Failed to load opening book: " << value << std::endl;
        }
    } else if (name == "SyzygyPath") {
        tb::set_path(value == "<empty>" ? "" : value);
        if (!tb::path().empty()) {
            std::cout << "info string Tablebase path set: " << tb::path()
                      << " (" << tb::loaded_tables() << " external files, up to "
                      << tb::max_pieces() << "-piece + built-in KPK bitbase)" << std::endl;
        }
    } else if (name == "SyzygyProbeDepth" && parse_int_safe(value, parsed)) {
        searcher_.set_tb_probe_depth(std::clamp(parsed, 1, 64));
    } else if (name == "SyzygyProbeLimit" && parse_int_safe(value, parsed)) {
        searcher_.set_tb_probe_limit(std::clamp(parsed, 0, 7));
    } else if (name == "FiftyMoveRule" && !value.empty()) {
        bool en = (value == "true" || value == "True" || value == "1");
        searcher_.set_fifty_move_rule(en);
        tb::set_rule50(en);
        searcher_.clear_tt();
    } else if ((name == "Move Overhead" || name == "MoveOverhead") && parse_int_safe(value, parsed)) {
        searcher_.set_move_overhead(std::clamp(parsed, 0, 5000));
    } else if (name == "Ponder" && !value.empty()) {
        ponder_ = (value == "true" || value == "True" || value == "1");
#ifdef AEGIS_TUNE
    } else if (parse_int_safe(value, parsed) && params::set_tunable(name, parsed)) {
        if (name == "LMRBase" || name == "LMRDiv") {
            rebuild_lmr_table();
        }
#endif
    }
}

void UCIEngine::handle_bench(int depth) {
    static const std::vector<std::string> BENCH_FENS = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "r2qkb1r/1ppp1ppp/p1n2n2/4p3/B3P1b1/5N2/PPPP1PPP/RNBQ1RK1 w kq - 2 5",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 0 5",
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 7",
        "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R b KQkq - 0 5",
        "r2q1rk1/1b1nbppp/p2ppn2/1p4B1/3NP3/2N2Q2/PPP2PPP/2KR1B1R w - - 4 11",
        "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 2 9",
        "r2qk2r/ppp2ppp/2n1bn2/2bpp3/4P3/1BP2N2/PP1P1PPP/RNBQ1RK1 w kq - 0 7",
        "r1b2rk1/2q1bppp/p2ppn2/1p4B1/3NPP2/2N2Q2/PPP3PP/R4RK1 w - - 0 12",
        "2r2rk1/1bqnbpp1/1p1ppn1p/p7/2PP4/1PN1PN2/PBQ2PPP/2RR2K1 w - - 0 14",
        "r4rk1/pbpnqppp/1p2pn2/3p4/2PP4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 9",
        "2rr2k1/1p1nbppp/p2ppn2/q7/3NP3/2N1B3/PPPQ1PPP/2KR1B1R w - - 4 13",
        "r1b1k2r/pp1n1ppp/2pbpn2/q7/2PP4/2N2NP1/PP2PPBP/R1BQ1RK1 b kq - 2 8",
        "r2q1rk1/pp2bppp/2n1bn2/3p4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 4 10",
        "3r2k1/pp1b1ppp/1qn1p3/3pP3/3P4/P2B1N2/1P2QPPP/2R2RK1 w - - 3 18",
        "r3r1k1/pp1n1ppp/2pb1q2/3p4/3P4/2NB1N2/PPQ2PPP/R3R1K1 w - - 2 14",
        "2r1r1k1/1p1q1ppp/p2p1n2/3Pp3/1P2P3/P1N2Q2/5PPP/2R1R1K1 w - - 0 21",
        "r2q1rk1/1p1bbppp/p1np1n2/4p3/4P3/1NN1BP2/PPPQ2PP/2KR1B1R w - - 2 11",
        "r1b2rk1/pp1nqppp/2p1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 9",
        "2r2rk1/pp2bppp/1qn1pn2/3p4/3P4/1PN1PN2/PB2BPPP/2RQ1RK1 w - - 4 13",
        "r4rk1/1bq1bppp/p1nppn2/1p6/3NP3/1BN1BP2/PPPQ2PP/R4RK1 w - - 2 12",
        "1r3rk1/2q2ppp/p2pb3/2p1p3/2P1P3/2NPB3/PPQ2PPP/R4RK1 w - - 0 16",
        "3r1rk1/pp3ppp/2n1b3/2qpP3/3P4/2P2N2/PP2QPPP/R3R1K1 w - - 0 17",
        "r1bq1rk1/1p2bppp/p1n1p3/3pP3/3P4/2NB1N2/PP3PPP/R1BQ1RK1 w - - 0 11",
        "r2q1rk1/pp1nbppp/2p1pn2/3p2B1/2PP4/2N1PN2/PP2BPPP/R2Q1RK1 w - - 4 10",
        "4r1k1/1p3ppp/p1n5/3p4/3P4/P1N2P2/1P4PP/4R1K1 w - - 0 25",
        "8/5pk1/6p1/3p3p/3P3P/5PP1/5K2/8 w - - 0 38",
        "8/p4pk1/1p4p1/2p4p/2P4P/1P4P1/P4PK1/8 w - - 0 35",
        "4r3/1p3pkp/p5p1/3p4/3P4/1P2R1P1/P4P1P/6K1 w - - 0 30",
        "8/1p3k2/p1p2p2/P1P2Pp1/1P4P1/4K3/8/8 w - - 0 42",
        "2r3k1/5ppp/p3p3/1p1pP3/3P4/P1R2P2/1P4PP/6K1 w - - 0 28",
        "8/2p2k2/1p1p1p2/pP1P1P2/P3K3/8/8/8 w - - 0 45",
        "r3k2r/1bqn1ppp/p2ppn2/1p4B1/3NP3/2N2Q2/PPP2PPP/2KR1B1R w kq - 2 11",
        "r1bqk2r/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQK2R w KQkq - 0 7",
        "r2qk2r/pp1bbppp/2n1pn2/2pp4/3P4/2P1PN2/PP1NBPPP/R1BQ1RK1 w kq - 2 8"
    };

    int bench_depth = std::clamp(depth, 1, 32);
    searcher_.clear_tt();
    uint64_t total_nodes = 0;
    uint64_t total_small_evals = 0;
    uint64_t total_big_evals = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (const auto& fen : BENCH_FENS) {
        Board b;
        b.set_fen(fen);
        searcher_.clear_tt();
        SearchLimits lim;
        lim.max_depth = bench_depth;
        lim.silent = true;
        SearchResult r = searcher_.search(b, lim);
        total_nodes += r.nodes;
        total_small_evals += r.small_evals;
        total_big_evals += r.big_evals;
    }

    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
    uint64_t nps = (total_nodes * 1000ULL) / static_cast<uint64_t>(std::max<int64_t>(1, ms));
    std::cout << total_nodes << " nodes " << nps << " nps (" << ms << " ms)";
    if (nnue::is_small_loaded() && (total_small_evals + total_big_evals) > 0) {
        uint64_t tot = total_small_evals + total_big_evals;
        double pct = (100.0 * static_cast<double>(total_small_evals)) / static_cast<double>(tot);
        std::cout << " [SmallNet: " << total_small_evals << "/" << tot << " (" << pct << "%)]";
    }
    std::cout << std::endl;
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
                  << "option name Hash type spin default 32 min 1 max 65536\n"
                  << "option name Clear Hash type button\n"
                  << "option name Threads type spin default 1 min 1 max 64\n"
                  << "option name MultiPV type spin default 1 min 1 max 256\n"
                  << "option name UseNNUE type check default true\n"
                  << "option name EvalFile type string default networks/aegis-v14.nnue\n"
                  << "option name EvalFileSmall type string default <empty>\n"
                  << "option name SmallNetThreshold type spin default 650 min 0 max 3000\n"
                  << "option name OwnBook type check default true\n"
                  << "option name BookBestMove type check default false\n"
                  << "option name BookDepth type spin default 40 min 1 max 100\n"
                  << "option name BookFile type string default books/Cerebellum3Merge.bin\n"
                  << "option name SyzygyPath type string default <empty>\n"
                  << "option name SyzygyProbeDepth type spin default 1 min 1 max 64\n"
                  << "option name SyzygyProbeLimit type spin default 7 min 0 max 7\n"
                  << "option name FiftyMoveRule type check default true\n"
                  << "option name Move Overhead type spin default 25 min 0 max 5000\n"
                  << "option name Ponder type check default false\n";
#ifdef AEGIS_TUNE
        for (const auto& p : params::all_tunables()) {
            std::cout << "option name " << p.name << " type spin default " << p.default_val
                      << " min " << p.min_val << " max " << p.max_val << "\n";
        }
#endif
        if (!nnue::is_enabled()) {
            std::cout << "info string WARNING: NNUE network not loaded - using weak handcrafted eval" << std::endl;
        }
        std::cout << "uciok" << std::endl;
    } else if (cmd == "isready") {
        std::lock_guard<std::mutex> io_lock(uci_io_mutex());
        std::cout << "readyok" << std::endl;
    } else if (cmd == "ucinewgame") {
        stop_and_join();
        searcher_.clear_tt();
        board_.set_fen(Board::STARTPOS_FEN);
    } else if (cmd == "position") {
        stop_and_join();
        handle_position(rest);
    } else if (cmd == "go") {
        handle_go(rest);
    } else if (cmd == "ponderhit") {
        searcher_.ponderhit();
    } else if (cmd == "setoption") {
        stop_and_join();
        handle_setoption(rest);
    } else if (cmd == "stop") {
        stop_and_join();
    } else if (cmd == "d") {
        stop_and_join();
        std::cout << board_.pretty() << "Static eval (HCE): " << evaluate(board_) << " cp";
        if (nnue::is_loaded()) {
            std::cout << " | NNUE: " << nnue::evaluate_direct(board_) << " cp"
                      << (nnue::is_enabled() ? " [active]" : " [loaded]");
        }
        if (nnue::is_small_loaded()) {
            std::cout << " | SmallNNUE: " << nnue::evaluate_direct_small(board_) << " cp";
        }
        tb::WDL wdl = tb::probe_wdl(board_);
        if (wdl != tb::WDL_NONE) {
            const char* wdl_str = "DRAW";
            if (wdl == tb::WDL_WIN) wdl_str = "WIN";
            else if (wdl == tb::WDL_CURSED_WIN) wdl_str = "CURSED WIN";
            else if (wdl == tb::WDL_BLESSED_LOSS) wdl_str = "BLESSED LOSS";
            else if (wdl == tb::WDL_LOSS) wdl_str = "LOSS";
            std::cout << " | TB: " << wdl_str;
            int dtz = tb::probe_dtz(board_);
            if (dtz >= 0) std::cout << " (DTZ " << dtz << ")";
        }
        std::cout << "\n";
    } else if (cmd == "bench") {
        stop_and_join();
        int depth = 12;
        std::istringstream bss(rest);
        bss >> depth;
        handle_bench(depth);
#ifdef AEGIS_TUNE
    } else if (cmd == "spsa") {
        for (const auto& p : params::all_tunables()) {
            std::cout << p.name << "," << *p.ptr << "," << p.min_val << "," << p.max_val << "," << p.step << "\n";
        }
#endif
    }
}

void UCIEngine::loop() {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "quit") {
            stop_and_join();
            break;
        }
        handle_command(line);
    }
    stop_and_join();
}

} // namespace chess
