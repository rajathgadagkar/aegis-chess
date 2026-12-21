#pragma once

#include "board.hpp"
#include "book.hpp"
#include "search.hpp"
#include <string>
#if !defined(__EMSCRIPTEN__)
#include <thread>
#endif

namespace chess {

class UCIEngine {
public:
    UCIEngine();
    ~UCIEngine();
    void loop();
    void handle_command(const std::string& line);

    // Directory of the running binary (from argv[0]); used to find networks/ and books/ when the
    // GUI launches the engine with a different working directory.
    static void set_exe_dir(const char* argv0);

    static constexpr const char* ENGINE_NAME = "AegisChess";
    static constexpr const char* ENGINE_VERSION = "5.3.0";
    static constexpr const char* ENGINE_AUTHOR = "Rajath Gadagkar";

private:
    Board board_;
    Searcher searcher_;
    OpeningBook book_;
    bool own_book_ = true;
    bool book_best_move_ = false;
    int book_depth_ = 40;
    bool ponder_ = false;
#if !defined(__EMSCRIPTEN__)
    std::thread search_thread_;
#endif

    void join_search();
    void stop_and_join();
    void handle_position(const std::string& args);
    void handle_go(const std::string& args);
    void handle_setoption(const std::string& args);
    void handle_bench(int depth = 12);
    bool apply_uci_move(const std::string& move_str);
};

} // namespace chess
