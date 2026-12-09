#pragma once

#include "board.hpp"
#include "search.hpp"
#include <string>

namespace chess {

class UCIEngine {
public:
    UCIEngine();
    void loop();
    void handle_command(const std::string& line);

    static constexpr const char* ENGINE_NAME = "AegisChess";
    static constexpr const char* ENGINE_VERSION = "1.7.0";
    static constexpr const char* ENGINE_AUTHOR = "Rajath Gadagkar";

private:
    Board board_;
    Searcher searcher_;

    void handle_position(const std::string& args);
    void handle_go(const std::string& args);
    void handle_setoption(const std::string& args);
    void handle_bench();
    bool apply_uci_move(const std::string& move_str);
};

} // namespace chess
