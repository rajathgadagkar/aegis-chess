#pragma once

#include "board.hpp"
#include "types.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace chess {

struct BookEntry {
    Move move{};
    uint16_t weight = 1;
};

class OpeningBook {
public:
    void init();
    bool is_initialized() const { return initialized_; }
    size_t position_count() const { return entries_.size(); }

    // Probe the opening book for the current position.
    // Returns Move{} (null) if no book move is found.
    Move probe(const Board& board, bool best_only = false) const;

private:
    bool initialized_ = false;
    std::unordered_map<Key, std::vector<BookEntry>> entries_;

    void add_line(const std::vector<std::string>& uci_moves, uint16_t weight);
};

} // namespace chess
