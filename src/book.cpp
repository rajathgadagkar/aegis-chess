#include "book.hpp"
#include "movegen.hpp"
#include <algorithm>
#include <random>

namespace chess {

void OpeningBook::add_line(const std::vector<std::string>& uci_moves, uint16_t weight) {
    Board b;
    b.set_fen(Board::STARTPOS_FEN);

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

        Key key = b.hash();
        auto& vec = entries_[key];
        bool merged = false;
        for (auto& e : vec) {
            if (e.move == found) {
                e.weight = static_cast<uint16_t>(std::min<int>(60000, e.weight + weight));
                merged = true;
                break;
            }
        }
        if (!merged) {
            vec.push_back({found, weight});
        }

        UndoState undo;
        b.make_move(found, undo);
    }
}

void OpeningBook::init() {
    if (initialized_) return;
    entries_.clear();

    // Curated classical & modern grandmaster opening repertoire
    struct LineSpec {
        uint16_t weight;
        std::vector<std::string> moves;
    };

    const std::vector<LineSpec> lines = {
        // Ruy Lopez (Morphy Defense, Berlin, Closed)
        {18, {"e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5a4","g8f6","e1g1","f8e7","f1e1","b7b5","a4b3","d7d6","c2c3","e8g8"}},
        {14, {"e2e4","e7e5","g1f3","b8c6","f1b5","g8f6","e1g1","f6e4","d2d4","e4d6","b5c6","d7c6","d4e5","d6f5","d1d8","e8d8"}},
        {10, {"e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5a4","g8f6","e1g1","f6e4","d2d4","b7b5","a4b3","d7d5","d4e5","c8e6"}},

        // Italian Game (Giuoco Piano, Pianissimo, Two Knights)
        {16, {"e2e4","e7e5","g1f3","b8c6","f1c4","f8c5","c2c3","g8f6","d2d3","d7d6","e1g1","a7a6","a2a4","e8g8"}},
        {14, {"e2e4","e7e5","g1f3","b8c6","f1c4","g8f6","d2d3","f8c5","c2c3","d7d6","e1g1","e8g8","h2h3","a7a6"}},
        {10, {"e2e4","e7e5","g1f3","b8c6","f1c4","g8f6","f3g5","d7d5","e4d5","c6a5","c4b5","c7c6","d5c6","b7c6","b5e2","h7h6"}},

        // Scotch Game & Petrov Defense
        {10, {"e2e4","e7e5","g1f3","b8c6","d2d4","e5d4","f3d4","g8f6","d4c6","b7c6","e4e5","d8e7","d1e2","f6d5"}},
        {10, {"e2e4","e7e5","g1f3","g8f6","f3e5","d7d6","e5f3","f6e4","d2d4","d6d5","f1d3","f8d6","e1g1","e8g8"}},

        // Sicilian Defense (Najdorf, Classical, Sveshnikov, Rossolimo, Alapin)
        {18, {"e2e4","c7c5","g1f3","d7d6","d2d4","c5d4","f3d4","g8f6","b1c3","a7a6","f1e2","e7e5","d4b3","f8e7","e1g1","e8g8"}},
        {16, {"e2e4","c7c5","g1f3","d7d6","d2d4","c5d4","f3d4","g8f6","b1c3","a7a6","c1e3","e7e5","d4b3","c8e6","f2f3","f8e7"}},
        {14, {"e2e4","c7c5","g1f3","b8c6","d2d4","c5d4","f3d4","g8f6","b1c3","e7e5","d4b5","d7d6","c1g5","a7a6","b5a3","b7b5"}},
        {12, {"e2e4","c7c5","g1f3","b8c6","f1b5","g7g6","e1g1","f8g7","f1e1","g8f6","b1c3","e8g8","e4e5","f6g4"}},
        {12, {"e2e4","c7c5","g1f3","e7e6","d2d4","c5d4","f3d4","b8c6","b1c3","d8c7","f1e2","a7a6","e1g1","g8f6"}},
        {10, {"e2e4","c7c5","c2c3","g8f6","e4e5","f6d5","d2d4","c5d4","g1f3","b8c6","c3d4","d7d6","f1c4","d5b6"}},

        // French Defense (Classical, Winawer, Tarrasch, Advance)
        {14, {"e2e4","e7e6","d2d4","d7d5","b1c3","g8f6","e4e5","f6d7","f2f4","c7c5","g1f3","b8c6","c1e3","a7a6"}},
        {12, {"e2e4","e7e6","d2d4","d7d5","b1c3","f8b4","e4e5","c7c5","a2a3","b4c3","b2c3","g8e7","d1g4","e8g8"}},
        {12, {"e2e4","e7e6","d2d4","d7d5","b1d2","g8f6","e4e5","f6d7","f1d3","c7c5","c2c3","b8c6","g1e2","c5d4","c3d4","f7f6"}},

        // Caro-Kann Defense (Classical, Advance, Exchange)
        {14, {"e2e4","c7c6","d2d4","d7d5","b1c3","d5e4","c3e4","c8f5","e4g3","f5g6","h2h4","h7h6","g1f3","b8d7"}},
        {12, {"e2e4","c7c6","d2d4","d7d5","e4e5","c8f5","g1f3","e7e6","f1e2","c6c5","c1e3","c5d4","f3d4","g8e7"}},
        {10, {"e2e4","c7c6","d2d4","d7d5","e4d5","c6d5","f1d3","b8c6","c2c3","g8f6","c1f4","c8g4","d1b3","d8d7"}},

        // Queen's Gambit Declined, Accepted & Slav
        {18, {"d2d4","d7d5","c2c4","e7e6","b1c3","g8f6","c4d5","e6d5","c1g5","f8e7","e2e3","e8g8","f1d3","b8d7","d1c2","f8e8"}},
        {14, {"d2d4","d7d5","c2c4","e7e6","g1f3","g8f6","b1c3","f8e7","c1f4","e8g8","e2e3","c7c5","d4c5","f8c5"}},
        {14, {"d2d4","d7d5","c2c4","c7c6","g1f3","g8f6","b1c3","d5c4","a2a4","c8f5","e2e3","e7e6","f1c4","f8b4","e1g1","e8g8"}},
        {10, {"d2d4","d7d5","c2c4","d5c4","g1f3","g8f6","e2e3","e7e6","f1c4","c7c5","e1g1","a7a6","d1e2","b7b5","c4b3","c8b7"}},

        // Nimzo-Indian, Queen's Indian, Catalan
        {16, {"d2d4","g8f6","c2c4","e7e6","b1c3","f8b4","e2e3","e8g8","f1d3","d7d5","g1f3","c7c5","e1g1","b8c6"}},
        {14, {"d2d4","g8f6","c2c4","e7e6","g1f3","d7d5","g2g3","f8e7","f1g2","e8g8","e1g1","d5c4","d1c2","a7a6"}},
        {12, {"d2d4","g8f6","c2c4","e7e6","g1f3","b7b6","g2g3","c8a6","b2b3","f8b4","c1d2","b4e7","f1g2","c7c6"}},

        // King's Indian & Grunfeld Defense
        {16, {"d2d4","g8f6","c2c4","g7g6","b1c3","f8g7","e2e4","d7d6","g1f3","e8g8","f1e2","e7e5","e1g1","b8c6","d4d5","c6e7"}},
        {14, {"d2d4","g8f6","c2c4","g7g6","b1c3","d7d5","c4d5","f6d5","e2e4","d5c3","b2c3","f8g7","g1f3","c7c5"}},

        // London System, English Opening & Reti
        {14, {"d2d4","d7d5","c1f4","g8f6","e2e3","c7c5","c2c3","b8c6","b1d2","e7e6","g1f3","f8d6","f4g3","e8g8"}},
        {14, {"c2c4","e7e5","b1c3","g8f6","g1f3","b8c6","g2g3","f8b4","f1g2","e8g8","e1g1","e5e4","f3g5","b4c3"}},
        {12, {"c2c4","g8f6","b1c3","e7e6","e2e4","d7d5","e4e5","d5d4","e5f6","d4c3","b2c3","d8f6","d2d4","c7c5"}},
        {12, {"g1f3","d7d5","g2g3","g8f6","f1g2","e7e6","e1g1","f8e7","d2d3","e8g8","b1d2","c7c5","e2e4","b8c6"}}
    };

    for (const auto& line : lines) {
        add_line(line.moves, line.weight);
    }
    initialized_ = true;
}

Move OpeningBook::probe(const Board& board, bool best_only) const {
    if (!initialized_) return Move{};
    auto it = entries_.find(board.hash());
    if (it == entries_.end() || it->second.empty()) return Move{};

    const auto& vec = it->second;

    // Verify legality defensively (protects against any Zobrist collision)
    Board copy = board;
    MoveList legal;
    generate_legal(copy, legal, false);

    std::vector<BookEntry> valid;
    valid.reserve(vec.size());
    uint32_t total_weight = 0;
    for (const auto& e : vec) {
        for (int i = 0; i < legal.size(); ++i) {
            if (legal[i] == e.move) {
                valid.push_back(e);
                total_weight += e.weight;
                break;
            }
        }
    }
    if (valid.empty() || total_weight == 0) return Move{};

    if (best_only || valid.size() == 1) {
        auto best = std::max_element(valid.begin(), valid.end(),
                                     [](const BookEntry& a, const BookEntry& b) {
                                         return a.weight < b.weight;
                                     });
        return best->move;
    }

    thread_local std::mt19937_64 rng(std::random_device{}());
    uint32_t pick = static_cast<uint32_t>(rng() % total_weight);
    uint32_t acc = 0;
    for (const auto& e : valid) {
        acc += e.weight;
        if (pick < acc) return e.move;
    }
    return valid.back().move;
}

} // namespace chess
