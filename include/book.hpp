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

struct BinaryBookRecord {
    uint64_t key = 0;
    uint16_t move_bits = 0; // Polyglot 15-bit move encoding: from(6) | to(6) | promo(3)
    uint16_t weight = 0;
    uint32_t learn = 0;
};

class OpeningBook {
public:
    void init();
    bool is_initialized() const { return initialized_; }
    size_t position_count() const { return entries_.size(); }

    // Load an external opening book (sorted 16-byte AEGISBK1 binary .bin or plain-text UCI lines).
    // Returns true on success; when loaded, probe() checks the external book first.
    bool load_file(const std::string& path);
    void clear_external();
    bool has_external() const { return !ext_records_.empty() || !ext_entries_.empty(); }
    size_t external_entry_count() const {
        return !ext_records_.empty() ? ext_records_.size() : ext_entries_.size();
    }

    // Export the active book (external if loaded, else built-in GM book) as a compact
    // sorted 16-byte big-endian binary book (AEGISBK1).
    bool save_binary(const std::string& path) const;

    // Encode/decode Polyglot 15-bit move format (including castling & promotions).
    static uint16_t encode_polyglot_move(const Board& board, Move m);
    static Move decode_polyglot_move(const Board& board, uint16_t bits);

    // Probe the opening book for the current position.
    // Returns Move{} (null) if no book move is found.
    Move probe(const Board& board, bool best_only = false) const;

private:
    bool initialized_ = false;
    std::unordered_map<Key, std::vector<BookEntry>> entries_;
    std::unordered_map<Key, std::vector<BookEntry>> ext_entries_;
    std::vector<BinaryBookRecord> ext_records_;
    std::string ext_path_;

    static void add_line_to(std::unordered_map<Key, std::vector<BookEntry>>& map,
                            const std::vector<std::string>& uci_moves, uint16_t weight);
    void add_line(const std::vector<std::string>& uci_moves, uint16_t weight);
    Move select_from_candidates(const Board& board, const std::vector<BookEntry>& vec,
                                bool best_only) const;
};

} // namespace chess
