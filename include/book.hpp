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

    // Load an external opening book:
    //   1. Standard Polyglot .bin (16-byte big-endian sorted records, Polyglot Zobrist keys)
    //   2. Aegis binary book (AEGISBK1 header + 16-byte big-endian sorted records)
    //   3. Plain-text UCI repertoire file ("e2e4 e7e5 ... | weight")
    // Returns true on success; when loaded, probe() checks the external book first.
    bool load_file(const std::string& path);
    void clear_external();
    bool has_external() const {
        return ext_disk_polyglot_ || !ext_records_.empty() || !ext_entries_.empty();
    }
    bool is_external_polyglot() const { return ext_is_polyglot_; }
    bool is_external_disk() const { return ext_disk_polyglot_; }
    size_t external_entry_count() const {
        if (ext_disk_polyglot_) return ext_disk_count_;
        return !ext_records_.empty() ? ext_records_.size() : ext_entries_.size();
    }

    // Export the active book as AEGISBK1 binary book.
    bool save_binary(const std::string& path) const;

    // Export the active book as a standard Polyglot .bin book.
    bool save_polyglot(const std::string& path) const;

    // Standard Polyglot 64-bit Zobrist hash of a board position.
    static uint64_t polyglot_hash(const Board& board);

    // Encode/decode Polyglot 15-bit move format (including castling & promotions).
    static uint16_t encode_polyglot_move(const Board& board, Move m);
    static Move decode_polyglot_move(const Board& board, uint16_t bits);

    // Probe the opening book for the current position.
    // Returns Move{} (null) if no book move is found.
    Move probe(const Board& board, bool best_only = false) const;

private:
    bool initialized_ = false;
    bool ext_is_polyglot_ = false;
    bool ext_disk_polyglot_ = false;
    size_t ext_disk_count_ = 0;
    std::unordered_map<Key, std::vector<BookEntry>> entries_;
    std::unordered_map<uint64_t, std::vector<BookEntry>> poly_entries_;
    std::unordered_map<Key, std::vector<BookEntry>> ext_entries_;
    std::vector<BinaryBookRecord> ext_records_;
    std::string ext_path_;

    static void add_line_to(std::unordered_map<Key, std::vector<BookEntry>>& map,
                            const std::vector<std::string>& uci_moves, uint16_t weight,
                            std::unordered_map<uint64_t, std::vector<BookEntry>>* poly_map = nullptr);
    void add_line(const std::vector<std::string>& uci_moves, uint16_t weight);
    Move select_from_candidates(const Board& board, const std::vector<BookEntry>& vec,
                                bool best_only) const;
};

} // namespace chess
