#include "book.hpp"
#include "movegen.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>

namespace chess {

namespace {

constexpr char BOOK_MAGIC[8] = {'A', 'E', 'G', 'I', 'S', 'B', 'K', '1'};

inline uint64_t read_be64(const uint8_t* p) {
    return (static_cast<uint64_t>(p[0]) << 56) |
           (static_cast<uint64_t>(p[1]) << 48) |
           (static_cast<uint64_t>(p[2]) << 40) |
           (static_cast<uint64_t>(p[3]) << 32) |
           (static_cast<uint64_t>(p[4]) << 24) |
           (static_cast<uint64_t>(p[5]) << 16) |
           (static_cast<uint64_t>(p[6]) << 8)  |
           (static_cast<uint64_t>(p[7]));
}

inline uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8)  |
           (static_cast<uint32_t>(p[3]));
}

inline uint16_t read_be16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}

inline void write_be64(uint8_t* p, uint64_t v) {
    for (int i = 7; i >= 0; --i) { p[i] = static_cast<uint8_t>(v & 0xFF); v >>= 8; }
}

inline void write_be32(uint8_t* p, uint32_t v) {
    for (int i = 3; i >= 0; --i) { p[i] = static_cast<uint8_t>(v & 0xFF); v >>= 8; }
}

inline void write_be16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>((v >> 8) & 0xFF);
    p[1] = static_cast<uint8_t>(v & 0xFF);
}

} // namespace

uint16_t OpeningBook::encode_polyglot_move(const Board& /*board*/, Move m) {
    int from = m.from();
    int to   = m.to();
    if (m.flag() == KING_CASTLE) {
        to = (from == E1) ? H1 : H8;
    } else if (m.flag() == QUEEN_CASTLE) {
        to = (from == E1) ? A1 : A8;
    }
    uint16_t promo = 0;
    if (m.is_promotion()) {
        switch (m.promo_piece()) {
            case KNIGHT: promo = 1; break;
            case BISHOP: promo = 2; break;
            case ROOK:   promo = 3; break;
            case QUEEN:  promo = 4; break;
            default:     promo = 0; break;
        }
    }
    return static_cast<uint16_t>((promo << 12) | ((from & 63) << 6) | (to & 63));
}

Move OpeningBook::decode_polyglot_move(const Board& board, uint16_t bits) {
    int to    = bits & 63;
    int from  = (bits >> 6) & 63;
    int promo = (bits >> 12) & 7;

    // Polyglot castling convention: king captures own rook square
    Piece p = board.piece_on(from);
    if (type_of(p) == KING) {
        if (from == E1 && to == H1) to = G1;
        else if (from == E1 && to == A1) to = C1;
        else if (from == E8 && to == H8) to = G8;
        else if (from == E8 && to == A8) to = C8;
    }

    Board copy = board;
    MoveList legal;
    generate_legal(copy, legal, false);
    for (int i = 0; i < legal.size(); ++i) {
        Move lm = legal[i];
        if (lm.from() != from || lm.to() != to) continue;
        if (promo == 0 && !lm.is_promotion()) return lm;
        if (promo != 0 && lm.is_promotion()) {
            PieceType want = QUEEN;
            if (promo == 1) want = KNIGHT;
            else if (promo == 2) want = BISHOP;
            else if (promo == 3) want = ROOK;
            else if (promo == 4) want = QUEEN;
            if (lm.promo_piece() == want) return lm;
        }
    }
    return Move{};
}

void OpeningBook::add_line_to(std::unordered_map<Key, std::vector<BookEntry>>& map,
                              const std::vector<std::string>& uci_moves, uint16_t weight) {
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
        auto& vec = map[key];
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

void OpeningBook::add_line(const std::vector<std::string>& uci_moves, uint16_t weight) {
    add_line_to(entries_, uci_moves, weight);
}

void OpeningBook::init() {
    if (initialized_) return;
    entries_.clear();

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

void OpeningBook::clear_external() {
    ext_records_.clear();
    ext_entries_.clear();
    ext_path_.clear();
}

bool OpeningBook::load_file(const std::string& path) {
    if (path.empty() || path == "<empty>") {
        clear_external();
        return true;
    }

    std::ifstream in(path, std::ios::binary);
    if (!in) return false;

    char magic[8]{};
    in.read(magic, 8);
    if (in && std::memcmp(magic, BOOK_MAGIC, 8) == 0) {
        std::vector<BinaryBookRecord> recs;
        uint8_t buf[16];
        while (in.read(reinterpret_cast<char*>(buf), 16)) {
            BinaryBookRecord r;
            r.key       = read_be64(buf);
            r.move_bits = read_be16(buf + 8);
            r.weight    = read_be16(buf + 10);
            r.learn     = read_be32(buf + 12);
            recs.push_back(r);
        }
        if (recs.empty()) return false;
        std::sort(recs.begin(), recs.end(), [](const BinaryBookRecord& a, const BinaryBookRecord& b) {
            return (a.key != b.key) ? (a.key < b.key) : (a.weight > b.weight);
        });
        ext_records_ = std::move(recs);
        ext_entries_.clear();
        ext_path_ = path;
        return true;
    }

    // Fallback: plain-text UCI repertoire file (lines of: "e2e4 e7e5 g1f3 b8c6 | 20")
    std::ifstream tin(path);
    if (!tin) return false;
    std::unordered_map<Key, std::vector<BookEntry>> parsed;
    std::string line;
    while (std::getline(tin, line)) {
        if (line.empty() || line[0] == '#') continue;
        uint16_t weight = 10;
        size_t bar = line.find('|');
        if (bar != std::string::npos) {
            try {
                weight = static_cast<uint16_t>(std::clamp(std::stoi(line.substr(bar + 1)), 1, 60000));
            } catch (...) {
                weight = 10;
            }
            line = line.substr(0, bar);
        }
        std::istringstream iss(line);
        std::vector<std::string> moves;
        std::string tok;
        while (iss >> tok) moves.push_back(tok);
        if (!moves.empty()) {
            add_line_to(parsed, moves, weight);
        }
    }
    if (parsed.empty()) return false;
    ext_entries_ = std::move(parsed);
    ext_records_.clear();
    ext_path_ = path;
    return true;
}

bool OpeningBook::save_binary(const std::string& path) const {
    std::vector<BinaryBookRecord> recs;
    if (!ext_records_.empty()) {
        recs = ext_records_;
    } else {
        const auto& src = !ext_entries_.empty() ? ext_entries_ : entries_;
        Board dummy;
        for (const auto& kv : src) {
            for (const auto& e : kv.second) {
                BinaryBookRecord r;
                r.key       = kv.first;
                r.move_bits = encode_polyglot_move(dummy, e.move);
                r.weight    = e.weight;
                r.learn     = 0;
                recs.push_back(r);
            }
        }
    }
    std::sort(recs.begin(), recs.end(), [](const BinaryBookRecord& a, const BinaryBookRecord& b) {
        return (a.key != b.key) ? (a.key < b.key) : (a.weight > b.weight);
    });

    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(BOOK_MAGIC, 8);
    uint8_t buf[16];
    for (const auto& r : recs) {
        write_be64(buf, r.key);
        write_be16(buf + 8, r.move_bits);
        write_be16(buf + 10, r.weight);
        write_be32(buf + 12, r.learn);
        out.write(reinterpret_cast<const char*>(buf), 16);
    }
    return static_cast<bool>(out);
}

Move OpeningBook::select_from_candidates(const Board& board, const std::vector<BookEntry>& vec,
                                         bool best_only) const {
    if (vec.empty()) return Move{};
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

Move OpeningBook::probe(const Board& board, bool best_only) const {
    Key key = board.hash();

    // 1. Probe external sorted binary book via O(log N) lower_bound
    if (!ext_records_.empty()) {
        auto it = std::lower_bound(ext_records_.begin(), ext_records_.end(), key,
                                   [](const BinaryBookRecord& r, uint64_t k) {
                                       return r.key < k;
                                   });
        if (it != ext_records_.end() && it->key == key) {
            std::vector<BookEntry> cands;
            for (; it != ext_records_.end() && it->key == key; ++it) {
                Move m = decode_polyglot_move(board, it->move_bits);
                if (!m.is_null() && it->weight > 0) {
                    cands.push_back({m, it->weight});
                }
            }
            if (!cands.empty()) {
                return select_from_candidates(board, cands, best_only);
            }
        }
    }

    // 2. Probe external text book if loaded
    if (!ext_entries_.empty()) {
        auto it = ext_entries_.find(key);
        if (it != ext_entries_.end() && !it->second.empty()) {
            return select_from_candidates(board, it->second, best_only);
        }
    }

    // 3. Fallback to built-in GM book
    if (!initialized_) return Move{};
    auto it = entries_.find(key);
    if (it == entries_.end() || it->second.empty()) return Move{};
    return select_from_candidates(board, it->second, best_only);
}

} // namespace chess
