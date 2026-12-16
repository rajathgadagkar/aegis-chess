#include "bitboard.hpp"
#include "board.hpp"
#include "book.hpp"
#include "movegen.hpp"
#include "zobrist.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace chess;

namespace {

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

Move parse_san(Board& b, const std::string& raw) {
    std::string s = raw;
    // Strip trailing check/mate/annotation symbols
    while (!s.empty() && (s.back() == '+' || s.back() == '#' || s.back() == '!' || s.back() == '?')) {
        s.pop_back();
    }
    if (s.empty()) return Move{};

    MoveList legal;
    generate_legal(b, legal, false);

    if (s == "O-O" || s == "0-0") {
        for (int i = 0; i < legal.size(); ++i) {
            if (legal[i].flag() == KING_CASTLE) return legal[i];
        }
        return Move{};
    }
    if (s == "O-O-O" || s == "0-0-0") {
        for (int i = 0; i < legal.size(); ++i) {
            if (legal[i].flag() == QUEEN_CASTLE) return legal[i];
        }
        return Move{};
    }

    PieceType promo = NO_PIECE_TYPE;
    size_t eq = s.find('=');
    if (eq != std::string::npos && eq + 1 < s.size()) {
        char pc = s[eq + 1];
        if (pc == 'Q') promo = QUEEN;
        else if (pc == 'R') promo = ROOK;
        else if (pc == 'B') promo = BISHOP;
        else if (pc == 'N') promo = KNIGHT;
        s = s.substr(0, eq);
    }

    PieceType pt = PAWN;
    size_t idx = 0;
    if (!s.empty() && s[0] >= 'A' && s[0] <= 'Z') {
        switch (s[0]) {
            case 'N': pt = KNIGHT; break;
            case 'B': pt = BISHOP; break;
            case 'R': pt = ROOK;   break;
            case 'Q': pt = QUEEN;  break;
            case 'K': pt = KING;   break;
            default: return Move{};
        }
        idx = 1;
    }

    // Remove 'x'
    std::string body;
    for (size_t i = idx; i < s.size(); ++i) {
        if (s[i] != 'x') body.push_back(s[i]);
    }
    if (body.size() < 2) return Move{};

    int to_file = body[body.size() - 2] - 'a';
    int to_rank = body[body.size() - 1] - '1';
    if (to_file < 0 || to_file > 7 || to_rank < 0 || to_rank > 7) return Move{};
    int to_sq = make_square(to_file, to_rank);

    int from_file = -1;
    int from_rank = -1;
    for (size_t i = 0; i + 2 < body.size(); ++i) {
        char c = body[i];
        if (c >= 'a' && c <= 'h') from_file = c - 'a';
        else if (c >= '1' && c <= '8') from_rank = c - '1';
    }

    for (int i = 0; i < legal.size(); ++i) {
        Move m = legal[i];
        if (m.to() != to_sq) continue;
        Piece moved = b.piece_on(m.from());
        if (type_of(moved) != pt) continue;
        if (from_file != -1 && file_of(m.from()) != from_file) continue;
        if (from_rank != -1 && rank_of(m.from()) != from_rank) continue;
        if (promo != NO_PIECE_TYPE) {
            if (!m.is_promotion() || m.promo_piece() != promo) continue;
        } else {
            if (m.is_promotion()) continue;
        }
        return m;
    }
    return Move{};
}

struct MoveStat {
    uint32_t count = 0;
    int min_ply = 99;
    uint32_t gm_weight = 0;
};

} // namespace

int main(int argc, char** argv) {
    attacks::init();
    zobrist::init();

    std::string pgn_path = (argc > 1) ? argv[1] : "books/8moves_v3.pgn";
    std::string out_path = (argc > 2) ? argv[2] : "books/aegis-book.bin";

    std::unordered_map<uint64_t, std::unordered_map<uint16_t, MoveStat>> book;
    book.reserve(150000);

    // 1. Parse PGN corpus (Stockfish 8moves_v3.pgn)
    std::ifstream in(pgn_path);
    if (!in) {
        std::cerr << "Failed to open PGN: " << pgn_path << "\n";
        return 1;
    }

    std::string line;
    std::string move_text;
    size_t games_parsed = 0;
    size_t moves_parsed = 0;

    auto process_game = [&](const std::string& text) {
        if (text.empty()) return;
        Board b;
        b.set_fen(Board::STARTPOS_FEN);
        std::istringstream iss(text);
        std::string tok;
        int ply = 0;
        while (iss >> tok) {
            if (tok == "1-0" || tok == "0-1" || tok == "1/2-1/2" || tok == "*") break;
            // Strip move numbers like "1." or "12..."
            size_t dot = tok.rfind('.');
            if (dot != std::string::npos) {
                tok = tok.substr(dot + 1);
                if (tok.empty()) continue;
            }
            Move m = parse_san(b, tok);
            if (m.is_null()) break;

            uint64_t pkey = OpeningBook::polyglot_hash(b);
            uint16_t mbits = OpeningBook::encode_polyglot_move(b, m);
            auto& st = book[pkey][mbits];
            st.count += 1;
            if (ply < st.min_ply) st.min_ply = ply;

            UndoState u;
            b.make_move(m, u);
            ++ply;
            ++moves_parsed;
        }
        if (ply > 0) ++games_parsed;
    };

    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line[0] == '[') {
            if (!move_text.empty()) {
                process_game(move_text);
                move_text.clear();
            }
            continue;
        }
        move_text += ' ';
        move_text += line;
    }
    if (!move_text.empty()) process_game(move_text);

    std::cout << "Parsed " << games_parsed << " PGN games (" << moves_parsed << " plies, "
              << book.size() << " raw positions).\n";

    // 2. Overlay AegisChess curated deep GM & anti-gambit repertoire (up to 22 ply)
    OpeningBook builtin;
    builtin.init();
    const std::string tmp_pg = "/tmp/aegis_builtin_pg.bin";
    builtin.save_polyglot(tmp_pg);
    {
        std::ifstream pgin(tmp_pg, std::ios::binary);
        uint8_t buf[16];
        size_t gm_entries = 0;
        while (pgin.read(reinterpret_cast<char*>(buf), 16)) {
            uint64_t key = 0;
            for (int i = 0; i < 8; ++i) key = (key << 8) | buf[i];
            uint16_t mbits = static_cast<uint16_t>((buf[8] << 8) | buf[9]);
            uint16_t w = static_cast<uint16_t>((buf[10] << 8) | buf[11]);
            auto& st = book[key][mbits];
            st.gm_weight += w;
            ++gm_entries;
        }
        std::remove(tmp_pg.c_str());
        std::cout << "Overlaid " << gm_entries << " curated GM/anti-gambit Polyglot entries.\n";
    }

    // 3. Filter and compute calibrated tournament weights
    Board sp;
    sp.set_fen(Board::STARTPOS_FEN);
    const uint64_t startpos_key = OpeningBook::polyglot_hash(sp);
    const uint16_t e2e4_bits = OpeningBook::encode_polyglot_move(sp, Move(E2, E4, DOUBLE_PAWN_PUSH));
    const uint16_t d2d4_bits = OpeningBook::encode_polyglot_move(sp, Move(D2, D4, DOUBLE_PAWN_PUSH));
    const uint16_t c2c4_bits = OpeningBook::encode_polyglot_move(sp, Move(C2, C4, DOUBLE_PAWN_PUSH));
    const uint16_t g1f3_bits = OpeningBook::encode_polyglot_move(sp, Move(G1, F3, QUIET));

    std::vector<BinaryBookRecord> records;
    records.reserve(book.size() * 2);
    size_t kept_positions = 0;

    for (const auto& kv : book) {
        uint64_t key = kv.first;
        std::vector<std::pair<uint16_t, uint16_t>> cands;

        for (const auto& mv : kv.second) {
            uint16_t mbits = mv.first;
            const MoveStat& st = mv.second;

            // At startpos, strictly play top-tier White openings (e4, d4, c4, Nf3)
            if (key == startpos_key) {
                if (mbits != e2e4_bits && mbits != d2d4_bits && mbits != c2c4_bits && mbits != g1f3_bits) {
                    continue;
                }
            }

            // Minimum frequency gate for non-GM PGN sidelines
            if (st.gm_weight == 0) {
                uint32_t min_cnt = 2;
                if (st.min_ply <= 3) min_cnt = 15;
                else if (st.min_ply <= 7) min_cnt = 5;
                else if (st.min_ply <= 11) min_cnt = 3;
                if (st.count < min_cnt) continue;
            }

            // Smooth calibrated weight: log/sqrt PGN consensus + strong GM repertoire boost
            double w = 0.0;
            if (st.count > 0) {
                w += 18.0 * std::sqrt(static_cast<double>(st.count));
            }
            if (st.gm_weight > 0) {
                w += 12.0 * static_cast<double>(st.gm_weight) + 120.0;
            }
            uint16_t final_w = static_cast<uint16_t>(std::clamp(static_cast<int>(std::lround(w)), 1, 60000));
            cands.push_back({mbits, final_w});
        }

        if (cands.empty()) continue;

        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
            return a.second > b.second;
        });

        // Keep top 6 moves per position and drop ultra-weak outliers (< 12% of best weight)
        uint16_t best_w = cands[0].second;
        uint16_t cutoff = static_cast<uint16_t>(std::max<int>(1, best_w / 8));
        size_t limit = std::min<size_t>(cands.size(), 6);
        bool any = false;
        for (size_t i = 0; i < limit; ++i) {
            if (cands[i].second < cutoff && i >= 1) break;
            BinaryBookRecord r;
            r.key = key;
            r.move_bits = cands[i].first;
            r.weight = cands[i].second;
            r.learn = 0;
            records.push_back(r);
            any = true;
        }
        if (any) ++kept_positions;
    }

    std::sort(records.begin(), records.end(), [](const BinaryBookRecord& a, const BinaryBookRecord& b) {
        return (a.key != b.key) ? (a.key < b.key) : (a.weight > b.weight);
    });

    std::ofstream out(out_path, std::ios::binary);
    if (!out) {
        std::cerr << "Failed to write Polyglot book: " << out_path << "\n";
        return 1;
    }
    uint8_t buf[16];
    for (const auto& r : records) {
        write_be64(buf, r.key);
        write_be16(buf + 8, r.move_bits);
        write_be16(buf + 10, r.weight);
        write_be32(buf + 12, r.learn);
        out.write(reinterpret_cast<const char*>(buf), 16);
    }
    out.close();

    std::cout << "Wrote " << out_path << ": " << kept_positions << " unique positions, "
              << records.size() << " move entries (" << (records.size() * 16 / 1024) << " KB).\n";
    return 0;
}
