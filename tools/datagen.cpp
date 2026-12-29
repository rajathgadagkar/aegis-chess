#include "bitboard.hpp"
#include "board.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include "search.hpp"
#include "tb.hpp"
#include "types.hpp"
#include "zobrist.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace chess;

namespace {

#pragma pack(push, 1)
struct Record {
    uint16_t feats[32];
    uint8_t count;
    uint8_t stm;
    int16_t score_white;
    uint8_t wdl_code;
    uint8_t pad;
};
struct BulletRecord {
    uint64_t occ;
    uint8_t pcs[16];
    int16_t score;
    uint8_t result;
    uint8_t ksq;
    uint8_t opp_ksq;
    uint8_t extra[3];
};
#pragma pack(pop)
static_assert(sizeof(Record) == 70, "Record must be exactly 70 bytes");
static_assert(sizeof(BulletRecord) == 32, "BulletRecord must be exactly 32 bytes");

struct Config {
    std::string out_path = "data/aegis_selfplay.data";
    std::string book_path = "books/UHO_Lichess_4852_v1.epd";
    std::string net_path = "networks/aegis-v14.nnue";
    std::string format = "bullet"; // "bullet" (32-byte bulletformat::ChessBoard) or "aegis" (70-byte)
    uint64_t target_positions = 1000000;
    int threads = 0;
    uint64_t nodes_per_move = 5000;
    int max_depth = 0;
    size_t hash_mb = 16;
    uint64_t seed = 20261215ULL;
    bool append = false;
};

Record encode_position(const Board& board, int score_white) {
    Record rec{};
    std::fill(std::begin(rec.feats), std::end(rec.feats), uint16_t(65535));
    int count = 0;
    Bitboard occ = board.all_occ();
    while (occ && count < 32) {
        int sq = pop_lsb(occ);
        Piece p = board.piece_on(sq);
        if (p != NO_PIECE) {
            rec.feats[count++] = static_cast<uint16_t>(static_cast<int>(p) * 64 + sq);
        }
    }
    rec.count = static_cast<uint8_t>(count);
    rec.stm = static_cast<uint8_t>(board.side() == WHITE ? 0 : 1);
    int clamped = std::clamp(score_white, -2000, 2000);
    rec.score_white = static_cast<int16_t>(clamped);
    rec.wdl_code = 1;
    rec.pad = 0;
    return rec;
}

BulletRecord encode_bullet_position(const Board& board, int score_stm) {
    BulletRecord rec{};
    const Color stm = board.side();
    const int flip = (stm == BLACK) ? 56 : 0;

    // Build STM-perspective occupancy bitboard and piece list in LSB order
    uint64_t occ_stm = 0ULL;
    uint8_t sq_piece[64]{};
    Bitboard occ = board.all_occ();
    while (occ) {
        int sq = pop_lsb(occ);
        Piece p = board.piece_on(sq);
        if (p == NO_PIECE) continue;
        int fsq = sq ^ flip;
        occ_stm |= (1ULL << fsq);
        uint8_t color_bit = (color_of(p) == stm) ? 0u : 8u;
        uint8_t pt = static_cast<uint8_t>(type_of(p)); // 0=P,1=N,2=B,3=R,4=Q,5=K
        sq_piece[fsq] = static_cast<uint8_t>(color_bit | pt);
    }

    rec.occ = occ_stm;
    uint64_t tmp = occ_stm;
    int idx = 0;
    while (tmp && idx < 32) {
        int fsq = pop_lsb(tmp);
        uint8_t nibble = sq_piece[fsq] & 0x0Fu;
        if ((idx & 1) == 0) {
            rec.pcs[idx >> 1] = nibble;
        } else {
            rec.pcs[idx >> 1] |= static_cast<uint8_t>(nibble << 4);
        }
        ++idx;
    }

    rec.score = static_cast<int16_t>(std::clamp(score_stm, -3000, 3000));
    rec.result = 1; // filled at game end from STM perspective (0=loss, 1=draw, 2=win)
    rec.ksq = static_cast<uint8_t>(board.king_sq(stm) ^ flip);
    rec.opp_ksq = static_cast<uint8_t>(board.king_sq(~stm) ^ (stm == WHITE ? 56 : 0));
    rec.extra[0] = rec.extra[1] = rec.extra[2] = 0;
    return rec;
}

bool load_book(const std::string& path, std::vector<std::string>& fens) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    fens.reserve(3000000);
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        size_t pos = line.find(';');
        if (pos != std::string::npos) line.resize(pos);
        while (!line.empty() && (line.back() == ' ' || line.back() == '\r' || line.back() == '\t')) {
            line.pop_back();
        }
        if (!line.empty()) {
            fens.push_back(std::move(line));
        }
    }
    return !fens.empty();
}

void play_random_plies(Board& board, int plies, std::mt19937_64& rng) {
    MoveList legal;
    for (int i = 0; i < plies; ++i) {
        legal.count = 0;
        generate_legal(board, legal, false);
        if (legal.empty()) break;
        std::uniform_int_distribution<int> dist(0, legal.size() - 1);
        UndoState undo;
        board.make_move(legal[dist(rng)], undo);
        if (board.is_repetition() || board.is_fifty_move_draw() || board.is_insufficient_material()) {
            break;
        }
    }
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --out <path>        Output file path (default: data/aegis_selfplay.data)\n"
              << "  --book <path>       Opening EPD/FEN book (default: books/UHO_Lichess_4852_v1.epd)\n"
              << "  --net <path>        NNUE file (default: networks/aegis-v14.nnue)\n"
              << "  --format <fmt>      Output format: bullet (32B, default) or aegis (70B)\n"
              << "  --positions <N>     Target positions to generate (default: 1000000)\n"
              << "  --threads <T>       Worker threads (default: hardware_concurrency - 1)\n"
              << "  --nodes <N>         Fixed nodes per move (default: 5000)\n"
              << "  --depth <D>         Fixed depth per move (overrides --nodes if > 0)\n"
              << "  --hash <MB>         TT size per worker in MB (default: 16)\n"
              << "  --seed <S>          PRNG seed (default: 20261215)\n"
              << "  --append            Append to existing output file\n";
}

} // namespace

int main(int argc, char* argv[]) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--out" && i + 1 < argc) cfg.out_path = argv[++i];
        else if (arg == "--book" && i + 1 < argc) cfg.book_path = argv[++i];
        else if (arg == "--net" && i + 1 < argc) cfg.net_path = argv[++i];
        else if (arg == "--format" && i + 1 < argc) cfg.format = argv[++i];
        else if (arg == "--positions" && i + 1 < argc) cfg.target_positions = std::stoull(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) cfg.threads = std::stoi(argv[++i]);
        else if (arg == "--nodes" && i + 1 < argc) cfg.nodes_per_move = std::stoull(argv[++i]);
        else if (arg == "--depth" && i + 1 < argc) cfg.max_depth = std::stoi(argv[++i]);
        else if (arg == "--hash" && i + 1 < argc) cfg.hash_mb = std::stoull(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) cfg.seed = std::stoull(argv[++i]);
        else if (arg == "--append") cfg.append = true;
        else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    const bool bullet_fmt = (cfg.format == "bullet");
    if (!bullet_fmt && cfg.format != "aegis") {
        std::cerr << "Unsupported --format '" << cfg.format << "' (use 'bullet' or 'aegis')\n";
        return 1;
    }

    if (cfg.threads <= 0) {
        unsigned hw = std::thread::hardware_concurrency();
        cfg.threads = hw > 1 ? static_cast<int>(hw - 1) : 1;
    }

    attacks::init();
    zobrist::init();
    tb::init();

    if (!nnue::load_network(cfg.net_path)) {
        std::cerr << "Failed to load NNUE network: " << cfg.net_path << "\n";
        return 1;
    }
    nnue::set_enabled(true);

    std::vector<std::string> book_fens;
    if (!cfg.book_path.empty()) {
        std::cout << "Loading opening book " << cfg.book_path << "..." << std::flush;
        if (load_book(cfg.book_path, book_fens)) {
            std::cout << " " << book_fens.size() << " positions.\n";
        } else {
            std::cout << " not found; falling back to randomized startpos openings.\n";
        }
    }

    std::filesystem::path out_p(cfg.out_path);
    if (out_p.has_parent_path()) {
        std::filesystem::create_directories(out_p.parent_path());
    }

    std::ios::openmode mode = std::ios::binary | (cfg.append ? std::ios::app : std::ios::trunc);
    std::ofstream fout(cfg.out_path, mode);
    if (!fout) {
        std::cerr << "Failed to open output file: " << cfg.out_path << "\n";
        return 1;
    }

    std::cout << "AegisChess Self-Play Datagen | net=" << cfg.net_path
              << " | format=" << cfg.format
              << " | threads=" << cfg.threads
              << " | " << (cfg.max_depth > 0 ? ("depth=" + std::to_string(cfg.max_depth))
                                             : ("nodes=" + std::to_string(cfg.nodes_per_move)))
              << " | target=" << cfg.target_positions
              << " | out=" << cfg.out_path << std::endl;

    std::atomic<uint64_t> total_positions{0};
    std::atomic<uint64_t> total_games{0};
    std::atomic<uint64_t> w_wins{0};
    std::atomic<uint64_t> draws{0};
    std::atomic<uint64_t> b_wins{0};
    std::mutex io_mtx;
    auto t_start = std::chrono::steady_clock::now();

    auto worker_fn = [&](int tid) {
        std::mt19937_64 rng(cfg.seed ^ (static_cast<uint64_t>(tid + 1) * 0x9E3779B97F4A7C15ULL));
        Searcher searcher(cfg.hash_mb, 1);
        searcher.set_fifty_move_rule(true);
        SearchLimits limits;
        limits.silent = true;
        if (cfg.max_depth > 0) {
            limits.max_depth = cfg.max_depth;
        } else {
            limits.max_depth = 64;
            limits.max_nodes = cfg.nodes_per_move;
        }

        std::vector<Record> game_buf;
        game_buf.reserve(256);
        std::vector<Record> flush_buf;
        flush_buf.reserve(4096);

        struct PendingBullet {
            BulletRecord rec;
            bool white_stm;
        };
        std::vector<PendingBullet> b_game_buf;
        b_game_buf.reserve(256);
        std::vector<BulletRecord> b_flush_buf;
        b_flush_buf.reserve(4096);
        MoveList legal;

        auto flush_records = [&]() {
            const size_t n = bullet_fmt ? b_flush_buf.size() : flush_buf.size();
            if (n == 0) return;
            uint64_t prev = total_positions.fetch_add(n, std::memory_order_relaxed);
            uint64_t allowed = n;
            if (prev >= cfg.target_positions) {
                total_positions.fetch_sub(n, std::memory_order_relaxed);
                flush_buf.clear();
                b_flush_buf.clear();
                return;
            }
            if (prev + allowed > cfg.target_positions) {
                allowed = cfg.target_positions - prev;
                total_positions.fetch_sub(n - allowed, std::memory_order_relaxed);
            }
            std::lock_guard<std::mutex> lock(io_mtx);
            if (bullet_fmt) {
                fout.write(reinterpret_cast<const char*>(b_flush_buf.data()),
                           static_cast<std::streamsize>(allowed * sizeof(BulletRecord)));
                b_flush_buf.clear();
            } else {
                fout.write(reinterpret_cast<const char*>(flush_buf.data()),
                           static_cast<std::streamsize>(allowed * sizeof(Record)));
                flush_buf.clear();
            }
        };

        while (total_positions.load(std::memory_order_relaxed) < cfg.target_positions) {
            Board board;
            uint64_t roll = rng() % 100;
            if (!book_fens.empty() && roll < 90) {
                std::uniform_int_distribution<size_t> bdist(0, book_fens.size() - 1);
                if (!board.set_fen(book_fens[bdist(rng)])) {
                    board.set_fen(Board::STARTPOS_FEN);
                }
                if ((rng() % 100) < 20) {
                    play_random_plies(board, 1 + static_cast<int>(rng() % 2), rng);
                }
            } else {
                board.set_fen(Board::STARTPOS_FEN);
                play_random_plies(board, 8 + static_cast<int>(rng() % 3), rng);
            }

            searcher.clear_tt();
            game_buf.clear();
            b_game_buf.clear();

            int win_streak = 0;
            int win_side = 0; // +1 white, -1 black
            int draw_streak = 0;
            uint8_t wdl_code = 1; // 0 = black win, 1 = draw, 2 = white win

            for (int ply = 0; ply < 240; ++ply) {
                legal.count = 0;
                generate_legal(board, legal, false);
                if (legal.empty()) {
                    if (board.in_check()) {
                        wdl_code = (board.side() == WHITE) ? 0 : 2;
                    } else {
                        wdl_code = 1;
                    }
                    break;
                }
                if (board.is_repetition() || board.is_fifty_move_draw() || board.is_insufficient_material()) {
                    wdl_code = 1;
                    break;
                }

                bool in_chk = board.in_check();
                searcher.arm_search();
                SearchResult res = searcher.search(board, limits);
                Move best = res.best_move;
                if (best.is_null()) {
                    best = legal[0];
                }

                int score_stm = res.score;
                int score_w = (board.side() == WHITE) ? score_stm : -score_stm;

                const int score_cap = bullet_fmt ? 3000 : 2000;
                if (!in_chk && !best.is_capture() && !best.is_promotion() &&
                    std::abs(score_stm) <= score_cap && popcount(board.all_occ()) >= 4) {
                    if (bullet_fmt) {
                        b_game_buf.push_back({encode_bullet_position(board, score_stm), board.side() == WHITE});
                    } else {
                        game_buf.push_back(encode_position(board, score_w));
                    }
                }

                // Adjudication
                if (std::abs(score_w) >= 1000) {
                    int sign = (score_w > 0) ? 1 : -1;
                    if (sign == win_side) {
                        ++win_streak;
                    } else {
                        win_side = sign;
                        win_streak = 1;
                    }
                    draw_streak = 0;
                    if (win_streak >= 5 && ply >= 12) {
                        wdl_code = (win_side > 0) ? 2 : 0;
                        break;
                    }
                } else {
                    win_streak = 0;
                    win_side = 0;
                    if (ply >= 40 && std::abs(score_w) <= 15) {
                        ++draw_streak;
                        if (draw_streak >= 10) {
                            wdl_code = 1;
                            break;
                        }
                    } else {
                        draw_streak = 0;
                    }
                }

                UndoState undo;
                board.make_move(best, undo);
            }

            if (wdl_code == 2) w_wins.fetch_add(1, std::memory_order_relaxed);
            else if (wdl_code == 0) b_wins.fetch_add(1, std::memory_order_relaxed);
            else draws.fetch_add(1, std::memory_order_relaxed);
            total_games.fetch_add(1, std::memory_order_relaxed);

            if (bullet_fmt) {
                for (auto& p : b_game_buf) {
                    p.rec.result = p.white_stm ? wdl_code : static_cast<uint8_t>(2 - wdl_code);
                    b_flush_buf.push_back(p.rec);
                }
            } else {
                for (auto& rec : game_buf) {
                    rec.wdl_code = wdl_code;
                    flush_buf.push_back(rec);
                }
            }
            const size_t buffered = bullet_fmt ? b_flush_buf.size() : flush_buf.size();
            if (buffered >= 2048 ||
                total_positions.load(std::memory_order_relaxed) + buffered >= cfg.target_positions) {
                flush_records();
            }
        }
        flush_records();
    };

    std::vector<std::thread> workers;
    workers.reserve(cfg.threads);
    for (int t = 0; t < cfg.threads; ++t) {
        workers.emplace_back(worker_fn, t);
    }

    uint64_t last_printed = 0;
    while (total_positions.load(std::memory_order_relaxed) < cfg.target_positions) {
        std::this_thread::sleep_for(std::chrono::seconds(5));
        uint64_t pos = total_positions.load(std::memory_order_relaxed);
        if (pos == last_printed && pos < cfg.target_positions) continue;
        last_printed = pos;
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        double rate = pos / std::max(0.1, elapsed);
        double eta = (pos > 0 && pos < cfg.target_positions) ? (cfg.target_positions - pos) / rate : 0.0;
        std::lock_guard<std::mutex> lock(io_mtx);
        std::cout << "  [" << pos << " / " << cfg.target_positions << " pos | "
                  << total_games.load(std::memory_order_relaxed) << " games | "
                  << "W/D/L=" << w_wins.load(std::memory_order_relaxed) << "/"
                  << draws.load(std::memory_order_relaxed) << "/"
                  << b_wins.load(std::memory_order_relaxed) << " | "
                  << static_cast<uint64_t>(rate) << " pos/s | ETA "
                  << static_cast<int>(eta) << "s]" << std::endl;
    }

    for (auto& w : workers) w.join();
    fout.flush();
    fout.close();

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    uint64_t final_pos = total_positions.load();
    std::cout << "Done: " << final_pos << " positions across " << total_games.load()
              << " games in " << static_cast<int>(elapsed) << "s ("
              << static_cast<uint64_t>(final_pos / std::max(0.1, elapsed)) << " pos/s) -> "
              << cfg.out_path << std::endl;
    return 0;
}
