#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#pragma pack(push, 1)
struct Record {
    uint16_t feats[32];
    uint8_t count;
    uint8_t stm;
    int16_t score_white;
    uint8_t wdl_code;
    uint8_t pad;
};
#pragma pack(pop)
static_assert(sizeof(Record) == 70, "Record must be 70 bytes");

static inline bool is_in_check(const uint8_t board[64], int ksq, int stm) {
    const int kr = ksq >> 3;
    const int kf = ksq & 7;
    const uint8_t opp = (stm == 0) ? 8 : 0;
    const uint8_t opp_p = opp + 1;
    const uint8_t opp_n = opp + 2;
    const uint8_t opp_b = opp + 3;
    const uint8_t opp_r = opp + 4;
    const uint8_t opp_q = opp + 5;
    const uint8_t opp_k = opp + 6;

    const int pr = (stm == 0) ? (kr + 1) : (kr - 1);
    if (pr >= 0 && pr < 8) {
        if (kf > 0 && board[pr * 8 + kf - 1] == opp_p) return true;
        if (kf < 7 && board[pr * 8 + kf + 1] == opp_p) return true;
    }

    static constexpr int kKnight[8][2] = {{-2,-1},{-2,1},{-1,-2},{-1,2},{1,-2},{1,2},{2,-1},{2,1}};
    for (int i = 0; i < 8; ++i) {
        int r = kr + kKnight[i][0], f = kf + kKnight[i][1];
        if (r >= 0 && r < 8 && f >= 0 && f < 8 && board[r * 8 + f] == opp_n) return true;
    }

    static constexpr int kOrtho[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};
    for (int i = 0; i < 4; ++i) {
        int r = kr + kOrtho[i][0], f = kf + kOrtho[i][1], step = 1;
        while (r >= 0 && r < 8 && f >= 0 && f < 8) {
            uint8_t p = board[r * 8 + f];
            if (p) {
                if (p == opp_r || p == opp_q || (step == 1 && p == opp_k)) return true;
                break;
            }
            r += kOrtho[i][0]; f += kOrtho[i][1]; ++step;
        }
    }

    static constexpr int kDiag[4][2] = {{-1,-1},{-1,1},{1,-1},{1,1}};
    for (int i = 0; i < 4; ++i) {
        int r = kr + kDiag[i][0], f = kf + kDiag[i][1], step = 1;
        while (r >= 0 && r < 8 && f >= 0 && f < 8) {
            uint8_t p = board[r * 8 + f];
            if (p) {
                if (p == opp_b || p == opp_q || (step == 1 && p == opp_k)) return true;
                break;
            }
            r += kDiag[i][0]; f += kDiag[i][1]; ++step;
        }
    }
    return false;
}

static inline bool is_tactical_uci(const uint8_t board[64], std::string_view uci) {
    if (uci.size() != 4) return true;
    int ff = uci[0] - 'a';
    int fr = uci[1] - '1';
    int tf = uci[2] - 'a';
    int tr = uci[3] - '1';
    if (ff < 0 || ff >= 8 || fr < 0 || fr >= 8 || tf < 0 || tf >= 8 || tr < 0 || tr >= 8) return true;
    int from_sq = fr * 8 + ff;
    int to_sq = tr * 8 + tf;
    if (board[to_sq] != 0) return true;
    uint8_t piece = board[from_sq];
    if ((piece == 1 || piece == 9) && ff != tf) return true;
    return false;
}

static inline bool parse_board_with_kings(std::string_view fen, uint16_t feats[32], uint8_t& count,
                                          uint8_t& stm, uint8_t board[64], int& wk_sq, int& bk_sq) {
    size_t sp = fen.find(' ');
    if (sp == std::string_view::npos || sp + 1 >= fen.size()) return false;
    std::string_view bstr = fen.substr(0, sp);
    char side = fen[sp + 1];
    if (side != 'w' && side != 'b') return false;
    stm = (side == 'w') ? 0 : 1;

    std::memset(board, 0, 64);
    wk_sq = -1;
    bk_sq = -1;
    int rank = 7, file_idx = 0, n = 0;

    for (char ch : bstr) {
        if (ch == '/') {
            --rank;
            file_idx = 0;
        } else if (ch >= '1' && ch <= '8') {
            file_idx += (ch - '0');
        } else {
            int col = -1, pt = -1;
            switch (ch) {
                case 'P': col = 0; pt = 0; break;
                case 'N': col = 0; pt = 1; break;
                case 'B': col = 0; pt = 2; break;
                case 'R': col = 0; pt = 3; break;
                case 'Q': col = 0; pt = 4; break;
                case 'K': col = 0; pt = 5; break;
                case 'p': col = 1; pt = 0; break;
                case 'n': col = 1; pt = 1; break;
                case 'b': col = 1; pt = 2; break;
                case 'r': col = 1; pt = 3; break;
                case 'q': col = 1; pt = 4; break;
                case 'k': col = 1; pt = 5; break;
                default: return false;
            }
            if (rank < 0 || file_idx > 7 || n >= 32) return false;
            int sq = rank * 8 + file_idx;
            feats[n++] = static_cast<uint16_t>(col * 384 + pt * 64 + sq);
            board[sq] = static_cast<uint8_t>(col * 8 + pt + 1);
            if (pt == 5) {
                if (col == 0) wk_sq = sq;
                else bk_sq = sq;
            }
            ++file_idx;
        }
    }
    if (n < 4 || n > 32 || wk_sq < 0 || bk_sq < 0) return false;
    for (int i = n; i < 32; ++i) feats[i] = 65535;
    count = static_cast<uint8_t>(n);
    return true;
}

static inline size_t find_matching_delim(std::string_view s, size_t pos, char open_c, char close_c) {
    int depth = 0;
    bool in_str = false;
    for (size_t i = pos; i < s.size(); ++i) {
        char c = s[i];
        if (c == '"' && (i == 0 || s[i - 1] != '\\')) {
            in_str = !in_str;
        } else if (!in_str) {
            if (c == open_c) ++depth;
            else if (c == close_c) {
                --depth;
                if (depth == 0) return i;
            }
        }
    }
    return std::string_view::npos;
}

static inline bool extract_string_field(std::string_view obj, std::string_view key, std::string_view& out) {
    size_t p = obj.find(key);
    if (p == std::string_view::npos) return false;
    p += key.size();
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == ':')) ++p;
    if (p >= obj.size() || obj[p] != '"') return false;
    ++p;
    size_t e = obj.find('"', p);
    if (e == std::string_view::npos) return false;
    out = obj.substr(p, e - p);
    return true;
}

static inline bool extract_int_field(std::string_view obj, std::string_view key, int& out) {
    size_t p = obj.find(key);
    if (p == std::string_view::npos) return false;
    p += key.size();
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == ':')) ++p;
    if (p >= obj.size()) return false;
    bool neg = false;
    if (obj[p] == '-') { neg = true; ++p; }
    if (p >= obj.size() || obj[p] < '0' || obj[p] > '9') return false;
    int val = 0;
    while (p < obj.size() && obj[p] >= '0' && obj[p] <= '9') {
        val = val * 10 + (obj[p] - '0');
        ++p;
    }
    out = neg ? -val : val;
    return true;
}

static std::string make_shard_path(const std::string& prefix, int idx) {
    char suffix[32];
    std::snprintf(suffix, sizeof(suffix), "_part%02d.bin", idx);
    return prefix + suffix;
}

int main(int argc, char** argv) {
    if (argc < 7) {
        std::fprintf(stderr,
            "Usage: %s <out_prefix> <shard_size> <max_total|0=all> <stride> <min_depth> <max_cp> [skip_shards=0]\n",
            argv[0]);
        return 1;
    }
    const std::string out_prefix = argv[1];
    const uint64_t shard_size = std::strtoull(argv[2], nullptr, 10);
    const uint64_t max_total  = std::strtoull(argv[3], nullptr, 10);
    const uint64_t stride     = std::strtoull(argv[4], nullptr, 10);
    const int min_depth       = std::atoi(argv[5]);
    const int max_cp          = std::atoi(argv[6]);
    const int skip_shards     = (argc >= 8) ? std::atoi(argv[7]) : 0;

    if (shard_size == 0) {
        std::fprintf(stderr, "Error: shard_size must be > 0\n");
        return 1;
    }

    int shard_idx = 0;
    uint64_t shard_pos = 0;
    std::string cur_path;
    FILE* fout = nullptr;

    auto open_shard = [&](int idx) -> bool {
        if (idx < skip_shards) {
            fout = nullptr;
            cur_path.clear();
            return true;
        }
        cur_path = make_shard_path(out_prefix, idx);
        fout = std::fopen(cur_path.c_str(), "wb");
        if (!fout) {
            std::perror("fopen");
            return false;
        }
        return true;
    };

    if (!open_shard(0)) return 1;

    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::vector<Record> buf;
    buf.reserve(200000);
    std::string line;
    line.reserve(4096);

    uint64_t seen = 0, total = 0, skip_depth = 0, skip_cp = 0, skip_chk = 0, skip_tac = 0;
    const double t0 = static_cast<double>(std::time(nullptr));

    std::fprintf(stderr,
        "C++ Multi-Shard Lichess Streamer -> %s_partXX.bin (shard=%llu, max=%llu, stride=%llu, min_depth=%d, max_cp=%d, skip_shards=%d)\n",
        out_prefix.c_str(), (unsigned long long)shard_size, (unsigned long long)max_total,
        (unsigned long long)stride, min_depth, max_cp, skip_shards);
    std::fflush(stderr);

    auto flush_buf = [&]() {
        if (!buf.empty()) {
            if (fout) {
                std::fwrite(buf.data(), sizeof(Record), buf.size(), fout);
            }
            buf.clear();
        }
    };

    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        ++seen;
        if (stride > 1 && (seen % stride) != 0) continue;

        std::string_view sv(line);
        std::string_view fen;
        if (!extract_string_field(sv, "\"fen\"", fen)) continue;

        size_t ev_pos = sv.find("\"evals\"");
        if (ev_pos == std::string_view::npos) continue;
        size_t arr_start = sv.find('[', ev_pos);
        if (arr_start == std::string_view::npos) continue;
        size_t arr_end = find_matching_delim(sv, arr_start, '[', ']');
        if (arr_end == std::string_view::npos) continue;

        int best_depth = -1;
        std::string_view best_ev;
        size_t cur = arr_start + 1;
        while (cur < arr_end) {
            size_t obj_start = sv.find('{', cur);
            if (obj_start == std::string_view::npos || obj_start >= arr_end) break;
            size_t obj_end = find_matching_delim(sv, obj_start, '{', '}');
            if (obj_end == std::string_view::npos || obj_end > arr_end) break;
            std::string_view ev_obj = sv.substr(obj_start, obj_end - obj_start + 1);
            int d = 0;
            if (extract_int_field(ev_obj, "\"depth\"", d) && d > best_depth) {
                best_depth = d;
                best_ev = ev_obj;
            }
            cur = obj_end + 1;
        }

        if (best_depth < min_depth || best_ev.empty()) {
            ++skip_depth;
            continue;
        }

        size_t pvs_pos = best_ev.find("\"pvs\"");
        if (pvs_pos == std::string_view::npos) continue;
        size_t pv0_start = best_ev.find('{', pvs_pos);
        if (pv0_start == std::string_view::npos) continue;
        size_t pv0_end = find_matching_delim(best_ev, pv0_start, '{', '}');
        if (pv0_end == std::string_view::npos) continue;
        std::string_view pv0 = best_ev.substr(pv0_start, pv0_end - pv0_start + 1);

        if (pv0.find("\"mate\"") != std::string_view::npos) {
            ++skip_cp;
            continue;
        }
        int score_w = 0;
        if (!extract_int_field(pv0, "\"cp\"", score_w) || std::abs(score_w) > max_cp) {
            ++skip_cp;
            continue;
        }

        Record rec{};
        uint8_t board[64];
        int wk_sq = -1, bk_sq = -1;
        if (!parse_board_with_kings(fen, rec.feats, rec.count, rec.stm, board, wk_sq, bk_sq)) continue;

        if (is_in_check(board, rec.stm == 0 ? wk_sq : bk_sq, rec.stm)) {
            ++skip_chk;
            continue;
        }

        std::string_view pv_line;
        if (!extract_string_field(pv0, "\"line\"", pv_line) || pv_line.empty()) {
            ++skip_tac;
            continue;
        }
        size_t sp = pv_line.find(' ');
        std::string_view first_uci = (sp == std::string_view::npos) ? pv_line : pv_line.substr(0, sp);
        if (is_tactical_uci(board, first_uci)) {
            ++skip_tac;
            continue;
        }

        rec.score_white = static_cast<int16_t>(score_w);
        rec.wdl_code = 255;
        rec.pad = 0;
        if (fout) {
            buf.push_back(rec);
        }
        ++total;
        ++shard_pos;

        if (buf.size() >= 200000) {
            flush_buf();
        }
        if (total % 5000000 == 0) {
            double dt = std::max(1.0, static_cast<double>(std::time(nullptr)) - t0);
            std::fprintf(stderr, "  Streamed %llu quiet pos (part%02d, seen=%llu, %.0f pos/s, %.0fs)\n",
                         (unsigned long long)total, shard_idx,
                         (unsigned long long)seen, total / dt, dt);
            std::fflush(stderr);
        }

        if (shard_pos >= shard_size) {
            flush_buf();
            if (fout) {
                std::fclose(fout);
                fout = nullptr;
                std::printf("SHARD_READY %s %llu\n", cur_path.c_str(), (unsigned long long)shard_pos);
                std::fflush(stdout);
            } else {
                std::fprintf(stderr, "  Skipped already-saved shard part%02d (%llu pos)\n",
                             shard_idx, (unsigned long long)shard_pos);
                std::fflush(stderr);
            }
            ++shard_idx;
            shard_pos = 0;
            if (max_total > 0 && total >= max_total) break;
            if (!open_shard(shard_idx)) return 1;
        } else if (max_total > 0 && total >= max_total) {
            break;
        }
    }

    flush_buf();
    if (fout) {
        std::fclose(fout);
        fout = nullptr;
        if (shard_pos > 0) {
            std::printf("SHARD_READY %s %llu\n", cur_path.c_str(), (unsigned long long)shard_pos);
            std::fflush(stdout);
        } else {
            std::remove(cur_path.c_str());
        }
    }

    double dt = std::max(1.0, static_cast<double>(std::time(nullptr)) - t0);
    std::fprintf(stderr,
        "Done: %llu quiet pos across %d shards (seen=%llu, skip_depth=%llu, skip_cp=%llu, skip_chk=%llu, skip_tac=%llu) in %.0fs (%.0f pos/s)\n",
        (unsigned long long)total, shard_idx + (shard_pos > 0 ? 1 : 0),
        (unsigned long long)seen, (unsigned long long)skip_depth,
        (unsigned long long)skip_cp, (unsigned long long)skip_chk,
        (unsigned long long)skip_tac, dt, total / dt);
    return 0;
}
