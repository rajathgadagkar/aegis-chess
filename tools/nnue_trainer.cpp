#include "bitboard.hpp"
#include "board.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include "search.hpp"
#include "tb.hpp"
#include "zobrist.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace chess;

namespace {

constexpr int KING_BKTS   = nnue::KING_BUCKETS;
constexpr int BASE_IN_SZ  = nnue::BASE_INPUT_SIZE;
constexpr int IN_SZ       = nnue::INPUT_SIZE;
constexpr int HID_SZ      = nnue::HIDDEN_SIZE;
constexpr int OUT_BUCKETS = nnue::OUTPUT_BUCKETS;
constexpr float K_SCALE   = 400.0f;
constexpr float OUT_SCALE = static_cast<float>(nnue::SCALE);

struct Sample {
    uint16_t white_feats[32];
    uint16_t black_feats[32];
    uint8_t count = 0;
    uint8_t stm = WHITE;
    uint8_t white_kb = 0;
    uint8_t black_kb = 0;
    uint8_t white_m = 0;     // 0 or 7 horizontal mirror mask
    uint8_t black_m = 0;     // 0 or 7 horizontal mirror mask
    int16_t score_white = 0; // centipawns from White's POV
    float wdl_white = 0.5f;  // 1.0 = White win, 0.5 = draw, 0.0 = Black win
    uint32_t game_id = 0;    // Game identifier for leak-free train/val splitting
};

inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

Sample extract_sample(const Board& b, int score_white, float wdl_white) {
    Sample s;
    s.stm = static_cast<uint8_t>(b.side());
    s.white_kb = static_cast<uint8_t>(nnue::king_bucket(WHITE, b.king_sq(WHITE)));
    s.black_kb = static_cast<uint8_t>(nnue::king_bucket(BLACK, b.king_sq(BLACK)));
    s.white_m  = static_cast<uint8_t>(nnue::king_mirror_mask(b.king_sq(WHITE), true));
    s.black_m  = static_cast<uint8_t>(nnue::king_mirror_mask(b.king_sq(BLACK), true));
    s.score_white = static_cast<int16_t>(std::clamp(score_white, -2000, 2000));
    s.wdl_white = wdl_white;
    Bitboard occ = b.all_occ();
    uint8_t n = 0;
    while (occ && n < 32) {
        int sq = pop_lsb(occ);
        Piece p = b.piece_on(sq);
        s.white_feats[n] = static_cast<uint16_t>(nnue::base_feature_index(WHITE, 0, p, sq));
        s.black_feats[n] = static_cast<uint16_t>(nnue::base_feature_index(BLACK, 0, p, sq));
        ++n;
    }
    s.count = n;
    return s;
}

bool load_epd(const std::string& path, std::vector<Sample>& out) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    Board b;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        size_t p1 = line.find('|');
        if (p1 == std::string::npos) continue;
        size_t p2 = line.find('|', p1 + 1);
        std::string fen = line.substr(0, p1);
        while (!fen.empty() && fen.back() == ' ') fen.pop_back();
        if (!b.set_fen(fen)) continue;

        int score_w = 0;
        float wdl_w = 0.5f;
        if (p2 != std::string::npos) {
            score_w = std::stoi(line.substr(p1 + 1, p2 - p1 - 1));
            wdl_w = std::stof(line.substr(p2 + 1));
        } else {
            wdl_w = std::stof(line.substr(p1 + 1));
            score_w = (b.side() == WHITE ? evaluate(b) : -evaluate(b));
        }
        out.push_back(extract_sample(b, score_w, wdl_w));
        out.back().game_id = static_cast<uint32_t>(out.size() / 64);
    }
    return !out.empty();
}

constexpr char DS_MAGIC[8] = {'A', 'E', 'G', 'I', 'S', 'D', 'S', '1'};

bool save_bin(const std::string& path, const std::vector<Sample>& samples,
              size_t begin_idx, bool append) {
    if (begin_idx > samples.size()) return false;
    uint64_t add_count = static_cast<uint64_t>(samples.size() - begin_idx);
    std::fstream fs;
    bool existing = false;
    uint64_t prev_count = 0;

    if (append) {
        fs.open(path, std::ios::in | std::ios::out | std::ios::binary);
        if (fs.is_open()) {
            char magic[8]{};
            fs.read(magic, 8);
            fs.read(reinterpret_cast<char*>(&prev_count), sizeof(prev_count));
            if (fs && std::memcmp(magic, DS_MAGIC, 8) == 0) {
                existing = true;
            } else {
                fs.close();
            }
        }
    }

    if (existing) {
        fs.seekp(0, std::ios::end);
    } else {
        fs.open(path, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!fs) return false;
        fs.write(DS_MAGIC, 8);
        uint64_t zero = 0;
        fs.write(reinterpret_cast<const char*>(&zero), sizeof(zero));
    }

    for (size_t i = begin_idx; i < samples.size(); ++i) {
        const Sample& s = samples[i];
        uint8_t wdl_code = (s.wdl_white > 0.75f) ? 2 : (s.wdl_white < 0.25f ? 0 : 1);
        fs.write(reinterpret_cast<const char*>(&s.count), 1);
        fs.write(reinterpret_cast<const char*>(&s.stm), 1);
        fs.write(reinterpret_cast<const char*>(&s.score_white), sizeof(s.score_white));
        fs.write(reinterpret_cast<const char*>(&wdl_code), 1);
        fs.write(reinterpret_cast<const char*>(s.white_feats),
                 static_cast<std::streamsize>(s.count) * static_cast<std::streamsize>(sizeof(uint16_t)));
    }

    uint64_t new_total = prev_count + add_count;
    fs.seekp(8, std::ios::beg);
    fs.write(reinterpret_cast<const char*>(&new_total), sizeof(new_total));
    return static_cast<bool>(fs);
}

bool load_bin(const std::string& path, std::vector<Sample>& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[8]{};
    uint64_t count = 0;
    in.read(magic, 8);
    in.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!in || std::memcmp(magic, DS_MAGIC, 8) != 0) return false;

    out.reserve(out.size() + static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
        Sample s;
        uint8_t wdl_code = 1;
        in.read(reinterpret_cast<char*>(&s.count), 1);
        in.read(reinterpret_cast<char*>(&s.stm), 1);
        in.read(reinterpret_cast<char*>(&s.score_white), sizeof(s.score_white));
        in.read(reinterpret_cast<char*>(&wdl_code), 1);
        if (!in || s.count > 32) return false;
        in.read(reinterpret_cast<char*>(s.white_feats),
                static_cast<std::streamsize>(s.count) * static_cast<std::streamsize>(sizeof(uint16_t)));
        if (!in) return false;
        s.wdl_white = (wdl_code == 2) ? 1.0f : (wdl_code == 0 ? 0.0f : 0.5f);
        for (uint8_t f = 0; f < s.count; ++f) {
            uint16_t wf = s.white_feats[f];
            s.black_feats[f] = static_cast<uint16_t>(((wf < 384) ? (wf + 384) : (wf - 384)) ^ 56);
            if (wf >= 320 && wf < 384) {
                int wk = wf - 320;
                s.white_kb = static_cast<uint8_t>(nnue::king_bucket(WHITE, wk));
                s.white_m  = static_cast<uint8_t>(nnue::king_mirror_mask(wk, true));
            } else if (wf >= 704 && wf < 768) {
                int bk = wf - 704;
                s.black_kb = static_cast<uint8_t>(nnue::king_bucket(BLACK, bk));
                s.black_m  = static_cast<uint8_t>(nnue::king_mirror_mask(bk, true));
            }
        }
        s.game_id = static_cast<uint32_t>(out.size() / 64);
        out.push_back(s);
    }
    return true;
}

void generate_selfplay(int num_games, int depth, uint64_t fixed_nodes, int threads, uint64_t base_seed,
                       const std::string& save_epd, std::vector<Sample>& dataset) {
    std::atomic<int> games_done{0};
    std::mutex ds_mtx;
    std::ofstream epd_out;
    if (!save_epd.empty()) {
        epd_out.open(save_epd);
    }

    auto worker_fn = [&](int tid) {
        std::mt19937_64 rng(base_seed + static_cast<uint64_t>(tid) * 999983ULL);
        Searcher searcher(8, 1);

        struct PendingPos {
            std::string fen;
            Sample sample;
        };
        std::vector<PendingPos> game_positions;
        game_positions.reserve(128);

        while (true) {
            int g = games_done.fetch_add(1);
            if (g >= num_games) break;

            Board b;
            b.set_fen(Board::STARTPOS_FEN);
            searcher.clear_tt();
            game_positions.clear();

            // 8 or 9 random opening plies for diversity across both colors
            bool aborted = false;
            int rand_plies = 8 + static_cast<int>(rng() & 1ULL);
            for (int r = 0; r < rand_plies; ++r) {
                MoveList legal;
                generate_legal(b, legal, false);
                if (legal.empty()) {
                    aborted = true;
                    break;
                }
                Move m = legal[rng() % static_cast<uint64_t>(legal.size())];
                UndoState u;
                b.make_move(m, u);
            }
            if (aborted) continue;

            float result_white = 0.5f;
            int adj_win_cnt = 0;
            int adj_loss_cnt = 0;
            int draw_cnt = 0;

            for (int ply = 0; ply < 220; ++ply) {
                if (b.is_repetition() || b.is_fifty_move_draw() || b.is_insufficient_material()) {
                    result_white = 0.5f;
                    break;
                }
                MoveList legal;
                generate_legal(b, legal, false);
                if (legal.empty()) {
                    if (b.in_check()) {
                        result_white = (b.side() == WHITE) ? 0.0f : 1.0f;
                    } else {
                        result_white = 0.5f;
                    }
                    break;
                }

                SearchLimits lim;
                if (fixed_nodes > 0) {
                    lim.max_nodes = fixed_nodes;
                    lim.max_depth = 32;
                } else {
                    lim.max_depth = depth;
                }
                lim.silent = true;
                SearchResult res = searcher.search(b, lim);
                if (res.best_move.is_null()) break;

                int score_w = (b.side() == WHITE) ? res.score : -res.score;

                // Record quiet, non-tactical positions
                if (!b.in_check() && !res.best_move.is_capture() && !res.best_move.is_promotion() &&
                    std::abs(score_w) <= 1200) {
                    PendingPos pp;
                    if (!save_epd.empty()) pp.fen = b.to_fen();
                    pp.sample = extract_sample(b, score_w, 0.5f);
                    game_positions.push_back(std::move(pp));
                }

                // Adjudication for speed
                if (score_w >= 850) {
                    ++adj_win_cnt;
                    adj_loss_cnt = 0;
                    if (adj_win_cnt >= 4) { result_white = 1.0f; break; }
                } else if (score_w <= -850) {
                    ++adj_loss_cnt;
                    adj_win_cnt = 0;
                    if (adj_loss_cnt >= 4) { result_white = 0.0f; break; }
                } else {
                    adj_win_cnt = adj_loss_cnt = 0;
                }

                if (ply >= 50 && std::abs(score_w) <= 15) {
                    if (++draw_cnt >= 10) { result_white = 0.5f; break; }
                } else {
                    draw_cnt = 0;
                }

                UndoState u;
                b.make_move(res.best_move, u);
            }

            std::lock_guard<std::mutex> lock(ds_mtx);
            uint32_t gid = static_cast<uint32_t>(g + 1);
            for (auto& pp : game_positions) {
                pp.sample.wdl_white = result_white;
                pp.sample.game_id = gid;
                dataset.push_back(pp.sample);
                if (epd_out.is_open()) {
                    epd_out << pp.fen << " | " << pp.sample.score_white << " | " << result_white << "\n";
                }
            }
            if ((g + 1) % 200 == 0 || g + 1 == num_games) {
                std::cout << "  Generated " << (g + 1) << "/" << num_games
                          << " games (" << dataset.size() << " quiet positions)" << std::endl;
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker_fn, t);
    for (auto& th : pool) th.join();
}

struct FloatNet {
    std::vector<float> ft_shared; // BASE_IN_SZ * HID_SZ (factorized shared weights)
    std::vector<float> ft_w;      // IN_SZ * HID_SZ (per-king-bucket residual weights)
    std::vector<float> ft_b;      // HID_SZ
    std::vector<float> out_w;     // OUT_BUCKETS * 2 * HID_SZ
    std::vector<float> out_b;     // OUT_BUCKETS

    FloatNet()
        : ft_shared(BASE_IN_SZ * HID_SZ, 0.0f),
          ft_w(IN_SZ * HID_SZ, 0.0f),
          ft_b(HID_SZ, 0.0f),
          out_w(OUT_BUCKETS * 2 * HID_SZ, 0.0f),
          out_b(OUT_BUCKETS, 0.0f) {}

    void init_random(uint64_t seed = 42) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> d_ft(0.0f, 0.06f);
        std::normal_distribution<float> d_out(0.0f, 0.11f);
        for (float& v : ft_shared) v = d_ft(rng);
        std::fill(ft_w.begin(), ft_w.end(), 0.0f);
        for (float& v : ft_b) v = 0.05f;
        for (float& v : out_w) v = d_out(rng);
        std::fill(out_b.begin(), out_b.end(), 0.0f);
    }

    void load_from_quantized(const nnue::Network& q) {
        const float inv_qa = 1.0f / static_cast<float>(nnue::QA);
        const float inv_qb = 1.0f / static_cast<float>(nnue::QB);
        const float inv_kb = 1.0f / static_cast<float>(KING_BKTS);
        for (int f = 0; f < BASE_IN_SZ * HID_SZ; ++f) {
            float avg = 0.0f;
            for (int kb = 0; kb < KING_BKTS; ++kb) {
                avg += static_cast<float>(q.ft_weights[kb * BASE_IN_SZ * HID_SZ + f]) * inv_qa;
            }
            avg *= inv_kb;
            ft_shared[f] = avg;
            for (int kb = 0; kb < KING_BKTS; ++kb) {
                ft_w[kb * BASE_IN_SZ * HID_SZ + f] =
                    static_cast<float>(q.ft_weights[kb * BASE_IN_SZ * HID_SZ + f]) * inv_qa - avg;
            }
        }
        for (int i = 0; i < HID_SZ; ++i) ft_b[i] = static_cast<float>(q.ft_biases[i]) * inv_qa;
        for (int b = 0; b < OUT_BUCKETS; ++b) {
            for (int i = 0; i < 2 * HID_SZ; ++i) {
                out_w[b * 2 * HID_SZ + i] = static_cast<float>(q.out_weights[b][i]) * inv_qb;
            }
            out_b[b] = static_cast<float>(q.out_bias[b]) * inv_qa * inv_qb;
        }

        // Break symmetry on zero-padded neurons when expanding from a smaller hidden layer (e.g. 256 -> 512).
        std::mt19937_64 rng(3401ULL);
        std::normal_distribution<float> d_ft(0.0f, 0.04f);
        int expanded = 0;
        for (int i = 0; i < HID_SZ; ++i) {
            bool is_zero = (q.ft_biases[i] == 0);
            if (is_zero) {
                for (int b = 0; b < OUT_BUCKETS && is_zero; ++b) {
                    if (q.out_weights[b][i] != 0 || q.out_weights[b][HID_SZ + i] != 0) is_zero = false;
                }
            }
            if (is_zero) {
                ++expanded;
                ft_b[i] = 0.05f;
                for (int f = 0; f < BASE_IN_SZ; ++f) {
                    ft_shared[f * HID_SZ + i] = d_ft(rng);
                }
                for (int b = 0; b < OUT_BUCKETS; ++b) {
                    out_w[b * 2 * HID_SZ + i]          = 0.0f;
                    out_w[b * 2 * HID_SZ + HID_SZ + i] = 0.0f;
                }
            }
        }
        if (expanded > 0) {
            std::cout << "  Expanded " << expanded << " zero-padded neurons with small symmetry-breaking weights" << std::endl;
        }
    }

    std::unique_ptr<nnue::Network> quantize() const {
        auto q = std::make_unique<nnue::Network>();
        q->num_king_buckets = KING_BKTS;
        q->ft_weights.assign(static_cast<size_t>(KING_BKTS) * BASE_IN_SZ * HID_SZ, 0);
        for (int kb = 0; kb < KING_BKTS; ++kb) {
            const int kb_off = kb * BASE_IN_SZ * HID_SZ;
            for (int f = 0; f < BASE_IN_SZ * HID_SZ; ++f) {
                float baked = ft_shared[f] + ft_w[kb_off + f];
                q->ft_weights[kb_off + f] = static_cast<int16_t>(
                    std::clamp<int>(static_cast<int>(std::lround(baked * nnue::QA)), -32000, 32000));
            }
        }
        for (int i = 0; i < HID_SZ; ++i) {
            q->ft_biases[i] = static_cast<int16_t>(
                std::clamp<int>(static_cast<int>(std::lround(ft_b[i] * nnue::QA)), -32000, 32000));
        }
        for (int b = 0; b < OUT_BUCKETS; ++b) {
            for (int i = 0; i < 2 * HID_SZ; ++i) {
                q->out_weights[b][i] = static_cast<int16_t>(
                    std::clamp<int>(static_cast<int>(std::lround(out_w[b * 2 * HID_SZ + i] * nnue::QB)), -127, 127));
            }
            q->out_bias[b] = static_cast<int32_t>(std::lround(out_b[b] * nnue::QA * nnue::QB));
        }
        q->fast_screlu_safe = true;
        q->loaded = true;
        return q;
    }
};

struct Grads {
    std::vector<float> ft_shared;
    std::vector<float> ft_w;
    std::vector<float> ft_b;
    std::vector<float> out_w;
    std::vector<float> out_b;
    double loss = 0.0;

    Grads()
        : ft_shared(BASE_IN_SZ * HID_SZ, 0.0f),
          ft_w(IN_SZ * HID_SZ, 0.0f),
          ft_b(HID_SZ, 0.0f),
          out_w(OUT_BUCKETS * 2 * HID_SZ, 0.0f),
          out_b(OUT_BUCKETS, 0.0f) {}

    void zero() {
        std::fill(ft_shared.begin(), ft_shared.end(), 0.0f);
        std::fill(ft_w.begin(), ft_w.end(), 0.0f);
        std::fill(ft_b.begin(), ft_b.end(), 0.0f);
        std::fill(out_w.begin(), out_w.end(), 0.0f);
        std::fill(out_b.begin(), out_b.end(), 0.0f);
        loss = 0.0;
    }
};

double eval_loss(const FloatNet& net, const std::vector<Sample>& data,
                 size_t begin, size_t end, float wdl_weight) {
    double total = 0.0;
    float acc_w[HID_SZ];
    float acc_b[HID_SZ];

    for (size_t idx = begin; idx < end; ++idx) {
        const Sample& s = data[idx];
        const int bkt = nnue::output_bucket(s.count);
        const float* ow = net.out_w.data() + static_cast<size_t>(bkt) * (2 * HID_SZ);
        const size_t w_off = static_cast<size_t>(s.white_kb) * BASE_IN_SZ;
        const size_t b_off = static_cast<size_t>(s.black_kb) * BASE_IN_SZ;

        std::memcpy(acc_w, net.ft_b.data(), sizeof(acc_w));
        std::memcpy(acc_b, net.ft_b.data(), sizeof(acc_b));
        for (uint8_t f = 0; f < s.count; ++f) {
            const size_t wf = static_cast<size_t>(s.white_feats[f] ^ s.white_m);
            const size_t bf = static_cast<size_t>(s.black_feats[f] ^ s.black_m);
            const float* ws = net.ft_shared.data() + wf * HID_SZ;
            const float* bs = net.ft_shared.data() + bf * HID_SZ;
            const float* ww = net.ft_w.data() + (w_off + wf) * HID_SZ;
            const float* bw = net.ft_w.data() + (b_off + bf) * HID_SZ;
            for (int i = 0; i < HID_SZ; ++i) {
                acc_w[i] += ws[i] + ww[i];
                acc_b[i] += bs[i] + bw[i];
            }
        }
        const float* us   = (s.stm == WHITE) ? acc_w : acc_b;
        const float* them = (s.stm == WHITE) ? acc_b : acc_w;
        float out = net.out_b[bkt];
        for (int i = 0; i < HID_SZ; ++i) {
            float vu = std::clamp(us[i], 0.0f, 1.0f);
            float vt = std::clamp(them[i], 0.0f, 1.0f);
            out += vu * vu * ow[i] + vt * vt * ow[HID_SZ + i];
        }
        float pred = sigmoid(out * OUT_SCALE / K_SCALE);
        float score_stm = (s.stm == WHITE) ? static_cast<float>(s.score_white)
                                           : static_cast<float>(-s.score_white);
        float wdl_stm   = (s.stm == WHITE) ? s.wdl_white : (1.0f - s.wdl_white);
        float target    = (1.0f - wdl_weight) * sigmoid(score_stm / K_SCALE) + wdl_weight * wdl_stm;
        float diff = pred - target;
        total += static_cast<double>(diff * diff);
    }
    return total / static_cast<double>(std::max<size_t>(1, end - begin));
}

void adam_step(float& param, float& m, float& v, float g,
               float lr, float bc1, float bc2, float clamp_lim, float wd = 1e-5f) {
    constexpr float BETA1 = 0.9f;
    constexpr float BETA2 = 0.999f;
    constexpr float EPS   = 1e-8f;
    g += wd * param;
    m = BETA1 * m + (1.0f - BETA1) * g;
    v = BETA2 * v + (1.0f - BETA2) * g * g;
    float m_hat = m / bc1;
    float v_hat = v / bc2;
    param -= lr * m_hat / (std::sqrt(v_hat) + EPS);
    param = std::clamp(param, -clamp_lim, clamp_lim);
}

} // namespace

int main(int argc, char** argv) {
    attacks::init();
    zobrist::init();
    tb::init();

    int num_games = 0;
    bool games_set = false;
    int depth = 6;
    uint64_t fixed_nodes = 0;
    int epochs = 35;
    int batch_size = 4096;
    int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    float lr = 0.0012f;
    float wdl_weight = 0.10f;
    uint64_t seed = 0xAE615004ULL;
    std::string load_path;
    std::vector<std::string> load_bins;
    std::string save_epd;
    std::string save_bin_path;
    std::string append_bin_path;
    std::string selfplay_net_path;
    std::string resume_net_path;
    std::string out_nnue = "networks/aegis-v8.nnue";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--games" && i + 1 < argc) { num_games = std::stoi(argv[++i]); games_set = true; }
        else if (arg == "--depth" && i + 1 < argc) depth = std::stoi(argv[++i]);
        else if (arg == "--nodes" && i + 1 < argc) fixed_nodes = std::stoull(argv[++i]);
        else if (arg == "--epochs" && i + 1 < argc) epochs = std::stoi(argv[++i]);
        else if (arg == "--batch" && i + 1 < argc) batch_size = std::stoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (arg == "--lr" && i + 1 < argc) lr = std::stof(argv[++i]);
        else if (arg == "--wdl" && i + 1 < argc) wdl_weight = std::stof(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (arg == "--load" && i + 1 < argc) load_path = argv[++i];
        else if (arg == "--load-bin" && i + 1 < argc) load_bins.push_back(argv[++i]);
        else if (arg == "--save-epd" && i + 1 < argc) save_epd = argv[++i];
        else if (arg == "--save-bin" && i + 1 < argc) save_bin_path = argv[++i];
        else if (arg == "--append-bin" && i + 1 < argc) append_bin_path = argv[++i];
        else if (arg == "--selfplay-net" && i + 1 < argc) selfplay_net_path = argv[++i];
        else if (arg == "--resume" && i + 1 < argc) resume_net_path = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_nnue = argv[++i];
    }
    if (!games_set && load_path.empty() && load_bins.empty()) {
        num_games = 1200;
    }

    std::cout << "=== AegisChess NNUE Trainer ((" << KING_BKTS << "x" << BASE_IN_SZ
              << " -> " << HID_SZ << ")x2 -> " << OUT_BUCKETS << " SCReLU) ===" << std::endl;
    std::cout << "Threads: " << threads << " | Epochs: " << epochs
              << " | Batch: " << batch_size << " | LR: " << lr
              << " | WDL weight: " << wdl_weight << std::endl;

    std::vector<Sample> dataset;
    auto t0 = std::chrono::steady_clock::now();

    if (!load_path.empty()) {
        std::cout << "Loading EPD dataset from " << load_path << "..." << std::endl;
        if (!load_epd(load_path, dataset)) {
            std::cerr << "Failed to load EPD dataset: " << load_path << std::endl;
            return 1;
        }
    }
    for (const auto& bp : load_bins) {
        size_t before = dataset.size();
        std::cout << "Loading binary shard " << bp << "..." << std::endl;
        if (!load_bin(bp, dataset)) {
            std::cerr << "Failed to load binary shard: " << bp << std::endl;
            return 1;
        }
        std::cout << "  Loaded " << (dataset.size() - before) << " positions" << std::endl;
    }

    if (num_games > 0) {
        if (!selfplay_net_path.empty()) {
            if (!nnue::load_network(selfplay_net_path)) {
                std::cerr << "Failed to load self-play network: " << selfplay_net_path << std::endl;
                return 1;
            }
            nnue::set_enabled(true);
            std::cout << "Self-play eval: NNUE (" << selfplay_net_path << ")" << std::endl;
        } else {
            nnue::set_enabled(false);
            std::cout << "Self-play eval: HCE" << std::endl;
        }
        size_t before_gen = dataset.size();
        if (fixed_nodes > 0) {
            std::cout << "Generating " << num_games << " self-play games at " << fixed_nodes << " nodes/move..." << std::endl;
        } else {
            std::cout << "Generating " << num_games << " self-play games at depth " << depth << "..." << std::endl;
        }
        generate_selfplay(num_games, depth, fixed_nodes, threads, seed, save_epd, dataset);

        if (!save_bin_path.empty()) {
            if (save_bin(save_bin_path, dataset, before_gen, false)) {
                std::cout << "Saved " << (dataset.size() - before_gen) << " positions to " << save_bin_path << std::endl;
            } else {
                std::cerr << "Failed to save binary shard: " << save_bin_path << std::endl;
            }
        }
        if (!append_bin_path.empty()) {
            if (save_bin(append_bin_path, dataset, before_gen, true)) {
                std::cout << "Appended " << (dataset.size() - before_gen) << " positions to " << append_bin_path << std::endl;
            } else {
                std::cerr << "Failed to append binary shard: " << append_bin_path << std::endl;
            }
        }
    }

    if (epochs <= 0) {
        std::cout << "Data generation complete (" << dataset.size() << " total positions). Skipping training." << std::endl;
        return 0;
    }

    if (dataset.size() < 200) {
        std::cerr << "Dataset too small (" << dataset.size() << " positions)." << std::endl;
        return 1;
    }

    auto t_data = std::chrono::duration_cast<std::chrono::seconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
    std::cout << "Dataset ready: " << dataset.size() << " positions (" << t_data << " s)" << std::endl;

    // Game-level train/validation split (~90% train / 10% val) so positions from
    // the same game never leak across splits.
    auto is_train_game = [](const Sample& s) {
        uint64_t h = static_cast<uint64_t>(s.game_id) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 30;
        return (h % 10ULL) != 0ULL;
    };
    auto split_it = std::partition(dataset.begin(), dataset.end(), is_train_game);
    size_t train_size = static_cast<size_t>(std::distance(dataset.begin(), split_it));
    size_t val_size = dataset.size() - train_size;
    if (val_size < 100 || train_size < 100) {
        val_size = std::max<size_t>(100, dataset.size() / 10);
        train_size = dataset.size() - val_size;
    }

    std::mt19937_64 shuffle_rng(20261209ULL);
    std::shuffle(dataset.begin(), dataset.begin() + static_cast<std::ptrdiff_t>(train_size), shuffle_rng);
    std::cout << "Game-level split: " << train_size << " train / " << val_size << " val positions" << std::endl;

    FloatNet net;
    if (!resume_net_path.empty()) {
        if (!nnue::load_network(resume_net_path, false)) {
            std::cerr << "Failed to load resume network: " << resume_net_path << std::endl;
            return 1;
        }
        net.load_from_quantized(nnue::global_network());
        std::cout << "Resumed weights from " << resume_net_path << std::endl;
    } else {
        net.init_random(1337ULL);
    }

    FloatNet m_state, v_state;
    FloatNet best_net = net;
    double best_val_mse = std::numeric_limits<double>::max();
    std::vector<Grads> tgrads(static_cast<size_t>(threads));
    int step = 0;

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Initial val MSE: " << eval_loss(net, dataset, train_size, dataset.size(), wdl_weight)
              << std::endl;

    for (int ep = 1; ep <= epochs; ++ep) {
        std::shuffle(dataset.begin(), dataset.begin() + static_cast<std::ptrdiff_t>(train_size), shuffle_rng);

        // Cosine decay from lr down to 0.05 * lr
        float progress = static_cast<float>(ep - 1) / static_cast<float>(std::max(1, epochs - 1));
        float cur_lr = lr * (0.05f + 0.95f * 0.5f * (1.0f + std::cos(3.14159265f * progress)));

        double epoch_loss = 0.0;
        size_t batches = 0;

        for (size_t b_start = 0; b_start < train_size; b_start += static_cast<size_t>(batch_size)) {
            size_t b_end = std::min(train_size, b_start + static_cast<size_t>(batch_size));
            size_t b_len = b_end - b_start;
            if (b_len == 0) break;

            std::vector<std::thread> workers;
            workers.reserve(threads);

            for (int t = 0; t < threads; ++t) {
                size_t t_begin = b_start + (b_len * static_cast<size_t>(t)) / static_cast<size_t>(threads);
                size_t t_end   = b_start + (b_len * static_cast<size_t>(t + 1)) / static_cast<size_t>(threads);
                workers.emplace_back([&, t, t_begin, t_end]() {
                    Grads& g = tgrads[static_cast<size_t>(t)];
                    g.zero();
                    float acc_w[HID_SZ];
                    float acc_b[HID_SZ];
                    float d_us[HID_SZ];
                    float d_them[HID_SZ];

                    for (size_t idx = t_begin; idx < t_end; ++idx) {
                        const Sample& s = dataset[idx];
                        const int bkt = nnue::output_bucket(s.count);
                        const size_t ow_off = static_cast<size_t>(bkt) * (2 * HID_SZ);
                        const float* ow = net.out_w.data() + ow_off;
                        float* g_ow = g.out_w.data() + ow_off;
                        const size_t w_off = static_cast<size_t>(s.white_kb) * BASE_IN_SZ;
                        const size_t b_off = static_cast<size_t>(s.black_kb) * BASE_IN_SZ;

                        std::memcpy(acc_w, net.ft_b.data(), sizeof(acc_w));
                        std::memcpy(acc_b, net.ft_b.data(), sizeof(acc_b));

                        for (uint8_t f = 0; f < s.count; ++f) {
                            const size_t wf = static_cast<size_t>(s.white_feats[f] ^ s.white_m);
                            const size_t bf = static_cast<size_t>(s.black_feats[f] ^ s.black_m);
                            const float* ws = net.ft_shared.data() + wf * HID_SZ;
                            const float* bs = net.ft_shared.data() + bf * HID_SZ;
                            const float* ww = net.ft_w.data() + (w_off + wf) * HID_SZ;
                            const float* bw = net.ft_w.data() + (b_off + bf) * HID_SZ;
                            for (int i = 0; i < HID_SZ; ++i) {
                                acc_w[i] += ws[i] + ww[i];
                                acc_b[i] += bs[i] + bw[i];
                            }
                        }

                        const float* us   = (s.stm == WHITE) ? acc_w : acc_b;
                        const float* them = (s.stm == WHITE) ? acc_b : acc_w;

                        float out = net.out_b[bkt];
                        for (int i = 0; i < HID_SZ; ++i) {
                            float vu = std::clamp(us[i], 0.0f, 1.0f);
                            float vt = std::clamp(them[i], 0.0f, 1.0f);
                            out += vu * vu * ow[i] + vt * vt * ow[HID_SZ + i];
                        }

                        float pred = sigmoid(out * OUT_SCALE / K_SCALE);
                        float score_stm = (s.stm == WHITE) ? static_cast<float>(s.score_white)
                                                           : static_cast<float>(-s.score_white);
                        float wdl_stm   = (s.stm == WHITE) ? s.wdl_white : (1.0f - s.wdl_white);
                        float target    = (1.0f - wdl_weight) * sigmoid(score_stm / K_SCALE) + wdl_weight * wdl_stm;

                        float diff = pred - target;
                        g.loss += static_cast<double>(diff * diff);

                        float d_raw = 2.0f * diff * pred * (1.0f - pred) * (OUT_SCALE / K_SCALE);
                        g.out_b[bkt] += d_raw;

                        for (int i = 0; i < HID_SZ; ++i) {
                            float vu = std::clamp(us[i], 0.0f, 1.0f);
                            float vt = std::clamp(them[i], 0.0f, 1.0f);
                            g_ow[i]          += d_raw * vu * vu;
                            g_ow[HID_SZ + i] += d_raw * vt * vt;
                            d_us[i]   = (us[i] > 0.0f && us[i] < 1.0f) ? (d_raw * ow[i] * 2.0f * vu) : 0.0f;
                            d_them[i] = (them[i] > 0.0f && them[i] < 1.0f) ? (d_raw * ow[HID_SZ + i] * 2.0f * vt) : 0.0f;
                        }

                        const float* d_w = (s.stm == WHITE) ? d_us : d_them;
                        const float* d_b = (s.stm == WHITE) ? d_them : d_us;

                        for (int i = 0; i < HID_SZ; ++i) {
                            g.ft_b[i] += d_w[i] + d_b[i];
                        }
                        for (uint8_t f = 0; f < s.count; ++f) {
                            const size_t wf = static_cast<size_t>(s.white_feats[f] ^ s.white_m);
                            const size_t bf = static_cast<size_t>(s.black_feats[f] ^ s.black_m);
                            float* gws = g.ft_shared.data() + wf * HID_SZ;
                            float* gbs = g.ft_shared.data() + bf * HID_SZ;
                            float* gw  = g.ft_w.data() + (w_off + wf) * HID_SZ;
                            float* gb  = g.ft_w.data() + (b_off + bf) * HID_SZ;
                            for (int i = 0; i < HID_SZ; ++i) {
                                gws[i] += d_w[i];
                                gbs[i] += d_b[i];
                                gw[i]  += d_w[i];
                                gb[i]  += d_b[i];
                            }
                        }
                    }
                });
            }
            for (auto& th : workers) th.join();

            // Reduce gradients into tgrads[0]
            Grads& agg = tgrads[0];
            for (int t = 1; t < threads; ++t) {
                const Grads& gt = tgrads[static_cast<size_t>(t)];
                agg.loss += gt.loss;
                for (int b = 0; b < OUT_BUCKETS; ++b) agg.out_b[b] += gt.out_b[b];
                for (int i = 0; i < OUT_BUCKETS * 2 * HID_SZ; ++i) agg.out_w[i] += gt.out_w[i];
                for (int i = 0; i < HID_SZ; ++i) agg.ft_b[i] += gt.ft_b[i];
                for (int i = 0; i < BASE_IN_SZ * HID_SZ; ++i) agg.ft_shared[i] += gt.ft_shared[i];
                for (int i = 0; i < IN_SZ * HID_SZ; ++i) agg.ft_w[i] += gt.ft_w[i];
            }

            float inv_n = 1.0f / static_cast<float>(b_len);
            epoch_loss += agg.loss * static_cast<double>(inv_n);
            ++batches;

            ++step;
            float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(step));
            float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(step));

            for (int i = 0; i < BASE_IN_SZ * HID_SZ; ++i) {
                adam_step(net.ft_shared[i], m_state.ft_shared[i], v_state.ft_shared[i], agg.ft_shared[i] * inv_n,
                          cur_lr, bc1, bc2, 1.98f, 1e-5f);
            }
            for (int i = 0; i < IN_SZ * HID_SZ; ++i) {
                adam_step(net.ft_w[i], m_state.ft_w[i], v_state.ft_w[i], agg.ft_w[i] * inv_n,
                          cur_lr * 0.5f, bc1, bc2, 1.25f, 5e-4f);
            }
            for (int i = 0; i < HID_SZ; ++i) {
                adam_step(net.ft_b[i], m_state.ft_b[i], v_state.ft_b[i], agg.ft_b[i] * inv_n,
                          cur_lr, bc1, bc2, 1.98f);
            }
            for (int i = 0; i < OUT_BUCKETS * 2 * HID_SZ; ++i) {
                adam_step(net.out_w[i], m_state.out_w[i], v_state.out_w[i], agg.out_w[i] * inv_n,
                          cur_lr, bc1, bc2, 1.98f);
            }
            for (int b = 0; b < OUT_BUCKETS; ++b) {
                adam_step(net.out_b[b], m_state.out_b[b], v_state.out_b[b], agg.out_b[b] * inv_n,
                          cur_lr, bc1, bc2, 3.98f);
            }
        }

        {
            double val_mse = eval_loss(net, dataset, train_size, dataset.size(), wdl_weight);
            if (val_mse < best_val_mse) {
                best_val_mse = val_mse;
                best_net = net;
            }
            std::cout << "Epoch " << std::setw(3) << ep << "/" << epochs
                      << " | lr=" << cur_lr
                      << " | train_mse=" << (epoch_loss / static_cast<double>(std::max<size_t>(1, batches)))
                      << " | val_mse=" << val_mse << std::endl;
        }
    }

    auto qnet = best_net.quantize();
    if (!nnue::save_network(out_nnue, *qnet)) {
        std::cerr << "Failed to save quantized NNUE to " << out_nnue << std::endl;
        return 1;
    }

    Board sp;
    sp.set_fen(Board::STARTPOS_FEN);
    std::cout << "Saved quantized NNUE (" << out_nnue << ", best val MSE=" << best_val_mse
              << "). Startpos eval: " << nnue::evaluate_direct(sp, *qnet) << " cp" << std::endl;
    return 0;
}
