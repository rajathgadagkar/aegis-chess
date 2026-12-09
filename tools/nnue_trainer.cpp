#include "bitboard.hpp"
#include "board.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include "search.hpp"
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
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace chess;

namespace {

constexpr int IN_SZ  = nnue::INPUT_SIZE;
constexpr int HID_SZ = nnue::HIDDEN_SIZE;
constexpr float K_SCALE = 400.0f;
constexpr float OUT_SCALE = static_cast<float>(nnue::SCALE);

struct Sample {
    uint16_t white_feats[32];
    uint16_t black_feats[32];
    uint8_t count = 0;
    uint8_t stm = WHITE;
    int16_t score_white = 0; // centipawns from White's POV
    float wdl_white = 0.5f;  // 1.0 = White win, 0.5 = draw, 0.0 = Black win
};

inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

Sample extract_sample(const Board& b, int score_white, float wdl_white) {
    Sample s;
    s.stm = static_cast<uint8_t>(b.side());
    s.score_white = static_cast<int16_t>(std::clamp(score_white, -2000, 2000));
    s.wdl_white = wdl_white;
    Bitboard occ = b.all_occ();
    uint8_t n = 0;
    while (occ && n < 32) {
        int sq = pop_lsb(occ);
        Piece p = b.piece_on(sq);
        s.white_feats[n] = static_cast<uint16_t>(nnue::feature_index(WHITE, p, sq));
        s.black_feats[n] = static_cast<uint16_t>(nnue::feature_index(BLACK, p, sq));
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
    }
    return !out.empty();
}

void generate_selfplay(int num_games, int depth, int threads,
                       const std::string& save_epd, std::vector<Sample>& dataset) {
    std::atomic<int> games_done{0};
    std::mutex ds_mtx;
    std::ofstream epd_out;
    if (!save_epd.empty()) {
        epd_out.open(save_epd);
    }

    auto worker_fn = [&](int tid) {
        std::mt19937_64 rng(0xAE615001ULL + static_cast<uint64_t>(tid) * 999983ULL);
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

            // 8 random opening plies for diversity
            bool aborted = false;
            for (int r = 0; r < 8; ++r) {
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
                lim.max_depth = depth;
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
            for (auto& pp : game_positions) {
                pp.sample.wdl_white = result_white;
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
    std::vector<float> ft_w;  // IN_SZ * HID_SZ
    std::vector<float> ft_b;  // HID_SZ
    std::vector<float> out_w; // 2 * HID_SZ
    float out_b = 0.0f;

    FloatNet() : ft_w(IN_SZ * HID_SZ, 0.0f), ft_b(HID_SZ, 0.0f), out_w(2 * HID_SZ, 0.0f) {}

    void init_random(uint64_t seed = 42) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> d_ft(0.0f, 0.08f);
        std::normal_distribution<float> d_out(0.0f, 0.15f);
        for (float& v : ft_w) v = d_ft(rng);
        for (float& v : ft_b) v = 0.05f;
        for (float& v : out_w) v = d_out(rng);
        out_b = 0.0f;
    }

    nnue::Network quantize() const {
        nnue::Network q;
        for (int i = 0; i < IN_SZ * HID_SZ; ++i) {
            q.ft_weights[i] = static_cast<int16_t>(
                std::clamp<int>(static_cast<int>(std::lround(ft_w[i] * nnue::QA)), -32000, 32000));
        }
        for (int i = 0; i < HID_SZ; ++i) {
            q.ft_biases[i] = static_cast<int16_t>(
                std::clamp<int>(static_cast<int>(std::lround(ft_b[i] * nnue::QA)), -32000, 32000));
        }
        for (int i = 0; i < 2 * HID_SZ; ++i) {
            q.out_weights[i] = static_cast<int16_t>(
                std::clamp<int>(static_cast<int>(std::lround(out_w[i] * nnue::QB)), -32000, 32000));
        }
        q.out_bias = static_cast<int32_t>(std::lround(out_b * nnue::QA * nnue::QB));
        q.loaded = true;
        return q;
    }
};

struct Grads {
    std::vector<float> ft_w;
    std::vector<float> ft_b;
    std::vector<float> out_w;
    float out_b = 0.0f;
    double loss = 0.0;

    Grads() : ft_w(IN_SZ * HID_SZ, 0.0f), ft_b(HID_SZ, 0.0f), out_w(2 * HID_SZ, 0.0f) {}

    void zero() {
        std::fill(ft_w.begin(), ft_w.end(), 0.0f);
        std::fill(ft_b.begin(), ft_b.end(), 0.0f);
        std::fill(out_w.begin(), out_w.end(), 0.0f);
        out_b = 0.0f;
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
        std::memcpy(acc_w, net.ft_b.data(), sizeof(acc_w));
        std::memcpy(acc_b, net.ft_b.data(), sizeof(acc_b));
        for (uint8_t f = 0; f < s.count; ++f) {
            const float* ww = net.ft_w.data() + static_cast<size_t>(s.white_feats[f]) * HID_SZ;
            const float* bw = net.ft_w.data() + static_cast<size_t>(s.black_feats[f]) * HID_SZ;
            for (int i = 0; i < HID_SZ; ++i) {
                acc_w[i] += ww[i];
                acc_b[i] += bw[i];
            }
        }
        const float* us   = (s.stm == WHITE) ? acc_w : acc_b;
        const float* them = (s.stm == WHITE) ? acc_b : acc_w;
        float out = net.out_b;
        for (int i = 0; i < HID_SZ; ++i) {
            float vu = std::clamp(us[i], 0.0f, 1.0f);
            float vt = std::clamp(them[i], 0.0f, 1.0f);
            out += vu * vu * net.out_w[i] + vt * vt * net.out_w[HID_SZ + i];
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
               float lr, float bc1, float bc2, float clamp_lim) {
    constexpr float BETA1 = 0.9f;
    constexpr float BETA2 = 0.999f;
    constexpr float EPS   = 1e-8f;
    constexpr float WD    = 1e-5f;
    g += WD * param;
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

    int num_games = 1200;
    int depth = 5;
    int epochs = 40;
    int batch_size = 4096;
    int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    float lr = 0.005f;
    float wdl_weight = 0.25f;
    std::string load_path;
    std::string save_epd;
    std::string out_nnue = "networks/aegis-v1.nnue";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--games" && i + 1 < argc) num_games = std::stoi(argv[++i]);
        else if (arg == "--depth" && i + 1 < argc) depth = std::stoi(argv[++i]);
        else if (arg == "--epochs" && i + 1 < argc) epochs = std::stoi(argv[++i]);
        else if (arg == "--batch" && i + 1 < argc) batch_size = std::stoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (arg == "--lr" && i + 1 < argc) lr = std::stof(argv[++i]);
        else if (arg == "--wdl" && i + 1 < argc) wdl_weight = std::stof(argv[++i]);
        else if (arg == "--load" && i + 1 < argc) load_path = argv[++i];
        else if (arg == "--save-epd" && i + 1 < argc) save_epd = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_nnue = argv[++i];
    }

    std::cout << "=== AegisChess NNUE Trainer ((768 -> " << HID_SZ << ")x2 -> 1 SCReLU) ===" << std::endl;
    std::cout << "Threads: " << threads << " | Epochs: " << epochs
              << " | Batch: " << batch_size << " | LR: " << lr
              << " | WDL weight: " << wdl_weight << std::endl;

    std::vector<Sample> dataset;
    auto t0 = std::chrono::steady_clock::now();

    if (!load_path.empty()) {
        std::cout << "Loading dataset from " << load_path << "..." << std::endl;
        if (!load_epd(load_path, dataset)) {
            std::cerr << "Failed to load EPD dataset: " << load_path << std::endl;
            return 1;
        }
    } else {
        std::cout << "Generating " << num_games << " self-play games at depth " << depth << "..." << std::endl;
        generate_selfplay(num_games, depth, threads, save_epd, dataset);
    }

    if (dataset.size() < 200) {
        std::cerr << "Dataset too small (" << dataset.size() << " positions)." << std::endl;
        return 1;
    }

    auto t_data = std::chrono::duration_cast<std::chrono::seconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
    std::cout << "Dataset ready: " << dataset.size() << " positions (" << t_data << " s)" << std::endl;

    std::mt19937_64 shuffle_rng(20261209ULL);
    std::shuffle(dataset.begin(), dataset.end(), shuffle_rng);

    size_t val_size = std::max<size_t>(100, dataset.size() / 10);
    size_t train_size = dataset.size() - val_size;

    FloatNet net;
    net.init_random(1337ULL);

    FloatNet m_state, v_state;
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
                        std::memcpy(acc_w, net.ft_b.data(), sizeof(acc_w));
                        std::memcpy(acc_b, net.ft_b.data(), sizeof(acc_b));

                        for (uint8_t f = 0; f < s.count; ++f) {
                            const float* ww = net.ft_w.data() + static_cast<size_t>(s.white_feats[f]) * HID_SZ;
                            const float* bw = net.ft_w.data() + static_cast<size_t>(s.black_feats[f]) * HID_SZ;
                            for (int i = 0; i < HID_SZ; ++i) {
                                acc_w[i] += ww[i];
                                acc_b[i] += bw[i];
                            }
                        }

                        const float* us   = (s.stm == WHITE) ? acc_w : acc_b;
                        const float* them = (s.stm == WHITE) ? acc_b : acc_w;

                        float out = net.out_b;
                        for (int i = 0; i < HID_SZ; ++i) {
                            float vu = std::clamp(us[i], 0.0f, 1.0f);
                            float vt = std::clamp(them[i], 0.0f, 1.0f);
                            out += vu * vu * net.out_w[i] + vt * vt * net.out_w[HID_SZ + i];
                        }

                        float pred = sigmoid(out * OUT_SCALE / K_SCALE);
                        float score_stm = (s.stm == WHITE) ? static_cast<float>(s.score_white)
                                                           : static_cast<float>(-s.score_white);
                        float wdl_stm   = (s.stm == WHITE) ? s.wdl_white : (1.0f - s.wdl_white);
                        float target    = (1.0f - wdl_weight) * sigmoid(score_stm / K_SCALE) + wdl_weight * wdl_stm;

                        float diff = pred - target;
                        g.loss += static_cast<double>(diff * diff);

                        float d_raw = 2.0f * diff * pred * (1.0f - pred) * (OUT_SCALE / K_SCALE);
                        g.out_b += d_raw;

                        for (int i = 0; i < HID_SZ; ++i) {
                            float vu = std::clamp(us[i], 0.0f, 1.0f);
                            float vt = std::clamp(them[i], 0.0f, 1.0f);
                            g.out_w[i]          += d_raw * vu * vu;
                            g.out_w[HID_SZ + i] += d_raw * vt * vt;
                            d_us[i]   = (us[i] > 0.0f && us[i] < 1.0f) ? (d_raw * net.out_w[i] * 2.0f * vu) : 0.0f;
                            d_them[i] = (them[i] > 0.0f && them[i] < 1.0f) ? (d_raw * net.out_w[HID_SZ + i] * 2.0f * vt) : 0.0f;
                        }

                        const float* d_w = (s.stm == WHITE) ? d_us : d_them;
                        const float* d_b = (s.stm == WHITE) ? d_them : d_us;

                        for (int i = 0; i < HID_SZ; ++i) {
                            g.ft_b[i] += d_w[i] + d_b[i];
                        }
                        for (uint8_t f = 0; f < s.count; ++f) {
                            float* gw = g.ft_w.data() + static_cast<size_t>(s.white_feats[f]) * HID_SZ;
                            float* gb = g.ft_w.data() + static_cast<size_t>(s.black_feats[f]) * HID_SZ;
                            for (int i = 0; i < HID_SZ; ++i) {
                                gw[i] += d_w[i];
                                gb[i] += d_b[i];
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
                agg.out_b += gt.out_b;
                for (int i = 0; i < 2 * HID_SZ; ++i) agg.out_w[i] += gt.out_w[i];
                for (int i = 0; i < HID_SZ; ++i) agg.ft_b[i] += gt.ft_b[i];
                for (int i = 0; i < IN_SZ * HID_SZ; ++i) agg.ft_w[i] += gt.ft_w[i];
            }

            float inv_n = 1.0f / static_cast<float>(b_len);
            epoch_loss += agg.loss * static_cast<double>(inv_n);
            ++batches;

            ++step;
            float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(step));
            float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(step));

            for (int i = 0; i < IN_SZ * HID_SZ; ++i) {
                adam_step(net.ft_w[i], m_state.ft_w[i], v_state.ft_w[i], agg.ft_w[i] * inv_n,
                          cur_lr, bc1, bc2, 1.98f);
            }
            for (int i = 0; i < HID_SZ; ++i) {
                adam_step(net.ft_b[i], m_state.ft_b[i], v_state.ft_b[i], agg.ft_b[i] * inv_n,
                          cur_lr, bc1, bc2, 1.98f);
            }
            for (int i = 0; i < 2 * HID_SZ; ++i) {
                adam_step(net.out_w[i], m_state.out_w[i], v_state.out_w[i], agg.out_w[i] * inv_n,
                          cur_lr, bc1, bc2, 3.98f);
            }
            adam_step(net.out_b, m_state.out_b, v_state.out_b, agg.out_b * inv_n,
                      cur_lr, bc1, bc2, 3.98f);
        }

        if (ep % 5 == 0 || ep == 1 || ep == epochs) {
            double val_mse = eval_loss(net, dataset, train_size, dataset.size(), wdl_weight);
            std::cout << "Epoch " << std::setw(3) << ep << "/" << epochs
                      << " | lr=" << cur_lr
                      << " | train_mse=" << (epoch_loss / static_cast<double>(std::max<size_t>(1, batches)))
                      << " | val_mse=" << val_mse << std::endl;
        }
    }

    nnue::Network qnet = net.quantize();
    if (!nnue::save_network(out_nnue, qnet)) {
        std::cerr << "Failed to save quantized NNUE to " << out_nnue << std::endl;
        return 1;
    }

    Board sp;
    sp.set_fen(Board::STARTPOS_FEN);
    std::cout << "Saved quantized NNUE (" << out_nnue << "). Startpos eval: "
              << nnue::evaluate_direct(sp, qnet) << " cp" << std::endl;
    return 0;
}
