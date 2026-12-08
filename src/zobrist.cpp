#include "zobrist.hpp"

namespace chess::zobrist {

Key PIECE_KEYS[PIECE_NB][SQUARE_NB]{};
Key SIDE_KEY = 0;
Key CASTLE_KEYS[16]{};
Key EP_KEYS[8]{};

namespace {

// Deterministic SplitMix64 PRNG for reproducible Zobrist hashes across platforms.
uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

} // namespace

void init() {
    uint64_t seed = 0x5A6F6272697374ULL; // "Zobrist"
    for (int p = 0; p < PIECE_NB; ++p) {
        for (int sq = 0; sq < SQUARE_NB; ++sq) {
            PIECE_KEYS[p][sq] = splitmix64(seed);
        }
    }
    SIDE_KEY = splitmix64(seed);
    for (int c = 0; c < 16; ++c) {
        CASTLE_KEYS[c] = splitmix64(seed);
    }
    for (int f = 0; f < 8; ++f) {
        EP_KEYS[f] = splitmix64(seed);
    }
}

} // namespace chess::zobrist
