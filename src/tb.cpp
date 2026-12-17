#include "tb.hpp"
#include "bitboard.hpp"
#include "movegen.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif !defined(__EMSCRIPTEN__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace chess {
namespace tb {

namespace {

// ============================================================================
// Part 1: Built-in Exact Retrograde KPK Bitbase + 2/3/4-Piece Theoretical Draws
// ============================================================================

constexpr int KPK_SIZE = 2 * 64 * 64 * 24;

enum EntryState : uint8_t {
    ST_UNKNOWN = 0,
    ST_INVALID = 1,
    ST_DRAW    = 2,
    ST_WIN     = 3
};

std::array<uint8_t, KPK_SIZE> g_kpk{};
bool g_initialized = false;

inline int kpk_index(int stm, int wk, int bk, int psq) {
    int pfile = file_of(psq);
    int prank = rank_of(psq) - 1;
    int pidx  = prank * 4 + pfile;
    return (((stm * 64 + wk) * 64 + bk) * 24) + pidx;
}

inline bool kings_adjacent(int sq1, int sq2) {
    return std::abs(file_of(sq1) - file_of(sq2)) <= 1 &&
           std::abs(rank_of(sq1) - rank_of(sq2)) <= 1;
}

inline bool pawn_attacks_sq(int psq, int target) {
    return (rank_of(target) == rank_of(psq) + 1) &&
           (std::abs(file_of(target) - file_of(psq)) == 1);
}

void build_kpk_bitbase() {
    g_kpk.fill(ST_UNKNOWN);

    for (int stm = 0; stm < 2; ++stm) {
        for (int wk = 0; wk < 64; ++wk) {
            for (int bk = 0; bk < 64; ++bk) {
                for (int prank = 1; prank <= 6; ++prank) {
                    for (int pfile = 0; pfile < 4; ++pfile) {
                        int psq = make_square(pfile, prank);
                        int idx = kpk_index(stm, wk, bk, psq);

                        if (wk == bk || wk == psq || bk == psq || kings_adjacent(wk, bk)) {
                            g_kpk[idx] = ST_INVALID;
                            continue;
                        }
                        if (stm == WHITE && pawn_attacks_sq(psq, bk)) {
                            g_kpk[idx] = ST_INVALID;
                            continue;
                        }

                        if (stm == WHITE) {
                            if (prank == 6) {
                                int promo = psq + 8;
                                if (promo != wk && promo != bk &&
                                    (!kings_adjacent(bk, promo) || kings_adjacent(wk, promo))) {
                                    g_kpk[idx] = ST_WIN;
                                }
                            }
                        } else {
                            Bitboard bmoves = attacks::KING_ATTACKS[bk];
                            bool has_legal = false;
                            bool can_capture_pawn = false;
                            while (bmoves) {
                                int to = pop_lsb(bmoves);
                                if (kings_adjacent(wk, to) || pawn_attacks_sq(psq, to)) continue;
                                has_legal = true;
                                if (to == psq) can_capture_pawn = true;
                            }
                            if (!has_legal || can_capture_pawn) {
                                g_kpk[idx] = ST_DRAW;
                            }
                        }
                    }
                }
            }
        }
    }

    bool changed = true;
    while (changed) {
        changed = false;
        for (int stm = 0; stm < 2; ++stm) {
            for (int wk = 0; wk < 64; ++wk) {
                for (int bk = 0; bk < 64; ++bk) {
                    for (int prank = 1; prank <= 6; ++prank) {
                        for (int pfile = 0; pfile < 4; ++pfile) {
                            int psq = make_square(pfile, prank);
                            int idx = kpk_index(stm, wk, bk, psq);
                            if (g_kpk[idx] != ST_UNKNOWN) continue;

                            if (stm == WHITE) {
                                bool any_win = false;
                                bool all_draw = true;

                                Bitboard wmoves = attacks::KING_ATTACKS[wk];
                                while (wmoves) {
                                    int to = pop_lsb(wmoves);
                                    if (to == psq || kings_adjacent(to, bk)) continue;
                                    uint8_t child = g_kpk[kpk_index(BLACK, to, bk, psq)];
                                    if (child == ST_WIN) { any_win = true; break; }
                                    if (child != ST_DRAW) all_draw = false;
                                }

                                if (!any_win && prank < 6) {
                                    int p1 = psq + 8;
                                    if (p1 != wk && p1 != bk) {
                                        uint8_t child = g_kpk[kpk_index(BLACK, wk, bk, p1)];
                                        if (child == ST_WIN) any_win = true;
                                        else if (child != ST_DRAW) all_draw = false;

                                        if (!any_win && prank == 1) {
                                            int p2 = psq + 16;
                                            if (p2 != wk && p2 != bk) {
                                                uint8_t child2 = g_kpk[kpk_index(BLACK, wk, bk, p2)];
                                                if (child2 == ST_WIN) any_win = true;
                                                else if (child2 != ST_DRAW) all_draw = false;
                                            }
                                        }
                                    }
                                }

                                if (any_win) {
                                    g_kpk[idx] = ST_WIN;
                                    changed = true;
                                } else if (all_draw) {
                                    g_kpk[idx] = ST_DRAW;
                                    changed = true;
                                }
                            } else {
                                bool any_draw = false;
                                bool all_win = true;

                                Bitboard bmoves = attacks::KING_ATTACKS[bk];
                                while (bmoves) {
                                    int to = pop_lsb(bmoves);
                                    if (kings_adjacent(wk, to) || pawn_attacks_sq(psq, to)) continue;
                                    if (to == psq) { any_draw = true; break; }
                                    uint8_t child = g_kpk[kpk_index(WHITE, wk, to, psq)];
                                    if (child == ST_DRAW) { any_draw = true; break; }
                                    if (child != ST_WIN) all_win = false;
                                }

                                if (any_draw) {
                                    g_kpk[idx] = ST_DRAW;
                                    changed = true;
                                } else if (all_win) {
                                    g_kpk[idx] = ST_WIN;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for (uint8_t& st : g_kpk) {
        if (st == ST_UNKNOWN) st = ST_DRAW;
    }
}

// ============================================================================
// Part 2: Cross-Platform Memory-Mapped Read-Only File Wrapper
// ============================================================================

class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile() { close(); }

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    bool open(const std::string& filepath) {
        close();
        if (filepath.empty()) return false;

#if defined(_WIN32)
        HANDLE hFile = CreateFileA(filepath.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                   nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) return false;

        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(hFile, &fsz) || fsz.QuadPart < 16) {
            CloseHandle(hFile);
            return false;
        }
        HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) {
            CloseHandle(hFile);
            return false;
        }
        void* view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        if (!view) {
            CloseHandle(hMap);
            CloseHandle(hFile);
            return false;
        }
        file_handle_ = hFile;
        map_handle_  = hMap;
        data_        = static_cast<const uint8_t*>(view);
        size_        = static_cast<size_t>(fsz.QuadPart);
        return true;

#elif !defined(__EMSCRIPTEN__)
        int fd = ::open(filepath.c_str(), O_RDONLY);
        if (fd < 0) return false;

        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 16) {
            ::close(fd);
            return false;
        }
        size_t fsize = static_cast<size_t>(st.st_size);
        void* mapped = ::mmap(nullptr, fsize, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (mapped == MAP_FAILED) return false;

#if defined(MADV_RANDOM)
        ::madvise(mapped, fsize, MADV_RANDOM);
#endif
        data_ = static_cast<const uint8_t*>(mapped);
        size_ = fsize;
        return true;

#else
        std::ifstream in(filepath, std::ios::binary | std::ios::ate);
        if (!in) return false;
        auto sz = in.tellg();
        if (sz < 16) return false;
        buf_.resize(static_cast<size_t>(sz));
        in.seekg(0);
        in.read(reinterpret_cast<char*>(buf_.data()), sz);
        if (!in) {
            buf_.clear();
            return false;
        }
        data_ = buf_.data();
        size_ = buf_.size();
        return true;
#endif
    }

    void close() {
#if defined(_WIN32)
        if (data_) {
            UnmapViewOfFile(data_);
            data_ = nullptr;
        }
        if (map_handle_) {
            CloseHandle(map_handle_);
            map_handle_ = nullptr;
        }
        if (file_handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(file_handle_);
            file_handle_ = INVALID_HANDLE_VALUE;
        }
        size_ = 0;
#elif !defined(__EMSCRIPTEN__)
        if (data_) {
            ::munmap(const_cast<uint8_t*>(data_), size_);
            data_ = nullptr;
        }
        size_ = 0;
#else
        buf_.clear();
        data_ = nullptr;
        size_ = 0;
#endif
    }

    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }
    bool is_open() const { return data_ != nullptr && size_ > 0; }

private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
#if defined(_WIN32)
    HANDLE file_handle_ = INVALID_HANDLE_VALUE;
    HANDLE map_handle_  = nullptr;
#elif defined(__EMSCRIPTEN__)
    std::vector<uint8_t> buf_;
#endif
};

// ============================================================================
// Part 3: Zero-Dependency C++17 Full 3..7-Piece Syzygy WDL/DTZ Prober
// ============================================================================

constexpr uint8_t WDL_MAGIC[4] = {0x71, 0xe8, 0x23, 0x5d};
constexpr uint8_t DTZ_MAGIC[4] = {0xd7, 0x66, 0x0c, 0x5d};

inline uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint32_t read_u32_be(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

inline uint64_t read_u64_be(const uint8_t* p) {
    return (static_cast<uint64_t>(p[0]) << 56) |
           (static_cast<uint64_t>(p[1]) << 48) |
           (static_cast<uint64_t>(p[2]) << 40) |
           (static_cast<uint64_t>(p[3]) << 32) |
           (static_cast<uint64_t>(p[4]) << 24) |
           (static_cast<uint64_t>(p[5]) << 16) |
           (static_cast<uint64_t>(p[6]) << 8) |
           static_cast<uint64_t>(p[7]);
}

// Combinatorial tables for Syzygy 3..7-piece indexing
uint64_t g_binomial[MAX_PIECES + 1][64];
uint64_t g_pawn_idx[5][24];
uint64_t g_pfactor[5][4];

constexpr int8_t TRIANGLE[64] = {
    6, 0, 1, 2, 2, 1, 0, 6,
    0, 7, 3, 4, 4, 3, 7, 0,
    1, 3, 8, 5, 5, 8, 3, 1,
    2, 4, 5, 9, 9, 5, 4, 2,
    2, 4, 5, 9, 9, 5, 4, 2,
    1, 3, 8, 5, 5, 8, 3, 1,
    0, 7, 3, 4, 4, 3, 7, 0,
    6, 0, 1, 2, 2, 1, 0, 6
};

constexpr int8_t FLIP_DIAG[64] = {
     0,  8, 16, 24, 32, 40, 48, 56,
     1,  9, 17, 25, 33, 41, 49, 57,
     2, 10, 18, 26, 34, 42, 50, 58,
     3, 11, 19, 27, 35, 43, 51, 59,
     4, 12, 20, 28, 36, 44, 52, 60,
     5, 13, 21, 29, 37, 45, 53, 61,
     6, 14, 22, 30, 38, 46, 54, 62,
     7, 15, 23, 31, 39, 47, 55, 63
};

constexpr int8_t LOWER[64] = {
    28,  0,  1,  2,  3,  4,  5,  6,
     0, 29,  7,  8,  9, 10, 11, 12,
     1,  7, 30, 13, 14, 15, 16, 17,
     2,  8, 13, 31, 18, 19, 20, 21,
     3,  9, 14, 18, 32, 22, 23, 24,
     4, 10, 15, 19, 22, 33, 25, 26,
     5, 11, 16, 20, 23, 25, 34, 27,
     6, 12, 17, 21, 24, 26, 27, 35
};

constexpr int8_t DIAG[64] = {
    0,  0,  0,  0,  0,  0,  0,  8,
    0,  1,  0,  0,  0,  0,  9,  0,
    0,  0,  2,  0,  0, 10,  0,  0,
    0,  0,  0,  3, 11,  0,  0,  0,
    0,  0,  0, 12,  4,  0,  0,  0,
    0,  0, 13,  0,  0,  5,  0,  0,
    0, 14,  0,  0,  0,  0,  6,  0,
   15,  0,  0,  0,  0,  0,  0,  7
};

constexpr int8_t FLAP[64] = {
    0,  0,  0,  0,  0,  0,  0, 0,
    0,  6, 12, 18, 18, 12,  6, 0,
    1,  7, 13, 19, 19, 13,  7, 1,
    2,  8, 14, 20, 20, 14,  8, 2,
    3,  9, 15, 21, 21, 15,  9, 3,
    4, 10, 16, 22, 22, 16, 10, 4,
    5, 11, 17, 23, 23, 17, 11, 5,
    0,  0,  0,  0,  0,  0,  0, 0
};

constexpr int8_t PTWIST[64] = {
     0,  0,  0,  0,  0,  0,  0,  0,
    47, 35, 23, 11, 10, 22, 34, 46,
    45, 33, 21,  9,  8, 20, 32, 44,
    43, 31, 19,  7,  6, 18, 30, 42,
    41, 29, 17,  5,  4, 16, 28, 40,
    39, 27, 15,  3,  2, 14, 26, 38,
    37, 25, 13,  1,  0, 12, 24, 36,
     0,  0,  0,  0,  0,  0,  0,  0
};

constexpr int INVFLAP[24] = {
     8, 16, 24, 32, 40, 48,
     9, 17, 25, 33, 41, 49,
    10, 18, 26, 34, 42, 50,
    11, 19, 27, 35, 43, 51
};

constexpr int FILE_TO_FILE[8] = {0, 1, 2, 3, 3, 2, 1, 0};

constexpr int16_t KK_IDX[10][64] = {
    { -1, -1, -1,  0,  1,  2,  3,  4, -1, -1, -1,  5,  6,  7,  8,  9,
      10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
      26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41,
      42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57 },
    { 58, -1, -1, -1, 59, 60, 61, 62, 63, -1, -1, -1, 64, 65, 66, 67,
      68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83,
      84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99,
     100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115 },
    {116,117, -1, -1, -1,118,119,120,121,122, -1, -1, -1,123,124,125,
     126,127,128,129,130,131,132,133,134,135,136,137,138,139,140,141,
     142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,
     158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173 },
    {174, -1, -1, -1,175,176,177,178,179, -1, -1, -1,180,181,182,183,
     184, -1, -1, -1,185,186,187,188,189,190,191,192,193,194,195,196,
     197,198,199,200,201,202,203,204,205,206,207,208,209,210,211,212,
     213,214,215,216,217,218,219,220,221,222,223,224,225,226,227,228 },
    {229,230, -1, -1, -1,231,232,233,234,235, -1, -1, -1,236,237,238,
     239,240, -1, -1, -1,241,242,243,244,245,246,247,248,249,250,251,
     252,253,254,255,256,257,258,259,260,261,262,263,264,265,266,267,
     268,269,270,271,272,273,274,275,276,277,278,279,280,281,282,283 },
    {284,285,286,287,288,289,290,291,292,293, -1, -1, -1,294,295,296,
     297,298, -1, -1, -1,299,300,301,302,303, -1, -1, -1,304,305,306,
     307,308,309,310,311,312,313,314,315,316,317,318,319,320,321,322,
     323,324,325,326,327,328,329,330,331,332,333,334,335,336,337,338 },
    { -1, -1,339,340,341,342,343,344, -1, -1,345,346,347,348,349,350,
      -1, -1,441,351,352,353,354,355, -1, -1, -1,442,356,357,358,359,
      -1, -1, -1, -1,443,360,361,362, -1, -1, -1, -1, -1,444,363,364,
      -1, -1, -1, -1, -1, -1,445,365, -1, -1, -1, -1, -1, -1, -1,446 },
    { -1, -1, -1,366,367,368,369,370, -1, -1, -1,371,372,373,374,375,
      -1, -1, -1,376,377,378,379,380, -1, -1, -1,447,381,382,383,384,
      -1, -1, -1, -1,448,385,386,387, -1, -1, -1, -1, -1,449,388,389,
      -1, -1, -1, -1, -1, -1,450,390, -1, -1, -1, -1, -1, -1, -1,451 },
    {452,391,392,393,394,395,396,397, -1, -1, -1, -1,398,399,400,401,
      -1, -1, -1, -1,402,403,404,405, -1, -1, -1, -1,406,407,408,409,
      -1, -1, -1, -1,453,410,411,412, -1, -1, -1, -1, -1,454,413,414,
      -1, -1, -1, -1, -1, -1,455,415, -1, -1, -1, -1, -1, -1, -1,456 },
    {457,416,417,418,419,420,421,422, -1,458,423,424,425,426,427,428,
      -1, -1, -1, -1, -1,429,430,431, -1, -1, -1, -1, -1,432,433,434,
      -1, -1, -1, -1, -1,435,436,437, -1, -1, -1, -1, -1,459,438,439,
      -1, -1, -1, -1, -1, -1,460,440, -1, -1, -1, -1, -1, -1, -1,461 }
};

constexpr int WDL_TO_MAP[5] = {1, 3, 0, 2, 0};
constexpr uint8_t PA_FLAGS[5] = {8, 0, 0, 0, 4};

inline int offdiag(int sq) {
    return rank_of(sq) - file_of(sq);
}

void init_syzygy_tables() {
    for (int i = 0; i <= MAX_PIECES; ++i) {
        for (int j = 0; j < 64; ++j) {
            if (i == 0) g_binomial[i][j] = 1;
            else if (j < i) g_binomial[i][j] = 0;
            else {
                uint64_t f = 1, l = 1;
                for (int k = 0; k < i; ++k) {
                    f *= static_cast<uint64_t>(j - k);
                    l *= static_cast<uint64_t>(k + 1);
                }
                g_binomial[i][j] = f / l;
            }
        }
    }

    for (int i = 0; i < 5; ++i) {
        int j = 0;
        for (int f = 0; f < 4; ++f) {
            uint64_t s = 0;
            for (int r = 0; r < 6; ++r, ++j) {
                g_pawn_idx[i][j] = s;
                s += (i == 0) ? 1ULL : g_binomial[i][PTWIST[INVFLAP[j]]];
            }
            g_pfactor[i][f] = s;
        }
    }
}

struct PairsData {
    int block_size = 0;
    int idx_bits = 0;
    int min_len = 0;
    int max_len = 0;
    bool is_const = false;
    uint8_t const_val = 0;
    uint8_t flags = 0;

    std::vector<uint64_t> base;
    std::vector<uint16_t> offset;
    std::vector<uint16_t> sym_len;
    std::vector<uint16_t> sym_left;
    std::vector<uint16_t> sym_right;

    size_t idx_bytes = 0;
    size_t sz_bytes = 0;
    size_t data_bytes = 0;

    const uint8_t* index_table = nullptr;
    const uint8_t* size_table = nullptr;
    const uint8_t* data = nullptr;
    size_t data_size = 0;
};

struct EncInfo {
    PairsData pairs;
    uint8_t pieces[MAX_PIECES]{};
    uint8_t norm[MAX_PIECES]{};
    uint64_t factor[MAX_PIECES]{};
    uint64_t tb_size = 0;
};

struct SyzygyTable {
    std::string name;
    int num_pieces = 0;
    int enc_type = 0; // 0 = 3-piece pivot (31332), 2 = 2-king (462)
    bool symmetric = false;
    bool has_pawns = false;
    int pawn_count[2]{}; // [0] = leading side pawns (smaller non-zero count), [1] = other side

    std::mutex load_mtx;

    // WDL (.rtbw)
    std::string wdl_path;
    MappedFile wdl_file;
    std::atomic<uint8_t> wdl_state{0}; // 0=unloaded, 1=valid, 2=invalid
    bool wdl_split = false;
    int wdl_files = 1;
    std::string wdl_key;
    EncInfo wdl_enc[4][2];

    // DTZ (.rtbz)
    std::string dtz_path;
    MappedFile dtz_file;
    std::atomic<uint8_t> dtz_state{0}; // 0=unloaded, 1=valid, 2=invalid
    int dtz_files = 1;
    std::string dtz_key;
    uint8_t dtz_flags[4]{};
    EncInfo dtz_enc[4];
    const uint8_t* dtz_map_base = nullptr;
    size_t dtz_map_idx[4][4]{};
    bool dtz_has_map[4]{};
    bool dtz_wide_map[4]{};
};

// Syzygy piece encoding: 1..6 = W_P..W_K, 9..14 = B_P..B_K
inline Piece from_syzygy_piece(uint8_t sp) {
    Color c = (sp & 8) ? BLACK : WHITE;
    PieceType pt = static_cast<PieceType>((sp & 7) - 1);
    return make_piece(c, pt);
}

std::string calc_board_key(const Board& board) {
    static constexpr PieceType ORDER[6] = {KING, QUEEN, ROOK, BISHOP, KNIGHT, PAWN};
    static constexpr char SYM[6] = {'K', 'Q', 'R', 'B', 'N', 'P'};
    std::string out;
    out.reserve(10);
    for (int i = 0; i < 6; ++i) {
        int cnt = popcount(board.piece_bb(WHITE, ORDER[i]));
        for (int k = 0; k < cnt; ++k) out.push_back(SYM[i]);
    }
    out.push_back('v');
    for (int i = 0; i < 6; ++i) {
        int cnt = popcount(board.piece_bb(BLACK, ORDER[i]));
        for (int k = 0; k < cnt; ++k) out.push_back(SYM[i]);
    }
    return out;
}

std::string recalc_key(const uint8_t* pcs, int n) {
    static constexpr uint8_t SYZ_ORDER[6] = {6, 5, 4, 3, 2, 1}; // K, Q, R, B, N, P
    static constexpr char SYM[6] = {'K', 'Q', 'R', 'B', 'N', 'P'};
    std::string out;
    out.reserve(10);
    for (int i = 0; i < 6; ++i) {
        for (int k = 0; k < n; ++k) {
            if (pcs[k] == SYZ_ORDER[i]) out.push_back(SYM[i]);
        }
    }
    out.push_back('v');
    for (int i = 0; i < 6; ++i) {
        for (int k = 0; k < n; ++k) {
            if (pcs[k] == (SYZ_ORDER[i] | 8)) out.push_back(SYM[i]);
        }
    }
    return out;
}

void set_norm_piece(const uint8_t* pcs, uint8_t* norm, int n, int enc_type) {
    std::memset(norm, 0, MAX_PIECES);
    norm[0] = (enc_type == 0) ? 3 : 2;
    for (int i = norm[0]; i < n; ) {
        int j = i;
        while (j < n && pcs[j] == pcs[i]) ++j;
        norm[i] = static_cast<uint8_t>(j - i);
        i = j;
    }
}

void set_norm_pawn(const uint8_t* pcs, uint8_t* norm, int n, int p0, int p1) {
    std::memset(norm, 0, MAX_PIECES);
    norm[0] = static_cast<uint8_t>(p0);
    if (p1 > 0) norm[p0] = static_cast<uint8_t>(p1);
    for (int i = p0 + p1; i < n; ) {
        int j = i;
        while (j < n && pcs[j] == pcs[i]) ++j;
        norm[i] = static_cast<uint8_t>(j - i);
        i = j;
    }
}

uint64_t calc_factors_piece(uint64_t* factor, int n, int order, const uint8_t* norm, int enc_type) {
    static constexpr uint64_t PIVFAC[3] = {31332ULL, 28056ULL, 462ULL};
    std::memset(factor, 0, sizeof(uint64_t) * MAX_PIECES);
    uint64_t f = 1;
    int n_rem = 64 - norm[0];
    int i = norm[0];
    for (int k = 0; i < n || k == order; ++k) {
        if (k == order) {
            factor[0] = f;
            f *= PIVFAC[enc_type];
        } else if (i < n) {
            factor[i] = f;
            f *= g_binomial[norm[i]][n_rem];
            n_rem -= norm[i];
            i += norm[i];
        }
    }
    return f;
}

uint64_t calc_factors_pawn(uint64_t* factor, int n, int order, int order2,
                           const uint8_t* norm, int file, int p0) {
    std::memset(factor, 0, sizeof(uint64_t) * MAX_PIECES);
    int i = norm[0];
    if (order2 < 0x0f) i += norm[i];
    int n_rem = 64 - i;
    uint64_t f = 1;

    for (int k = 0; i < n || k == order || k == order2; ++k) {
        if (k == order) {
            factor[0] = f;
            f *= g_pfactor[p0 - 1][file];
        } else if (k == order2) {
            factor[p0] = f;
            f *= g_binomial[norm[p0]][48 - p0];
        } else if (i < n) {
            factor[i] = f;
            f *= g_binomial[norm[i]][n_rem];
            n_rem -= norm[i];
            i += norm[i];
        }
    }
    return f;
}

int pawn_file(int* pos, int p0) {
    for (int i = 1; i < p0; ++i) {
        if (FLAP[pos[0]] > FLAP[pos[i]]) {
            std::swap(pos[0], pos[i]);
        }
    }
    return FILE_TO_FILE[pos[0] & 0x07];
}

uint64_t encode_piece(const int* pos_in, const EncInfo& ei, int n, int enc_type) {
    int p[MAX_PIECES]{};
    for (int i = 0; i < n; ++i) p[i] = pos_in[i];

    if (p[0] & 0x04) {
        for (int i = 0; i < n; ++i) p[i] ^= 0x07;
    }
    if (p[0] & 0x20) {
        for (int i = 0; i < n; ++i) p[i] ^= 0x38;
    }
    int diag_limit = (enc_type == 0) ? 3 : 2;
    for (int i = 0; i < n; ++i) {
        int od = offdiag(p[i]);
        if (od != 0) {
            if (i < diag_limit && od > 0) {
                for (int j = 0; j < n; ++j) p[j] = FLIP_DIAG[p[j]];
            }
            break;
        }
    }

    uint64_t idx = 0;
    int i = 0;
    if (enc_type == 0) {
        int ci = (p[1] > p[0]) ? 1 : 0;
        int cj = ((p[2] > p[0]) ? 1 : 0) + ((p[2] > p[1]) ? 1 : 0);
        if (offdiag(p[0]) != 0) {
            idx = static_cast<uint64_t>(TRIANGLE[p[0]]) * 63 * 62 +
                  static_cast<uint64_t>(p[1] - ci) * 62 +
                  static_cast<uint64_t>(p[2] - cj);
        } else if (offdiag(p[1]) != 0) {
            idx = 6ULL * 63 * 62 +
                  static_cast<uint64_t>(DIAG[p[0]]) * 28 * 62 +
                  static_cast<uint64_t>(LOWER[p[1]]) * 62 +
                  static_cast<uint64_t>(p[2] - cj);
        } else if (offdiag(p[2]) != 0) {
            idx = 6ULL * 63 * 62 + 4ULL * 28 * 62 +
                  static_cast<uint64_t>(DIAG[p[0]]) * 7 * 28 +
                  static_cast<uint64_t>(DIAG[p[1]] - ci) * 28 +
                  static_cast<uint64_t>(LOWER[p[2]]);
        } else {
            idx = 6ULL * 63 * 62 + 4ULL * 28 * 62 + 4ULL * 7 * 28 +
                  static_cast<uint64_t>(DIAG[p[0]]) * 7 * 6 +
                  static_cast<uint64_t>(DIAG[p[1]] - ci) * 6 +
                  static_cast<uint64_t>(DIAG[p[2]] - cj);
        }
        i = 3;
    } else {
        int kk = KK_IDX[TRIANGLE[p[0]]][p[1]];
        if (kk < 0) return 0;
        idx = static_cast<uint64_t>(kk);
        i = 2;
    }

    idx *= ei.factor[0];

    while (i < n) {
        int t = ei.norm[i];
        for (int j = i; j < i + t; ++j) {
            for (int k = j + 1; k < i + t; ++k) {
                if (p[j] > p[k]) std::swap(p[j], p[k]);
            }
        }
        uint64_t s = 0;
        for (int m = i; m < i + t; ++m) {
            int sq = p[m];
            int adj = 0;
            for (int l = 0; l < i; ++l) {
                if (sq > p[l]) ++adj;
            }
            s += g_binomial[m - i + 1][sq - adj];
        }
        idx += s * ei.factor[i];
        i += t;
    }
    return idx;
}

uint64_t encode_pawn(const int* pos_in, const EncInfo& ei, int n, int p0, int p1) {
    int p[MAX_PIECES]{};
    for (int i = 0; i < n; ++i) p[i] = pos_in[i];

    if (p[0] & 0x04) {
        for (int i = 0; i < n; ++i) p[i] ^= 0x07;
    }

    for (int i = 1; i < p0; ++i) {
        for (int j = i + 1; j < p0; ++j) {
            if (PTWIST[p[i]] < PTWIST[p[j]]) std::swap(p[i], p[j]);
        }
    }

    int t = p0 - 1;
    uint64_t idx = g_pawn_idx[t][FLAP[p[0]]];
    for (int i = t; i > 0; --i) {
        idx += g_binomial[t - i + 1][PTWIST[p[i]]];
    }
    idx *= ei.factor[0];

    int i = p0;
    if (p1 > 0) {
        int end_p = i + p1;
        for (int j = i; j < end_p; ++j) {
            for (int k = j + 1; k < end_p; ++k) {
                if (p[j] > p[k]) std::swap(p[j], p[k]);
            }
        }
        uint64_t s = 0;
        for (int m = i; m < end_p; ++m) {
            int sq = p[m];
            int adj = 0;
            for (int l = 0; l < i; ++l) {
                if (sq > p[l]) ++adj;
            }
            s += g_binomial[m - i + 1][sq - adj - 8];
        }
        idx += s * ei.factor[i];
        i = end_p;
    }

    while (i < n) {
        int cnt = ei.norm[i];
        for (int j = i; j < i + cnt; ++j) {
            for (int k = j + 1; k < i + cnt; ++k) {
                if (p[j] > p[k]) std::swap(p[j], p[k]);
            }
        }
        uint64_t s = 0;
        for (int m = i; m < i + cnt; ++m) {
            int sq = p[m];
            int adj = 0;
            for (int l = 0; l < i; ++l) {
                if (sq > p[l]) ++adj;
            }
            s += g_binomial[m - i + 1][sq - adj];
        }
        idx += s * ei.factor[i];
        i += cnt;
    }
    return idx;
}

bool setup_pairs_header(const uint8_t* base_ptr, size_t total_size, size_t& off,
                        uint64_t tb_size, PairsData& pd, bool is_wdl) {
    if (off + 2 > total_size) return false;
    pd.flags = base_ptr[off];
    if (pd.flags & 0x80) {
        pd.is_const = true;
        pd.const_val = is_wdl ? base_ptr[off + 1] : 0;
        pd.idx_bytes = 0;
        pd.sz_bytes = 0;
        pd.data_bytes = 0;
        off += 2;
        return true;
    }

    if (off + 10 > total_size) return false;
    pd.is_const = false;
    int block_shift = base_ptr[off + 1];
    if (block_shift > 20) return false;
    pd.block_size = 1 << block_shift;
    pd.idx_bits = base_ptr[off + 2];
    if (pd.idx_bits < 1 || pd.idx_bits > 30) return false;
    uint32_t real_num_blocks = read_u32_le(base_ptr + off + 4);
    uint64_t num_blocks = static_cast<uint64_t>(real_num_blocks) + base_ptr[off + 3];
    int max_len = base_ptr[off + 8];
    int min_len = base_ptr[off + 9];
    int h = max_len - min_len + 1;
    if (min_len < 1 || max_len > 32 || h < 1 || h > 32) return false;
    off += 10;

    if (off + static_cast<size_t>(2 * h) + 2 > total_size) return false;
    pd.min_len = min_len;
    pd.max_len = max_len;
    pd.offset.resize(static_cast<size_t>(h));
    for (int i = 0; i < h; ++i) {
        pd.offset[static_cast<size_t>(i)] = read_u16_le(base_ptr + off + static_cast<size_t>(2 * i));
    }
    off += static_cast<size_t>(2 * h);

    int num_syms = read_u16_le(base_ptr + off);
    off += 2;
    if (num_syms <= 0 || num_syms > 4096) return false;
    if (off + static_cast<size_t>(3 * num_syms) > total_size) return false;

    pd.sym_left.assign(static_cast<size_t>(num_syms), 0);
    pd.sym_right.assign(static_cast<size_t>(num_syms), 0);
    pd.sym_len.assign(static_cast<size_t>(num_syms), 0);

    for (int s = 0; s < num_syms; ++s) {
        const uint8_t* p = base_ptr + off + static_cast<size_t>(3 * s);
        uint16_t s1 = static_cast<uint16_t>(p[0] | ((p[1] & 0x0f) << 8));
        uint16_t s2 = static_cast<uint16_t>((p[1] >> 4) | (p[2] << 4));
        pd.sym_left[static_cast<size_t>(s)] = s1;
        pd.sym_right[static_cast<size_t>(s)] = s2;
    }
    off += static_cast<size_t>(3 * num_syms) + static_cast<size_t>(num_syms & 1);

    std::vector<uint8_t> state(static_cast<size_t>(num_syms), 0);
    auto calc_len = [&](auto&& self, int s) -> uint16_t {
        if (s < 0 || s >= num_syms) return 1;
        if (state[static_cast<size_t>(s)] == 2) return pd.sym_len[static_cast<size_t>(s)];
        if (state[static_cast<size_t>(s)] == 1) return 1;
        state[static_cast<size_t>(s)] = 1;
        uint16_t s2 = pd.sym_right[static_cast<size_t>(s)];
        uint16_t len = 1;
        if (s2 != 0x0fff) {
            len = static_cast<uint16_t>(self(self, pd.sym_left[static_cast<size_t>(s)]) +
                                        self(self, s2));
        }
        pd.sym_len[static_cast<size_t>(s)] = len;
        state[static_cast<size_t>(s)] = 2;
        return len;
    };
    for (int s = 0; s < num_syms; ++s) calc_len(calc_len, s);

    pd.base.assign(static_cast<size_t>(h), 0);
    for (int i = h - 2; i >= 0; --i) {
        pd.base[static_cast<size_t>(i)] =
            (pd.base[static_cast<size_t>(i + 1)] +
             pd.offset[static_cast<size_t>(i)] -
             pd.offset[static_cast<size_t>(i + 1)]) / 2;
    }
    for (int i = 0; i < h; ++i) {
        pd.base[static_cast<size_t>(i)] <<= (64 - (min_len + i));
    }

    uint64_t num_indices = (tb_size + (1ULL << pd.idx_bits) - 1ULL) >> pd.idx_bits;
    pd.idx_bytes  = static_cast<size_t>(num_indices * 6ULL);
    pd.sz_bytes   = static_cast<size_t>(num_blocks * 2ULL);
    pd.data_bytes = static_cast<size_t>(static_cast<uint64_t>(real_num_blocks) * static_cast<uint64_t>(pd.block_size));
    return true;
}

uint16_t decompress_pairs(const PairsData& pd, uint64_t idx, bool is_dtz) {
    if (pd.is_const) return pd.const_val;
    if (!pd.index_table || !pd.size_table || !pd.data) return 0;

    uint64_t main_idx = idx >> pd.idx_bits;
    int lit_idx = static_cast<int>(idx & ((1ULL << pd.idx_bits) - 1ULL)) - (1 << (pd.idx_bits - 1));

    const uint8_t* ip = pd.index_table + main_idx * 6;
    uint32_t block = read_u32_le(ip);
    lit_idx += static_cast<int>(read_u16_le(ip + 4));

    if (lit_idx < 0) {
        while (lit_idx < 0 && block > 0) {
            --block;
            lit_idx += static_cast<int>(read_u16_le(pd.size_table + static_cast<size_t>(block) * 2)) + 1;
        }
    } else {
        while (true) {
            int bsz = static_cast<int>(read_u16_le(pd.size_table + static_cast<size_t>(block) * 2)) + 1;
            if (lit_idx < bsz) break;
            lit_idx -= bsz;
            ++block;
        }
    }

    size_t byte_off = static_cast<size_t>(block) * static_cast<size_t>(pd.block_size);
    if (byte_off + 8 > pd.data_size) return 0;

    const uint8_t* ptr = pd.data + byte_off;
    const uint8_t* end = pd.data + pd.data_size;
    uint64_t buf = read_u64_be(ptr);
    ptr += 8;
    int bit_cnt = 0;

    int sym = 0;
    for (int iter = 0; iter < 8192; ++iter) {
        int l = pd.min_len;
        while (l < pd.max_len && buf < pd.base[static_cast<size_t>(l - pd.min_len)]) {
            ++l;
        }
        int li = l - pd.min_len;
        sym = static_cast<int>(pd.offset[static_cast<size_t>(li)] +
                               ((buf - pd.base[static_cast<size_t>(li)]) >> (64 - l)));
        if (sym < 0 || static_cast<size_t>(sym) >= pd.sym_len.size()) return 0;

        int slen = pd.sym_len[static_cast<size_t>(sym)];
        if (lit_idx < slen) break;
        lit_idx -= slen;

        buf <<= l;
        bit_cnt += l;
        while (bit_cnt >= 32 && ptr + 4 <= end) {
            bit_cnt -= 32;
            uint32_t next32 = read_u32_be(ptr);
            ptr += 4;
            buf |= static_cast<uint64_t>(next32) << bit_cnt;
        }
    }

    for (int depth = 0; depth < 64; ++depth) {
        if (sym < 0 || static_cast<size_t>(sym) >= pd.sym_right.size()) return 0;
        uint16_t right = pd.sym_right[static_cast<size_t>(sym)];
        if (right == 0x0fff) {
            uint16_t leaf = pd.sym_left[static_cast<size_t>(sym)];
            return is_dtz ? (leaf & 0x0fff) : (leaf & 0x00ff);
        }
        uint16_t left = pd.sym_left[static_cast<size_t>(sym)];
        int left_len = (left < pd.sym_len.size()) ? pd.sym_len[left] : 1;
        if (lit_idx < left_len) {
            sym = left;
        } else {
            lit_idx -= left_len;
            sym = right;
        }
    }
    return 0;
}

bool ensure_wdl_loaded(SyzygyTable& t) {
    uint8_t st = t.wdl_state.load(std::memory_order_acquire);
    if (st != 0) return st == 1;

    std::lock_guard<std::mutex> lock(t.load_mtx);
    st = t.wdl_state.load(std::memory_order_relaxed);
    if (st != 0) return st == 1;

    auto fail = [&]() {
        t.wdl_file.close();
        t.wdl_state.store(2, std::memory_order_release);
        return false;
    };

    if (t.wdl_path.empty() || !t.wdl_file.open(t.wdl_path)) return fail();
    const uint8_t* data = t.wdl_file.data();
    size_t total_size = t.wdl_file.size();
    if (total_size < 16 || std::memcmp(data, WDL_MAGIC, 4) != 0) return fail();

    t.wdl_split = (data[4] & 0x01) != 0;
    t.wdl_files = (data[4] & 0x02) ? 4 : 1;
    int num_sides = t.wdl_split ? 2 : 1;
    size_t off = 5;

    if (!t.has_pawns) {
        if (off + 1 + static_cast<size_t>(t.num_pieces) > total_size) return fail();
        uint8_t ob = data[off];
        int ord[2] = { ob & 0x0f, ob >> 4 };
        for (int s = 0; s < 2; ++s) {
            EncInfo& ei = t.wdl_enc[0][s];
            for (int i = 0; i < t.num_pieces; ++i) {
                uint8_t b = data[off + 1 + static_cast<size_t>(i)];
                ei.pieces[i] = (s == 0) ? (b & 0x0f) : (b >> 4);
            }
            set_norm_piece(ei.pieces, ei.norm, t.num_pieces, t.enc_type);
            ei.tb_size = calc_factors_piece(ei.factor, t.num_pieces, ord[s], ei.norm, t.enc_type);
        }
        off += 1 + static_cast<size_t>(t.num_pieces);
        off += off & 1;
        t.wdl_key = recalc_key(t.wdl_enc[0][0].pieces, t.num_pieces);
    } else {
        int header_ord_bytes = 1 + (t.pawn_count[1] > 0 ? 1 : 0);
        for (int f = 0; f < 4; ++f) {
            if (off + static_cast<size_t>(header_ord_bytes + t.num_pieces) > total_size) return fail();
            int ord0[2] = { data[off] & 0x0f, data[off] >> 4 };
            int ord2[2] = { 0x0f, 0x0f };
            if (t.pawn_count[1] > 0) {
                ord2[0] = data[off + 1] & 0x0f;
                ord2[1] = data[off + 1] >> 4;
            }
            for (int s = 0; s < 2; ++s) {
                EncInfo& ei = t.wdl_enc[f][s];
                for (int i = 0; i < t.num_pieces; ++i) {
                    uint8_t b = data[off + static_cast<size_t>(header_ord_bytes + i)];
                    ei.pieces[i] = (s == 0) ? (b & 0x0f) : (b >> 4);
                }
                set_norm_pawn(ei.pieces, ei.norm, t.num_pieces, t.pawn_count[0], t.pawn_count[1]);
                ei.tb_size = calc_factors_pawn(ei.factor, t.num_pieces, ord0[s], ord2[s],
                                               ei.norm, f, t.pawn_count[0]);
            }
            off += static_cast<size_t>(header_ord_bytes + t.num_pieces);
            off += off & 1;
        }
        t.wdl_key = t.name;
    }

    // 1. Pairs headers for all (file, side)
    for (int f = 0; f < t.wdl_files; ++f) {
        for (int s = 0; s < num_sides; ++s) {
            EncInfo& ei = t.wdl_enc[f][s];
            if (!setup_pairs_header(data, total_size, off, ei.tb_size, ei.pairs, true)) {
                return fail();
            }
        }
    }

    // 2. Index tables for all (file, side)
    for (int f = 0; f < t.wdl_files; ++f) {
        for (int s = 0; s < num_sides; ++s) {
            PairsData& pd = t.wdl_enc[f][s].pairs;
            if (off + pd.idx_bytes > total_size) return fail();
            pd.index_table = pd.is_const ? nullptr : (data + off);
            off += pd.idx_bytes;
        }
    }

    // 3. Size tables for all (file, side)
    for (int f = 0; f < t.wdl_files; ++f) {
        for (int s = 0; s < num_sides; ++s) {
            PairsData& pd = t.wdl_enc[f][s].pairs;
            if (off + pd.sz_bytes > total_size) return fail();
            pd.size_table = pd.is_const ? nullptr : (data + off);
            off += pd.sz_bytes;
        }
    }

    // 4. 64-byte aligned compressed data blocks for all (file, side)
    for (int f = 0; f < t.wdl_files; ++f) {
        for (int s = 0; s < num_sides; ++s) {
            PairsData& pd = t.wdl_enc[f][s].pairs;
            if (pd.is_const) {
                pd.data = nullptr;
                pd.data_size = 0;
                continue;
            }
            off = (off + 63) & ~size_t{63};
            if (off + pd.data_bytes > total_size) return fail();
            pd.data = data + off;
            pd.data_size = pd.data_bytes;
            off += pd.data_bytes;
        }
    }

    t.wdl_state.store(1, std::memory_order_release);
    return true;
}

bool ensure_dtz_loaded(SyzygyTable& t) {
    uint8_t st = t.dtz_state.load(std::memory_order_acquire);
    if (st != 0) return st == 1;

    std::lock_guard<std::mutex> lock(t.load_mtx);
    st = t.dtz_state.load(std::memory_order_relaxed);
    if (st != 0) return st == 1;

    auto fail = [&]() {
        t.dtz_file.close();
        t.dtz_state.store(2, std::memory_order_release);
        return false;
    };

    if (t.dtz_path.empty() || !t.dtz_file.open(t.dtz_path)) return fail();
    const uint8_t* data = t.dtz_file.data();
    size_t total_size = t.dtz_file.size();
    if (total_size < 16 || std::memcmp(data, DTZ_MAGIC, 4) != 0) return fail();

    t.dtz_files = (data[4] & 0x02) ? 4 : 1;
    size_t off = 5;

    if (!t.has_pawns) {
        if (off + 1 + static_cast<size_t>(t.num_pieces) > total_size) return fail();
        int ord = data[off] & 0x0f;
        EncInfo& ei = t.dtz_enc[0];
        for (int i = 0; i < t.num_pieces; ++i) {
            ei.pieces[i] = data[off + 1 + static_cast<size_t>(i)] & 0x0f;
        }
        set_norm_piece(ei.pieces, ei.norm, t.num_pieces, t.enc_type);
        ei.tb_size = calc_factors_piece(ei.factor, t.num_pieces, ord, ei.norm, t.enc_type);
        off += 1 + static_cast<size_t>(t.num_pieces);
        off += off & 1;
        t.dtz_key = recalc_key(ei.pieces, t.num_pieces);
    } else {
        int header_ord_bytes = 1 + (t.pawn_count[1] > 0 ? 1 : 0);
        for (int f = 0; f < 4; ++f) {
            if (off + static_cast<size_t>(header_ord_bytes + t.num_pieces) > total_size) return fail();
            int ord = data[off] & 0x0f;
            int ord2 = (t.pawn_count[1] > 0) ? (data[off + 1] & 0x0f) : 0x0f;
            EncInfo& ei = t.dtz_enc[f];
            for (int i = 0; i < t.num_pieces; ++i) {
                ei.pieces[i] = data[off + static_cast<size_t>(header_ord_bytes + i)] & 0x0f;
            }
            set_norm_pawn(ei.pieces, ei.norm, t.num_pieces, t.pawn_count[0], t.pawn_count[1]);
            ei.tb_size = calc_factors_pawn(ei.factor, t.num_pieces, ord, ord2, ei.norm, f, t.pawn_count[0]);
            off += static_cast<size_t>(header_ord_bytes + t.num_pieces);
            off += off & 1;
        }
        t.dtz_key = t.name;
    }

    // 1. Pairs headers for all files
    for (int f = 0; f < t.dtz_files; ++f) {
        EncInfo& ei = t.dtz_enc[f];
        if (!setup_pairs_header(data, total_size, off, ei.tb_size, ei.pairs, false)) {
            return fail();
        }
        t.dtz_flags[f] = ei.pairs.flags;
    }

    // 2. DTZ maps (8-bit or 16-bit wide) for all files
    size_t map_start = off;
    t.dtz_map_base = data + map_start;
    for (int f = 0; f < t.dtz_files; ++f) {
        t.dtz_has_map[f]  = (t.dtz_flags[f] & 2) != 0;
        t.dtz_wide_map[f] = (t.dtz_flags[f] & 16) != 0;
        if (t.dtz_has_map[f]) {
            if (!t.dtz_wide_map[f]) {
                for (int i = 0; i < 4; ++i) {
                    if (off + 1 > total_size) return fail();
                    uint8_t cnt = data[off];
                    t.dtz_map_idx[f][i] = (off + 1) - map_start;
                    off += 1 + static_cast<size_t>(cnt);
                    if (off > total_size) return fail();
                }
            } else {
                off += off & 1;
                for (int i = 0; i < 4; ++i) {
                    if (off + 2 > total_size) return fail();
                    uint16_t cnt = read_u16_le(data + off);
                    t.dtz_map_idx[f][i] = (off + 2) - map_start;
                    off += 2 + 2 * static_cast<size_t>(cnt);
                    if (off > total_size) return fail();
                }
            }
        }
    }
    off += off & 1;

    // 3. Index tables for all files
    for (int f = 0; f < t.dtz_files; ++f) {
        PairsData& pd = t.dtz_enc[f].pairs;
        if (off + pd.idx_bytes > total_size) return fail();
        pd.index_table = pd.is_const ? nullptr : (data + off);
        off += pd.idx_bytes;
    }

    // 4. Size tables for all files
    for (int f = 0; f < t.dtz_files; ++f) {
        PairsData& pd = t.dtz_enc[f].pairs;
        if (off + pd.sz_bytes > total_size) return fail();
        pd.size_table = pd.is_const ? nullptr : (data + off);
        off += pd.sz_bytes;
    }

    // 5. 64-byte aligned compressed data blocks for all files
    for (int f = 0; f < t.dtz_files; ++f) {
        PairsData& pd = t.dtz_enc[f].pairs;
        if (pd.is_const) {
            pd.data = nullptr;
            pd.data_size = 0;
            continue;
        }
        off = (off + 63) & ~size_t{63};
        if (off + pd.data_bytes > total_size) return fail();
        pd.data = data + off;
        pd.data_size = pd.data_bytes;
        off += pd.data_bytes;
    }

    t.dtz_state.store(1, std::memory_order_release);
    return true;
}

std::string g_tb_path;
int g_loaded_tables = 0;
int g_max_pieces = 4;
bool g_rule50 = true;
std::unordered_map<std::string, std::unique_ptr<SyzygyTable>> g_syzygy;
std::mutex g_syzygy_mutex;

void parse_table_name_meta(SyzygyTable& t, const std::string& name) {
    t.name = name;
    auto vpos = name.find('v');
    if (vpos == std::string::npos) return;
    std::string s0 = name.substr(0, vpos);
    std::string s1 = name.substr(vpos + 1);
    t.num_pieces = static_cast<int>(s0.size() + s1.size());
    t.symmetric = (s0 == s1);

    int p0 = 0, p1 = 0;
    for (char c : s0) if (c == 'P') ++p0;
    for (char c : s1) if (c == 'P') ++p1;
    t.has_pawns = (p0 + p1) > 0;
    if (t.has_pawns) {
        if (p1 > 0 && (p0 == 0 || p1 < p0)) std::swap(p0, p1);
        t.pawn_count[0] = p0;
        t.pawn_count[1] = p1;
        t.enc_type = 0;
    } else {
        static constexpr char PCHR[6] = {'K', 'Q', 'R', 'B', 'N', 'P'};
        int unique_cnt = 0;
        for (char pc : PCHR) {
            if (std::count(s0.begin(), s0.end(), pc) == 1) ++unique_cnt;
            if (std::count(s1.begin(), s1.end(), pc) == 1) ++unique_cnt;
        }
        t.enc_type = (unique_cnt >= 3) ? 0 : 2;
    }
}

bool fill_piece_positions(const Board& board, uint8_t cmirror, int sq_mirror,
                          const uint8_t* pcs, int start_idx, int n, int* pos) {
    int i = start_idx;
    while (i < n) {
        uint8_t sp = pcs[i] ^ cmirror;
        Piece piece = from_syzygy_piece(sp);
        Bitboard bb = board.piece_bb(piece);
        if (!bb) return false;
        while (bb) {
            if (i >= n) return false;
            pos[i++] = pop_lsb(bb) ^ sq_mirror;
        }
    }
    return i == n;
}

WDL probe_syzygy_table_raw(const Board& board) {
    if (g_syzygy.empty() || board.castling() != NO_CASTLING) return WDL_NONE;
    int count = popcount(board.all_occ());
    if (count == 2) return WDL_DRAW;
    if (count < 3 || count > MAX_PIECES) return WDL_NONE;

    std::string tname = canonical_table_name(board);
    auto it = g_syzygy.find(tname);
    if (it == g_syzygy.end()) return WDL_NONE;

    SyzygyTable& t = *it->second;
    if (!ensure_wdl_loaded(t)) return WDL_NONE;

    uint8_t cmirror = 0;
    int sq_mirror = 0;
    int bside = 0;
    if (!t.symmetric) {
        std::string bkey = calc_board_key(board);
        if (bkey != t.wdl_key) {
            cmirror = 8;
            sq_mirror = 0x38;
            bside = (board.side() == WHITE) ? 1 : 0;
        } else {
            bside = (board.side() != WHITE) ? 1 : 0;
        }
    } else {
        cmirror = (board.side() == WHITE) ? 0 : 8;
        sq_mirror = (board.side() == WHITE) ? 0 : 0x38;
        bside = 0;
    }
    if (!t.wdl_split) bside = 0;

    int pos[MAX_PIECES]{};
    uint64_t idx = 0;
    const PairsData* pd = nullptr;

    if (!t.has_pawns) {
        const EncInfo& ei = t.wdl_enc[0][bside];
        if (!fill_piece_positions(board, cmirror, 0, ei.pieces, 0, t.num_pieces, pos)) {
            return WDL_NONE;
        }
        idx = encode_piece(pos, ei, t.num_pieces, t.enc_type);
        pd = &ei.pairs;
    } else {
        uint8_t lead_sp = t.wdl_enc[0][0].pieces[0] ^ cmirror;
        Bitboard lead_bb = board.piece_bb(from_syzygy_piece(lead_sp));
        int i = 0;
        while (lead_bb) {
            if (i >= t.num_pieces) return WDL_NONE;
            pos[i++] = pop_lsb(lead_bb) ^ sq_mirror;
        }
        if (i != t.pawn_count[0]) return WDL_NONE;
        int f = pawn_file(pos, t.pawn_count[0]);
        if (f >= t.wdl_files) f = 0;
        const EncInfo& ei = t.wdl_enc[f][bside];
        if (!fill_piece_positions(board, cmirror, sq_mirror, ei.pieces, i, t.num_pieces, pos)) {
            return WDL_NONE;
        }
        idx = encode_pawn(pos, ei, t.num_pieces, t.pawn_count[0], t.pawn_count[1]);
        pd = &ei.pairs;
    }

    uint16_t val = decompress_pairs(*pd, idx, false);
    if (val > 4) return WDL_NONE;
    static constexpr WDL MAP_WDL[5] = {
        WDL_LOSS, WDL_BLESSED_LOSS, WDL_DRAW, WDL_CURSED_WIN, WDL_WIN
    };
    return MAP_WDL[val];
}

// Alpha-beta non-EP capture wrapper for exact Syzygy WDL probing.
// out_status: 1 = quiet/table result, 2 = winning/cutoff capture.
WDL probe_syzygy_ab(Board& board, WDL alpha, WDL beta, int* out_status = nullptr) {
    MoveList caps;
    generate_pseudo_legal(board, caps, true);
    Color us = board.side();

    for (int i = 0; i < caps.size(); ++i) {
        Move m = caps[i];
        if (!m.is_capture() || m.is_ep()) continue;
        if (type_of(board.piece_on(m.to())) == KING) continue;
        UndoState undo;
        board.make_move(m, undo);
        if (board.in_check(us)) {
            board.unmake_move(m, undo);
            continue;
        }
        WDL child = probe_syzygy_ab(board, static_cast<WDL>(-beta), static_cast<WDL>(-alpha), nullptr);
        board.unmake_move(m, undo);
        if (child == WDL_NONE) return WDL_NONE;
        WDL v = static_cast<WDL>(-child);
        if (v > alpha) {
            alpha = v;
            if (alpha >= beta) {
                if (out_status) *out_status = 2;
                return alpha;
            }
        }
    }

    WDL v = probe_syzygy_table_raw(board);
    if (v == WDL_NONE) return WDL_NONE;
    if (alpha >= v) {
        if (out_status) *out_status = (alpha > WDL_DRAW) ? 2 : 1;
        return alpha;
    }
    if (out_status) *out_status = 1;
    return v;
}

WDL probe_syzygy_wdl_ep(Board& board) {
    WDL v = probe_syzygy_ab(board, WDL_LOSS, WDL_WIN);
    if (v == WDL_NONE || board.ep_square() == NO_SQ) return v;

    MoveList legal;
    generate_legal(board, legal, false);
    WDL v1 = WDL_NONE;
    bool has_non_ep = false;
    for (int i = 0; i < legal.size(); ++i) {
        Move m = legal[i];
        if (!m.is_ep()) {
            has_non_ep = true;
            continue;
        }
        UndoState undo;
        board.make_move(m, undo);
        WDL child = probe_syzygy_ab(board, WDL_LOSS, WDL_WIN);
        board.unmake_move(m, undo);
        if (child == WDL_NONE) return WDL_NONE;
        WDL ev = static_cast<WDL>(-child);
        if (v1 == WDL_NONE || ev > v1) v1 = ev;
    }
    if (v1 != WDL_NONE) {
        if (v1 >= v) v = v1;
        else if (v == WDL_DRAW && !has_non_ep) v = v1;
    }
    return v;
}

// Raw DTZ table lookup. Returns >= 0 on hit, -1 if stored for opposite side, -2 on error/missing.
int probe_dtz_table_raw(const Board& board, WDL wdl) {
    if (g_syzygy.empty() || board.castling() != NO_CASTLING) return -2;
    int count = popcount(board.all_occ());
    if (count < 3 || count > MAX_PIECES) return -2;

    std::string tname = canonical_table_name(board);
    auto it = g_syzygy.find(tname);
    if (it == g_syzygy.end()) return -2;

    SyzygyTable& t = *it->second;
    if (!ensure_dtz_loaded(t)) return -2;

    uint8_t cmirror = 0;
    int sq_mirror = 0;
    int bside = 0;
    if (!t.symmetric) {
        std::string bkey = calc_board_key(board);
        if (bkey != t.dtz_key) {
            cmirror = 8;
            sq_mirror = 0x38;
            bside = (board.side() == WHITE) ? 1 : 0;
        } else {
            bside = (board.side() != WHITE) ? 1 : 0;
        }
    } else {
        cmirror = (board.side() == WHITE) ? 0 : 8;
        sq_mirror = (board.side() == WHITE) ? 0 : 0x38;
        bside = 0;
    }

    int pos[MAX_PIECES]{};
    int file_idx = 0;
    uint64_t idx = 0;

    if (!t.has_pawns) {
        if ((t.dtz_flags[0] & 1) != bside && !t.symmetric) return -1;
        const EncInfo& ei = t.dtz_enc[0];
        if (!fill_piece_positions(board, cmirror, 0, ei.pieces, 0, t.num_pieces, pos)) return -2;
        idx = encode_piece(pos, ei, t.num_pieces, t.enc_type);
    } else {
        uint8_t lead_sp = t.dtz_enc[0].pieces[0] ^ cmirror;
        Bitboard lead_bb = board.piece_bb(from_syzygy_piece(lead_sp));
        int i = 0;
        while (lead_bb) {
            if (i >= t.num_pieces) return -2;
            pos[i++] = pop_lsb(lead_bb) ^ sq_mirror;
        }
        if (i != t.pawn_count[0]) return -2;
        file_idx = pawn_file(pos, t.pawn_count[0]);
        if (file_idx >= t.dtz_files) file_idx = 0;
        if ((t.dtz_flags[file_idx] & 1) != bside) return -1;
        const EncInfo& ei = t.dtz_enc[file_idx];
        if (!fill_piece_positions(board, cmirror, sq_mirror, ei.pieces, i, t.num_pieces, pos)) return -2;
        idx = encode_pawn(pos, ei, t.num_pieces, t.pawn_count[0], t.pawn_count[1]);
    }

    uint16_t raw = decompress_pairs(t.dtz_enc[file_idx].pairs, idx, true);
    int res = static_cast<int>(raw);
    int wdl_idx = static_cast<int>(wdl) + 2; // 0..4
    if (t.dtz_has_map[file_idx]) {
        int slot = WDL_TO_MAP[wdl_idx];
        if (!t.dtz_wide_map[file_idx]) {
            res = t.dtz_map_base[t.dtz_map_idx[file_idx][slot] + raw];
        } else {
            res = read_u16_le(t.dtz_map_base + t.dtz_map_idx[file_idx][slot] + 2 * static_cast<size_t>(raw));
        }
    }
    if (!(t.dtz_flags[file_idx] & PA_FLAGS[wdl_idx]) || (static_cast<int>(wdl) & 1)) {
        res *= 2;
    }
    return res;
}

int probe_dtz_no_ep(Board& board, WDL* out_wdl, int depth_guard) {
    int status = 0;
    WDL wdl = probe_syzygy_ab(board, WDL_LOSS, WDL_WIN, &status);
    if (out_wdl) *out_wdl = wdl;
    if (wdl == WDL_NONE) return -1;
    if (wdl == WDL_DRAW) return 0;

    int base_dtz = (wdl == WDL_WIN || wdl == WDL_LOSS) ? 1 : 101;
    if (status == 2) return base_dtz;

    if (wdl > WDL_DRAW) {
        // Check non-capturing pawn moves that preserve the win
        MoveList legal;
        generate_legal(board, legal, false);
        for (int i = 0; i < legal.size(); ++i) {
            Move m = legal[i];
            if (m.is_capture() || type_of(board.piece_on(m.from())) != PAWN) continue;
            UndoState undo;
            board.make_move(m, undo);
            WDL cw = probe_syzygy_wdl_ep(board);
            board.unmake_move(m, undo);
            if (cw != WDL_NONE && static_cast<WDL>(-cw) == wdl) {
                return base_dtz;
            }
        }
    }

    int raw_dtz = probe_dtz_table_raw(board, wdl);
    if (raw_dtz >= 0) {
        return base_dtz + raw_dtz;
    }
    if (raw_dtz == -2 || depth_guard > 2) return -1;

    // Stored for the opposite side: step 1 ply
    MoveList legal;
    generate_legal(board, legal, false);
    if (wdl > WDL_DRAW) {
        int best = 100000;
        for (int i = 0; i < legal.size(); ++i) {
            Move m = legal[i];
            if (m.is_capture() || type_of(board.piece_on(m.from())) == PAWN) continue;
            UndoState undo;
            board.make_move(m, undo);
            WDL cw = WDL_NONE;
            int cd = probe_dtz_no_ep(board, &cw, depth_guard + 1);
            board.unmake_move(m, undo);
            if (cd >= 0 && cw != WDL_NONE && static_cast<WDL>(-cw) == wdl) {
                if (cd + 1 < best) best = cd + 1;
            }
        }
        return (best < 100000) ? best : -1;
    } else {
        int worst = 0;
        for (int i = 0; i < legal.size(); ++i) {
            Move m = legal[i];
            bool zeroing = m.is_capture() || m.is_promotion() ||
                           type_of(board.piece_on(m.from())) == PAWN;
            UndoState undo;
            board.make_move(m, undo);
            int cd = 0;
            if (zeroing) {
                if (wdl == WDL_LOSS) {
                    cd = 1;
                } else {
                    WDL cw = probe_syzygy_ab(board, WDL_CURSED_WIN, WDL_WIN);
                    cd = (cw == WDL_WIN) ? 0 : 101;
                }
            } else {
                WDL cw = WDL_NONE;
                int sub = probe_dtz_no_ep(board, &cw, depth_guard + 1);
                cd = (sub >= 0) ? (sub + 1) : -1;
            }
            board.unmake_move(m, undo);
            if (cd > worst) worst = cd;
        }
        return worst > 0 ? worst : -1;
    }
}

WDL probe_builtin_wdl(const Board& board) {
    Bitboard all = board.all_occ();
    int count = popcount(all);
    if (count > 4) return WDL_NONE;
    if (count == 2) return WDL_DRAW;

    if (count == 3) {
        Bitboard wp = board.piece_bb(WHITE, PAWN);
        Bitboard bp = board.piece_bb(BLACK, PAWN);
        if (wp) {
            int wk  = lsb(board.piece_bb(WHITE, KING));
            int bk  = lsb(board.piece_bb(BLACK, KING));
            int psq = lsb(wp);
            bool w_wins = probe_kpk_white(board.side(), wk, bk, psq);
            if (!w_wins) return WDL_DRAW;
            return (board.side() == WHITE) ? WDL_WIN : WDL_LOSS;
        }
        if (bp) {
            int wk  = lsb(board.piece_bb(BLACK, KING)) ^ 56;
            int bk  = lsb(board.piece_bb(WHITE, KING)) ^ 56;
            int psq = lsb(bp) ^ 56;
            Color stm = ~board.side();
            bool b_wins = probe_kpk_white(stm, wk, bk, psq);
            if (!b_wins) return WDL_DRAW;
            return (board.side() == BLACK) ? WDL_WIN : WDL_LOSS;
        }
        if (board.piece_bb(WHITE, KNIGHT) || board.piece_bb(BLACK, KNIGHT) ||
            board.piece_bb(WHITE, BISHOP) || board.piece_bb(BLACK, BISHOP)) {
            return WDL_DRAW;
        }
    }

    if (count == 4) {
        if (popcount(board.piece_bb(WHITE, KNIGHT)) == 2 ||
            popcount(board.piece_bb(BLACK, KNIGHT)) == 2) {
            return WDL_DRAW;
        }
        Bitboard majors_pawns = board.piece_bb(WHITE, PAWN) | board.piece_bb(BLACK, PAWN) |
                                board.piece_bb(WHITE, ROOK) | board.piece_bb(BLACK, ROOK) |
                                board.piece_bb(WHITE, QUEEN) | board.piece_bb(BLACK, QUEEN);
        if (!majors_pawns) {
            int w_minors = popcount(board.piece_bb(WHITE, KNIGHT) | board.piece_bb(WHITE, BISHOP));
            int b_minors = popcount(board.piece_bb(BLACK, KNIGHT) | board.piece_bb(BLACK, BISHOP));
            if (w_minors == 1 && b_minors == 1) return WDL_DRAW;
        }
        Bitboard wp = board.piece_bb(WHITE, PAWN);
        Bitboard wb = board.piece_bb(WHITE, BISHOP);
        if (wp && wb && popcount(wp) == 1 && popcount(wb) == 1) {
            int psq = lsb(wp);
            int pf = file_of(psq);
            if (pf == 0 || pf == 7) {
                int promo_sq = (pf == 0) ? A8 : H8;
                int bsq = lsb(wb);
                bool promo_light = ((file_of(promo_sq) + rank_of(promo_sq)) & 1) != 0;
                bool bishop_light = ((file_of(bsq) + rank_of(bsq)) & 1) != 0;
                if (promo_light != bishop_light) {
                    int bk = lsb(board.piece_bb(BLACK, KING));
                    int dist_bk = std::max(std::abs(file_of(bk) - file_of(promo_sq)),
                                           std::abs(rank_of(bk) - rank_of(promo_sq)));
                    if (dist_bk <= 1) return WDL_DRAW;
                }
            }
        }
        Bitboard bp = board.piece_bb(BLACK, PAWN);
        Bitboard bb = board.piece_bb(BLACK, BISHOP);
        if (bp && bb && popcount(bp) == 1 && popcount(bb) == 1) {
            int psq = lsb(bp);
            int pf = file_of(psq);
            if (pf == 0 || pf == 7) {
                int promo_sq = (pf == 0) ? A1 : H1;
                int bsq = lsb(bb);
                bool promo_light = ((file_of(promo_sq) + rank_of(promo_sq)) & 1) != 0;
                bool bishop_light = ((file_of(bsq) + rank_of(bsq)) & 1) != 0;
                if (promo_light != bishop_light) {
                    int wk = lsb(board.piece_bb(WHITE, KING));
                    int dist_wk = std::max(std::abs(file_of(wk) - file_of(promo_sq)),
                                           std::abs(rank_of(wk) - rank_of(promo_sq)));
                    if (dist_wk <= 1) return WDL_DRAW;
                }
            }
        }
    }

    return WDL_NONE;
}

int wdl_to_search_score(const Board& board, WDL wdl, int ply) {
    if (wdl == WDL_NONE) return SCORE_NONE;
    if (wdl == WDL_DRAW) return 0;
    if (g_rule50 && (wdl == WDL_CURSED_WIN || wdl == WDL_BLESSED_LOSS)) return 0;

    int total_pieces = popcount(board.all_occ());
    int progress = 0;
    Bitboard wp = board.piece_bb(WHITE, PAWN);
    Bitboard bp = board.piece_bb(BLACK, PAWN);
    if (wp && total_pieces == 3) {
        int psq = lsb(wp);
        int wk  = lsb(board.piece_bb(WHITE, KING));
        int bk  = lsb(board.piece_bb(BLACK, KING));
        int dist = std::max(std::abs(file_of(wk) - file_of(psq)),
                            std::abs(rank_of(wk) - rank_of(psq)));
        int bk_dist = std::max(std::abs(file_of(bk) - file_of(psq)),
                               std::abs(rank_of(bk) - rank_of(psq)));
        progress = rank_of(psq) * 40 - dist * 8 + bk_dist * 4;
    } else if (bp && total_pieces == 3) {
        int psq = lsb(bp);
        int wk  = lsb(board.piece_bb(WHITE, KING));
        int bk  = lsb(board.piece_bb(BLACK, KING));
        int dist = std::max(std::abs(file_of(bk) - file_of(psq)),
                            std::abs(rank_of(bk) - rank_of(psq)));
        int wk_dist = std::max(std::abs(file_of(wk) - file_of(psq)),
                               std::abs(rank_of(wk) - rank_of(psq)));
        progress = (7 - rank_of(psq)) * 40 - dist * 8 + wk_dist * 4;
    } else if (total_pieces >= 4) {
        Color winner = (wdl == WDL_WIN || wdl == WDL_CURSED_WIN) ? board.side() : ~board.side();
        Color loser  = ~winner;
        auto mat_of = [&](Color c) {
            return 10 * popcount(board.piece_bb(c, PAWN))
                 + 30 * popcount(board.piece_bb(c, KNIGHT) | board.piece_bb(c, BISHOP))
                 + 50 * popcount(board.piece_bb(c, ROOK))
                 + 90 * popcount(board.piece_bb(c, QUEEN));
        };
        int mat_diff = mat_of(winner) - mat_of(loser);
        progress = std::clamp(mat_diff / 3, -60, 80) + std::max(0, 7 - total_pieces) * 8;
    }

    if (wdl == WDL_WIN || wdl == WDL_CURSED_WIN) return (SCORE_TB_WIN - ply + progress);
    return -(SCORE_TB_WIN - ply + progress);
}

} // namespace

void init() {
    if (g_initialized) return;
    build_kpk_bitbase();
    init_syzygy_tables();
    g_initialized = true;
}

bool is_initialized() { return g_initialized; }

std::string canonical_table_name(const Board& board, bool* out_mirror) {
    static constexpr PieceType ORDER[5] = {QUEEN, ROOK, BISHOP, KNIGHT, PAWN};
    static constexpr char SYM[5] = {'Q', 'R', 'B', 'N', 'P'};

    auto side_str = [&](Color c) {
        std::string s = "K";
        for (int i = 0; i < 5; ++i) {
            int cnt = popcount(board.piece_bb(c, ORDER[i]));
            for (int k = 0; k < cnt; ++k) s.push_back(SYM[i]);
        }
        return s;
    };

    std::string ws = side_str(WHITE);
    std::string bs = side_str(BLACK);

    auto rank_side = [](const std::string& s) {
        static const std::string PRIO = "KQRBNP";
        std::vector<int> key;
        key.push_back(static_cast<int>(s.size()));
        for (char c : s) {
            auto p = PRIO.find(c);
            key.push_back(p == std::string::npos ? 0 : (6 - static_cast<int>(p)));
        }
        return key;
    };

    bool mirror = (rank_side(bs) > rank_side(ws));
    if (out_mirror) *out_mirror = mirror;
    return mirror ? (bs + "v" + ws) : (ws + "v" + bs);
}

bool set_path(const std::string& p) {
    if (!g_initialized) init();
    std::lock_guard<std::mutex> lock(g_syzygy_mutex);
    g_tb_path = p;
    g_loaded_tables = 0;
    g_max_pieces = 4;
    g_syzygy.clear();

    if (p.empty() || p == "<empty>") {
        g_tb_path.clear();
        return true;
    }

    bool any_valid_dir = false;
    size_t start = 0;
    while (start <= p.size()) {
#if defined(_WIN32)
        size_t sep = p.find(';', start);
#else
        size_t sep = p.find_first_of(":;", start);
#endif
        std::string dir = (sep == std::string::npos) ? p.substr(start) : p.substr(start, sep - start);
        if (!dir.empty()) {
            std::error_code ec;
            if (std::filesystem::exists(dir, ec) && std::filesystem::is_directory(dir, ec)) {
                any_valid_dir = true;
                for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
                    if (!entry.is_regular_file(ec)) continue;
                    auto ext = entry.path().extension().string();
                    if (ext != ".rtbw" && ext != ".rtbz") continue;
                    std::string stem = entry.path().stem().string();
                    auto& ptr = g_syzygy[stem];
                    if (!ptr) {
                        ptr = std::make_unique<SyzygyTable>();
                        parse_table_name_meta(*ptr, stem);
                    }
                    SyzygyTable& tbl = *ptr;
                    if (tbl.num_pieces >= 3 && tbl.num_pieces <= MAX_PIECES) {
                        if (ext == ".rtbw") tbl.wdl_path = entry.path().string();
                        else                tbl.dtz_path = entry.path().string();
                        ++g_loaded_tables;
                        if (tbl.num_pieces > g_max_pieces) g_max_pieces = tbl.num_pieces;
                    }
                }
            }
        }
        if (sep == std::string::npos) break;
        start = sep + 1;
    }
    return any_valid_dir;
}

const std::string& path() { return g_tb_path; }
int loaded_tables() { return g_loaded_tables; }
int max_pieces() { return g_max_pieces; }
void set_rule50(bool enable) { g_rule50 = enable; }
bool rule50() { return g_rule50; }

bool probe_kpk_white(Color stm, int wk, int bk, int psq) {
    if (!g_initialized) init();
    if (file_of(psq) >= 4) {
        wk  ^= 7;
        bk  ^= 7;
        psq ^= 7;
    }
    return g_kpk[kpk_index(static_cast<int>(stm), wk, bk, psq)] == ST_WIN;
}

WDL probe_wdl(const Board& board) {
    if (!g_initialized) init();

    WDL builtin = probe_builtin_wdl(board);
    if (builtin != WDL_NONE) return builtin;

    if (!g_syzygy.empty() && board.castling() == NO_CASTLING &&
        popcount(board.all_occ()) <= g_max_pieces) {
        Board copy = board;
        return probe_syzygy_wdl_ep(copy);
    }
    return WDL_NONE;
}

int probe_dtz(const Board& board, WDL* out_wdl) {
    if (!g_initialized) init();
    if (g_syzygy.empty() || board.castling() != NO_CASTLING) return -1;
    int count = popcount(board.all_occ());
    if (count < 3 || count > MAX_PIECES) return -1;

    Board copy = board;
    WDL wdl = WDL_NONE;
    int dtz = probe_dtz_no_ep(copy, &wdl, 0);

    if (copy.ep_square() != NO_SQ) {
        MoveList legal;
        generate_legal(copy, legal, false);
        WDL best_ep_wdl = WDL_NONE;
        bool has_non_ep = false;
        for (int i = 0; i < legal.size(); ++i) {
            Move m = legal[i];
            if (!m.is_ep()) {
                has_non_ep = true;
                continue;
            }
            UndoState undo;
            copy.make_move(m, undo);
            WDL cw = probe_syzygy_ab(copy, WDL_LOSS, WDL_WIN);
            copy.unmake_move(m, undo);
            if (cw != WDL_NONE) {
                WDL ev = static_cast<WDL>(-cw);
                if (best_ep_wdl == WDL_NONE || ev > best_ep_wdl) best_ep_wdl = ev;
            }
        }
        if (best_ep_wdl != WDL_NONE) {
            int ep_dtz = (best_ep_wdl == WDL_DRAW) ? 0
                       : ((best_ep_wdl == WDL_WIN || best_ep_wdl == WDL_LOSS) ? 1 : 101);
            if (wdl == WDL_NONE || best_ep_wdl > wdl ||
                (best_ep_wdl == wdl && best_ep_wdl > WDL_DRAW && ep_dtz < dtz) ||
                (!has_non_ep && wdl == WDL_DRAW)) {
                wdl = best_ep_wdl;
                dtz = ep_dtz;
            }
        }
    }

    if (out_wdl) *out_wdl = wdl;
    return dtz;
}

bool rank_root_moves(const Board& board, std::vector<RootMove>& out_moves, bool& has_dtz) {
    out_moves.clear();
    has_dtz = false;
    if (!g_initialized) init();
    if (board.castling() != NO_CASTLING) return false;
    int count = popcount(board.all_occ());
    if (count < 2 || count > g_max_pieces) return false;

    WDL root_wdl = probe_wdl(board);
    if (root_wdl == WDL_NONE) return false;

    MoveList legal;
    generate_legal(const_cast<Board&>(board), legal, false);
    if (legal.empty()) return false;

    bool is_builtin_kpk = (count == 3 &&
                           (board.piece_bb(WHITE, PAWN) || board.piece_bb(BLACK, PAWN)) &&
                           g_syzygy.empty());
    bool any_dtz = is_builtin_kpk;

    Board copy = board;
    out_moves.reserve(static_cast<size_t>(legal.size()));

    for (int i = 0; i < legal.size(); ++i) {
        Move m = legal[i];
        bool zeroing = m.is_capture() || m.is_promotion() ||
                       type_of(copy.piece_on(m.from())) == PAWN;
        UndoState undo;
        copy.make_move(m, undo);

        MoveList child_legal;
        generate_legal(copy, child_legal, false);
        if (child_legal.empty()) {
            bool mated = copy.in_check();
            copy.unmake_move(m, undo);
            RootMove rm;
            rm.move  = m;
            rm.wdl   = mated ? WDL_WIN : WDL_DRAW;
            rm.dtz   = mated ? 1 : 0;
            rm.rank  = mated ? 1000000 : 0;
            rm.score = mated ? (SCORE_MATE - 1) : 0;
            if (mated) any_dtz = true;
            out_moves.push_back(rm);
            continue;
        }

        bool repeats = copy.is_repetition();
        WDL child_wdl = WDL_NONE;
        int child_dtz = probe_dtz(copy, &child_wdl);
        if (child_dtz >= 0) any_dtz = true;
        if (child_wdl == WDL_NONE) {
            child_wdl = probe_wdl(copy);
        }
        int child_sc = probe_score(copy, 1);
        bool safe_kpk_promo = false;
        if (child_wdl == WDL_NONE && is_builtin_kpk && m.is_promotion() &&
            (m.promo_piece() == QUEEN || m.promo_piece() == ROOK)) {
            // Child is KQvK or KRvK (non-stalemate): winning if enemy king cannot legally capture the promoted piece.
            int opp_k = copy.king_sq(copy.side());
            int our_k = copy.king_sq(~copy.side());
            bool capturable = ((attacks::KING_ATTACKS[opp_k] & sq_bb(m.to())) != 0ULL) &&
                              ((attacks::KING_ATTACKS[our_k] & sq_bb(m.to())) == 0ULL);
            child_wdl = capturable ? WDL_DRAW : WDL_LOSS;
            if (!capturable) {
                child_dtz = 0;
                any_dtz = true;
                safe_kpk_promo = true;
            }
        }
        copy.unmake_move(m, undo);

        if (child_wdl == WDL_NONE) continue;
        WDL my_wdl = static_cast<WDL>(-child_wdl);

        int eff_wdl = static_cast<int>(my_wdl);
        int dtz_plies = (child_dtz >= 0) ? (child_dtz + 1) : 50;
        if (g_rule50 && child_dtz >= 0) {
            if (my_wdl == WDL_WIN && !zeroing && board.halfmove_clock() + dtz_plies > 100) {
                eff_wdl = static_cast<int>(WDL_CURSED_WIN);
            } else if (my_wdl == WDL_LOSS && !zeroing && board.halfmove_clock() + dtz_plies > 100) {
                eff_wdl = static_cast<int>(WDL_BLESSED_LOSS);
            }
        } else if (!g_rule50) {
            if (my_wdl == WDL_CURSED_WIN) eff_wdl = static_cast<int>(WDL_WIN);
            else if (my_wdl == WDL_BLESSED_LOSS) eff_wdl = static_cast<int>(WDL_LOSS);
        }

        int rank = eff_wdl * 100000;
        if (eff_wdl > 0) {
            rank += (zeroing ? 5000 : 0) - dtz_plies * 4;
            if (safe_kpk_promo) rank += (m.promo_piece() == QUEEN) ? 25000 : 20000;
            if (repeats) rank -= 50000;
            if (child_sc != SCORE_NONE && child_sc <= -(SCORE_TB_WIN - 512)) {
                rank += (-child_sc) - SCORE_TB_WIN;
            }
        } else if (eff_wdl < 0) {
            rank += dtz_plies * 4;
        }

        int sc = 0;
        if (eff_wdl == WDL_WIN)       sc =  SCORE_TB_WIN - dtz_plies;
        else if (eff_wdl == WDL_LOSS) sc = -SCORE_TB_WIN + dtz_plies;

        RootMove rm;
        rm.move  = m;
        rm.wdl   = static_cast<WDL>(eff_wdl);
        rm.dtz   = (child_dtz >= 0) ? dtz_plies : -1;
        rm.rank  = rank;
        rm.score = sc;
        out_moves.push_back(rm);
    }

    if (out_moves.empty()) return false;
    std::stable_sort(out_moves.begin(), out_moves.end(),
                     [](const RootMove& a, const RootMove& b) { return a.rank > b.rank; });
    has_dtz = any_dtz;
    return true;
}

bool probe_root_dtz(const Board& board, Move& best_move, int& score) {
    std::vector<RootMove> ranked;
    bool has_dtz = false;
    if (!rank_root_moves(board, ranked, has_dtz) || ranked.empty()) return false;
    if (!has_dtz) return false;
    best_move = ranked[0].move;
    score = ranked[0].score;
    return true;
}

int probe_score(const Board& board, int ply) {
    WDL wdl = probe_wdl(board);
    return wdl_to_search_score(board, wdl, ply);
}

int probe_builtin_score(const Board& board, int ply) {
    if (!g_initialized) init();
    WDL wdl = probe_builtin_wdl(board);
    return wdl_to_search_score(board, wdl, ply);
}

} // namespace tb
} // namespace chess
