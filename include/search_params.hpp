#pragma once

#include <algorithm>
#include <string>
#include <vector>

namespace chess {

// Central list of tunable search parameters.
// Format: X(name, default_val, min_val, max_val, step)
#define AEGIS_SEARCH_PARAMS(X)                \
    X(RFPImprovingMult,     65,   25,  140,   8) \
    X(RFPNonImprovingMult,  85,   35,  170,  10) \
    X(RFPTtPvBonus,         20,    0,   80,   6) \
    X(RazorMargin,         300,  120,  600,  25) \
    X(NMPEvalDiv,          200,   80,  400,  20) \
    X(ProbCutMargin,       200,   80,  400,  20) \
    X(ProbCutNonImp,        50,    0,  150,  12) \
    X(FPMargin,            120,   40,  260,  15) \
    X(LMPBase,               3,    1,    8,   1) \
    X(HistPruneMult,      4000, 1000, 9000, 400) \
    X(CapHistPruneMult,   3500, 1000, 9000, 400) \
    X(SEEQuietMult,         50,   15,  120,   8) \
    X(SEECapMult,           85,   25,  180,  12) \
    X(SEDoubleMargin,       25,    5,   80,   6) \
    X(LMRBase,              75,   20,  160,  10) \
    X(LMRDiv,              225,  120,  400,  18) \
    X(LMRNonImproving,     768,  128, 1536,  96) \
    X(LMRTtCapture,        768,  128, 1536,  96) \
    X(LMRHistDiv,         8192, 3000,16384, 600) \
    X(LMRDeeperMargin,      60,   15,  160,  10) \
    X(HistBonusMult,        16,    6,   40,   3) \
    X(AspDelta,             25,    8,   60,   4)

namespace params {

#ifdef AEGIS_TUNE
#define AEGIS_DECL_PARAM(name, def, mn, mx, step) inline int name = def;
#else
#define AEGIS_DECL_PARAM(name, def, mn, mx, step) inline constexpr int name = def;
#endif

AEGIS_SEARCH_PARAMS(AEGIS_DECL_PARAM)
#undef AEGIS_DECL_PARAM

struct ParamInfo {
    const char* name;
    int default_val;
    int min_val;
    int max_val;
    int step;
#ifdef AEGIS_TUNE
    int* ptr;
#endif
};

#ifdef AEGIS_TUNE
inline const std::vector<ParamInfo>& all_tunables() {
    static const std::vector<ParamInfo> list = {
#define AEGIS_LIST_PARAM(name, def, mn, mx, step) {#name, def, mn, mx, step, &name},
        AEGIS_SEARCH_PARAMS(AEGIS_LIST_PARAM)
#undef AEGIS_LIST_PARAM
    };
    return list;
}

inline bool set_tunable(const std::string& name, int value) {
    for (const auto& p : all_tunables()) {
        if (name == p.name) {
            *p.ptr = std::clamp(value, p.min_val, p.max_val);
            return true;
        }
    }
    return false;
}
#endif

} // namespace params
} // namespace chess
