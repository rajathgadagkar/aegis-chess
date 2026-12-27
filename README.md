<div align="center">

<img src="docs/assets/aegischess-logo.webp" alt="AegisChess chrome king emblem" width="220" />

# ♟️ AegisChess

### A strong, from-scratch C++17 chess engine &amp; in-browser Play/Analysis Studio

`v5.5.1` &middot; `~3560+ Elo` &middot; `Pure C++17` &middot; `GPLv3`

<br>

**[▶ Launch Live Web Studio](https://rajathgadagkar.github.io/aegis-chess/)** &nbsp;&middot;&nbsp; **[Overview](#what-is-aegischess)** &nbsp;&middot;&nbsp; **[Highlights](#highlights-v551)** &nbsp;&middot;&nbsp; **[Quick Start](#quick-start)** &nbsp;&middot;&nbsp; **[Architecture](#engine-architecture)** &nbsp;&middot;&nbsp; **[UCI Options](#uci-options)** &nbsp;&middot;&nbsp; **[Progression](#development-progression)**

</div>

---

## What is AegisChess?

**AegisChess** is an independent, open-source chess engine written completely from scratch in modern **C++17** &mdash; with zero external libraries or third-party engine code. Playing at **~3560 Elo** (well above human Grandmaster strength), it is designed to be fast, self-contained, and easy for anyone to try, study, or build on.

Whether you are new to chess engines or an experienced developer, there are two easy ways to use it:

- **Play or analyze right in your browser:** Open the **[AegisChess Web Studio](https://rajathgadagkar.github.io/aegis-chess/)** to play against the real C++ engine (compiled to WebAssembly), explore top variations with Multi-PV arrows, or run a one-click Full-Game Review &mdash; no download required.
- **Connect it to any chess app or bot:** Build the native binary and load it into **En Croissant**, **Arena**, **CuteChess**, **BanksiaGUI**, or a **Lichess** bot via the standard **UCI** (Universal Chess Interface) protocol.

### How it plays so strongly

Every modern chess engine has two halves &mdash; **Search** (looking ahead) and **Evaluation** (judging a position):

1. **Deep, selective search:** AegisChess examines **2.3&ndash;2.5+ million positions per second** on a single CPU core with its 16-bucket 1024 Pairwise NNUE (**9M+ nps** on 4 cores), using modern pruning, extensions, and history heuristics to focus deeply on critical lines while ignoring hopeless moves.
2. **Custom neural network evaluation (NNUE):** Rather than relying only on hand-written chess rules, AegisChess evaluates positions with a wide, SIMD-accelerated neural network (`aegis-v14.nnue`, `24.0 MB`) trained on **1B unique Bullet S2 positions** (**24.0B position-passes** via Bullet CUDA) &mdash; with an automatic handcrafted fallback if no network file is present.
3. **Opening books &amp; perfect endgames:** Out of the box, it supports standard **Polyglot `.bin`** opening books (including the 11.1M-entry Cerebellum book with zero RAM overhead) and full **3&ndash;7-piece Syzygy endgame tablebases** for mathematically perfect endgame play.

Every new idea &mdash; from search tweaks to neural network generations &mdash; is tested head-to-head in hundreds of games against the previous version before merging, and backed by an automated suite of **103 unit, move-generation, tactical, and search tests** across Linux, macOS, and Windows.

> [!TIP]
> **New here?** Click **[Launch Live Web Studio](https://rajathgadagkar.github.io/aegis-chess/)** to play or analyze a game instantly in your browser, or jump to **[Quick Start](#quick-start)** to build the native binary in one command.

---

## Highlights (`v5.5.1`)

| Area | Specification &amp; Verified Metrics |
| :--- | :--- |
| **Calibrated Strength** | **~3560+ Elo** (`v5.5.1` **`+18.3 Elo`**, **LOS `95.6%`** over `v5.5.0` across `400g` [`+24.4 ± 32.7` @ `40ms` + `+12.2 ± 26.6` @ `100ms`]; `+51 Elo` over `v5.4.0`) |
| **Throughput** | **`2.5M+ nps`** single-threaded with `make pgo` (`+7.2%` NPS, `3,270,062` bench nodes, `-0.43%` nodes vs `v5.5.0`) and **`9M+ nps`** on 4 cores on Apple Silicon with ARM NEON, **zero-copy `push_null` NNUE accumulator aliasing**, **early `skip_quiets` LMP gating**, **branchless sparse NNZ AVX2** (**+9.1% NPS** on native x86-64 AVX2), WASM SIMD128 inference, and lockless XOR-verified atomic TT with **Linux 2 MB Transparent Huge Pages** |
| **Evaluation** | **16-Bucket 1024-Wide Pairwise NNUE Gen 14** (`AEGISNN4`, `(16x768 -> 1024)x2 -> 8`, `24.0 MB`, trained via Bullet CUDA across **`240` superbatches = `24.0B` position-passes** on **`1B` unique Bullet S2 positions** with `0.30` calibrated output scale, Finny tables with network-generation invalidation, backward-compatible `AEGISNN5`&ndash;`AEGISNN1` loader) + **Search Optimism** &amp; automatic Texel-tuned tapered HCE fallback |
| **Search &amp; Endgames** | **Search Optimism** (material-scaled root-score bias), full UCI **Ponder** (`ponder`/`ponderhit`/`bestmove ... ponder ...`, opt-in default `false`), cache-line-aligned Lazy SMP (`SKIP_SIZE`/`SKIP_PHASE` diversification + MultiPV-safe weighted thread voting), lockless XOR-verified 64-bit atomic 6-way TT, TT-first deferred movegen, dedicated check-evasion generator, 7th-rank pawn push &amp; negative-LMR extensions, exact ply-100 checkmate-over-rule-50 &amp; built-in KPK promotion/KBNvK mop-up endgame conversion, passed-pawn-span OCB &amp; late 50-move endgame dampening, complexity-aware LMR, Singular Extensions / Multi-Cut, ProbCut, 6-ply continuation history, 7-table gravity correction history (including `TT_UPPER` fail-lows), and continuous NodeTM + smoothed falling-eval time management |
| **Books &amp; Tablebases** | **Zero-RAM on-disk Polyglot `.bin`** (`books/Cerebellum3Merge.bin`, `170 MB`, `11,123,374` entries via `make cerebellum`; falls back to bundled `books/aegis-book.bin` with `21,315` positions and `1,653`-pos built-in repertoire, `BookDepth=40`) + **full 3..7-piece Syzygy WDL/DTZ** memory-mapped probing with **TB Swindle** &amp; **TB Fighting Draw** modes, `go ... searchmoves`, and exact retrograde KPK bitbase |
| **Zero Dependencies** | Pure C++17 engine, C++17 NNUE/Texel trainers (`aegis-tuner`, `aegis-nnue-trainer`, `aegis-datagen`), vanilla JS/WASM Web Studio (`docs/`), and Python testing scripts &mdash; compiles with zero warnings under `-Wall -Wextra -Wpedantic` (`103/103` automated tests passing, ASan/UBSan clean) |

---

## Quick Start

### Build with Make
```bash
make              # Build native optimized binary (./aegis-chess)
make pgo          # Profile-Guided Optimization build
make cerebellum   # Download & install Cerebellum3Merge.bin opening book
make test         # Run 103 unit, perft, tactical, and search tests
make bench        # Run 40-position depth-12 benchmark
make wasm         # Build WebAssembly + NNUE bundle for docs/
```

### Build with CMake
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Training &amp; Tuning Tools
```bash
make tuner         # Build Texel HCE evaluation tuner (./aegis-tuner)
make nnue-trainer  # Build C++17 NNUE trainer & datagen (./aegis-nnue-trainer)
make tune          # Run internal SPSA search tuning
```

> [!NOTE]
> AegisChess works out of the box with **En Croissant**, **CuteChess**, **BanksiaGUI**, **Arena**, and Lichess bot bridges. Interactive debugging commands `d` (ASCII board, FEN, static eval), `go perft <depth>`, and `bench` are also supported directly on `stdin`.

---

## Engine Architecture

### Board Representation &amp; Move Generation
- **64-bit Bitboards + Mailbox:** Fast bitboard operations paired with a redundant mailbox array for `O(1)` piece-on-square queries.
- **Plain Magic Bitboards:** `O(1)` sliding piece attack generation initialized deterministically at startup via Carry-Rippler subset enumeration, plus precomputed `BETWEEN_BB` ray tables.
- **Legality &amp; Evasions:** Dedicated check-evasion generator (`generate_evasions`), pin-aware fast legality checking, empty-bitboard slider attack guards, and zero-hash `Board::unmake_move`.
- **Incremental Zobrist Hashing:** SplitMix64 keys for full position (`hash`), pawn structure (`pawn_hash`), per-color non-pawn material (`non_pawn_hash[2]`), and minor/major pieces (`minor_hash`, `major_hash`).
- **FIDE Draw Detection:** Threefold repetition, 50-move clock, and insufficient material (including same-colored vs opposite-colored bishop checks).

### Search
- **Iterative Deepening &amp; Time Management:** Smooth Aspiration Windows (`±16 cp` initial, `delta += delta/2 + 5`, fail-low beta narrowing, fail-high depth reduction) paired with **Continuous NodeTM** (`best_nodes / total_nodes`), **7-step best-move stability**, **eval-drop time scaling**, forced-move fast exit, and configurable `Move Overhead`.
- **Lazy SMP &amp; Transposition Table:** Persistent worker thread pool with score+depth thread voting over a **6-way, 10-byte, 64-byte cache-line-packed** lockless `std::atomic` TT (`+50%` capacity per MB) with 8-bit generation aging, cached raw static eval, hardware prefetching, TT-first deferred move generation (`Board::is_pseudo_legal`), and non-atomic per-worker node counting.
- **Extensions, Reductions &amp; Pruning:**
  - **Singular Extensions:** Depth `>= 6`, Double Singular Extensions (`+2` ply), Singular Multi-Cut, and Negative Singular Extensions (`-1` ply, `-2` at cut-nodes).
  - **ProbCut:** `depth >= 5` non-PV nodes with SEE-filtered shallow capture verification and `cap_history` ordering.
  - **Quiescence Search:** TT probing, TT-score stand-pat refinement, 1/2-ply continuation correction history, in-check evasions, per-capture delta pruning, and SEE filtering.
  - **LMR-Depth &amp; Leaf Pruning:** Extended futility (`lmr_d <= 6`), history leaf pruning (`lmr_d <= 3`), `lmr_d`-scaled quiet SEE (`depth <= 8`), Capture Futility Pruning (`lmr_d <= 4`), Reverse Futility Pruning (`depth <= 7`), Razoring, Late Move Pruning (`depth <= 6` with `skip_quiets`), and Capture History Pruning.
  - **Null-Move &amp; IIR:** Adaptive Null-Move Pruning with mate-threat detection and verification search (`depth >= 12`), Internal Iterative Reductions (cut-node `depth >= 3` and prior-depth `tt_depth + 4 < depth`), Hindsight Extensions/Reductions, and 50-Move Rule Eval Dampening.
  - **1024-Scaled Fractional LMR:** Starting at `depth >= 2`, including Check-Evasion LMR (`in_chk && depth >= 3 && legal_moves >= 3`), modulated by TT-PV, TT-Capture, Capture/Bad-Capture LMR (`+1` ply), Cut-Node LMR, Cutoff-Count LMR, Pawn/Piece Threats, Deeper/Shallow Re-Search, and 1/2/4/6-ply Continuation History (with LMR re-search `conthist` feedback).
- **5-Stage MovePicker &amp; History:** TT move &rarr; Winning/Equal Captures (SEE + MVV-LVA + Capture History) &rarr; Promotions &rarr; Killers &rarr; Countermove &rarr; Single-pass cached Quiet History (From-To + Piece-To + Pawn-Structure + Threat-Indexed + 1/2/4/6-Ply Continuation History Gravity with capture-cutoff malus) &rarr; Losing Captures, plus 7-table gravity-updated Correction History.

### Evaluation
- **SIMD King-Bucketed NNUE (Default when `networks/aegis-v14.nnue` is present):**
  - Horizontally-mirrored **16-bucket 1024-wide `(16x768 -> 1024)x2 -> 8` Pairwise (`u0 * u1`)** quantized `int16`/`int32` (`QA=255, QB=64`) dual-perspective architecture (`AEGISNN4`, `24.0 MB`, trained via Bullet CUDA across `240` superbatches = `24.0B` position-passes on `1B` unique Leela Bullet S2 positions with `0.30` calibrated output scale) with 8 material-phase output buckets and backward-compatible loading of `AEGISNN5`, `AEGISNN4`, `AEGISNN3`, `AEGISNN2`, and `AEGISNN1`.
  - **Single-Pass Fused Inference:** Pre-transposed cache-line L1 weights, register-resident ARM64 NEON / x86 AVX2 SIMD kernels, lossless dead-neuron compaction &amp; L2-resident bucket layouts, per-worker Finny tables, and `O(1)` lazy dirty-flag accumulator stack.
  - **Training Pipeline:** Built-in multi-threaded factorized C++17 trainer (`tools/nnue_trainer.cpp`), C++17 self-play datagen (`aegis-datagen`), compact `AEGISDS1` shards, and Stockfish teacher relabeling (`tools/relabel_sf.py`).
- **Handcrafted Evaluation (Automatic Fallback):** Tapered middlegame/endgame evaluation across 24 game-phase units with PeSTO material/PST anchors, Texel-tuned structural weights, thread-local Pawn Hash Table, concave safe-mobility tables, quadratic king-zone safety, unblocked passed pawns, rook batteries, and endgame mop-up / opposite-colored bishop scaling.

### Opening Books &amp; Endgame Tablebases
- **Opening Books:** Full standard **Polyglot `.bin`** support (`include/polyglot_keys.hpp`) with **zero-RAM `O(log N)` on-disk binary search** for large books (`> 4 MB`). Auto-loads **`books/Cerebellum3Merge.bin`** (`170 MB`, `11,123,374` entries via `make cerebellum` or GitHub Releases), falling back to bundled `books/aegis-book.bin` (`446 KB`, `21,315` unique positions / `28,512` moves) and a `1,653`-position built-in GM/anti-gambit repertoire, with quality-filtered temperature sampling (`max_w / 4` cutoff, `w^1.5` weighting) and `BookDepth=40`.
- **Tablebases:** Zero-dependency C++17 **full 3..7-piece Syzygy `.rtbw` / `.rtbz`** reader with cross-platform memory-mapped I/O (`mmap`+`MADV_RANDOM` / Win32 `MapViewOfFile`), lock-free per-table lazy loading, `enc_type` 0 &amp; 2 indexing, 8-bit &amp; 16-bit wide DTZ maps, **TB Swindle Mode** &amp; **TB Fighting Draw Mode**, `SyzygyProbeLimit`, UCI `tbhits`, and WDL-optimal root filtering for Multi-PV &amp; infinite analysis &mdash; plus a built-in retrograde-analyzed exact **KPK bitbase** (`196,608` states) and **KBPK / 4-piece theoretical draws**.

---

## UCI Options

| Option | Type | Default | Range | Description |
| :--- | :---: | :---: | :---: | :--- |
| `Hash` | `spin` | `32` | `1 - 65536` | Transposition table size in MB |
| `Clear Hash` | `button` | &mdash; | &mdash; | Clear the transposition table |
| `Threads` | `spin` | `1` | `1 - 64` | Number of Lazy SMP search threads |
| `MultiPV` | `spin` | `1` | `1 - 256` | Number of ranked principal variation lines to compute and report |
| `UseNNUE` | `check` | `true` | `true / false` | Enable `(16x768 -> 1024)x2 -> 8` Pairwise NNUE evaluation (auto-falls back to HCE if `EvalFile` is missing) |
| `EvalFile` | `string` | `networks/aegis-v14.nnue` | file path | Path to an `AEGISNN5` / `AEGISNN4` / `AEGISNN3` (or legacy `AEGISNN2`/`AEGISNN1`) quantized NNUE network |
| `OwnBook` | `check` | `true` | `true / false` | Use opening book (external `BookFile` if loaded, else built-in book) |
| `BookBestMove` | `check` | `false` | `true / false` | Always play the highest-weight book move |
| `BookDepth` | `spin` | `40` | `1 - 100` | Maximum fullmove depth to probe the opening book |
| `BookFile` | `string` | `books/Cerebellum3Merge.bin` | file path | Path to an external Polyglot `.bin` (auto-uses zero-RAM on-disk search for `>4 MB` books), `AEGISBK1`, or plain-text UCI book |
| `SyzygyPath` | `string` | `<empty>` | directory | Directory (or `:`/`;`-separated list) containing 3..7-piece Syzygy `.rtbw`/`.rtbz` tablebases (KPK bitbase is always active) |
| `SyzygyProbeDepth` | `spin` | `1` | `1 - 64` | Minimum remaining search depth to probe endgame tablebases |
| `SyzygyProbeLimit` | `spin` | `7` | `0 - 7` | Maximum piece count to probe Syzygy tablebases in search (`0` disables in-search TB probing) |
| `FiftyMoveRule` | `check` | `true` | `true / false` | Enforce the 50-move rule in search, eval dampening, and Syzygy TB (`false` outputs pure theoretical eval) |
| `MoveOverhead` | `spin` | `25` | `0 - 5000` | Time management safety buffer in milliseconds (also accepts `Move Overhead`) |
| `Ponder` | `check` | `false` | `true / false` | Enable pondering on the opponent's time (`go ponder`, `ponderhit`, `bestmove ... ponder ...`) |

---

## Verification, Testing &amp; Training

### Perft Suite
Move generation is verified against standard Chess Programming Wiki perft counts on every CI run (Ubuntu, macOS &amp; Windows) alongside `103/103` automated unit, tactical, and search tests:

| Position | Depth | Nodes | Status |
| :--- | :---: | ---: | :---: |
| Starting Position | 5 | `4,865,609` | Verified |
| Kiwipete | 4 | `4,085,603` | Verified |
| Position 3 (Endgame / EP) | 5 | `674,624` | Verified |
| Position 4 (Promotions / Castling) | 4 | `422,333` | Verified |
| Position 5 (Discovered Checks) | 4 | `2,103,487` | Verified |

### Match Testing, SPRT &amp; SPSA
```bash
python3 scripts/match.py /path/to/baseline ./aegis-chess --games 200 --movetime 50 --concurrency 6 --opt-a OwnBook=false --opt-b OwnBook=false
./scripts/sprt.sh /path/to/baseline ./aegis-chess --stc --gainer --concurrency 6
make tune
python3 scripts/spsa.py --internal --iters 200 --games 16 --tc 4+0.04 --concurrency 6
./scripts/gauntlet.sh ./aegis-chess 2500 50 8+0.08 6
```

### NNUE Training &amp; Stockfish Teacher Distillation
```bash
make nnue-trainer
./aegis-nnue-trainer --selfplay-net networks/aegis-v6.nnue --games 20000 --nodes 5000 --threads 6 --epochs 0 --save-epd data/selfplay.epd --seed 1
python3 tools/relabel_sf.py --in data/selfplay.epd --out data/sf19_labeled.epd --nodes 1000 --workers 6
./aegis-nnue-trainer --load data/sf19_labeled.epd --epochs 30 --threads 6 --lr 0.001 --wdl 0.10 --out networks/aegis-v7.nnue
```

### Texel HCE Tuning
```bash
make tuner
./aegis-tuner --games 1200 --depth 6 --epochs 1000
./aegis-tuner --load quiet-labeled.epd --epochs 1000
```

---

## Web Playground &amp; Analysis Studio (`v5.5.1`)

The `docs/` directory hosts a zero-dependency GitHub Pages chess studio at **[rajathgadagkar.github.io/aegis-chess](https://rajathgadagkar.github.io/aegis-chess/)**, powered directly by the real C++17 **AegisChess `v5.5.1` + `aegis-v14.nnue`** engine compiled to WebAssembly (`make wasm`, `-O3 -msimd128` with native WASM SIMD128 NNUE kernels, with automatic JS fallback):

| Feature | Details |
| :--- | :--- |
| **WASM + NNUE Engine** | Runs `docs/aegis-wasm.wasm` + `docs/aegis-v14.nnue` (`24.0 MB`) inside a dedicated Web Worker with 32 MB TT, real-time Multi-PV streaming, warm-worker analysis cancellation, 46-line opening book, and exact KPK/KBPK tablebases |
| **Time Controls** | UltraBullet (`0.5+0`), Bullet (`1+0`, `1+1`, `2+1`), Blitz (`3+0`, `3+2`, `5+0`, `5+3`), Rapid (`10+0`, `10+5`, `15+10`), Classical (`30+0`, `30+20`), persistent Custom Time Controls (`Minutes` + `Increment`), tenths-of-a-second precision under 10s, and Pause / Resume (`Space`) |
| **Full-Game Review &amp; Analysis** | One-click **Review Game** analyzes every ply in the background with WASM + NNUE v14, populating White / Black Accuracy %, move badges (`★`, `?!`, `?`, `??`), color-coded error markers on the clickable SVG eval graph, **Multi-PV (`1` / `2` / `3` Lines)** with clickable ranked SAN variations and layered board arrows, continuous depth-64 Infinite Analysis with persistent TT, Auto-Replay, live `50-Move Rule` toggle, `.pgn` import/export, and Keyboard Shortcuts (`?`) |
| **Gameplay Ergonomics** | Chess.com-style click-or-drag Premoves, Resign, interactive 3-fold / 50-move Claim Draw banner, 4 persistent Board Themes, ECO Opening Detector, and right-click tactical arrows |

---

## Development Progression

Every major search and evaluation milestone is tracked against its immediate predecessor via fixed-position benchmarks and head-to-head matches:

### `v5.0.0` &ndash; `v5.5.1` &amp; `v4.0.0` &ndash; `v4.19.0` (Zero-Copy Null-Move NNUE &amp; Early LMP, Bullet CUDA 16-Bucket 1024-Wide Pairwise NNUE Gen 14, Correctness &amp; Timed Search Hardening, Search Optimism, UCI Ponder, AVX2 Sparse NNZ L1, 7-Piece Syzygy, Polyglot/Cerebellum)

| Version | Key Additions | Bench | Measured Gain |
| :--- | :--- | :---: | :---: |
| **`v5.5.1`** | **Zero-Copy Null-Move NNUE, Early `skip_quiets` LMP &amp; PGO**: Ply-indexed `AccumulatorStack::push_null` aliasing parent accumulators (eliminating 4 KB `memcpy` on null moves), early `skip_quiets` gate before `STAGE_KILLERS`/`STAGE_GEN_QUIETS` once `legal_moves >= lmp_limit`, and Clang PGO (`+7.2%` NPS, `103/103` tests) | `3,270,062` (40p d12, `+7.2%` PGO nps, `-0.43%` nodes) | **+18.3 Elo** (`400g` `OwnBook=false`, `95.6%` LOS: `+24.4 ± 32.7` @ `40ms` + `+12.2 ± 26.6` @ `100ms`) |
| `v5.5.0` | **16-Bucket 1024-Wide Pairwise NNUE Gen 14 (`networks/aegis-v14.nnue`, `AEGISNN4`, `24.0 MB`, `24.0B` Leela Bullet S2 position-passes)**: `(16x768 -> 1024)x2 -> 8` net trained natively in Rust/CUDA via `bullet_lib` (`240` superbatches, cosine LR `0.001 -> 0.00001`, `wdl=0.25`, `0.30` calibrated output scale), synced Web Studio (`docs/aegis-v14.nnue`) &amp; official `notebooks/` (`103/103` tests) | `3,284,197` (40p d12, `2.37M nps`, `-7.0%` nodes) | **+33.1 ± 22.2 Elo** (`400g` `OwnBook=false`, `99.8%` LOS: `+47.2` @ `40ms` + `+19.1` @ `100ms`) |
| `v5.4.0` | **Search/TT Hardening &amp; Timed-Play Fixes**: Binary-relative NNUE/book resolution + missing-NNUE stderr warning, conditional en-passant Zobrist hashing, ply-aware threefold repetition (`is_repetition(ply)`), `Clear Hash` UCI button + `64 GB` Hash cap, interrupted-iteration root best-move preservation, Linux 2 MB Transparent Huge Pages (`MADV_HUGEPAGE`) for TT, and cleaned official-only `notebooks/` (`103/103` tests) | `3,532,979` (40p d12, `2.54M nps`) | **+7.0 ± 22.9 Elo** (`400g` timed, `72.5%` LOS) + Linux THP TLB speedup |
| `v5.3.0` | **16-Bucket Wide Pairwise NNUE Gen 13 (`networks/aegis-v13.nnue`, `AEGISNN5`, `12.14 MB`, `2.0B` Leela Bullet S2 positions)**: `(16x768 -> 512)x2 -> 32 -> 8` WSD+SWA net trained across 20 superbatches on Leela S2 (`wdl=0.25`) with `0.45` calibrated output scale + `--eval-scale` GPU export support (`103/103` tests) | `3,212,227` (40p d12, `2.51M nps`) | **+79.5 ± 39.3 Elo** (`200g` `40ms`, `61.3%`, `100.0%` LOS) |
| `v5.2.0` | **Search Optimism, `TT_UPPER` Correction History Fix &amp; Smoothed Falling-Eval TM**: Per-side `Worker::optimism[2]` driven by smoothed root `avg_score` blended into `scale_eval` by remaining material, `TT_UPPER` fail-low correction-history updates even when `best_move` is a capture, and smoothed `max(score_drop, avg_drop)` time management (`102/102` tests) | `3,234,251` (40p d12, `2.86M nps`) | **+21.7 ± 23.1 Elo** (`400g` `50ms`, `96.8%` LOS) &middot; **+19.7 Elo** (`600g`, `98.1%` LOS) |
| `v5.1.1` | **UCI Ponder &amp; Branchless AVX2 Sparse NNZ L1 Inference**: Full race-free UCI `ponder` / `ponderhit` / `bestmove ... ponder ...` (default `Ponder=false`, opt-in by GUI/client) and branchless 4-byte NNZ chunk scanning (`l1_weights_4`) for x86-64 AVX2 NNUE L1 inference (`102/102` tests) | `3,168,770` (40p d12, bit-exact) | **+9.1% NPS** native x86-64 AVX2 (`AMD EPYC`) &middot; **+4.8% NPS** Rosetta 2 AVX2 &middot; UCI Ponder support |
| `v5.1.0` | **Search, Move Ordering &amp; Dual-Pass SPSA Retune for 512-L1 NNUE**: Capture-history-adjusted SEE in `STAGE_GOOD_CAPS`, `quiescence()` `tt_pv` preservation, post-legality TT prefetch, eval-diff prior-move quiet history, TT fail-high quiet history bonus, capture-history-adjusted main-loop FP, `!improving` capture LMR, and two local fixed-node SPSA retuning passes (2,400g @ 20k nodes + 1,920g @ 30k nodes) across all 21 search parameters (`98/98` tests) | `3,168,770` (40p d12, `-24.4%` nodes) | **+20.3 ± 33.4 Elo** vs `v5.0.0` (`120g` `100ms`, `88.4%` LOS) &middot; **60.0%** vs SF19 `3190` &middot; **20.0%** (`-241 Elo`) vs **full SF19** |
| `v5.0.0` | **Wide 512-L1 Pairwise NNUE Gen 12 (`networks/aegis-v12.nnue`, `AEGISNN5`, `6.37 MB`, `264.2M` positions) + Endgame Conversion Fixes**: `(8x768 -> 512)x2 -> 16 -> 8` WSD+SWA net trained on full Lichess `depth>=16` + SF19 + self-play shards; fixed built-in KPK 7th-rank promotion, ply-100 checkmate-over-rule-50 priority, cursed-win TB tiebreaker underflow, instant root TB mate UCI output, and KBNvK corner mop-up (`91/91` tests) | `4,190,277` (40p d12, `-15.9%` nodes) | **+38.4 ± 31.2 Elo** (`200g` `150ms`, `99.2%` LOS) &middot; **+20.9 ± 27.5 Elo** (`300g` `50ms`, `93.2%` LOS) |
| `v4.19.0` | **Concurrency, Endgame &amp; Stability Hardening + Web Studio Polish**: Lockless XOR-tag TT torn-read fix, `SCORE_TB_WIN` TT ply normalization &amp; same-key move backfill, Finny table generation invalidation on `EvalFile` reload, MultiPV Lazy SMP helper-voting guard, safe UCI integer parsing, passed-pawn-span OCB &amp; late 50-move endgame dampening, and zero-jump Web Studio UI (`87/87` tests, ASan/UBSan clean) | `4,983,011` (40p d12, `11.9M+ nps` 4T) | **+5.2 ± 28.3 Elo** (`200g` endgame) &middot; **~3300&ndash;3350 Elo** (`840g` SF19 calibration) |
| `v4.18.0` | **Lockless Split-Key TT, Cross-Platform SIMD, Lazy SMP Scaling &amp; Search Strength**: 64-byte split-key atomic TT, deferred NNUE pushes, WASM SIMD128 + unrolled AVX2 kernels, cache-line-aligned `Worker` &amp; `SKIP_SIZE`/`SKIP_PHASE` Lazy SMP, NMP static-eval guard, 7th-rank pawn extension, `abs_corr`/negative-LMR/PV bad-capture LMR, and fail-low prior-move history bonus (`83/83` tests) | `4,983,011` (40p d12, `3.77M nps` 1T / `12.98M nps` 4T) | **+27.9 ± 20.1 Elo** (`400g` `OwnBook=false`: `+86 =260 -54`, `54.0%`, `99.68%` LOS) &middot; **~3350 Elo** vs SF19 |
| `v4.17.0` | **Quiet History Pointer Hoisting &amp; Search Pruning Refinements**: Loop-invariant `QuietHistCtx` hoisting in `STAGE_GEN_QUIETS` and `quiescence()`, NMP `!improving` bonus (`d>=4`), history-adjusted Futility Pruning (`move_hist / 64`), and LMR on losing/low-history checks (`83/83` tests) | `3,961,169` (40p d12, `3.43M nps`, `-9.6%` nodes) | **+7.8 ± 18.6 Elo** (`400g` `4+0.04` `OwnBook=false`: `+100 =209 -91`, `51.1%`, `79.6%` LOS) |
| `v4.16.0` | **Check-Evasion LMR, LMR Re-Search ContHist Feedback &amp; Continuous NodeTM**: Check-evasion LMR (`in_chk && d>=3`), 1/2/4-ply `conthist` bonus/malus on LMR re-searches, continuous NodeTM + 7-step best-move stability + eval-drop time scaling, refined Web Studio UI &amp; bugfixes (`83/83` tests) | `4,382,324` (40p d12, `3.38M nps`, `-2.1%` nodes) | **+13.9 ± 17.3 Elo** (`400g` `4+0.04` `OwnBook=false`: `+99 =218 -83`, `52.0%`, `94.2%` LOS) |
| `v4.15.0` | **Search Bugfixes, Memory-Safety Hardening, Prior-Depth IIR &amp; Deeper Singular Extensions**: 7 search/board bugfixes, UCI `seldepth`, worker `negamax` stack-overflow &amp; ProbCut OOB fixes (ASan+UBSan clean), Prior-Depth IIR (`tt_depth + 4 < depth`), deeper Singular Extensions (`d>=6`), fail-low `-1` negative extension (`83/83` tests) | `4,477,407` (40p d12, `3.40M nps`) | **~+35 Elo** combined (`+23.2 Elo` `300g` bugfixes + `+12.2 ± 22.5 Elo` `400g` IIR/SE) |
| `v4.14.0` | **Cerebellum Opening Book Integration &amp; Zero-RAM On-Disk Polyglot Engine**: `O(log N)` on-disk `seekg` binary search (`> 4 MB`, `0 MB` RAM, `<1 ms` load), auto-load priority for **`books/Cerebellum3Merge.bin`** (`170 MB`, `11.1M` entries), `BookDepth=40`, `make cerebellum` (`80/80` tests) | `4,064,511` (40p d12, `3.22M nps`) | `11.1M`-entry Cerebellum book @ `0 MB` RAM |
| `v4.13.0` | **Standard Polyglot `.bin` Opening Book Engine**: Full Polyglot Zobrist hashing (`include/polyglot_keys.hpp`), auto-detect Polyglot/`AEGISBK1`/text loader, bundled `books/aegis-book.bin` (`21,315` positions), `1,653`-pos built-in fallback, temperature sampling, `BookDepth` (`80/80` tests) | `4,064,511` (40p d12, `3.08M nps`) | Bit-exact `v4.12.0` search parity + `21,315`-pos Polyglot engine book |
| `v4.12.0` | **Endgame, TB Swindle/Fighting Modes &amp; Bullet Time Management**: Opposite-colored bishop (`7/10`) &amp; insufficient-mating-material dampening, TB TT pollution guards &amp; caching, 6th/7th-rank pawn-push LMR, zero-increment bullet pacing (`78/78` tests) | `4,064,511` (40p d12, `3.22M nps`, `-3.4%` nodes) | **+43.7 ± 46.5 Elo** (`200g` `3+0.05`, `96.9%` LOS) &middot; **+46.6 ± 68.2 Elo** (`60g` `5+0`) |
| `v4.11.1` | **Single-Pass Fused `AEGISNN5` Inference**: Pre-transposed cache-line L1 weights (`l1_weights_t`), register-resident ARM64 NEON L1+L2 SCReLU + fused skip, AVX2 fused skip (`76/76` tests) | `4,207,348` (40p d12, `3.23M nps`, `+7.9%` NPS) | Bit-exact non-functional speedup (`+7.9%` median NPS) |
| `v4.11.0` | **2-Layer Pairwise NNUE Gen 11 (`networks/aegis-v11.nnue`, `AEGISNN5`, `3.0 MB`) + Fighting Endgame TB Modes + `aegis-datagen`**: 2-layer `(8x768 -> 256)x2 -> 16 -> 8` SWA NNUE on `137.8M` positions (`val_mse=0.005500`), TB Swindle &amp; Fighting Draw modes, `go ... searchmoves` (`76/76` tests) | `4,207,348` (40p d12, `3.01M nps`, `-6.5%` nodes) | **+19.1 ± 22.4 Elo** (`400g` `OwnBook=false`: `+120 =182 -98`, `95.3%` LOS) |
| `v4.10.0` | **Gravity Correction History, NMP/Fail-Soft &amp; Speed Optimizations**: Gravity updates across all 7 corrhist tables, NMP TT-upper guard + fail-soft delta, inline `std::array` board history, `BETWEEN_BB` pins, `captures_only` movegen, 2x-unrolled AVX2 | `4,499,183` (40p d12, `3.47M nps`) | **+13.3 ± 18.4 Elo** (`600g` `OwnBook=false`: `+142 =339 -119`, `92.4%` LOS) |
| `v4.9.0` | **SPSA-Tuned Search &amp; Pruning Upgrades**: 100-iteration SPSA across 21 search constants (`1,200` games), Capture Futility Pruning, Cut-Node IIR, Cut-Node `-2` Negative SE, `qsearch`/`ProbCut` state fixes | `4,189,753` (40p d12, `-20.8%` nodes) | **+27.9 ± 22.6 Elo** (`400g` `OwnBook=false`: `+104 =224 -72`, `99.2%` LOS) |
| `v4.8.0` | **Search, Lazy SMP &amp; Time Management**: Persistent Lazy SMP thread pool, diversified helper depths, ply/PV-gated check extensions, quiescence 1/2-ply continuation corrhist, ply-dependent `mtg` | `5,292,313` (40p d12, `3.39M nps`) | **+13.9 ± 31.7 Elo** (`200g` `OwnBook=false`: `+47 =114 -39`, `80.6%` LOS) |
| `v4.7.1` | **Correctness, Concurrency &amp; CI Hardening**: Lockless `std::atomic` 10-byte TT, non-blocking dedicated-thread UCI with mutex-synced stdout, winning-only mate early-exit, ASan/UBSan/TSan CI (`73/73` tests) | `5,508,886` (40p d12, `3.49M nps`) | Bit-for-bit identical bench, zero ASan/UBSan/TSan findings |
| `v4.7.0` | **Full 3..7-Piece Syzygy WDL/DTZ Tablebases**: Memory-mapped I/O (`mmap` / `MapViewOfFile`), lock-free lazy init, `enc_type` 0 &amp; 2, 8/16-bit DTZ, `SyzygyProbeLimit`, `tbhits`, Multi-PV WDL filtering (`71/71` tests) | `5,508,886` (40p d12, `3.48M nps`) | **0.0 ± 28.2 Elo** regression check (`200g`: `+34 =132 -34`) |
| `v4.6.0` | **NNUE Gen 10 (`networks/aegis-v10.nnue`, `3.0 MB`)**: 8-Bucket `(8x768 -> 256)x2 -> 8` Pairwise (`AEGISNN4`) on `95.80M` quiet positions (`15.80M` SF19 + `80M` Lichess CC0, val MSE `0.006003`) | `5,508,886` (40p d12, `3.76M nps`) | **+61.4 ± 25.1 Elo** (`400g`: `+143 =184 -73`, `100.0%` LOS) &middot; **~3195 Elo** vs SF19 `3190` |
| `v4.5.0` | **Material-Phase Eval Scaling &amp; Linear History**: Material-phase scaling, linear history bonus &amp; separate malus, `AEGISNN5` architecture support, MSVC 1MB stack fix (`65/65` tests) | `5,381,582` (40p d12, `3.79M nps`) | **+27.0 ± 22.1 Elo** (`400g`: `+100 =231 -69`, `99.2%` LOS) &middot; **~3160 Elo** vs SF19 `3100` |
| `v4.4.1` | **One-Click Full-Game Review** in Web Studio: background WASM + NNUE ply-by-ply sweep, accuracy %, `★` / `??` badges, SVG graph markers, `< Err` / `Err >` navigation | `4,936,333` (40p d12, `4.09M nps`) | 61/61 unit tests, synced Studio &amp; Release |
| `v4.4.0` | **Multi-PV (`1–256`), AVX2 Pairwise SIMD &amp; 7-Target Multi-OS Releases**: Multi-PV WASM &amp; Analysis Studio UI | `4,936,333` (40p d12, `4.09M nps`) | 61/61 unit tests, zero overhead at `MultiPV=1` |
| `v4.3.0` | **NNUE Gen 9 (`networks/aegis-v9.nnue`, `3.0 MB`)**: 8-Bucket `(8x768 -> 256)x2 -> 8` Pairwise (`AEGISNN4`) trained on GPU across `15.80M` SF19 + `25M` Lichess CC0 positions | `4,936,333` (40p d12, `4.09M nps`) | **~+225 Elo** over `v4.2.0` &middot; **~3111 Elo** vs SF19 `3000` (`65.5%`) |
| `v4.2.0` | **Fused NEON Finny Refresh &amp; NMP Mate-Threat Detection**: Deferred threat bitboards, `opp_worsening` RFP/LMR, decisive-cutoff history bonus | `4,353,766` (40p d12, `4.33M nps`) | **+22.0 ± 28.7 Elo** (`300g`, `93.5%` LOS) &middot; **~2864 Elo** vs SF19 `2850` |
| `v4.1.0` | **NNUE Gen 8 (`networks/aegis-v8.nnue`, `6.0 MB`)**: 8-Bucket `(8x768 -> 512)x2 -> 8` SCReLU distilled from `15.80M` SF19-relabeled quiet positions | `4,110,660` (40p d12, `4.08M nps`, `-9.7%` nodes) | **+43.1 ± 30.9 Elo** (`300g`, `99.7%` LOS) |
| `v4.0.1` | ARM64 NEON `vmlal_high_s16` (`SMLAL2`), LMR threat-destination penalty, RFP fail-medium, ProbCut `cap_history` ordering | `4,550,220` (40p d12, `4.30M nps`) | **+8.1 ± 28.4 Elo** (`300g`, `71.3%` LOS) |
| `v4.0.0` | **NNUE Gen 7 (`networks/aegis-v7.nnue`, `6.0 MB`)**: Full 8-Bucket `(8x768 -> 512)x2 -> 8` SCReLU (`5.16M` SF19 positions) &amp; GNU GPLv3 license | `4,775,367` (40p d12, `4.18M nps`) | **+68.6 ± 37.9 Elo** (`200g`, `100.0%` LOS) |

<details>
<summary><strong>Earlier Milestones (<code>v1.0.0</code> &ndash; <code>v3.9.0</code>)</strong></summary>

| Version | Key Additions | Bench | Measured Gain |
| :--- | :--- | :---: | :---: |
| `v3.9.0` | Quiescence TT-score refinement, Smooth Aspiration (`±16`), Extended RFP (`d<=7`) &amp; LMP (`d<=6`), Bad-Capture LMR, Capture-Cutoff Malus, Zero-Hash `unmake_move`, Cached NNUE `king_state` | `4,673,621` (40p d12, `4.31M nps` PGO) | **+37.2 ± 27.3 Elo** (`300g`, `99.6%` LOS) |
| `v3.8.0` | LMR-Depth Pruning (extended futility, history leaf, quiet SEE), LMR `d>=2`, `skip_quiets` LMP, Quiescence CorrHist &amp; Fail-Soft, Cached Quiet History MovePicker | `5,411,448` (40p d12, `4.51M nps` PGO) | **+92.4 ± 27.6 Elo** (`300g`, `100.0%` LOS) |
| `v3.7.0` | Lossless NNUE Dead-Neuron Compaction (`512 -> 96` active lanes, `6.3 MB -> 576 KB` L2-resident FT weights, `kb_shift=1`), Heap-Allocated NNUE Loading | `5,872,409` (40p d12, `4.01M nps` PGO) | **+34.9 Elo** (`60g`, `+38.0%` NPS) |
| `v3.6.0` | 6-Way 10-Byte Cache-Line-Packed TT, Dedicated Check-Evasion Generator, `in_chk` Propagation, Pawn-Structure History, Lazy SMP Thread Voting, `make pgo` | `5,872,409` (40p d12, `2.91M nps` PGO) | **+46.6 Elo** (`60g`) |
| `v3.5.0` | Minor/Major Correction History, Full-Piece Lazy Threat Bitboards, Hindsight Ext/Red, Cutoff-Count LMR, 8-Bucket `(8x768 -> 512)x2 -> 8` NNUE | `5,522,378` (40p d12, `2.50M nps`) | **+52.5 Elo** (`80g`) |
| `v3.4.1` | 4x-Unrolled `int32` NEON SCReLU (`+7.8%` NPS), SPSA Sign-Flip &amp; Cross-Shard `game_id` Fixes, Web Studio Custom TC Fix | `6,086,841` (40p d12, `2.41M nps`) | **+26.1 Elo** (`40g`) |
| `v3.4.0` | Scaled 512-Neuron NNUE Gen 6 (`aegis-v6.nnue`): `(4x768 -> 512)x2 -> 8` SCReLU, `3.12M` SF19 positions, 4x-Unrolled NEON SIMD | `5,830,650` (40p d12, `2.40M nps`) | **+38.4 ± 38.7 Elo** fixed-node / **+8.7 Elo** wall-clock |
| `v3.3.0` | NNUE Gen 5 (`aegis-v5.nnue`, Stockfish 19 Teacher Distillation): `1.56M` SF19-relabeled positions (`tools/relabel_sf.py`), Web Studio `v3.3.0` | `5,682,107` (40p d12, `2.97M nps`) | **+85.0 ± 39.6 Elo** (`200g`, `100.0%` LOS) |
| `v3.2.0` | Aegis Strength Lab: `fastchess` SPRT, 40-pos d12 `bench`, 22-param SPSA Tuner, `MoveOverhead`, Native+LTO Builds, Leak-Free Val Split | `5,910,870` (40p d12, `2.84M nps`) | **+17.4 ± 29.2 Elo** (`200g`, `87.9%` LOS) |
| `v3.1.0` | King-Bucketed NNUE v4 (`AEGISNN3`): `(4x768 -> 256)x2 -> 8` SCReLU, Per-Worker Finny Tables, Factorized Trainer (`aegis-v4.nnue`) | `21,217` NNUE (`3.03M nps`) | **+70.4 Elo** (`40g`, `60.0%`) |
| `v3.0.0` | NNUE v3 (`AEGISNN2`): `(768 -> 256)x2 -> 8` SCReLU, 8 Output Buckets, 2x-Unrolled NEON SIMD (`aegis-v3.nnue`) | `21,785` NNUE (`2.18M nps`) | **+61.4 Elo** (`40g`, `58.8%`) |
| `v2.9.0` | TT-Cached Static Eval, Pin-Aware Fast Legality, Quiescence TT Prefetch, Pawn-Threat Quiet Ordering &amp; LMR | `16,676` NNUE (d20 `1,257 ms`) | **+52.5 Elo** (`40g`, `57.5%`) |
| `v2.8.0` | 5-Stage MovePicker, In-Check Quiescence Evasions + Delta Pruning, 1024-Scaled LMR, 6-Ply ContHist, 2-Ply ContCorr, `FiftyMoveRule`, Web Studio Premoves | `16,676` NNUE (`2.38M nps`) | **+46.6 Elo** (`30g`, `56.7%`) |
| `v2.7.0` | Lazy Dirty-Flag NNUE Accumulator Stack, TT-First Deferred Move Generation, Non-Atomic Node Counting, 5-Piece Syzygy WDL/DTZ | `15,230` NNUE (`-8.5%` nodes) | **+94.9 Elo** (`30g`, `63.3%`) |
| `v2.6.0` | 50-Move Rule Eval Dampening, Null-Move Verification (`d>=12`), Capture History Pruning, LMR Shallow Re-Search, Eval-Scaled History | `16,642` NNUE (`1.85M nps`) | **+11.6 Elo** (`30g`, `51.7%`) |
| `v2.5.0` | TT-PV Bit, TT-Capture &amp; Capture LMR, LMR Deeper Re-Search, Double Singular Extensions, 4-Ply ContHist, ContCorr, Adaptive NMP | `15,383` NNUE (`-5.4%` nodes) | **+94.9 Elo** (`30g`, `63.3%`) |
| `v2.4.0` | 889-Position Engine Book + `pgn_to_book.py`, Best-Move Node-Fraction Time Mgmt, KBPK/4-Piece TB Draws, Web Studio `v2.4.0` | `16,265` NNUE (`3.25M nps`) | 44/44 unit tests, smarter timed play |
| `v2.3.0` | External `BookFile` (`AEGISBK1`), Exact Retrograde KPK Bitbase (`196,608` states), `AEGISDS1` Binary Shard Trainer &amp; Gen-2 NNUE | `16,265` NNUE (`2.71M nps`) | **+23.2 Elo** NNUE (`30g`) |
| `v2.2.0` | 1/2-Ply Continuation History, Cut-Node LMR, Smooth History LMR, NNUE Default | `24,987` HCE (`3.12M nps`) | **+94.9 Elo** NNUE (`30g`) |
| `v2.1.0` | ARM NEON / x86 AVX2 SIMD NNUE, ProbCut, Non-Pawn Correction History, 2.06M-Pos NNUE | `27,736` NNUE (`3.96M nps`) | **+58.5 Elo** HCE / **+269.4 Elo** NNUE |
| `v2.0.0` | Built-In GM Opening Book (`341` pos), Singular Multi-Cut, Negative Singular Extensions, History Leaf Pruning, 1.02M-Pos NNUE, Web Studio `v2.0` | `24,724` (5p d6, `4.12M nps`) | **+11.6 Elo** HCE / **+107.5 Elo** NNUE |
| `v1.9.0` | Pawn Correction History + 680k-Pos NNUE | `24,724` (5p d6, `3.53M nps`) | **+46.6 Elo** HCE / **+88.7 Elo** NNUE |
| `v1.8.0` | NNUE Foundation (`(768 -> 128)x2 -> 1` SCReLU, `AEGISNN1`, `aegis-nnue-trainer`, `networks/aegis-v1.nnue`) | `26,105` NNUE (`3.73M nps`) | Opt-in (`UseNNUE`) |
| `v1.7.0` | 4-Way Cache-Line-Aligned TT, Hardware Prefetch, Dynamic Time Management | `23,672` (5p d6, `3.95M nps`) | **+46.6 Elo** (`30g`) |
| `v1.6.0` | Texel Evaluation Tuner (`tools/texel_tuner.cpp`, Adam), Concave Mobility Tables, Unblocked Passed Pawns, Pawn Threats, Rook Battery, King Open-File Penalty | `23,672` (5p d6, `3.95M nps`) | **+34.9 Elo** (`30g`) |
| `v1.5.0` | Incremental `pawn_hash` + Thread-Local Pawn Hash Table, Connected/Phalanx Pawns, Endgame Mop-Up, Opposite-Colored Bishop Scaling | `27,878` (5p d6, `3.98M nps`) | **+46.6 Elo** (`30g`) |
| `v1.4.0` | Singular Extensions, L1-cache Piece-To History, Capture History, History-adjusted LMR | `25,749` (5p d6, `7 ms`) | **+34.9 Elo** (`30g`) |
| `v1.3.0` | Razoring, LMP, Main-Search SEE Pruning, IIR, Quiescence TT + Delta Pruning, King-Zone Safety, Outposts, 7th-Rank Rooks, Safe Mobility | `27,391` (5p d6, `7 ms`) | **+82.6 Elo** (`30g`) |
| `v1.2.0` | Lockless XOR-verified TT + Lazy SMP multi-threading (`Threads`) | `52,945` (5p d6, `11 ms`) | **~20M nps** @ 4T (`+2 ply` / 500ms) |
| `v1.1.0` | Magic Bitboards, SEE, Aspiration Windows, RFP, Futility, Log-LMR, Countermoves, History Gravity, Passed/Isolated Pawns, Mobility, King Shield | `40,924` (5p d6, `12 ms`) | **+127.0 Elo** (`20g`) |
| `v1.0.0` | Bitboards, Zobrist TT, PVS, Quiescence, NMP, basic LMR, PeSTO eval | `270,734` (5p d6, `65 ms`) | Baseline |

</details>

---

## Roadmap

- [x] `v1.0.0`&ndash;`v3.9.0`: Magic Bitboards, Lazy SMP, Syzygy WDL/DTZ, KPK Bitbase, Texel Tuner, SIMD NNUE Foundation &amp; King-Bucketed SCReLU, Singular Extensions, ProbCut, 6-Ply ContHist, 5-Stage MovePicker, 6-Way 10-Byte TT, Lossless Dead-Neuron Compaction, PGO
- [x] `v4.0.0`&ndash;`v4.19.0`: Gen 7&ndash;11 NNUE (`AEGISNN5` 2-Layer Pairwise, `networks/aegis-v11.nnue`, `3.0 MB`, `137.8M` positions), Material-Phase Scaling, Multi-PV, Web Studio Full-Game Review &amp; Zero-Jump UI Polish, **full 3..7-piece Syzygy WDL/DTZ** + **TB Swindle &amp; Fighting Draw Modes**, lockless XOR-verified 64-bit atomic TT + non-blocking UCI, cache-line-aligned Lazy SMP (`SKIP_SIZE`/`SKIP_PHASE`), WASM SIMD128 + AVX2/NEON kernels, SPSA-tuned search, Gravity CorrHist, **Zero-RAM On-Disk Polyglot Engine + Cerebellum (`11.1M` entries)**, Prior-Depth IIR + Deeper SE, 7th-rank pawn &amp; negative-LMR extensions, passed-pawn-span OCB &amp; late 50-move endgame dampening (`~3300–3350` Elo calibrated vs Stockfish 19)
- [x] Full Polyglot Zobrist book compatibility
- [x] `v5.0.0`: Wide 2-layer Pairwise NNUE Gen 12 (`(8x768 -> 512)x2 -> 16 -> 8`, `networks/aegis-v12.nnue`, `6.37 MB`, `264.2M` positions) + verified endgame conversion fixes (`+38.4 ± 31.2 Elo` at `150ms/move`, `99.2%` LOS)
- [x] `v5.1.0`: Search, move-ordering &amp; dual-pass fixed-node SPSA retune for 512-L1 NNUE (`+20.3 ± 33.4 Elo` vs `v5.0.0` at `100ms/move`, `-24.4%` bench nodes, `20.0%` / `-241 Elo` vs full-strength Stockfish 19)
- [x] `v5.1.1`: Full UCI `Ponder` (`ponder`/`ponderhit`/`bestmove ... ponder ...`, default `false`) &amp; branchless AVX2 Sparse NNZ L1 inference (`+9.1%` native x86-64 AVX2 NPS, `102/102` tests)
- [x] `v5.2.0`: Search Optimism, `TT_UPPER` correction history fix &amp; smoothed falling-eval TM (`+21.7 ± 23.1 Elo` over `v5.1.1` in `400g`, `+19.7 Elo` / `98.1%` LOS across `600g`, `102/102` tests)
- [x] `v5.3.0`: 16-Bucket Wide Pairwise NNUE Gen 13 (`(16x768 -> 512)x2 -> 32 -> 8`, `networks/aegis-v13.nnue`, `12.14 MB`, `2.0B` Leela Bullet S2 positions, `0.45` calibrated output scale, `+79.5 ± 39.3 Elo` / `100.0%` LOS over `v5.2.0`)
- [x] `v5.4.0`: Correctness, UCI &amp; timed-play hardening (binary-relative NNUE/book paths, conditional EP hashing, ply-aware threefold repetition, `Clear Hash`, `64 GB` Hash cap, interrupted-iteration root move preservation `+7.0 ± 22.9 Elo` over `400g`, Linux THP TT)
- [x] `v5.5.0`: Bullet CUDA 16-Bucket 1024-Wide Pairwise NNUE Gen 14 (`(16x768 -> 1024)x2 -> 8`, `networks/aegis-v14.nnue`, `24.0 MB`, `240` superbatches = `24.0B` Leela Bullet S2 position-passes, `0.30` calibrated output scale, `+33.1 ± 22.2 Elo` / `99.8%` LOS over `v5.4.0` across `400g`)
- [x] `v5.5.1`: Zero-copy `push_null` NNUE accumulator aliasing, early `skip_quiets` LMP gate &amp; Clang PGO (`+18.3 Elo` / `95.6%` LOS over `v5.5.0` across `400g`, `+7.2%` PGO NPS, `103/103` tests)
- [ ] Next Elo jump: `aegis-v15.nnue` (1024+ FT with multi-layer `AEGISNN5`/`AEGISNN6` PSQT dual-head scaling + SPSA retune) toward `3600+` Elo

---

## Acknowledgments &amp; Credits

- **Stockfish (GPLv3), Lichess Open Database (CC0), Bullet (`jw1912/bullet`) &amp; Leela Chess Zero / `linrock/bullet-training-data`:** AegisChess is an independent, from-scratch C++17 engine containing no Stockfish or Leela source code. Its NNUE weights are trained on external datasets: **Stockfish 19** teacher evaluations (`tools/relabel_sf.py`), the **Lichess CC0 Stockfish Evaluation Database**, and **`linrock/bullet-training-data` (subset S2)** (`aegis-v13.nnue` &amp; `aegis-v14.nnue`, combining Stockfish CP evaluations with Leela Chess Zero game WDL outcomes, trained with `bullet_lib`). Stockfish 19 is also used for Elo gauntlet calibration.
- **Chess Programming Wiki (CPW):** Invaluable reference for bitboard techniques, search heuristics, and standard perft verification positions.
- **Ronald de Man &amp; Ronald Friederich:** Syzygy endgame tablebase format (`.rtbw` / `.rtbz`) and PeSTO piece-square evaluation anchors used in the HCE fallback.
- **`fastchess`:** Fast multi-threaded SPRT match testing harness supported by `scripts/sprt.sh`.

---

## License

GNU General Public License v3.0 (GPLv3) &mdash; see [LICENSE](LICENSE) for full details.
