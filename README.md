# AegisChess

**AegisChess** is a high-performance, zero-dependency UCI chess engine written from scratch in modern C++17, paired with a browser-based **Play & Analysis Studio** hosted on GitHub Pages. Designed around clean, readable systems engineering and strict empirical validation, every search heuristic, evaluation term, and neural network iteration in AegisChess is tested head-to-head against its predecessor before merging — growing by over **+800 Elo** single-threaded since its `v1.0.0` baseline.

Under the hood, AegisChess combines **Plain Magic Bitboards** (perft-verified across all Chess Programming Wiki suites), a **Lazy SMP** multi-threaded Principal Variation Search with **TT-first deferred move generation** over a **64-byte cache-line-aligned 4-way Transposition Table** (with cached static eval and pin-aware legality), modern selectivity (**Singular Extensions/Multi-Cut**, **ProbCut**, **Pawn / Non-Pawn / Continuation Correction History**, **Pawn-Threat Ordering & LMR**, **History Leaf Pruning**, **LMP/RFP/SEE/IIR/LMR**), **Best-Move Node-Fraction Time Management**, an **889-position engine-grade Opening Book** (plus external `BookFile` and PGN-to-book compiler), **3/4/5-piece Syzygy WDL/DTZ disk probing** alongside a built-in **exact retrograde-analyzed KPK Bitbase + KBPK/4-piece draws**, and **dual evaluation backends**: a Texel-tuned tapered Handcrafted Evaluation (HCE) alongside a lazy-updated, Finny-table-cached, 2x-unrolled SIMD-accelerated (**ARM NEON / x86 AVX2**) horizontally-mirrored king-bucketed `(4x768 -> 256)x2 -> 8` SCReLU **NNUE** (`AEGISNN3`) with 8 material-phase output buckets and its own built-in multi-threaded factorized C++17 self-play trainer. Everything compiles cleanly with zero external libraries and zero warnings under `-Wall -Wextra -Wpedantic`.

## Development Progression

Every major search and evaluation milestone is tracked against its immediate predecessor via fixed-position benchmarks and head-to-head self-play matches:

| Version | Key Additions | Bench (5 pos, d6) | Measured Gain |
| :--- | :--- | :---: | :---: |
| `v1.0.0` | Bitboards, Zobrist TT, PVS, Quiescence, NMP, basic LMR, PeSTO eval | `270,734` nodes (`65 ms`) | Baseline |
| `v1.1.0` | Magic Bitboards, SEE, Aspiration Windows, RFP, Futility, Log-LMR, Countermoves, History Gravity, Passed/Isolated Pawns, Mobility, King Shield | `40,924` nodes (`12 ms`) | **+127.0 Elo** (`+10 =7 -3`) |
| `v1.2.0` | Lockless XOR-verified TT + **Lazy SMP** multi-threading (`Threads` UCI option) | `52,945` nodes (`11 ms` @ 1T) | **~20M nps** @ 4T (`+2 ply` / 500ms) |
| `v1.3.0` | Razoring, LMP, Main-Search SEE Pruning, IIR, Quiescence TT + Delta Pruning, King-Zone Safety, Knight Outposts, 7th-Rank Rooks, Safe Mobility | `27,391` nodes (`7 ms` @ 1T) | **+82.6 Elo** (`+14 =9 -7`) |
| `v1.4.0` | Singular Extensions, L1-cache Piece-To History, Capture History, History-adjusted LMR | `25,749` nodes (`7 ms` @ 1T) | **+34.9 Elo** (`+11 =11 -8`) |
| `v1.5.0` | Incremental `pawn_hash` + **Thread-Local Pawn Hash Table**, Connected/Phalanx Pawns, Endgame Mop-Up, Opposite-Colored Bishop Scaling | `27,878` nodes (`7 ms`, `3.98M nps`) | **+46.6 Elo** (`+9 =16 -5`) |
| `v1.6.0` | **Texel Evaluation Tuner** (`tools/texel_tuner.cpp`, Adam), **Concave Mobility Tables**, Unblocked Passed Pawns, Pawn Threats, Rook Battery, King Open-File Penalty | `23,672` nodes (`6 ms`, `3.95M nps`) | **+34.9 Elo** (`+14 =5 -11`) |
| `v1.7.0` | **4-Way Cache-Line-Aligned TT** (`alignas(64)` buckets, 8-bit generation aging, quality replacement), **Hardware Prefetch**, **Dynamic Time Management** | `23,672` nodes (`6 ms`, `3.95M nps`) | **+46.6 Elo** (`+12 =10 -8`) |
| `v1.8.0` | **NNUE Evaluation Foundation** (`(768 -> 128)x2 -> 1` SCReLU, incremental per-worker accumulator stack, `AEGISNN1` format, `UseNNUE` / `EvalFile` UCI options, C++17 `aegis-nnue-trainer`, starter `networks/aegis-v1.nnue`) | `23,672` HCE / `26,105` NNUE (`3.73M nps`) | Opt-in (`UseNNUE`, 0-overhead HCE default) |
| `v1.9.0` | **Pawn Correction History** (`64 KB` per-worker damped EMA eval correction) + **Scaled-Up NNUE** (`680,599` quiet positions, 45 epochs) | `24,724` nodes (`7 ms`, `3.53M nps`) | **+46.6 Elo** HCE (`+9 =16 -5`), **+88.7 Elo** NNUE (`+12 =1 -7`) |
| `v2.0.0` | **Built-In GM Opening Book** (`341` positions, `OwnBook` / `BookBestMove`), **Singular Multi-Cut**, **Negative Singular Extensions**, **History Leaf Pruning**, **1.02M-Pos NNUE** (`15,000` d5 games, 50 epochs), **Web Studio v2.0** | `24,724` nodes (`6 ms`, `4.12M nps`) | **+11.6 Elo** HCE (`+8 =15 -7`, book off), **+107.5 Elo** NNUE (`+12 =2 -6`) |
| `v2.1.0` | **ARM NEON / x86 AVX2 SIMD NNUE** (`+59%` deeper-search NPS), **ProbCut**, **Non-Pawn Correction History**, **2.06M-Pos NNUE** (`30,000` d5 games, 60 epochs) | `24,993` HCE (`3.57M nps`) / `27,736` NNUE (`3.96M nps`) | **+58.5 Elo** HCE (`+11 =13 -6`), **+269.4 Elo** NNUE (`+14 =5 -1`), **+17.4 Elo** NNUE vs HCE (`+8 =5 -7`) |
| `v2.2.0` | **1-Ply & 2-Ply Continuation History** (`conthist`), **Cut-Node LMR**, **Smooth History LMR**, **NNUE Default** (`UseNNUE=true` with graceful HCE fallback) | `24,987` HCE (`3.12M nps`) | **+94.9 Elo** NNUE (`+13 =12 -5`) |
| `v2.3.0` | **External Opening Books** (`BookFile`, `AEGISBK1` 16-byte binary + text UCI), **Exact Retrograde KPK Bitbase** (`196,608` states, `SyzygyPath`/`SyzygyProbeDepth`), **Multi-Gen 10M+ Binary Shard NNUE Trainer** (`AEGISDS1`) & **Gen-2 NNUE** (`829k` NNUE self-play fine-tune) | `16,265` NNUE (`2.71M nps`) | **+23.2 Elo** NNUE (`+11 =10 -9`) |
| `v2.4.0` | **Engine-Grade Opening Book** (`92` deep lines, `889` positions + `scripts/pgn_to_book.py`), **Best-Move Node-Fraction Time Management** & forced-move fast exit, **KBPK Wrong-Bishop & 4-Piece Minor TB Draws**, **Web Studio v2.4.0** (Adaptive Smart Time, Killers/History/Aspiration/RFP, JS KPK Bitbase, 46-line engine book) | `16,265` NNUE (`3.25M nps`) | 44/44 unit tests, zero-regression search + smarter timed play |
| `v2.5.0` | **TT-PV Bit**, **TT-Capture LMR**, **Capture LMR**, **LMR Deeper Re-Search**, **Double Singular Extensions**, **4-Ply Continuation History**, **Continuation Correction History** (`cont_corr`), and **Stronger Adaptive NMP** (`R = 3 + d/3 + min((ev-beta)/200, 3)`) | `15,383` NNUE (`-5.4%` nodes) | **+94.9 Elo** (`+11 =16 -3`, `63.3%`) |
| `v2.6.0` | **50-Move Rule Eval Dampening**, **Null-Move Verification Search** (`depth >= 12`), **Capture History Pruning**, **LMR Shallow Re-Search**, **Eval-Based History Bonus Scaling**, **Aspiration Fail-High Depth Reduction**, and **Web Studio v2.6.0** | `16,642` NNUE (`1.85M nps`) | **+11.6 Elo** (`+7 =17 -6`, `51.7%`) |
| `v2.7.0` | **Lazy Dirty-Flag NNUE Accumulator Stack**, **TT-First Deferred Move Generation** (`Board::is_pseudo_legal`), **Non-Atomic Per-Worker Node Counting**, **5-Piece Syzygy WDL/DTZ Disk Probing & Root DTZ**, and **Web Studio v2.7.0** (Infinite Analysis, Resign, 3-Fold/50-Move Claim Draw) | `15,230` NNUE (`-8.5%` nodes) | **+94.9 Elo** (`+11 =16 -3`, `63.3%`) |
| `v2.8.0` | **5-Stage MovePicker** (`generate_quiets`, deferred quiet gen after killers/countermove), **In-Check Quiescence Evasions + Per-Capture Delta Pruning**, **1024-Scaled Fractional LMR**, **6-Ply Continuation History**, **2-Ply Continuation Correction History**, **Improving Fallback Across Checks**, `FiftyMoveRule` UCI option & **Web Studio v2.8.0** (Premoves + 50-Move Rule toggle) | `16,676` NNUE (`2.38M nps`) | **+46.6 Elo** (`+8 =18 -4`, `56.7%`) |
| `v2.9.0` | **TT-Cached Raw Static Eval**, **Pin-Aware Fast Legality** (pinned-piece bitboard + fast non-pinned legality check), **Quiescence TT Prefetch**, **Pawn-Threat Quiet Move Ordering & LMR**, and **Web Studio Instant Analysis Switching & Premove Fixes** | `16,676` NNUE (d20 in `1,257 ms`) | **+52.5 Elo** (`+13 =20 -7`, `57.5%`) |
| `v3.0.0` | **NNUE v3 (`AEGISNN2`)**: **`(768 -> 256)x2 -> 8` SCReLU** with **8 Material-Phase Output Buckets**, **2x-Unrolled ARM NEON SIMD** (`~2.05M nps` zero-overhead width doubling), **Backward-Compatible `AEGISNN1` Loader**, and **Residual-Expanded Trainer** (`994k` depth-6 `v2.9.0` self-play positions, `networks/aegis-v3.nnue`, `393 KB`) | `21,785` NNUE (`2.18M nps`) | **+61.4 Elo** (`+18 =11 -11`, `58.8%`) |
| `v3.1.0` | **King-Bucketed NNUE v4 (`AEGISNN3`)**: **Horizontally-Mirrored `(4x768 -> 256)x2 -> 8` SCReLU**, **Per-Worker Finny Tables** (`2x8` cached bucket/mirror accumulators, `3.03M nps` bench, d20 in `1,373 ms`), **Factorized Shared+Residual Trainer** (`1.48M` depth-6 `v3.0.0` self-play positions, `networks/aegis-v4.nnue`, `1.5 MB`), and **Web Studio `v3.1.0`** | `21,217` NNUE (`3.03M nps`) | **+70.4 Elo** (`+16 =16 -8`, `60.0%`) |
| `v3.2.0` | **Aegis Strength Lab & Automated SPSA Search Tuning**: **`fastchess` SPRT Harness** (`scripts/sprt.sh` with `OwnBook=false`, `8moves_v3.pgn`, STC/LTC & gainer/simplify presets), **40-Position Depth-12 `bench`**, **22-Parameter SPSA Search Tuner** (`include/search_params.hpp`, `make tune`, `scripts/spsa.py`, 60 iters / 720 games), **`MoveOverhead` UCI Option** (`25 ms` default + 1024-node time checks), **Native CPU + LTO Build Flags**, **Stockfish Gauntlet Script** (`scripts/gauntlet.sh`), and **Leak-Free Game-Level NNUE Validation Split + `--nodes` Datagen** | `5,910,870` (40 pos, d12, `2.84M nps`) | **+17.4 ± 29.2 Elo** (`fastchess` 200g `4+0.04`: `+48 =114 -38`, `87.9%` LOS) |
| `v3.3.0` | **NNUE Gen 5 (`networks/aegis-v5.nnue`, Stockfish 19 Teacher Distillation)**: **1.56M Stockfish-19-Relabeled Quiet Positions** (`tools/relabel_sf.py`, `300–500` SF19 nodes/pos), **Warm-Start Teacher Fine-Tuning** from `aegis-v4.nnue` (25 epochs, `wdl=0.05`, leak-free game-level val MSE `0.009270 -> 0.006501`), **Fixed-Node SPRT Mode** (`--nodes`), and **Web Studio `v3.3.0`** (13 Categorized + Custom Time Controls, Live Accuracy %, Auto-Replay, `.pgn` Export, Shortcuts Modal) | `5,682,107` (40 pos, d12, `2.97M nps`, `-3.9%` nodes) | **+85.0 ± 39.6 Elo** (`fastchess` 200g `20k` nodes: `+97 =54 -49`, `62.0%`, `100.0%` LOS; **~2965 CCRL Blitz Elo** vs SF19) |
| `v3.4.0` | **Scaled 512-Neuron NNUE Gen 6 (`networks/aegis-v6.nnue`)**: **`(4x768 -> 512)x2 -> 8` SCReLU** (`3.0 MB`), **4x-Unrolled ARM NEON SIMD** (`2.40M nps`), **Zero-Padded Backward-Compatible `AEGISNN3`/`AEGISNN2` Loader** & **Symmetry-Breaking Neuron Expansion**, trained across **3.12M Stockfish-19-Relabeled Positions** (`30` epochs, leak-free val MSE `0.006759 -> 0.006109`) & **Web Studio `v3.4.0`** | `5,830,650` (40 pos, d12, `2.40M nps`) | **+38.4 ± 38.7 Elo** fixed-node (`200g` `20k`: `+82 =58 -60`, `97.5%` LOS) / **+8.7 ± 42.3 Elo** wall-clock (`120g` `6+0.06`: `+28 =67 -25`) |
| `v3.4.1` | **4x-Unrolled `int32` ARM NEON SCReLU** (`vrshrq_n_u16(..., 3)` + `vmlal_s16`, `+7.8%` steady-state NPS, `0 cp` eval diff), **SPSA Sign-Flip Fix** (`scripts/spsa.py`), **Cross-Shard `game_id` Fix** (`tools/nnue_trainer.cpp`), & **Web Studio `v3.4.1`** (instant Custom Time Control apply, Enter/live edit, `0`/decimal support, cache-busted assets) | `6,086,841` (40 pos, d12, `2.41M nps`) | **+26.1 Elo** wall-clock (`40g` `50ms/move`: `+13 =17 -10`, `53.8%`) |
| `v3.5.0` | **Minor/Major Correction History** (`minor_hash`, `major_hash`, corr-scaled RFP), **Full-Piece Lazy Threat Bitboards** (`compute_threats`, threat-indexed quiet history & lesser-piece ordering/LMR), **Hindsight Extensions/Reductions & Cutoff-Count LMR**, **8-Bucket NNUE Architecture (`(8x768 -> 512)x2 -> 8`)** with bit-exact 4-bucket backward loading & **Exact `int16->int32` NEON SCReLU** (`[-127, 127]` clamped trainer export), plus **Zero-Dependency SPSA Internal Runner** (`scripts/spsa.py --internal`) | `5,522,378` (40 pos, d12, `2.50M nps`, `-9.3%` nodes) | **+52.5 Elo** wall-clock (`80g` `50ms/move`: `+28 =36 -16`, `57.5%`) |
| `v3.6.0` | **6-Way 10-Byte Cache-Line-Packed TT** (`+50%` hash capacity per MB), **Dedicated Check-Evasion Move Generator** (`generate_evasions` + precomputed `BETWEEN_BB`), **`in_chk` Tree Propagation**, **Pawn-Structure Quiet History** (`pawn_history[256]`), **Lazy SMP Score+Depth Thread Voting**, and **Profile-Guided Optimization** (`make pgo`) | `5,872,409` (40 pos, d12, `2.91M nps` PGO / `2.84M nps` std, `+12.1%` NPS) | **+46.6 Elo** wall-clock (`60g` `50ms/move`: `+20 =28 -12`, `56.7%`) |
| `v3.7.0` | **Lossless NNUE Dead-Neuron Compaction** (`512 -> 96` active L1 lanes, **5.33x** SIMD & `memcpy` reduction), **L2-Resident 4-Bucket Layout** (`kb_shift=1`, shrinks active FT weights `6.3 MB -> 576 KB`, zero Finny churn within 4-bucket groups, 100% bit-exact eval), and **Heap-Allocated NNUE Loading/Trainer Fixes** | `5,872,409` (40 pos, d12, `4.01M nps` PGO, `+38.0%` NPS, exact node parity) | **+34.9 Elo** wall-clock (`60g` `50ms/move`: `+15 =36 -9`, `55.0%`) |
| `v3.8.0` | **LMR-Depth Pruning** (extended futility `lmr_d <= 6`, history leaf pruning `lmr_d <= 3`, `lmr_d`-scaled quiet SEE `depth <= 8`), **LMR from `depth >= 2` / `legal_moves >= 2`**, **`skip_quiets` LMP fast-skip**, **Quiescence Correction History & Fail-Soft Stand-Pat**, **Single-Pass Cached Quiet History MovePicker**, and **Parallel 60-Opening Match Runner** (`scripts/match.py --concurrency`) | `5,411,448` (40 pos, d12, `4.51M nps` PGO, `-7.8%` nodes, `+12.3%` NPS; 4T d16 in `93 ms` @ `15.5M nps`) | **+98.1 ± 34.7 Elo** (`200g` `50ms`: `+79 =97 -24`, `100.0%` LOS) / **+81.4 ± 45.6 Elo** (`100g` `100ms`: `+34 =55 -11`, `100.0%` LOS) |
| `v3.9.0` | **Quiescence TT-Score Stand-Pat Refinement**, **Tighter Smooth Aspiration Windows** (`±16` initial, `delta += delta/2 + 5`), **Extended RFP (`depth <= 7`) & LMP (`depth <= 6`)**, **Extra Bad-Capture LMR (`+1` ply)**, **Capture-Cutoff Quiet History Malus**, **Zero-Hash `Board::unmake_move`**, **Slider Attack Guards**, and **Cached Parent `king_state` in NNUE `push_move`** | `4,673,621` (40 pos, d12, `4.31M nps` PGO, `-13.6%` nodes, `-11.4%` time-to-depth; 4T d16 in `101 ms` @ `14.2M nps`) | **+54.3 ± 34.3 Elo** (`200g` `50ms`: `+66 =99 -35`, `99.9%` LOS) / **+37.2 ± 27.3 Elo** combined `300g` (`+88 =156 -56`, `99.6%` LOS) |

## Engine Architecture

### Board Representation & Move Generation
- 64-bit bitboard representation with redundant mailbox array for O(1) piece-on-square queries.
- O(1) **Plain Magic Bitboards** initialized deterministically at startup via Carry-Rippler subset enumeration.
- Incremental **SplitMix64 Zobrist hashing** for full position keys (`hash`), pawn-structure keys (`pawn_hash`), and per-color non-pawn material keys (`non_pawn_hash[2]`).
- Full FIDE draw detection: threefold repetition, 50-move clock, and insufficient material.

### Search
- **Iterative Deepening** with **Aspiration Windows** (`±25 cp` initial window, fail-low beta narrowing, fail-high depth reduction, exponential widening) and **Best-Move Node-Fraction Time Management** (tracks per-root-move node share, stops early on single legal moves or dominant stable best moves, and extends smoothly on score drops, PV changes, or split root effort).
- **Principal Variation Search (PVS)** with **Lazy SMP** parallel search over a **4-way set-associative, 64-byte cache-line-aligned** lockless XOR-verified atomic Transposition Table with 8-bit **generation aging**, depth/age/bound quality replacement, **hardware cache prefetching**, **TT-first deferred move generation** (validates and searches the TT move via `Board::is_pseudo_legal` before generating or scoring the move list), and **non-atomic per-worker node counting** (flushed to the shared atomic counter every 2,048 nodes).
- **Built-In & External Engine Opening Books**: Zero-dependency Zobrist-keyed modern engine repertoire (`include/book.hpp`, `src/book.cpp`, **889 unique positions** across 92 deep 16-ply lines) plus external `BookFile` support for sorted 16-byte big-endian `AEGISBK1` binary books (Polyglot 15-bit move encoding, `O(log N)` binary search, `save_binary()` export), plain-text UCI repertoire files, and a zero-dependency PGN-to-book compiler (`scripts/pgn_to_book.py`), with weighted random or deterministic best-move probing (`OwnBook` / `BookBestMove` / `BookFile`).
- **5-Piece Syzygy WDL/DTZ Tablebases & Exact KPK Bitbase**: Zero-dependency C++17 **3/4/5-piece Syzygy `.rtbw` / `.rtbz` disk reader** (`include/tb.hpp`, `src/tb.cpp`) with canonical Huffman + Re-Pair decompression, in-search WDL probing, and 50-move-aware **root DTZ move selection** (`probe_root_dtz`), paired with a built-in retrograde-analyzed exact **KPK bitbase** (all `196,608` states solved at startup in `< 5 ms`), exact **KBPK wrong-colored bishop rook-pawn draws**, and **3/4-piece theoretical draws** (`SyzygyPath` and `SyzygyProbeDepth` UCI options).
- **Selectivity, Extensions & Pruning**:
  - **Singular Extensions** (`depth >= 8`) with **Double Singular Extensions** (`+2` ply when deeply singular on non-PV nodes), **Singular Multi-Cut** (`s_beta >= beta`), and **Negative Singular Extensions** (`-1` ply when not singular above beta)
  - **ProbCut** (`depth >= 5` non-PV nodes, SEE-filtered shallow capture verification at `beta + 200 + 50 * !improving`)
  - Quiescence search with **TT probing**, **Delta Pruning**, and **SEE** capture pruning
  - **Reverse Futility Pruning (RFP)**, **Razoring**, **Futility Pruning**, **Late Move Pruning (LMP)**, **History Leaf Pruning** (`depth <= 2` quiet moves with deep negative history), **Capture History Pruning** (`depth <= 4` losing captures with poor capture history), and **Main-Search SEE Pruning** scaled by the **Improving Heuristic**, **50-Move Rule Eval Dampening**, **TT-PV Bit** tracking, **Pawn / Non-Pawn / Continuation Correction History** (per-worker damped EMA tables), and TT-refined static eval
  - **Internal Iterative Reductions (IIR)**, aggressive adaptive **Null-Move Pruning (NMP)** (`R = 3 + d/3 + min((eval-beta)/200, 3)`) with **Null-Move Verification Search** (`depth >= 12` against endgame zugzwang), and check extensions
  - Precomputed logarithmic **Late Move Reductions (LMR)** with **TT-PV**, **TT-Capture LMR**, **Capture LMR**, **Cut-Node LMR**, **LMR Deeper & Shallow Re-Search**, and smooth **1/2/4-Ply Continuation History** modulation
- **Move Ordering**: TT move -> Winning/Equal Captures (SEE + MVV-LVA + **Capture History**) -> Promotions -> Killers -> Countermove Heuristic -> **Eval-Scaled From-To + Piece-To + 1/2/4-Ply Continuation History Gravity with Malus** -> Losing Captures.

### Evaluation
- **Dual Evaluation Backends** (selectable via UCI `UseNNUE` & `EvalFile`):
  - **Lazy Finny-Table King-Bucketed SIMD NNUE v4 (Default when `networks/aegis-v4.nnue` is present)**: Horizontally-mirrored `(4x768 -> 256)x2 -> 8` SCReLU quantized `int16`/`int32` (`QA=255, QB=64`) dual-perspective neural network with **4 horizontally-mirrored king buckets** (center/uncastled, castled/flank, ranks 3-4, ranks 5-8), **8 material-phase output buckets** (`(piece_count - 2) / 4`), **per-worker Finny tables** (`2x8` cached bucket/mirror accumulators that delta-update only changed pieces on king-bucket crossings), an **O(1) lazy dirty-flag accumulator stack**, **2x-unrolled ARM NEON / x86 AVX2** vectorized updates & SCReLU inference, portable `AEGISNN3` binary format (`networks/aegis-v4.nnue`, ~1.5 MB, with automatic backward-compatible loading of legacy `AEGISNN2` and `AEGISNN1` nets), and a multi-generation factorized C++17 trainer (`tools/nnue_trainer.cpp`) supporting shared+residual feature factorization, `--selfplay-net`, `--resume`, best-validation checkpointing, and compact `AEGISDS1` binary dataset shards (`~40 bytes/pos`, scaling to 10M+ positions in ~400 MB).
  - **Handcrafted Evaluation (Automatic Fallback)**: Tapered middlegame/endgame evaluation interpolated across 24 game-phase units with **PeSTO** material/PST anchors and **Texel-calibrated** structural weights.
- **Thread-Local Pawn Hash Table** (16,384 entries per worker, zero lock contention) caching pawn PSTs, **connected/phalanx pawns**, **passed pawns**, **isolated** and **doubled** pawn penalties, and pawn attack bitboards.
- **Non-linear Concave Mobility Tables** for Knights, Bishops, Rooks, and Queens over enemy-pawn-filtered safe squares.
- Positional & endgame terms: **unblocked passed pawn** bonus, **pawn threats** on enemy minor pieces, **rook battery** (doubled rooks), **king open / semi-open file** penalties (when enemy majors are present), quadratic **king-zone attack safety**, **knight outposts**, **rooks on the 7th rank**, endgame king proximity to passed pawns, **endgame mop-up** evaluation, **opposite-colored bishop** drawishness scaling, **bishop pair**, **open / semi-open rook files**, **king pawn shield**, and side-to-move tempo.

## Building & Running

### Makefile
```bash
make
make pgo
make test
make bench
make tuner
make nnue-trainer
```

### CMake
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### UCI Options

| Option | Type | Default | Range | Description |
| :--- | :---: | :---: | :---: | :--- |
| `Hash` | `spin` | `32` | `1 - 1024` | Transposition table size in MB |
| `Threads` | `spin` | `1` | `1 - 64` | Number of Lazy SMP search threads |
| `OwnBook` | `check` | `true` | `true / false` | Use opening book (external `BookFile` if loaded, else built-in GM book) |
| `BookBestMove` | `check` | `false` | `true / false` | Always play the highest-weight book move |
| `BookFile` | `string` | `<empty>` | file path | Path to an external `AEGISBK1` binary `.bin` or plain-text UCI repertoire file |
| `SyzygyPath` | `string` | `<empty>` | directory | Directory containing endgame tablebases (built-in exact KPK bitbase is always active) |
| `SyzygyProbeDepth` | `spin` | `1` | `1 - 64` | Minimum remaining search depth to probe endgame tablebases |
| `FiftyMoveRule` | `check` | `true` | `true / false` | Enforce the 50-move rule in search, eval dampening, and Syzygy TB (`false` outputs pure theoretical eval) |
| `UseNNUE` | `check` | `true` | `true / false` | Enable `(4x768 -> 256)x2 -> 8` NNUE evaluation (auto-falls back to HCE if `EvalFile` is missing) |
| `EvalFile` | `string` | `networks/aegis-v4.nnue` | file path | Path to an `AEGISNN3` (or legacy `AEGISNN2`/`AEGISNN1`) quantized NNUE network |

AegisChess works with **En Croissant**, **CuteChess**, **BanksiaGUI**, **Arena**, and Lichess bot bridges. Interactive debugging commands `d` (ASCII board + FEN + static eval), `go perft <depth>`, and `bench` are also supported on stdin.

## Verification & SPRT Testing

Move generation is verified against standard Chess Programming Wiki perft counts on every CI run (Ubuntu & macOS):

| Position | Depth | Nodes | Status |
| :--- | :---: | ---: | :---: |
| Starting Position | 5 | `4,865,609` | Verified |
| Kiwipete | 4 | `4,085,603` | Verified |
| Position 3 (Endgame / EP) | 5 | `674,624` | Verified |
| Position 4 (Promotions / Castling) | 4 | `422,333` | Verified |
| Position 5 (Discovered Checks) | 4 | `2,103,487` | Verified |

Run SPRT matches against a baseline binary using `fastchess` (with `OwnBook=false` and a standard opening book such as `books/8moves_v3.pgn`), run automated SPSA search parameter tuning, or measure Elo against Stockfish:

```bash
# STC SPRT (8+0.08, elo0=0 elo1=5) or simplification test (elo0=-5 elo1=0)
./scripts/sprt.sh /path/to/baseline-binary ./aegis-chess --stc --gainer --concurrency 6
./scripts/sprt.sh /path/to/baseline-binary ./aegis-chess --stc --simplify --concurrency 6

# Automated SPSA search parameter tuning (22 parameters in include/search_params.hpp)
make tune
python3 scripts/spsa.py --iters 200 --games 16 --tc 4+0.04 --concurrency 6

# Calibrated gauntlet vs Stockfish (UCI_LimitStrength)
./scripts/gauntlet.sh ./aegis-chess 2500 50 8+0.08 6
```

Run the built-in multi-threaded **Texel Evaluation Tuner** or **NNUE Trainer** (supports fixed-node `--nodes` or fixed-depth self-play, binary shards, and leak-free game-level train/validation splitting):

```bash
make tuner
./aegis-tuner --games 1200 --depth 6 --epochs 1000
./aegis-tuner --load quiet-labeled.epd --epochs 1000

make nnue-trainer
./aegis-nnue-trainer --selfplay-net networks/aegis-v4.nnue --games 10000 --nodes 5000 --threads 6 --epochs 0 --append-bin data/gen5.bin --seed 1
./aegis-nnue-trainer --load-bin data/gen5.bin --resume networks/aegis-v4.nnue --epochs 20 --lr 0.0005 --wdl 0.25 --out networks/aegis-v5.nnue
```

## Web Playground & Analysis Studio (`v3.9.0`)

The `docs/` directory hosts a zero-dependency GitHub Pages chess studio featuring:
- **Expanded & Custom Time Controls with Low-Time Precision**: Categorized presets across **UltraBullet (`0.5+0`)**, **Bullet (`1+0`, `1+1`, `2+1`)**, **Blitz (`3+0`, `3+2`, `5+0`, `5+3`)**, **Rapid (`10+0`, `10+5`, `15+10`)**, and **Classical (`30+0`, `30+20`)**, plus a persistent **Custom Time Control** (`Minutes` + `Increment`), **tenths-of-a-second countdown under 10s**, low-time pulse highlight, and **Pause / Resume (`Space`)**.
- **Live Accuracy & Move-Quality Breakdown**: Real-time **White / Black Accuracy %** (centipawn-loss model) alongside counts of inaccuracies (`?!`), mistakes (`?`), and blunders (`??`), plus **Auto-Replay (`▶`/`⏸`, `Space`)** in Analysis Mode, full-header **`.pgn` file export**, and an interactive **Keyboard Shortcuts (`?`)** dialog.
- **Instant-Switch Continuous Infinite Analysis & 50-Move Rule Toggle**: In **Analysis Mode**, the engine searches continuously up to depth 64 without artificial time stops and immediately respawns busy workers on move navigation for `< 5 ms` position switching, paired with a live **Enforce 50-Move Rule** toggle to switch between tournament evaluation and pure theoretical evaluation. In **Play Mode**, the 50-move rule is always enforced and `Auto (Smart Time)` allocates time from the active Fischer clock (or converges adaptively in Unlimited games), with a **Move Now** button.
- **Chess.com-Style Premoves, Resign & Claim Draw**: Play Mode supports click-or-drag **Premoves** (red highlight, right-click or `Esc` to cancel, seamless mid-drag turn-change execution, instant execution if legal once the engine responds, auto-queen on promotion), a **Resign** button, and an interactive **Claim Draw** prompt banner on **3-fold repetition** or the **50-move rule** (`halfmove >= 100`), while automatic draws trigger only at FIDE's mandatory **5-fold repetition** or **75-move rule**.
- **Stronger Browser Engine**: Web Worker search with **46-line engine opening book**, **exact retrograde KPK bitbase + KBPK/4-piece draws** (with live `TB:WIN/DRAW/LOSS` badge), **Killer Moves**, **History Heuristic**, **Aspiration Windows**, **Reverse Futility Pruning**, and **Null-Move Pruning**.
- **Play & Analysis Modes**: Spoiler-free gameplay by default with opt-in live eval/PV/graph/hints, **live move-quality badges** (`??` blunder, `?` mistake, `?!` inaccuracy), **6 curated test position presets** (including KPK Exact Win & KBPK Wrong-Bishop Draw tablebase positions), check/game-over status banner highlights, full move timeline navigation (`|<`, `<`, `>`, `>|`, clickable SAN move list & SVG eval graph), global **keyboard shortcuts** (`←/→`, `Home/End`, `F` flip, `Z` undo, `N` new game, `H` hint), live **ECO Opening Detector** (53+ lines), **4 Board Themes** persisted in `localStorage`, **right-click tactical arrows & highlights**, and **PGN/FEN Import, Copy & Export**.

## Roadmap

- [x] Perft-verified Magic Bitboard move generator & Zobrist hashing
- [x] Alpha-Beta PVS, SEE, Aspiration Windows, RFP, Futility, Log-LMR, History Gravity
- [x] Lockless TT & Lazy SMP multi-threading (`Threads`)
- [x] Razoring, LMP, Main-Search SEE Pruning, IIR, Quiescence TT, King-Zone Safety, Outposts, Safe Mobility
- [x] Singular Extensions, Piece-To History & Capture History
- [x] Incremental Pawn Hash Table, Connected/Phalanx Pawns, Endgame Mop-Up & OCB Scaling
- [x] Play & Analysis Studio on GitHub Pages with opt-in live evaluation
- [x] Texel evaluation tuner (`tools/texel_tuner.cpp`, Adam) & concave mobility / structural eval tuning
- [x] 4-way cache-line-aligned generation-aware TT, hardware prefetch & dynamic time management
- [x] NNUE evaluation foundation (`(768 -> 128)x2 -> 1` SCReLU, incremental accumulators, C++17 trainer & `networks/aegis-v1.nnue`)
- [x] Pawn Correction History (`+46.6 Elo`) & scaled-up 680k-position NNUE (`+88.7 Elo` over v1.8.0 net)
- [x] Built-in GM Opening Book (`341` positions), Singular Multi-Cut / Negative Extensions, History Leaf Pruning, 1.02M-position NNUE (`+107.5 Elo` over v1.9.0 net), and Web Studio v2.0
- [x] ARM NEON / x86 AVX2 SIMD NNUE, ProbCut (`+58.5 Elo` HCE), Non-Pawn Correction History, and 2.06M-position NNUE (`+269.4 Elo` over v2.0.0 NNUE, `+17.4 Elo` over v2.1.0 HCE)
- [x] 1-Ply & 2-Ply Continuation History, Cut-Node LMR, Smooth History LMR, and NNUE enabled by default (`UseNNUE=true` with graceful HCE fallback)
- [x] External Opening Book support (`BookFile`, `AEGISBK1` 16-byte binary + plain-text UCI), Exact Retrograde KPK Bitbase (`196,608` states, `SyzygyPath`/`SyzygyProbeDepth`), and Multi-Gen `AEGISDS1` Binary Shard NNUE Trainer + Gen-2 NNUE (`+23.2 Elo` over v2.2.0)
- [x] Engine-Grade 889-Position Book + `scripts/pgn_to_book.py`, Best-Move Node-Fraction Time Management, KBPK/4-Piece TB Draws, and Web Studio `v2.4.0` (Adaptive Smart Time + JS KPK Bitbase)
- [x] TT-PV Bit, TT-Capture & Capture LMR, LMR Deeper Re-Search, Double Singular Extensions, 4-Ply Continuation History, Continuation Correction History & Stronger NMP (`+94.9 Elo` over v2.4.0)
- [x] 50-Move Rule Eval Dampening, Null-Move Verification Search, Capture History Pruning, LMR Shallow Re-Search, Eval-Based History Bonus Scaling, Aspiration Fail-High Reduction & Web Studio `v2.6.0` (`+11.6 Elo` over v2.5.0)
- [x] Lazy Dirty-Flag NNUE Accumulator Stack, TT-First Deferred Move Generation, Non-Atomic Node Counting, 5-Piece Syzygy WDL/DTZ Disk Probing & Root DTZ, and Web Studio `v2.7.0` (`+94.9 Elo` over v2.6.0)
- [x] 5-Stage MovePicker (`generate_quiets`), In-Check Quiescence Evasions & Delta Pruning, 1024-Scaled Fractional LMR, 6-Ply Continuation History, 2-Ply Continuation Correction History, `FiftyMoveRule` UCI option, and Web Studio `v2.8.0` Premoves (`+46.6 Elo` over v2.7.0)
- [x] TT-Cached Static Eval, Pin-Aware Fast Legality, Quiescence TT Prefetch, Pawn-Threat Quiet Ordering/LMR, and Instant Analysis Mode Switching (`+52.5 Elo` over v2.8.0)
- [x] NNUE v3 (`AEGISNN2`): `(768 -> 256)x2 -> 8` SCReLU with 8 Material-Phase Output Buckets, 2x-Unrolled NEON SIMD, and 994k Depth-6 Self-Play Residual Training (`+61.4 Elo` over v2.9.0)
- [x] King-Bucketed NNUE v4 (`AEGISNN3`): Horizontally-Mirrored `(4x768 -> 256)x2 -> 8` SCReLU with Per-Worker Finny Tables & Factorized 1.48M Depth-6 Self-Play Training (`+70.4 Elo` over v3.0.0)
- [x] Aegis Strength Lab (`fastchess` SPRT, 40-pos d12 `bench`, `MoveOverhead`, native+LTO builds), 22-parameter automated SPSA search tuning (`+17.4 ± 29.2 Elo`, 200g `4+0.04`), and leak-free game-level NNUE validation splitting + `--nodes` datagen (`v3.2.0`)
- [x] NNUE Gen 5 (`networks/aegis-v5.nnue`): Stockfish 19 Teacher Distillation across 1.56M quiet positions (`tools/relabel_sf.py`, `+85.0 ± 39.6 Elo`, 200g fixed-node `fastchess`, `100.0%` LOS) & Web Studio `v3.3.0`
- [x] Scaled 512-Neuron NNUE Gen 6 (`networks/aegis-v6.nnue`): `(4x768 -> 512)x2 -> 8` SCReLU with 4x-unrolled NEON SIMD, backward-compatible zero-padded loader, and 3.12M Stockfish-19 teacher distillation (`+38.4 Elo` fixed-node / `+8.7 Elo` wall-clock `6+0.06`, `v3.4.0`)
- [x] 4x-Unrolled `int32` ARM NEON SCReLU (`+7.8%` steady-state NPS, `+26.1 Elo` wall-clock), SPSA sign-flip & multi-shard `game_id` fixes, and Web Studio `v3.4.1` Custom Time Control fix
- [x] Minor/Major Correction History, Full-Piece Lazy Threat Bitboards & Threat-Indexed History, Hindsight Extensions/Reductions, Cutoff-Count LMR, 8-Bucket `(8x768 -> 512)x2 -> 8` NNUE + Exact `int16->int32` NEON Fast Path, and Zero-Dependency SPSA Internal Runner (`+52.5 Elo`, `v3.5.0`)
- [x] 6-Way 10-Byte Cache-Line-Packed TT (`+50%` capacity), Dedicated Check-Evasion Move Generator (`generate_evasions`), `in_chk` Tree Propagation, Pawn-Structure Quiet History, Lazy SMP Thread Voting, and `make pgo` (`+12.1%` NPS, `+46.6 Elo`, `v3.6.0`)
- [x] Lossless NNUE Dead-Neuron Compaction (`512 -> 96` active lanes, `6.3 MB -> 576 KB` L2-resident FT weights, `kb_shift=1`), Heap-Allocated NNUE Loading/Trainer (`+38.0%` PGO NPS, `+34.9 Elo`, `v3.7.0`)
- [x] LMR-Depth Pruning (extended futility, history leaf, quiet SEE), LMR `d>=2`, `skip_quiets` LMP, Quiescence Correction History & Fail-Soft, Cached Quiet History MovePicker, and Parallel 60-Opening Match Runner (`-7.8%` nodes, `4.51M nps` PGO, `+92.4 ± 27.6 Elo` over 300 games, `v3.8.0`)
- [x] Quiescence TT-Score Refinement, Smooth Aspiration Windows (`±16`), Extended RFP (`d<=7`) & LMP (`d<=6`), Bad-Capture LMR, Capture-Cutoff Quiet Malus, Zero-Hash `unmake_move`, and Cached NNUE `king_state` (`-13.6%` nodes, `-11.4%` time-to-depth, `+37.2 ± 27.3 Elo` over 300 games, `v3.9.0`)
- [ ] Train Gen 7 `(8x768 -> 512)x2 -> 8` NNUE on 10M+ Stockfish-19 positions & run 200+ iter SPSA tune calibrated to Gen 7
- [ ] 6-piece Syzygy WDL/DTZ disk probing & full Polyglot Zobrist book compatibility

## License

MIT License — see [LICENSE](LICENSE) for details.
