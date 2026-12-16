# AegisChess

**AegisChess** is a high-performance, zero-dependency UCI chess engine written from scratch in modern C++17, paired with a browser-based **Play & Analysis Studio** hosted on GitHub Pages. Built around clean systems engineering and strict empirical validation, every search heuristic, evaluation term, and neural network generation is verified head-to-head against its predecessor before merging.

## Highlights (`v4.15.0`)

- **Zero External Dependencies**: Pure C++17 engine, C++17 NNUE/Texel trainers + multi-threaded self-play datagen (`aegis-datagen`), vanilla JS Web Studio, and Python testing scripts — compiles with `0` warnings under `-Wall -Wextra -Wpedantic`.
- **Calibrated Strength**: **~3295+ Elo** (`+23.2` + `+12.2 Elo` across `v4.15.0` search/bugfix upgrades over `v4.14.0`; `v4.6.0` calibrated at **~3195 Elo** vs Stockfish 19 `UCI_Elo=3190` [SF19 max cap], followed by `+13.9`, `+27.9`, `+13.3`, `+19.1`, `+43.7`, and `~+35` Elo across `v4.8.0`–`v4.15.0`).
- **Throughput**: `3.40M+ nps` single-threaded on Apple Silicon (`4,477,407` nodes on 40-pos depth-12 `bench`) with full ARM NEON / x86 AVX2 SIMD inference and Lazy SMP scaling.
- **Dual Evaluation Backends**: SIMD-accelerated (**ARM NEON / x86 AVX2**) horizontally-mirrored king-bucketed **2-Layer Pairwise NNUE** (`AEGISNN5`, `(8x768 -> 256)x2 -> 16 -> 8`, `3.0 MB`, SWA trained on `137.8M` positions, Finny tables, backward-compatible `AEGISNN4`/`AEGISNN3`/`AEGISNN2`/`AEGISNN1` loader) with automatic fallback to a Texel-tuned tapered Handcrafted Evaluation (HCE).
- **Modern Search**: Lazy SMP with score+depth thread voting, 6-way 10-byte cache-line-packed TT, TT-first deferred move generation, dedicated check-evasion generator, Singular Extensions / Multi-Cut, ProbCut, LMR-depth pruning, 6-ply continuation history, pawn-structure & threat-indexed quiet history, and gravity-updated 7-table correction history (Pawn, Minor, Major, Non-Pawn, Continuation).
- **Complete Endgame & Opening Support**: **Zero-RAM on-disk Polyglot `.bin`** opening book engine with **Cerebellum (`books/Cerebellum3Merge.bin`, `170 MB`, `11,123,374` entries)** auto-loaded on startup (install via `make cerebellum` or download directly from GitHub Releases; falls back cleanly to bundled `books/aegis-book.bin` with `21,315` positions and `1,653`-position built-in GM/anti-gambit fallback, quality-filtered temperature sampling, and `BookDepth=40`), **full 3..7-piece Syzygy WDL/DTZ** cross-platform memory-mapped probing with **TB Swindle Mode** & **TB Fighting Draw Mode**, UCI `go ... searchmoves`, `SyzygyProbeLimit`, `tbhits`, and an exact retrograde-analyzed KPK bitbase + KBPK/4-piece draws.

## Quick Start

### Build with Make
```bash
make
make pgo
make cerebellum
make test
make bench
make wasm
```

### Build with CMake
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Additional Tools
```bash
make tuner
make nnue-trainer
make tune
```

AegisChess works out of the box with **En Croissant**, **CuteChess**, **BanksiaGUI**, **Arena**, and Lichess bot bridges. Interactive debugging commands `d` (ASCII board, FEN, static eval), `go perft <depth>`, and `bench` are also supported on stdin.

## Engine Architecture

### Board Representation & Move Generation
- 64-bit bitboard representation with redundant mailbox array for `O(1)` piece-on-square queries.
- `O(1)` **Plain Magic Bitboards** initialized deterministically at startup via Carry-Rippler subset enumeration, plus precomputed `BETWEEN_BB` ray tables.
- Dedicated **check-evasion move generator** (`generate_evasions`), **pin-aware fast legality** checking, empty-bitboard slider attack guards, and **zero-hash `Board::unmake_move`**.
- Incremental **SplitMix64 Zobrist hashing** for full position keys (`hash`), pawn-structure keys (`pawn_hash`), per-color non-pawn keys (`non_pawn_hash[2]`), and minor/major piece keys (`minor_hash`, `major_hash`).
- Full FIDE draw detection: threefold repetition, 50-move clock, and insufficient material.

### Search
- **Iterative Deepening & Time Management**: Smooth **Aspiration Windows** (`±16 cp` initial, `delta += delta/2 + 5`, fail-low beta narrowing, fail-high depth reduction) paired with **Best-Move Node-Fraction Time Management**, forced-move fast exit, and configurable `MoveOverhead`.
- **Lazy SMP & Transposition Table**: Multi-threaded Principal Variation Search with **score+depth thread voting** over a **6-way, 10-byte, 64-byte cache-line-packed** lockless atomic TT (`+50%` capacity per MB) with 8-bit generation aging, cached raw static eval, hardware cache prefetching, **TT-first deferred move generation** (`Board::is_pseudo_legal`), and non-atomic per-worker node counting.
- **Selectivity, Extensions & Pruning**:
  - **Singular Extensions** (`depth >= 8`), **Double Singular Extensions** (`+2` ply), **Singular Multi-Cut**, and **Negative Singular Extensions** (`-1` ply)
  - **ProbCut** (`depth >= 5` non-PV nodes, SEE-filtered shallow capture verification)
  - **Quiescence Search** with TT probing, **TT-score stand-pat refinement**, correction history, in-check evasions, per-capture delta pruning, and SEE filtering
  - **LMR-Depth Pruning**: extended futility (`lmr_d <= 6`), history leaf pruning (`lmr_d <= 3`), and `lmr_d`-scaled quiet SEE (`depth <= 8`)
  - **Reverse Futility Pruning (`depth <= 7`)**, **Razoring**, **Late Move Pruning (`depth <= 6` with `skip_quiets` fast-skip)**, **Capture History Pruning**, **Hindsight Extensions/Reductions**, **50-Move Rule Eval Dampening**, and **5-Table Correction History** (Pawn, Minor, Major, Non-Pawn, and 1/2-Ply Continuation)
  - **Internal Iterative Reductions (IIR)**, adaptive **Null-Move Pruning** with **Null-Move Verification Search** (`depth >= 12`), and `in_chk` tree propagation
  - **1024-Scaled Fractional LMR** starting at `depth >= 2`, modulated by TT-PV, TT-Capture, Capture/Bad-Capture LMR (`+1` ply), Cut-Node LMR, Cutoff-Count LMR, Pawn/Piece Threats, Deeper/Shallow Re-Search, and 1/2/4/6-Ply Continuation History
- **5-Stage MovePicker**: TT move -> Winning/Equal Captures (SEE + MVV-LVA + Capture History) -> Promotions -> Killers -> Countermove -> Single-pass cached **Quiet History** (From-To + Piece-To + Pawn-Structure + Threat-Indexed + 1/2/4/6-Ply Continuation History Gravity with capture-cutoff malus) -> Losing Captures.

### Evaluation
- **SIMD King-Bucketed NNUE (Default when `networks/aegis-v11.nnue` is present)**:
  - Horizontally-mirrored **2-layer `(8x768 -> 256)x2 -> 16 -> 8` Pairwise (`u0 * u1`)** quantized `int16`/`int32` (`QA=255, QB=64`) dual-perspective architecture (`AEGISNN5`, `3.0 MB`, SWA trained on `137.8M` positions) with 8 material-phase output buckets and backward-compatible loading of `AEGISNN4`, `AEGISNN3` (SCReLU), `AEGISNN2`, and `AEGISNN1` networks.
  - **Lossless Dead-Neuron Compaction** & **L2-Resident Bucket Layout** (`kb_shift=1` for 4-bucket nets like `aegis-v6.nnue`, shrinking active FT weights `6.3 MB -> 576 KB` and active SIMD lanes `512 -> 96` with `0 cp` eval difference).
  - **Per-Worker Finny Tables**, **O(1) lazy dirty-flag accumulator stack** with cached parent king states, and **4x-unrolled ARM NEON / x86 AVX2** exact `int16->int32` SCReLU inference.
  - Built-in multi-threaded factorized C++17 trainer (`tools/nnue_trainer.cpp`) supporting shared+residual king-bucket factorization, leak-free game-level validation splits, compact `AEGISDS1` binary shards, and Stockfish teacher relabeling (`tools/relabel_sf.py`).
- **Handcrafted Evaluation (Automatic Fallback)**: Tapered middlegame/endgame evaluation interpolated across 24 game-phase units with PeSTO material/PST anchors, Texel-tuned structural weights, thread-local Pawn Hash Table, concave safe-mobility tables, quadratic king-zone safety, unblocked passed pawns, rook batteries, and endgame mop-up / opposite-colored bishop scaling.

### Opening Books & Endgame Tablebases
- **Opening Books**: Full standard **Polyglot `.bin`** support (`include/polyglot_keys.hpp`) with **zero-RAM `O(log N)` on-disk binary search** for large books (`> 4 MB`). Auto-loads **`books/Cerebellum3Merge.bin`** (`170 MB`, `11,123,374` entries — install via `make cerebellum` or download from GitHub Releases), falling back to bundled `books/aegis-book.bin` (`446 KB`, `21,315` unique positions / `28,512` moves) and a `1,653`-position built-in GM/anti-gambit repertoire, with quality-filtered temperature sampling (`max_w / 4` cutoff, `w^1.5` weighting) and `BookDepth=40`.
- **Tablebases**: Zero-dependency C++17 **full 3..7-piece Syzygy `.rtbw` / `.rtbz`** reader with cross-platform memory-mapped I/O (`mmap`+`MADV_RANDOM` on POSIX, `CreateFileMapping`/`MapViewOfFile` on Windows), lock-free per-table lazy loading, `enc_type` 0 & 2 indexing, 8-bit & 16-bit wide DTZ maps, `SyzygyProbeLimit`, UCI `tbhits` reporting, and WDL-optimal root filtering for Multi-PV & infinite analysis — plus a built-in retrograde-analyzed exact **KPK bitbase** (`196,608` states) and **KBPK / 4-piece theoretical draws**.

## UCI Options

| Option | Type | Default | Range | Description |
| :--- | :---: | :---: | :---: | :--- |
| `Hash` | `spin` | `32` | `1 - 1024` | Transposition table size in MB |
| `Threads` | `spin` | `1` | `1 - 64` | Number of Lazy SMP search threads |
| `MultiPV` | `spin` | `1` | `1 - 256` | Number of ranked principal variation lines to compute and report |
| `UseNNUE` | `check` | `true` | `true / false` | Enable `(8x768 -> 256)x2 -> 8` Pairwise NNUE evaluation (auto-falls back to HCE if `EvalFile` is missing) |
| `EvalFile` | `string` | `networks/aegis-v11.nnue` | file path | Path to an `AEGISNN5` / `AEGISNN4` / `AEGISNN3` (or legacy `AEGISNN2`/`AEGISNN1`) quantized NNUE network |
| `OwnBook` | `check` | `true` | `true / false` | Use opening book (external `BookFile` if loaded, else built-in book) |
| `BookBestMove` | `check` | `false` | `true / false` | Always play the highest-weight book move |
| `BookDepth` | `spin` | `40` | `1 - 100` | Maximum fullmove depth to probe the opening book |
| `BookFile` | `string` | `books/Cerebellum3Merge.bin` | file path | Path to an external Polyglot `.bin` (auto-uses zero-RAM on-disk search for `>4 MB` books), `AEGISBK1`, or plain-text UCI book |
| `SyzygyPath` | `string` | `<empty>` | directory | Directory (or `:`/`;`-separated list) containing 3..7-piece Syzygy `.rtbw`/`.rtbz` tablebases (KPK bitbase is always active) |
| `SyzygyProbeDepth` | `spin` | `1` | `1 - 64` | Minimum remaining search depth to probe endgame tablebases |
| `SyzygyProbeLimit` | `spin` | `7` | `0 - 7` | Maximum piece count to probe Syzygy tablebases in search (`0` disables in-search TB probing) |
| `FiftyMoveRule` | `check` | `true` | `true / false` | Enforce the 50-move rule in search, eval dampening, and Syzygy TB (`false` outputs pure theoretical eval) |
| `MoveOverhead` | `spin` | `25` | `0 - 5000` | Time management safety buffer in milliseconds |

## Verification, Testing & Training

### Perft Suite
Move generation is verified against standard Chess Programming Wiki perft counts on every CI run (Ubuntu, macOS & Windows):

| Position | Depth | Nodes | Status |
| :--- | :---: | ---: | :---: |
| Starting Position | 5 | `4,865,609` | Verified |
| Kiwipete | 4 | `4,085,603` | Verified |
| Position 3 (Endgame / EP) | 5 | `674,624` | Verified |
| Position 4 (Promotions / Castling) | 4 | `422,333` | Verified |
| Position 5 (Discovered Checks) | 4 | `2,103,487` | Verified |

### Match Testing, SPRT & SPSA
```bash
python3 scripts/match.py /path/to/baseline ./aegis-chess --games 200 --movetime 50 --concurrency 6 --opt-a OwnBook=false --opt-b OwnBook=false
./scripts/sprt.sh /path/to/baseline ./aegis-chess --stc --gainer --concurrency 6
make tune
python3 scripts/spsa.py --internal --iters 200 --games 16 --tc 4+0.04 --concurrency 6
./scripts/gauntlet.sh ./aegis-chess 2500 50 8+0.08 6
```

### NNUE Training & Stockfish Teacher Distillation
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

## Development Progression

Every major search and evaluation milestone is tracked against its immediate predecessor via fixed-position benchmarks and head-to-head matches:

| Version | Key Additions | Bench | Measured Gain |
| :--- | :--- | :---: | :---: |
| `v1.0.0` | Bitboards, Zobrist TT, PVS, Quiescence, NMP, basic LMR, PeSTO eval | `270,734` (5p d6, `65 ms`) | Baseline |
| `v1.1.0` | Magic Bitboards, SEE, Aspiration Windows, RFP, Futility, Log-LMR, Countermoves, History Gravity, Passed/Isolated Pawns, Mobility, King Shield | `40,924` (5p d6, `12 ms`) | **+127.0 Elo** (`+10 =7 -3`) |
| `v1.2.0` | Lockless XOR-verified TT + **Lazy SMP** multi-threading (`Threads`) | `52,945` (5p d6, `11 ms`) | **~20M nps** @ 4T (`+2 ply` / 500ms) |
| `v1.3.0` | Razoring, LMP, Main-Search SEE Pruning, IIR, Quiescence TT + Delta Pruning, King-Zone Safety, Outposts, 7th-Rank Rooks, Safe Mobility | `27,391` (5p d6, `7 ms`) | **+82.6 Elo** (`+14 =9 -7`) |
| `v1.4.0` | Singular Extensions, L1-cache Piece-To History, Capture History, History-adjusted LMR | `25,749` (5p d6, `7 ms`) | **+34.9 Elo** (`+11 =11 -8`) |
| `v1.5.0` | Incremental `pawn_hash` + **Thread-Local Pawn Hash Table**, Connected/Phalanx Pawns, Endgame Mop-Up, Opposite-Colored Bishop Scaling | `27,878` (5p d6, `3.98M nps`) | **+46.6 Elo** (`+9 =16 -5`) |
| `v1.6.0` | **Texel Evaluation Tuner** (`tools/texel_tuner.cpp`, Adam), **Concave Mobility Tables**, Unblocked Passed Pawns, Pawn Threats, Rook Battery, King Open-File Penalty | `23,672` (5p d6, `3.95M nps`) | **+34.9 Elo** (`+14 =5 -11`) |
| `v1.7.0` | **4-Way Cache-Line-Aligned TT**, Hardware Prefetch, Dynamic Time Management | `23,672` (5p d6, `3.95M nps`) | **+46.6 Elo** (`+12 =10 -8`) |
| `v1.8.0` | **NNUE Foundation** (`(768 -> 128)x2 -> 1` SCReLU, `AEGISNN1`, C++17 `aegis-nnue-trainer`, `networks/aegis-v1.nnue`) | `26,105` NNUE (`3.73M nps`) | Opt-in (`UseNNUE`) |
| `v1.9.0` | **Pawn Correction History** + **680k-Pos NNUE** | `24,724` (5p d6, `3.53M nps`) | **+46.6 Elo** HCE / **+88.7 Elo** NNUE |
| `v2.0.0` | **Built-In GM Opening Book** (`341` pos), Singular Multi-Cut, Negative Singular Extensions, History Leaf Pruning, **1.02M-Pos NNUE**, Web Studio `v2.0` | `24,724` (5p d6, `4.12M nps`) | **+11.6 Elo** HCE / **+107.5 Elo** NNUE |
| `v2.1.0` | **ARM NEON / x86 AVX2 SIMD NNUE**, ProbCut, Non-Pawn Correction History, **2.06M-Pos NNUE** | `27,736` NNUE (`3.96M nps`) | **+58.5 Elo** HCE / **+269.4 Elo** NNUE |
| `v2.2.0` | **1/2-Ply Continuation History**, Cut-Node LMR, Smooth History LMR, **NNUE Default** | `24,987` HCE (`3.12M nps`) | **+94.9 Elo** NNUE (`+13 =12 -5`) |
| `v2.3.0` | External `BookFile` (`AEGISBK1`), **Exact Retrograde KPK Bitbase** (`196,608` states), `AEGISDS1` Binary Shard Trainer & Gen-2 NNUE | `16,265` NNUE (`2.71M nps`) | **+23.2 Elo** NNUE (`+11 =10 -9`) |
| `v2.4.0` | **889-Position Engine Book** + `pgn_to_book.py`, Best-Move Node-Fraction Time Mgmt, KBPK/4-Piece TB Draws, Web Studio `v2.4.0` | `16,265` NNUE (`3.25M nps`) | 44/44 unit tests, smarter timed play |
| `v2.5.0` | TT-PV Bit, TT-Capture & Capture LMR, LMR Deeper Re-Search, Double Singular Extensions, 4-Ply ContHist, ContCorr, Adaptive NMP | `15,383` NNUE (`-5.4%` nodes) | **+94.9 Elo** (`+11 =16 -3`, `63.3%`) |
| `v2.6.0` | 50-Move Rule Eval Dampening, Null-Move Verification (`d>=12`), Capture History Pruning, LMR Shallow Re-Search, Eval-Scaled History | `16,642` NNUE (`1.85M nps`) | **+11.6 Elo** (`+7 =17 -6`, `51.7%`) |
| `v2.7.0` | **Lazy Dirty-Flag NNUE Accumulator Stack**, **TT-First Deferred Move Generation**, Non-Atomic Node Counting, **5-Piece Syzygy WDL/DTZ** | `15,230` NNUE (`-8.5%` nodes) | **+94.9 Elo** (`+11 =16 -3`, `63.3%`) |
| `v2.8.0` | **5-Stage MovePicker**, In-Check Quiescence Evasions + Delta Pruning, 1024-Scaled LMR, 6-Ply ContHist, 2-Ply ContCorr, `FiftyMoveRule`, Web Studio Premoves | `16,676` NNUE (`2.38M nps`) | **+46.6 Elo** (`+8 =18 -4`, `56.7%`) |
| `v2.9.0` | TT-Cached Static Eval, Pin-Aware Fast Legality, Quiescence TT Prefetch, Pawn-Threat Quiet Ordering & LMR | `16,676` NNUE (d20 `1,257 ms`) | **+52.5 Elo** (`+13 =20 -7`, `57.5%`) |
| `v3.0.0` | **NNUE v3 (`AEGISNN2`)**: `(768 -> 256)x2 -> 8` SCReLU, 8 Output Buckets, 2x-Unrolled NEON SIMD (`aegis-v3.nnue`) | `21,785` NNUE (`2.18M nps`) | **+61.4 Elo** (`+18 =11 -11`, `58.8%`) |
| `v3.1.0` | **King-Bucketed NNUE v4 (`AEGISNN3`)**: `(4x768 -> 256)x2 -> 8` SCReLU, **Per-Worker Finny Tables**, Factorized Trainer (`aegis-v4.nnue`) | `21,217` NNUE (`3.03M nps`) | **+70.4 Elo** (`+16 =16 -8`, `60.0%`) |
| `v3.2.0` | **Aegis Strength Lab**: `fastchess` SPRT, 40-pos d12 `bench`, 22-param SPSA Tuner, `MoveOverhead`, Native+LTO Builds, Leak-Free Val Split | `5,910,870` (40p d12, `2.84M nps`) | **+17.4 ± 29.2 Elo** (`200g` `4+0.04`, `87.9%` LOS) |
| `v3.3.0` | **NNUE Gen 5 (`aegis-v5.nnue`, Stockfish 19 Teacher Distillation)**: 1.56M SF19-relabeled quiet positions (`tools/relabel_sf.py`), Web Studio `v3.3.0` | `5,682,107` (40p d12, `2.97M nps`) | **+85.0 ± 39.6 Elo** (`200g` `20k` nodes, `100.0%` LOS) |
| `v3.4.0` | **Scaled 512-Neuron NNUE Gen 6 (`aegis-v6.nnue`)**: `(4x768 -> 512)x2 -> 8` SCReLU, 3.12M SF19-relabeled positions, 4x-Unrolled NEON SIMD | `5,830,650` (40p d12, `2.40M nps`) | **+38.4 ± 38.7 Elo** fixed-node / **+8.7 Elo** wall-clock |
| `v3.4.1` | 4x-Unrolled `int32` NEON SCReLU (`+7.8%` NPS), SPSA Sign-Flip & Cross-Shard `game_id` Fixes, Web Studio Custom TC Fix | `6,086,841` (40p d12, `2.41M nps`) | **+26.1 Elo** wall-clock (`40g` `50ms/move`) |
| `v3.5.0` | **Minor/Major Correction History**, **Full-Piece Lazy Threat Bitboards**, Hindsight Ext/Red, Cutoff-Count LMR, **8-Bucket `(8x768 -> 512)x2 -> 8` NNUE** + Exact `int16->int32` NEON | `5,522,378` (40p d12, `2.50M nps`) | **+52.5 Elo** wall-clock (`80g` `50ms/move`) |
| `v3.6.0` | **6-Way 10-Byte Cache-Line-Packed TT**, Dedicated Check-Evasion Generator, `in_chk` Propagation, Pawn-Structure History, Lazy SMP Thread Voting, `make pgo` | `5,872,409` (40p d12, `2.91M nps` PGO) | **+46.6 Elo** wall-clock (`60g` `50ms/move`) |
| `v3.7.0` | **Lossless NNUE Dead-Neuron Compaction** (`512 -> 96` active lanes, `6.3 MB -> 576 KB` L2-resident FT weights, `kb_shift=1`), Heap-Allocated NNUE Loading | `5,872,409` (40p d12, `4.01M nps` PGO) | **+34.9 Elo** wall-clock (`60g` `50ms/move`, `+38.0%` NPS) |
| `v3.8.0` | **LMR-Depth Pruning** (extended futility, history leaf, quiet SEE), LMR `d>=2`, `skip_quiets` LMP, Quiescence CorrHist & Fail-Soft, Cached Quiet History MovePicker | `5,411,448` (40p d12, `4.51M nps` PGO) | **+92.4 ± 27.6 Elo** combined `300g` (`+113 =152 -35`, `100.0%` LOS) |
| `v3.9.0` | **Quiescence TT-Score Refinement**, Smooth Aspiration (`±16`), Extended RFP (`d<=7`) & LMP (`d<=6`), Bad-Capture LMR, Capture-Cutoff Malus, Zero-Hash `unmake_move`, Cached NNUE `king_state` | `4,673,621` (40p d12, `4.31M nps` PGO) | **+37.2 ± 27.3 Elo** combined `300g` (`+88 =156 -56`, `99.6%` LOS) |
| `v4.0.0` | **NNUE Gen 7 (`networks/aegis-v7.nnue`, `6.0 MB`)**: Full **8-Bucket `(8x768 -> 512)x2 -> 8` SCReLU** distilled from **`5,157,105` Stockfish-19-relabeled quiet positions** (`scripts/train_gen7.sh`, 8 shards, 30 epochs, val MSE `0.006485`) & **GNU GPLv3** license | `4,775,367` (40p d12, `4.18M nps` PGO; 4T d16 `16.6M nps`) | **+68.6 ± 37.9 Elo** (`200g` `50ms`: `+80 =79 -41`, `59.8%`, `100.0%` LOS) |
| `v4.0.1` | ARM64 NEON `vmlal_high_s16` (`SMLAL2`) in exact SCReLU, LMR threat-destination penalty (`+512`), RFP fail-medium, ProbCut `cap_history` ordering + `tt_.prefetch`, `AspDelta` (`16`) wiring | `4,550,220` (40p d12, `4.30M nps` PGO, `-4.7%` nodes / `-4.9%` time) | **+8.1 ± 28.4 Elo** (`300g` combined: `+81 =145 -74`, `71.3%` LOS) |
| `v4.1.0` | **NNUE Gen 8 (`networks/aegis-v8.nnue`, `6.0 MB`)**: Full **8-Bucket `(8x768 -> 512)x2 -> 8` SCReLU** distilled from **`15,799,599` Stockfish-19-relabeled quiet positions** (`scripts/train_gen8.sh`, `12` fresh `v7` self-play shards @ `1,000` SF19 nodes + Gen 7 data, 25 epochs, val MSE `0.006372`) | `4,110,660` (40p d12, `4.08M nps` PGO, `-9.7%` nodes) | **+43.1 ± 30.9 Elo** (`300g` combined: `+110 =117 -73`, `56.2%`, `99.7%` LOS; `+63.2 Elo` @ `100ms`) |
| `v4.2.0` | **Fused Single-Pass NEON Finny Refresh & Castling**, Deferred Threat Bitboards past TT Cutoffs, **NMP Mate-Threat Detection**, `opp_worsening` RFP/LMR, Decisive-Cutoff History Bonus | `4,353,766` (40p d12, `4.33M nps` PGO, `1,005 ms`) | **+22.0 ± 28.7 Elo** (`300g`: `+89 =141 -70`, `93.5%` LOS) · **~2864 Elo** vs SF19 `2850` (`+36 =32 -32`) |
| `v4.3.0` | **NNUE Gen 9 (`networks/aegis-v9.nnue`, `3.0 MB`)**: **8-Bucket `(8x768 -> 256)x2 -> 8` Pairwise (`AEGISNN4`)** trained on GPU (`tools/train_nnue_gpu.py`) across `15.80M` SF19 self-play + `25M` quiet-filtered, strided Lichess CC0 Stockfish evaluations | `4,936,333` (40p d12, `4.09M nps` PGO, `1,208 ms`) | **~+225 Elo** over `v4.2.0` (`+214.8` 128pw vs v8 + `+10.4` 256pw vs 128pw) · **~3111 Elo** vs SF19 `3000` (`+43 =45 -12`, `65.5%`, `100.0%` LOS) |
| `v4.4.0` | **Multi-PV (`MultiPV` `1–256`)**, **AVX2 Pairwise SIMD** (`AEGISNN4`), **Windows MSVC + 7-Target Multi-OS GitHub Releases**, Multi-PV WASM & Analysis Studio UI (1–3 ranked clickable lines + layered board arrows) | `4,936,333` (40p d12, `4.09M nps` PGO) | 61/61 unit tests, zero overhead at `MultiPV=1` |
| `v4.4.1` | **One-Click Full-Game Review** in Web Studio: background WASM + NNUE v9 ply-by-ply sweep, live progress bar, `★` Best Move & blunder badges, color-coded eval graph error markers, and `< Err` / `Err >` mistake navigation | `4,936,333` (40p d12, `4.09M nps` PGO) | 61/61 unit tests, synced Studio & Release |
| `v4.5.0` | **Material-Phase Eval Scaling**, **Linear History Bonus & Separate Malus**, 2-layer `AEGISNN5` architecture support (NEON/AVX2), and Windows MSVC 1MB stack fix (`65/65` tests) | `5,381,582` (40p d12, `3.79M nps`) | **+27.0 ± 22.1 Elo** (`400g`: `+100 =231 -69`, `99.2%` LOS) · **~3160 Elo** vs SF19 `3100` (`+37 =43 -20`, `99.0%` LOS) |
| `v4.6.0` | **NNUE Gen 10 (`networks/aegis-v10.nnue`, `3.0 MB`)**: **8-Bucket `(8x768 -> 256)x2 -> 8` Pairwise (`AEGISNN4`)** trained on **`95.80M` quiet positions** (`15.80M` SF19 self-play + `80M` depth-16+ Lichess CC0 evaluations, 15 epochs, val MSE `0.006003`, `0%` size/speed overhead) | `5,508,886` (40p d12, `3.76M nps`) | **+61.4 ± 25.1 Elo** (`400g`: `+143 =184 -73`, `58.8%`, `100.0%` LOS) · **~3195 Elo** vs SF19 `3190` (`+32 =37 -31`, `50.5%`) |
| `v4.7.0` | **Full 3..7-Piece Syzygy WDL/DTZ Tablebases**: cross-platform memory-mapped I/O (`mmap`+`MADV_RANDOM` / Win32 `MapViewOfFile`), lock-free per-table lazy init, `enc_type` 0 & 2, 8/16-bit wide DTZ maps, `SyzygyProbeLimit` (`0–7`), UCI `tbhits`, Multi-PV/infinite WDL-optimal root filtering (`71/71` tests) | `5,508,886` (40p d12, `3.48M nps`) | **0.0 ± 28.2 Elo** regression check (`200g` `OwnBook=false`: `+34 =132 -34`, `50.0%`), bit-for-bit identical bench |
| `v4.7.1` | **Correctness, Concurrency & CI Hardening**: lockless `std::atomic` 10-byte TT (`Threads > 1` race fix), non-blocking dedicated-thread UCI `go`/`stop`/`quit`/`isready` with mutex-synced stdout, winning-only mate early-exit, dead-code cleanup (`score_move`, `HistBonusMult`), ASan/UBSan/TSan CI job (`73/73` tests) | `5,508,886` (40p d12, `3.49M nps`) | Bit-for-bit identical bench, zero ASan/UBSan/TSan findings |
| `v4.8.0` | **Search, Lazy SMP & Time Management**: persistent Lazy SMP worker thread pool (`pool_cv_`), diversified helper depth schedules, ply/PV-gated check extensions, quiescence 1/2-ply continuation corrhist, ply-dependent `mtg` & smooth `score_drop` time scaling | `5,292,313` (40p d12, `3.39M nps`) | **+13.9 ± 31.7 Elo** (`200g` `OwnBook=false`: `+47 =114 -39`, `52.0%`, `80.6%` LOS), zero TSan races |
| `v4.9.0` | **SPSA-Tuned Search & Pruning Upgrades**: 100-iteration SPSA tuning across all 21 search constants (`1,200` paired games), Capture Futility Pruning (`lmr_d <= 4`), Cut-Node IIR (`d >= 3`), Cut-Node `-2` Negative Singular Extension, and `qsearch`/`ProbCut` `prev_move`/`prior_reduction` state fixes | `4,189,753` (40p d12, `-20.8%` nodes) | **+27.9 ± 22.6 Elo** (`400g` `OwnBook=false`: `+104 =224 -72`, `54.0%`, `99.2%` LOS) |
| `v4.10.0` | **Gravity Correction History, NMP/Fail-Soft & Speed Optimizations**: Stockfish-style gravity updates across all 7 correction-history tables (fixing EMA residual damping), NMP TT-upper guard + fail-soft NMP/qsearch delta, inline `std::array` board history, `BETWEEN_BB` pin detection, specialized `captures_only` movegen, 2x-unrolled AVX2 NNUE, and GCC warning cleanup | `4,499,183` (40p d12, `3.47M nps`) | **+13.3 ± 18.4 Elo** (`600g` combined `OwnBook=false`: `+142 =339 -119`, `51.9%`, `92.4%` LOS) |
| `v4.11.0` | **2-Layer Pairwise NNUE Gen 11 (`networks/aegis-v11.nnue`, `AEGISNN5`, `3.0 MB`) + Fighting Endgame TB Modes + `aegis-datagen`**: 2-layer `(8x768 -> 256)x2 -> 16 -> 8` SWA NNUE trained on `137.8M` positions (`val_mse=0.005500` vs `0.006003`), **TB Swindle Mode** (fights in lost TB positions), **TB Fighting Draw Mode** (ranks optimal TB draws by NNUE pressure), UCI `go ... searchmoves`, and multi-threaded C++17 `aegis-datagen` (`76/76` tests) | `4,207,348` (40p d12, `3.01M nps`, `-6.5%` nodes) | **+19.1 ± 22.4 Elo** (`400g` combined `OwnBook=false`: `+120 =182 -98`, `52.8%`, `95.3%` LOS) |
| `v4.11.1` | **Single-Pass Fused `AEGISNN5` Inference**: Pre-transposed cache-line L1 weights (`l1_weights_t`), register-resident 16-accumulator ARM64 NEON L1 + L2 SCReLU + fused skip (zero `act[]`/`z1[]` stack buffers), AVX2 fused skip + 4x-unrolled L1 matmul, and scalar/WASM byte-level zero-skip (`76/76` tests, bit-for-bit identical) | `4,207,348` (40p d12, `3.23M nps`, `+7.9%` NPS) | Bit-exact non-functional speedup (`+7.9%` median NPS, `200g` smoke test `0` crashes) |
| `v4.12.0` | **Endgame, TB Swindle/Fighting Modes & Bullet Time Management**: Opposite-colored bishop (`7/10`) & insufficient-mating-material eval dampening, TB-mode TT pollution guards, in-search TB TT caching, 6th/7th-rank pawn-push LMR (`-1` ply), TB WDL simplification tiebreak + root DTZ 3-fold repetition guard, zero-increment bullet time pacing (`mtg=28..44`, `avail/4` soft, `avail/2` hard, 1024-node checks), and standard UCI `Move Overhead` (`78/78` tests) | `4,064,511` (40p d12, `3.22M nps`, `-3.4%` nodes) | **+43.7 ± 46.5 Elo** (`200g` `3+0.05`, `96.9%` LOS) · **+46.6 ± 68.2 Elo** (`60g` `5+0`, `0` vs `14` timeouts) |
| `v4.13.0` | **Standard Polyglot `.bin` Opening Book Engine**: Full Polyglot Zobrist hashing (`include/polyglot_keys.hpp`), auto-detect Polyglot `.bin` / `AEGISBK1` / text loader & `save_polyglot()`, prebuilt `books/aegis-book.bin` (`21,315` unique positions / `28,512` moves auto-loaded on startup), expanded `1,653`-position built-in GM/anti-gambit fallback, quality-filtered temperature sampling (`max_w / 4`, `w^1.5`), `BookDepth` UCI option, `tools/build_book.cpp`, and `tools/spsa_tuner.py` (`80/80` tests) | `4,064,511` (40p d12, `3.08M nps`) | Bit-exact `v4.12.0` search parity + `21,315`-pos Polyglot engine book |
| `v4.14.0` | **Cerebellum Opening Book Integration & Zero-RAM On-Disk Polyglot Engine**: `O(log N)` on-disk `seekg` binary search for large Polyglot `.bin` books (`> 4 MB`, `0 MB` RAM overhead, `<1 ms` load), auto-load priority for **`books/Cerebellum3Merge.bin`** (`170 MB`, `11,123,374` entries) with `BookDepth=40` default, `make cerebellum` installer, and automatic GitHub Release asset bundling (`80/80` tests) | `4,064,511` (40p d12, `3.22M nps`) | `11.1M`-entry Cerebellum book @ `0 MB` RAM |
| `v4.15.0` | **Search Bugfixes, Memory-Safety Hardening, Prior-Depth IIR & Deeper Singular Extensions**: 7 search/board bugfixes, UCI `seldepth`, worker `negamax` stack-overflow (`Worker::scratch`) & ProbCut `MVV_LVA` OOB fixes (ASan+UBSan clean), Prior-Depth IIR (`tt_depth + 4 < depth`), deeper Singular Extensions (`depth >= 6`), fail-low `-1` negative extension, and synced Web Studio (`83/83` tests) | `4,477,407` (40p d12, `3.40M nps`) | **~+35 Elo** combined (`+23.2 Elo` `300g` bugfixes + `+12.2 ± 22.5 Elo` `400g` IIR/SE) |

## Web Playground & Analysis Studio (`v4.15.0`)

The `docs/` directory hosts a zero-dependency GitHub Pages chess studio powered directly by the real C++17 **AegisChess `v4.15.0` + `aegis-v11.nnue`** engine compiled to WebAssembly (`make wasm`, `-O3 -msimd128`, ~1.5–2.0M nps in-browser, with automatic JS fallback):
- **Real C++17 WASM + NNUE Engine**: Runs `docs/aegis-wasm.wasm` + `docs/aegis-v11.nnue` (`3.0 MB`) inside a dedicated Web Worker with 32 MB TT, real-time Multi-PV streaming, warm-worker analysis cancellation, 46-line opening book, and exact KPK/KBPK tablebases.
- **Categorized & Custom Time Controls**: UltraBullet (`0.5+0`), Bullet (`1+0`, `1+1`, `2+1`), Blitz (`3+0`, `3+2`, `5+0`, `5+3`), Rapid (`10+0`, `10+5`, `15+10`), Classical (`30+0`, `30+20`), persistent Custom Time Controls (`Minutes` + `Increment`), tenths-of-a-second precision under 10s, and Pause / Resume (`Space`).
- **Live Accuracy, Multi-PV & Full-Game Review**: One-click **Review Game** analyzes every ply in the background with WASM + NNUE v11, populating White / Black Accuracy %, move badges (`★`, `?!`, `?`, `??`), color-coded error markers on the clickable SVG eval graph, and **`< Err` / `Err >`** quick-jump navigation into **Multi-PV (`1` / `2` / `3` Lines)** with clickable ranked SAN variations and layered board arrows, plus continuous depth-64 Infinite Analysis with persistent TT, Auto-Replay, live `Enforce 50-Move Rule` toggle, `.pgn` export, and Keyboard Shortcuts (`?`).
- **Gameplay Ergonomics**: Chess.com-style click-or-drag Premoves, Resign, interactive 3-fold / 50-move Claim Draw banner, 4 persistent Board Themes, ECO Opening Detector, and right-click tactical arrows.

## Roadmap

- [x] `v1.0.0`–`v2.9.0`: Magic Bitboards, Lazy SMP, Syzygy 5-Piece WDL/DTZ, KPK Bitbase, 889-Position Book, Texel Tuner, SIMD NNUE Foundation, Singular Extensions, ProbCut, 6-Ply ContHist, 5-Stage MovePicker, Lazy Accumulators
- [x] `v3.0.0`–`v3.4.1`: King-Bucketed `(4x768 -> 512)x2 -> 8` SCReLU NNUE, Finny Tables, `fastchess` SPRT, 22-Param SPSA Tuner, Stockfish 19 Teacher Distillation (`aegis-v5.nnue`, `aegis-v6.nnue`), 4x-Unrolled NEON SIMD
- [x] `v3.5.0`–`v3.9.0`: Minor/Major CorrHist, Full-Piece Threat Bitboards, 8-Bucket NNUE Architecture, 6-Way 10-Byte TT, Dedicated Check-Evasion Gen, Lossless Dead-Neuron Compaction, PGO (`4.31M nps`), LMR-Depth Pruning, Quiescence TT Refinement
- [x] `v4.0.0`–`v4.15.0`: Full 8-bucket Gen 7/8 SCReLU, Gen 9/10 `AEGISNN4` Pairwise, & Gen 11 `AEGISNN5` **2-Layer Pairwise NNUE** (`networks/aegis-v11.nnue`, `3.0 MB`, `137.8M` positions, SWA `val_mse=0.005500`), Material-Phase Eval Scaling & Linear History Bonus/Malus, AVX2 Pairwise SIMD, Multi-PV (`1–256`), Web Studio Full-Game Review, 7-target multi-OS Releases, **full 3..7-piece memory-mapped Syzygy WDL/DTZ** + **TB Swindle & Fighting Draw Modes** + UCI `searchmoves`, lockless atomic TT + non-blocking UCI, persistent Lazy SMP thread pool, SPSA-tuned search (`+27.9 Elo`), Gravity Correction History (`+13.3 Elo`), Endgame/TB/Bullet Time upgrade (`+43.7 Elo`), **Zero-RAM On-Disk Polyglot Engine + Cerebellum (`11.1M` entries, `BookDepth=40`)**, Prior-Depth IIR + deeper Singular Extensions + memory-safety hardening (`~+35 Elo`), and `aegis-datagen`
- [x] Full Polyglot Zobrist book compatibility
- [ ] Wider 2-layer Pairwise NNUE (`512` hidden / `16` king buckets on `200M+` self-play + quiet positions) & deeper search refinements toward `3500+` Elo

## Acknowledgments & Credits

- **Stockfish (GPLv3) & Lichess Open Database (CC0)**: Huge credit to the Stockfish and Lichess communities. Starting with `aegis-v5.nnue` (`v3.3.0`), AegisChess's NNUE networks are trained using **Stockfish 19** as an external evaluation teacher (`tools/relabel_sf.py`) and quiet-filtered positions from the **Lichess CC0 Stockfish Evaluation Database** (`tools/train_nnue_gpu.py`), and Stockfish 19 is used for Elo gauntlet calibration. AegisChess is an independent, from-scratch C++17 engine and contains no Stockfish source code.
- **Chess Programming Wiki (CPW)**: Invaluable reference for bitboard techniques, search heuristics, and standard perft verification positions.
- **Ronald de Man & Ronald Friederich**: Syzygy endgame tablebase format (`.rtbw` / `.rtbz`) and PeSTO piece-square evaluation anchors used in the HCE fallback.
- **`fastchess`**: Fast multi-threaded SPRT match testing harness supported by `scripts/sprt.sh`.

## License

GNU General Public License v3.0 (GPLv3) — see [LICENSE](LICENSE) for full details.
