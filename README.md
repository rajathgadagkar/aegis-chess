# AegisChess

A fast, modular, zero-dependency **C++17 bitboard UCI chess engine** with a perft-verified move generator, tapered PeSTO evaluation, alpha-beta search with PVS/LMR/null-move pruning, and an interactive browser playground.

## Features

- **Bitboard Board Representation**: 64-bit piece and occupancy bitboards with incremental SplitMix64 Zobrist hashing, full FEN import/export, threefold repetition detection, 50-move rule, and insufficient material detection.
- **Perft-Verified Move Generation**: Complete legal move generation covering castling, en passant, promotions, pins, and checks—verified against standard Chess Programming Wiki perft counts.
- **Search Engine**:
  - Iterative deepening with soft/hard time management (`wtime`, `btime`, `winc`, `binc`, `movetime`, `depth`, `nodes`)
  - Negamax with Alpha-Beta pruning & Principal Variation Search (PVS)
  - Zobrist-keyed Transposition Table with configurable `Hash` UCI option and mate-distance scoring
  - Quiescence search (captures & queen promotions) to eliminate the horizon effect
  - Move ordering: TT move → MVV-LVA captures → Killer moves → History heuristic
  - Null-Move Pruning (NMP), Late Move Reductions (LMR), and check extensions
- **Tapered Evaluation**: PeSTO-style middlegame and endgame piece values and Piece-Square Tables interpolated by game phase, plus bishop pair, doubled pawn, open/semi-open rook file, and tempo bonuses.
- **UCI Protocol Compatible**: Works out of the box with CuteChess, Arena, BanksiaGUI, En Croissant, and Lichess bots.
- **Interactive Web Playground**: Play directly in your browser via `docs/index.html` (ready for GitHub Pages).

## Quick Start

### Build & Test (Makefile)

```bash
make
make test
make bench
```

### Build & Test (CMake)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Run via UCI

```bash
./aegis-chess
```

Example UCI session:

```text
uci
isready
position startpos moves e2e4 c7c5 g1f3
go depth 8
d
quit
```

## Verification & Benchmarks

All move generation paths are verified against standard perft reference counts:

| Position | Depth | Verified Nodes |
| --- | :---: | ---: |
| Starting Position | 5 | 4,865,609 |
| Kiwipete | 4 | 4,085,603 |
| Position 3 (Endgame / En Passant) | 5 | 674,624 |
| Position 4 (Promotions / Castling) | 4 | 422,333 |
| Position 5 (Discovered Checks) | 4 | 2,103,487 |

Running `./aegis-chess bench` executes a 5-position depth-6 search suite (~3.7M nodes/sec on Apple Silicon).

## Project Structure

```text
├── include/          # Engine headers (bitboard, board, movegen, eval, tt, search, uci)
├── src/              # C++17 engine implementation
├── tests/            # Perft, Zobrist, FEN, and tactical mate test suite
├── docs/             # Zero-dependency interactive playable chess UI (GitHub Pages)
├── .github/workflows # Cross-platform CI (Ubuntu & macOS) + GitHub Pages deployment
├── CMakeLists.txt
└── Makefile
```

## License

MIT License — see [LICENSE](LICENSE) for details.
