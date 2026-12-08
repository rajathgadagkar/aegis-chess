# AegisChess

A fast, modular, zero-dependency **C++17 bitboard UCI chess engine** with O(1) Magic Bitboards, a perft-verified move generator, Static Exchange Evaluation (SEE), tapered PeSTO + structural evaluation, modern alpha-beta search, and an interactive browser playground.

## Features

- **Magic Bitboards & Position State**: O(1) Magic Bitboard sliding attack tables, incremental SplitMix64 Zobrist hashing, full FEN import/export, threefold repetition, 50-move rule, and insufficient material detection.
- **Perft-Verified Move Generation**: Complete legal move generation covering castling, en passant, promotions, pins, and checks—verified against standard Chess Programming Wiki perft counts.
- **Search Engine (`v1.1.0`)**:
  - Iterative deepening with **Aspiration Windows** and soft/hard UCI time management (`wtime`, `btime`, `winc`, `binc`, `movetime`, `depth`, `nodes`)
  - Negamax with Alpha-Beta pruning & Principal Variation Search (PVS)
  - Zobrist-keyed Transposition Table (`Hash` UCI option) with mate-distance scoring
  - **Static Exchange Evaluation (SEE)** for quiescence capture pruning and winning/losing capture ordering
  - **Reverse Futility Pruning (RFP)**, **Futility Pruning**, Null-Move Pruning (NMP), check extensions, and the **Improving Heuristic**
  - **Log-formula Late Move Reductions (LMR)**, Killer moves, **Countermove Heuristic**, and **History Gravity + Malus**
- **Tapered Evaluation**: PeSTO-style middlegame and endgame piece values and Piece-Square Tables interpolated by game phase, plus rank-scaled passed pawns, isolated/doubled pawn penalties, piece mobility, bishop pair, open/semi-open rook files, king pawn shield, and tempo bonus.
- **UCI Protocol & Testing Tooling**: Compatible with CuteChess, Arena, BanksiaGUI, En Croissant, and Lichess bots, with built-in SPRT (`scripts/sprt.sh`) and zero-dependency Python match runner (`scripts/match.py`).
- **Interactive Web Playground**: Play directly in your browser via `docs/index.html` (deployed via GitHub Pages).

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

### SPRT & Head-to-Head Testing

```bash
./scripts/sprt.sh /path/to/baseline-binary ./aegis-chess 4
python3 scripts/match.py ./aegis-chess /path/to/baseline-binary --games 20 --movetime 80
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

- **Bench (`./aegis-chess bench`, 5 positions at depth 6)**: `40,924 nodes` in `12 ms` (`~3.4M nps`, 6.6× fewer nodes and 5.4× faster time-to-depth than `v1.0.0`).
- **Self-play (`v1.1.0` vs `v1.0.0`, 20 games at 50 ms/move)**: `+10 =7 -3` (`67.5%`, **+127 Elo**).

## Project Structure

```text
├── include/          # Engine headers (bitboard, board, movegen, eval, tt, search, uci)
├── src/              # C++17 engine implementation
├── tests/            # Perft, Zobrist, FEN, SEE, and tactical mate test suite
├── scripts/          # SPRT (fastchess/cutechess-cli) and zero-dep Python UCI match runner
├── docs/             # Zero-dependency interactive playable chess UI (GitHub Pages)
├── .github/workflows # Cross-platform CI (Ubuntu & macOS) + GitHub Pages deployment
├── CMakeLists.txt
└── Makefile
```

## License

MIT License — see [LICENSE](LICENSE) for details.
