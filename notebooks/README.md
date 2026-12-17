# AegisChess NNUE Training Notebooks

Colab notebooks used to stream datasets and train AegisChess NNUE networks (`AEGISNN4` and `AEGISNN5`).

## Current Workflow (`aegis-v13` — Full Lichess DB + SF19/Self-Play, Split CPU / GPU)

To maximize unique training positions without burning GPU compute units on data downloads, the `aegis-v13` pipeline uses a compiled C++17 multi-shard streamer (`tools/stream_lichess.cpp`, ~25–50x faster than Python) split across two notebooks, storing all artifacts inside `MyDrive/AegisChess/aegis_v13_full/`:

1. **Step 1 (CPU runtime)**: [`10_v13_512l1_full_step1_cpu_stream.ipynb`](10_v13_512l1_full_step1_cpu_stream.ipynb) — Compiles `tools/stream_lichess.cpp` and streams **all** unique quiet, `depth >= 16`, `|cp| <= 1200` positions from the full Lichess CC0 eval database (`stride=1`) into resumable 50M-position (`3.50 GB`) shards (`lichess_full_d16_partXX.bin`) with stale-FUSE remount protection.
2. **Step 2 (A100/L4 GPU runtime)**: [`11_v13_512l1_full_step2_gpu_train.ipynb`](11_v13_512l1_full_step2_gpu_train.ipynb) — Stages all `lichess_full_d16_part*.bin` shards plus `gen8_all_sf19.bin` (15.8M SF19) and `aegis_v410_2m.bin` (2.0M Aegis self-play) to local SSD, trains `AEGISNN5` (`8x768 -> 512x2 Pairwise -> L1(16) SCReLU -> 8 + skip`, 15 epochs, WSD + guarded 4-epoch SWA, `--wdl 0.10`), and exports `aegis-v13.nnue`.

## Notebook Index

| # | Notebook | Runtime | Architecture / Task | Output Artifact |
| --- | --- | --- | --- | --- |
| 01 | [`01_v9_8kb_256pw_gpu_train.ipynb`](01_v9_8kb_256pw_gpu_train.ipynb) | GPU | `AEGISNN4` (`8x768 -> 256x2` Pairwise) | `aegis-v9.nnue` |
| 02 | [`02_v10_l1_gpu_train.ipynb`](02_v10_l1_gpu_train.ipynb) | GPU | `AEGISNN4` / `AEGISNN5` L1 experiments | `aegis-v10.nnue`, `aegis-v10-l1.nnue` |
| 03 | [`03_v11_16kb_512pw_2stage.ipynb`](03_v11_16kb_512pw_2stage.ipynb) | CPU + GPU | `AEGISNN4` (`16x768 -> 512x2` Pairwise, 2-stage) | `aegis-v11-16kb-512pw.nnue` |
| 04 | [`04_lichess_80m_cpu_cache.ipynb`](04_lichess_80m_cpu_cache.ipynb) | CPU | Lichess CC0 quiet depth >= 16 shard builder (80M) | `lichess_quiet_80m_d16.bin` |
| 05 | [`05_v12_8kb_256l1_138m_gpu_train.ipynb`](05_v12_8kb_256l1_138m_gpu_train.ipynb) | GPU | `AEGISNN5` (`8x768 -> 256x2`, `pairwise_l1`, 138M pos) | `aegis-v12-l1.nnue` |
| 06 | [`06_v12_16kb_256l1_gpu_train.ipynb`](06_v12_16kb_256l1_gpu_train.ipynb) | GPU | `AEGISNN5` (`16x768 -> 256x2`, `pairwise_l1`) | `aegis-v12-16kb-256l1.nnue` |
| 07 | [`07_v13_16kb_512l1_gpu_train.ipynb`](07_v13_16kb_512l1_gpu_train.ipynb) | GPU | `AEGISNN5` (`16x768 -> 512x2`, `pairwise_l1`) | `aegis-v13-16kb-512-l1.nnue` |
| 08 | [`08_v12_512l1_step1_cpu_stream.ipynb`](08_v12_512l1_step1_cpu_stream.ipynb) | CPU | Lichess CC0 quiet depth >= 16 streamer (50M, Python) | `lichess_quiet_50m_d16.bin` |
| 09 | [`09_v12_512l1_step2_gpu_train.ipynb`](09_v12_512l1_step2_gpu_train.ipynb) | GPU | `AEGISNN5` (`8x768 -> 512x2`, `pairwise_l1`, 50M pos) | `aegis-v12.nnue` |
| 10 | [`10_v13_512l1_full_step1_cpu_stream.ipynb`](10_v13_512l1_full_step1_cpu_stream.ipynb) | CPU | Full Lichess CC0 multi-shard C++ streamer (50M/shard) | `lichess_full_d16_partXX.bin` |
| 11 | [`11_v13_512l1_full_step2_gpu_train.ipynb`](11_v13_512l1_full_step2_gpu_train.ipynb) | GPU | `AEGISNN5` (`8x768 -> 512x2`, `pairwise_l1`, Full DB + SF19) | `aegis-v13.nnue` |

## Training Datasets

Raw binary shards (`lichess_full_d16_part*.bin`, `lichess_quiet_*.bin`, `gen8_all_sf19.bin`, `aegis_v410_2m.bin`, 140 MB–8.4 GB) and PyTorch `.pt` checkpoints exceed GitHub's 100 MB file limit and are stored in Google Drive (`MyDrive/AegisChess/`). They can be regenerated via the CPU streaming notebooks above or via `tools/datagen.cpp` + `tools/relabel_sf.py`.
