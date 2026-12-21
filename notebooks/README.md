# AegisChess NNUE Training Notebooks

Colab notebooks used to stream datasets and train AegisChess NNUE networks (`AEGISNN4`, `AEGISNN5`, and `AEGISNN6`).

## Current Workflow (`aegis-v13.nnue` in `v5.3.0` — 1B Unique Bullet S2 Dataset)

Two-step CPU-stream + GPU-train pipeline using `linrock/bullet-training-data` subset S2 (32-byte `bulletformat::ChessBoard` records with both Stockfish CP eval and true Leela Chess Zero game WDL outcomes). The experimental `aegis-v15` run produced the calibrated production network shipped as **`networks/aegis-v13.nnue`** in **AegisChess `v5.3.0`** (`+79.5 ± 39.3 Elo` vs `aegis-v12.nnue`, `200g`, `40ms/move`, `OwnBook=false`):

1. **Step 1 — Stream 1B unique positions (CPU runtime, 0 GPU credits — completed)**: [`16_v15_bullet_s2_cpu_stream.ipynb`](16_v15_bullet_s2_cpu_stream.ipynb) — Streams 20 × 50M shards (`32.00 GB`) into `MyDrive/AegisChess/aegis_v15_bullet_s2/s2_bullet_part00.data`..`part19.data`.
2. **Step 2 — Train & export calibrated net (A100/L4 GPU runtime — completed)**: [`17_v15_bullet_s2_gpu_train.ipynb`](17_v15_bullet_s2_gpu_train.ipynb) — Trains `AEGISNN5` (`16x768 -> 512x2 Pairwise -> L1(32) SCReLU -> 8 + skip`, configurable to `hidden=768` or `AEGISNN6`) using low-RAM 100M-position superbatches (`20` superbatches = `2.0B` training presentations over `1B` unique records, `batch=32768`, `lr=0.0010`, WSD + 4-superbatch SWA, `--wdl 0.25`, `--eval-scale 0.45`). Note: 32-byte Bullet records lack game IDs, so validation is position-level rather than game-level.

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
| 12 | [`12_v13_16kb_768l1_gpu_train.ipynb`](12_v13_16kb_768l1_gpu_train.ipynb) | GPU | `AEGISNN5` (`16x768 -> 768x2`, `pairwise_l1`, 264.2M Full DB) | `aegis-v13.nnue` |
| 13 | [`13_v14_16kb_512l1_32h_psqt_gpu_train.ipynb`](13_v14_16kb_512l1_32h_psqt_gpu_train.ipynb) | GPU | `AEGISNN6` (`16x768 -> 512x2`, `L1=32` + 8-bucket PSQT, 264.2M) | `aegis-v14.nnue` |
| 14 | [`14_v14b_8kb_512l1_32h_psqt_50m_ab_gpu_train.ipynb`](14_v14b_8kb_512l1_32h_psqt_50m_ab_gpu_train.ipynb) | GPU | `AEGISNN6` (`8x768 -> 512x2`, `L1=32` + material-init PSQT, 50M A/B) | `aegis-v14b.nnue` |
| 15 | [`15_v14c_8kb_512l1_32h_50m_ab_gpu_train.ipynb`](15_v14c_8kb_512l1_32h_50m_ab_gpu_train.ipynb) | GPU | `AEGISNN5` (`8x768 -> 512x2`, `L1=32`, no PSQT, 50M A/B) | `aegis-v14c.nnue` |
| 16 | [`16_v15_bullet_s2_cpu_stream.ipynb`](16_v15_bullet_s2_cpu_stream.ipynb) | CPU | `linrock/bullet-training-data` S2 streamer (1B pos, 32B/rec, CP+WDL) | `s2_bullet_partXX.data` |
| 17 | [`17_v15_bullet_s2_gpu_train.ipynb`](17_v15_bullet_s2_gpu_train.ipynb) | GPU | `AEGISNN5` (`16x768 -> 512x2`, `L1=32`, 1B unique Bullet S2 / 2.0B presentations, WDL=0.25, `--eval-scale 0.45`) | `aegis-v15.nnue` (shipped as `aegis-v13.nnue` in `v5.3.0`) |

## Training Datasets

Raw binary shards (`lichess_full_d16_part*.bin`, `lichess_quiet_*.bin`, `gen8_all_sf19.bin`, `aegis_v410_2m.bin`, 140 MB–8.4 GB) and PyTorch `.pt` checkpoints exceed GitHub's 100 MB file limit and are stored in Google Drive (`MyDrive/AegisChess/`). They can be regenerated via the CPU streaming notebooks above or via `tools/datagen.cpp` + `tools/relabel_sf.py`.
