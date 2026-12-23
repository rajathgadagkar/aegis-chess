# AegisChess Official NNUE Training Notebooks

Colab notebooks used to stream datasets and train the official released AegisChess NNUE networks (`aegis-v9.nnue` through `aegis-v14.nnue`). Earlier networks (`aegis-v1.nnue`–`aegis-v8.nnue`) were trained locally via `tools/nnue_trainer.cpp`.

## Current Production Workflow (`aegis-v14.nnue` in `v5.5.0`)

Two-step CPU-stream + Bullet CUDA GPU-train pipeline using `linrock/bullet-training-data` subset S2 (32-byte `bulletformat::ChessBoard` records combining Stockfish CP evaluations with Leela Chess Zero game WDL outcomes):

1. **Step 1 — Stream 1B unique positions (CPU runtime, 0 GPU credits)**: [`07_v13_bullet_s2_cpu_stream.ipynb`](07_v13_bullet_s2_cpu_stream.ipynb) — Streams 20 × 50M shards (`32.00 GB`) into `MyDrive/AegisChess/aegis_v15_bullet_s2/s2_bullet_part00.data`..`part19.data`.
2. **Step 2 — Train & export calibrated net with Bullet CUDA (T4/L4/A100 GPU runtime)**: [`09_v14_16kb_1024pw_bullet_t4_train.ipynb`](09_v14_16kb_1024pw_bullet_t4_train.ipynb) — Trains `AEGISNN4` (`(16x768 -> 1024)x2 -> 8` Pairwise) natively in Rust/CUDA via `bullet_lib` with automatic Google Drive checkpoint resume (`240` superbatches = `24.0B` position-passes over `1B` unique records, `batch=16384`, `wdl=0.25`, cosine LR `0.001 -> 0.00001`, `--eval-scale 0.30`). Shipped as **`networks/aegis-v14.nnue`** (`24.0 MB`, **`+33.1 ± 22.2 Elo`**, **LOS `99.8%`** vs `v5.4.0` / `aegis-v13.nnue` across `400g`, `OwnBook=false`).

## Official Notebook Index

| # | Notebook | Runtime | Official Network & Architecture | Release |
| --- | --- | --- | --- | --- |
| 01 | [`01_v9_8kb_256pw_gpu_train.ipynb`](01_v9_8kb_256pw_gpu_train.ipynb) | GPU | `aegis-v9.nnue` — `AEGISNN4` (`(8x768 -> 256)x2 -> 8` Pairwise) | `v4.3.0` |
| 02 | [`02_v10_lichess_80m_cpu_cache.ipynb`](02_v10_lichess_80m_cpu_cache.ipynb) | CPU | Lichess CC0 quiet `depth>=16` shard builder (`80M` pos) for `aegis-v10.nnue` | `v4.6.0` |
| 03 | [`03_v10_8kb_256pw_gpu_train.ipynb`](03_v10_8kb_256pw_gpu_train.ipynb) | GPU | `aegis-v10.nnue` — `AEGISNN4` (`(8x768 -> 256)x2 -> 8`, `95.8M` pos) | `v4.6.0` |
| 04 | [`04_v11_8kb_256l1_138m_gpu_train.ipynb`](04_v11_8kb_256l1_138m_gpu_train.ipynb) | GPU | `aegis-v11.nnue` — `AEGISNN5` (`(8x768 -> 256)x2 -> 16 -> 8`, `137.8M` pos) | `v4.11.0` |
| 05 | [`05_v12_lichess_full_cpu_stream.ipynb`](05_v12_lichess_full_cpu_stream.ipynb) | CPU | Full Lichess CC0 multi-shard C++ streamer (`50M`/shard) for `aegis-v12.nnue` | `v5.0.0` |
| 06 | [`06_v12_8kb_512l1_full_gpu_train.ipynb`](06_v12_8kb_512l1_full_gpu_train.ipynb) | GPU | `aegis-v12.nnue` — `AEGISNN5` (`(8x768 -> 512)x2 -> 16 -> 8`, `264.2M` pos) | `v5.0.0` |
| 07 | [`07_v13_bullet_s2_cpu_stream.ipynb`](07_v13_bullet_s2_cpu_stream.ipynb) | CPU | `linrock/bullet-training-data` S2 streamer (`1B` unique pos, 32B/rec) for `aegis-v13.nnue` / `v14` | `v5.3.0` |
| 08 | [`08_v13_16kb_512l1_bullet_s2_gpu_train.ipynb`](08_v13_16kb_512l1_bullet_s2_gpu_train.ipynb) | GPU | `aegis-v13.nnue` — `AEGISNN5` (`(16x768 -> 512)x2 -> 32 -> 8`, `1B` unique / `2.0B` pres, `--eval-scale 0.45`) | `v5.3.0` |
| 09 | [`09_v14_16kb_1024pw_bullet_t4_train.ipynb`](09_v14_16kb_1024pw_bullet_t4_train.ipynb) | T4/L4/A100 | `aegis-v14.nnue` — Bullet CUDA `AEGISNN4` (`(16x768 -> 1024)x2 -> 8` Pairwise, `24.0B` pos-passes, `--eval-scale 0.30`) | `v5.5.0` |
| 10 | [`10_v15_16kb_1024pw_l1_bullet_t4_train.ipynb`](10_v15_16kb_1024pw_l1_bullet_t4_train.ipynb) | T4/L4/A100 | `aegis-v15` (in progress) — Bullet CUDA `AEGISNN6` (`(16x768 -> 1024)x2 Pairwise -> L1(16) SCReLU -> 8` + Skip + PSQT, 5-ckpt SWA) | `v5.6.0` (next) |

## Training Datasets

Raw binary shards (`s2_bullet_part*.data`, `lichess_full_d16_part*.bin`, `lichess_quiet_*.bin`, `gen8_all_sf19.bin`) and PyTorch / Bullet checkpoints exceed GitHub's 100 MB file limit and are stored in Google Drive (`MyDrive/AegisChess/`). They can be regenerated via the CPU streaming notebooks above or via `tools/datagen.cpp` + `tools/relabel_sf.py`.
