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
| 10 | [`10_v15_16kb_1024pw_l1_bullet_t4_train.ipynb`](10_v15_16kb_1024pw_l1_bullet_t4_train.ipynb) | T4/L4/A100 | `aegis-v15` (tested & rejected) — Bullet CUDA `AEGISNN6` (`(16x768 -> 1024)x2 Pairwise -> L1(16) SCReLU -> 8` + Skip + PSQT; `-19.6%` NPS outweighed `+6.9` Elo/node) | Rejected |
| 11 | [`11_v16_t80_binpack_cpu_download.ipynb`](11_v16_t80_binpack_cpu_download.ipynb) | CPU | Stockfish official T80 binpack downloader (`test80-2022-08-aug-16tb7p.v6-dd.min.binpack`, `10.8 GB`, ODbL v1.0) | Rejected |
| 12 | [`12_v16_16kb_1024pw_t80_bullet_t4_train.ipynb`](12_v16_16kb_1024pw_t80_bullet_t4_train.ipynb) | T4/L4/A100 | `aegis-v16` (tested & rejected) — Bullet CUDA `AEGISNN4` (`1024` Pairwise) on pure Stockfish T80 (`-20.9` to `-52.5` Elo @ `100ms` vs `v14` S2) | Rejected |
| 13 | [`13_v17_16kb_1536pw_s2_gpu_train.ipynb`](13_v17_16kb_1536pw_s2_gpu_train.ipynb) | A100/L4/T4 | `aegis-v17` (held back) — Bullet CUDA `AEGISNN4` (`1536` Pairwise, `36.0 MB`) on S2 (`+27.9` Elo/node, but `-20%` to `-22%` NPS canceled out the gain) | Held back |
| 14 | [`14_v18_16kb_1024pw_s2t80_gpu_train.ipynb`](14_v18_16kb_1024pw_s2t80_gpu_train.ipynb) | A100/L4/T4 | `aegis-v18` (held back) — Bullet CUDA `AEGISNN4` (`1024` Pairwise, `24.0 MB`, `0%` NPS loss) on exact per-batch `75%` S2 + `25%` T80 mix (`+29.0` @ 40ms, `-15.6` @ 100ms) | Held back |
| 15 | [`15_v19_32kb_1024pw_s2_gpu_train.ipynb`](15_v19_32kb_1024pw_s2_gpu_train.ipynb) | A100/L4 | `aegis-v19` (held back) — Bullet CUDA `AEGISNN4` (`32x768 -> 1024` Pairwise, `50.35 MB`, pure S2 `sb=360`, `-3.5` @ 40ms / `-10.4` @ 100ms) | Held back |
| 16 | [`16_v20_incipit4b_cpu_download.ipynb`](16_v20_incipit4b_cpu_download.ipynb) | CPU | `adamtwiss/incipit-data` (`cal2/`, ~4.05B pos) downloader & round-robin interleaver into 8 `.vf` chunks (`MyDrive/AegisChess/aegis_v20_incipit4b_data/`) | Held back |
| 17 | [`17_v20_16kb_1024pw_incipit4b_gpu_train.ipynb`](17_v20_16kb_1024pw_incipit4b_gpu_train.ipynb) | A100/L4 | `aegis-v20` (held back) — Bullet CUDA `AEGISNN4` (`16x768 -> 1024` Pairwise, `24.0 MB`, `0%` NPS loss) on `~4.05B` calibrated Incipit self-play (`sb=400`, `-82.6` to `-161.2` Elo @ 40ms) | Held back |
| 18 | [`18_v21_sf_master_cpu_download.ipynb`](18_v21_sf_master_cpu_download.ipynb) | CPU | `official-stockfish/master-binpacks` (~33.4 GB: `pylon` + `wrongIsRight` + `farseerT76` + `fishpack32`) downloader & `BINP`-block interleaver into 10 chunks (`MyDrive/AegisChess/aegis_v21_sf_master_data/`) | Held back |
| 19 | [`19_v21_16kb_1024pw_sf_master_gpu_train.ipynb`](19_v21_16kb_1024pw_sf_master_gpu_train.ipynb) | A100/L4 | `aegis-v21` (held back) — Bullet CUDA `AEGISNN4` (`16x768 -> 1024` Pairwise, `24.0 MB`, `0%` NPS loss) on `~33.4 GB` official Stockfish 17 master binpacks (`sb=400`, peak `s040` `-12.2` @ 40ms / `-6.9` @ 100ms, dead even with `v14`) | Held back |
| 20 | [`20_v22_big_16kb_1536pw_sf_master_gpu_train.ipynb`](20_v22_big_16kb_1536pw_sf_master_gpu_train.ipynb) | A100/L4 | `aegis-v22-big` (held back) — Dual-Net BigNet `AEGISNN4` (`16x768 -> 1536` Pairwise, `36.0 MB`) on `~33.4 GB` SF17 master binpacks (`sb=400`, `+45.4` Elo/node @ 20k nodes, `-24.4` @ 100ms alone) | Held back |
| 21 | [`21_v22_small_16kb_256pw_sf_master_gpu_train.ipynb`](21_v22_small_16kb_256pw_sf_master_gpu_train.ipynb) | L4/T4/A100 | `aegis-v22-small` (held back) — Dual-Net SmallNet `AEGISNN4` (`16x768 -> 256` Pairwise, `6.0 MB`, `sb=200`); paired with `v22-big` (`s042`, `T=650`) scored `-3.5 ± 29.4` Elo (`200g @ 100ms`) vs `v14` | Held back |
| 22 | [`22_v23_big_16kb_2048pw_sf_master_gpu_train.ipynb`](22_v23_big_16kb_2048pw_sf_master_gpu_train.ipynb) | A100/L4 | `aegis-v23-big` (held back) — Dual-Net BigNet `AEGISNN4` (`16x768 -> 2048` Pairwise, `48.0 MB`) on `~33.4 GB` SF17 master binpacks (`sb=500`, `+70.4 ± 53.6` Elo/node @ 20k nodes, `-34.9 ± 53.5` @ 100ms alone due to `-34.6%` NPS) | Held back |
| 23 | [`23_v23_small_16kb_128pw_sf_master_gpu_train.ipynb`](23_v23_small_16kb_128pw_sf_master_gpu_train.ipynb) | L4/T4/A100 | `aegis-v23-small` (held back) — Dual-Net SmallNet `AEGISNN4` (`16x768 -> 128` Pairwise, `3.0 MB`, `sb=200`); paired with `v23-big` (`s040`) scored `-70.4 ± 52.8` @ `T=300` (60g @ 100ms; `-52.5` @ 20k nodes) and `-17.4 ± 59.5` @ `T=850` (60g @ 100ms) vs `v14` | Held back |
| 24 | [`24_v24_selfplay_v23big_cpu_datagen.ipynb`](24_v24_selfplay_v23big_cpu_datagen.ipynb) | CPU | `v24` self-play datagen (`aegis-datagen --format bullet`) using `v23-big` (`2048` Pairwise, `+70.4` Elo/node) at `5000` nodes/move -> 32-byte `.data` shards in `MyDrive/AegisChess/aegis_v24_selfplay_data/` | Planned |

## Training Datasets

Raw binary shards (`s2_bullet_part*.data`, `lichess_full_d16_part*.bin`, `lichess_quiet_*.bin`, `gen8_all_sf19.bin`) and PyTorch / Bullet checkpoints exceed GitHub's 100 MB file limit and are stored in Google Drive (`MyDrive/AegisChess/`). They can be regenerated via the CPU streaming notebooks above or via `tools/datagen.cpp` + `tools/relabel_sf.py`.
