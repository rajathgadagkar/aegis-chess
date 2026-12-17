# AegisChess NNUE Training Notebooks Archive

Historical Google Colab notebooks used across AegisChess NNUE training generations (`v9` through `v13` experiments). For the current split CPU-streaming / GPU-training workflow, use the top-level notebooks in `scripts/`:

- `../aegis_v12_1_cpu_stream.ipynb` — CPU-only Lichess CC0 quiet dataset streamer
- `../aegis_v12_2_gpu_train.ipynb` — GPU-only `AEGISNN5` (`hidden=512`, `pairwise_l1`) trainer

## Archived Notebooks

| Notebook | Purpose |
| --- | --- |
| `aegis_nnue_colab_old.ipynb`, `aegis_nnue_colab_v1.ipynb`, `aegis_nnue_colab_v2.ipynb`, `aegis_nnue_colab.ipynb`, `aegis_nnue_colab_v3.ipynb` | Early Colab GPU training runs (`v9`–`v10`, SCReLU / Pairwise / L1 experiments) |
| `aegis_v11_512pw_colab.ipynb`, `aegis_v11_512pw_gen8_colab.ipynb`, `aegis_nnue_colab_v11.ipynb` | `aegis-v11` training runs (256/512 pairwise, 8/16 king buckets, gen8 + Lichess mixes) |
| `aegis_cache_lichess_80m_cpu_colab.ipynb` | CPU-only Lichess CC0 80M depth >= 16 quiet shard caching |
| `aegis_v12_256pw_96m_colab.ipynb`, `aegis_v12_256pw_96m_fast_colab.ipynb`, `aegis_v12_256pw_96m_fast_colab_v2.ipynb`, `aegis_v12_train_a100_colab.ipynb` | `v12` 96M/80M fast A100/L4 training runs |
| `aegis-nnue-v12.ipynb`, `aegis_v12_l1_138m_colab.ipynb` | `v12` L1 (`138M`) and 512-hidden training runs |
| `aegis-chess-nnue-dec-16.ipynb`, `aegis-chess-nnue-dec-16-v2.ipynb` | 16-king-bucket (`256l1` and `512l1`) experiments |

## Training Datasets (Not Committed — Exceed GitHub's 100 MB File Limit)

The raw binary training shards and PyTorch `.pt` checkpoints are stored in Google Drive (`MyDrive/AegisChess/`) rather than Git because they exceed GitHub's 100 MB per-file limit:

- `lichess_quiet_30m.bin` (2.1 GB), `lichess_quiet_80m_d16.bin` (5.6 GB), `lichess_quiet_120m.bin` (8.4 GB) — reproducible via `../aegis_v12_1_cpu_stream.ipynb` or `aegis_cache_lichess_80m_cpu_colab.ipynb` from the Lichess CC0 evaluation database
- `gen8_all_sf19.epd` (1.0 GB), `gen8_all_sf19.bin` (1.1 GB), `aegis_v410_2m.bin` (140 MB) — reproducible via `tools/datagen.cpp` + `tools/relabel_sf.py` + `scripts/train_gen8.sh`
