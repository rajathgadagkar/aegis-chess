#!/usr/bin/env python3
"""
PyTorch GPU NNUE Trainer for AegisChess (Google Colab Pro L4 / A100 / T4).

Supports:
  - Converting .epd ("FEN | score_white | wdl_white") to compact binary shards (.bin).
  - Streaming quiet-filtered, strided Lichess CC0 Stockfish evaluations (.jsonl.zst) into .bin.
  - Training (kb x 768 -> 128|256|512)x2 -> 8 networks on CUDA GPUs across one or more
    memmapped .bin shards with factorized shared + per-king-bucket FT weights.
  - Exporting bit-exact quantized AEGISNN3 (SCReLU) or AEGISNN4 (Pairwise u0*u1)
    binary .nnue files directly compatible with AegisChess src/nnue.cpp.

Usage:
  python3 tools/train_nnue_gpu.py convert --epd data/gen8/gen8_all_sf19.epd --out gen8.bin
  python3 tools/train_nnue_gpu.py stream-lichess --max 30000000 --stride 4 --out lichess_quiet_30m.bin
  python3 tools/train_nnue_gpu.py train --data gen8.bin lichess_quiet_30m.bin --kb 8 --hidden 128 --arch pairwise --epochs 15 --out aegis-v10-128pw.nnue
"""

import argparse
import io
import json
import math
import os
import struct
import time
import urllib.request
import numpy as np

BASE_IN_SZ = 768
LICHESS_EVAL_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
OUT_BUCKETS = 8
L1_SIZE = 16
QA = 255
QB = 64
Q_ACT = 127
Q_PSQT = 1024
SCALE = 400.0
K_SCALE = 400.0

PIECE_MAP = {
    "P": (0, 0), "N": (0, 1), "B": (0, 2), "R": (0, 3), "Q": (0, 4), "K": (0, 5),
    "p": (1, 0), "n": (1, 1), "b": (1, 2), "r": (1, 3), "q": (1, 4), "k": (1, 5),
}

RECORD_DTYPE = np.dtype([
    ("feats", "<u2", (32,)),   # White-perspective base features (0..767), padded with 65535
    ("count", "u1"),           # Number of active pieces (2..32)
    ("stm", "u1"),             # 0 = White, 1 = Black
    ("score_white", "<i2"),    # Centipawns from White's POV, clamped [-2000, 2000]
    ("wdl_code", "u1"),        # 0 = Black win, 1 = Draw, 2 = White win
    ("pad", "u1"),
], align=False)  # 70 bytes/position -> 15.8M pos = ~1.05 GB uncompressed, ~280 MB .npz/.gz

BULLET_DTYPE = np.dtype([
    ("occ_bytes", "u1", (8,)), # Little-endian u64 occupancy bitboard (STM-oriented)
    ("pcs", "u1", (16,)),      # 32 4-bit nibbles (low then high): bit3=color (0=STM,1=NSTM), bits0..2=pt (0=P..5=K)
    ("score", "<i2"),          # Centipawns from STM's POV
    ("result", "u1"),          # 0 = STM loss, 1 = Draw, 2 = STM win
    ("ksq", "u1"),             # STM king square (0..63)
    ("opp_ksq", "u1"),         # Opponent king square (0..63)
    ("extra", "u1", (3,)),     # Padding / extra bytes
], align=False)  # 32 bytes/position (bulletformat::ChessBoard)


def king_bucket_np(ksq: np.ndarray, is_black: bool, num_kb: int) -> np.ndarray:
    rel = (ksq ^ 56) if is_black else ksq
    r = rel >> 3
    f = rel & 7
    mf = np.where(f < 4, f ^ 7, f)
    if num_kb == 16:
        outer = (mf >= 6).astype(np.int32)
        b = np.where(
            r == 0, mf - 4,
            np.where(
                r == 1, 4 + (mf - 4),
                np.where(
                    r == 2, 8 + outer,
                    np.where(
                        r == 3, 10 + outer,
                        np.where(r <= 5, 12 + outer, 14 + outer)
                    )
                )
            )
        )
        return b
    b8 = np.where(
        r <= 1,
        np.where(mf == 4, r, np.where(mf == 5, 2, 3)),
        np.where(r == 2, 4, np.where(r == 3, 5, np.where(r <= 5, 6, 7)))
    )
    return (b8 >> 1) if num_kb == 4 else b8


def parse_epd_line(line: str):
    p1 = line.find("|")
    if p1 < 0:
        return None
    p2 = line.find("|", p1 + 1)
    if p2 < 0:
        return None
    fen = line[:p1].strip()
    parts = fen.split()
    if len(parts) < 2:
        return None
    board_str, side_str = parts[0], parts[1]
    stm = 0 if side_str == "w" else 1
    score_w = max(-2000, min(2000, int(line[p1 + 1:p2].strip())))
    wdl_f = float(line[p2 + 1:].strip())
    wdl_code = 2 if wdl_f > 0.75 else (0 if wdl_f < 0.25 else 1)

    feats = encode_board_str(board_str)
    if feats is None:
        return None
    return feats, stm, score_w, wdl_code


def encode_board_str(board_str: str):
    feats = []
    rank = 7
    file_idx = 0
    for ch in board_str:
        if ch == "/":
            rank -= 1
            file_idx = 0
        elif "1" <= ch <= "8":
            file_idx += ord(ch) - ord("0")
        elif ch in PIECE_MAP:
            col, pt = PIECE_MAP[ch]
            sq = rank * 8 + file_idx
            feats.append(col * 384 + pt * 64 + sq)
            file_idx += 1
        else:
            return None
    if len(feats) < 2 or len(feats) > 32:
        return None
    return feats


_KNIGHT_DIRS = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
_ORTHO_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_DIAG_DIRS = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def parse_board_with_kings(board_str: str):
    feats = []
    board = [0] * 64
    wk_sq = -1
    bk_sq = -1
    rank = 7
    file_idx = 0
    for ch in board_str:
        if ch == "/":
            rank -= 1
            file_idx = 0
        elif "1" <= ch <= "8":
            file_idx += ord(ch) - ord("0")
        elif ch in PIECE_MAP:
            if rank < 0 or file_idx > 7:
                return None
            col, pt = PIECE_MAP[ch]
            sq = rank * 8 + file_idx
            feats.append(col * 384 + pt * 64 + sq)
            board[sq] = col * 8 + pt + 1
            if pt == 5:
                if col == 0:
                    wk_sq = sq
                else:
                    bk_sq = sq
            file_idx += 1
        else:
            return None
    if len(feats) < 4 or len(feats) > 32 or wk_sq < 0 or bk_sq < 0:
        return None
    return feats, board, wk_sq, bk_sq


def is_in_check(board, ksq: int, stm: int) -> bool:
    kr = ksq >> 3
    kf = ksq & 7
    opp = 8 if stm == 0 else 0
    opp_p = opp + 1
    opp_n = opp + 2
    opp_b = opp + 3
    opp_r = opp + 4
    opp_q = opp + 5
    opp_k = opp + 6

    pr = kr + 1 if stm == 0 else kr - 1
    if 0 <= pr < 8:
        if kf > 0 and board[pr * 8 + kf - 1] == opp_p:
            return True
        if kf < 7 and board[pr * 8 + kf + 1] == opp_p:
            return True

    for dr, df in _KNIGHT_DIRS:
        r, f = kr + dr, kf + df
        if 0 <= r < 8 and 0 <= f < 8 and board[r * 8 + f] == opp_n:
            return True

    for dr, df in _ORTHO_DIRS:
        r, f = kr + dr, kf + df
        step = 1
        while 0 <= r < 8 and 0 <= f < 8:
            p = board[r * 8 + f]
            if p:
                if p == opp_r or p == opp_q or (step == 1 and p == opp_k):
                    return True
                break
            r += dr
            f += df
            step += 1

    for dr, df in _DIAG_DIRS:
        r, f = kr + dr, kf + df
        step = 1
        while 0 <= r < 8 and 0 <= f < 8:
            p = board[r * 8 + f]
            if p:
                if p == opp_b or p == opp_q or (step == 1 and p == opp_k):
                    return True
                break
            r += dr
            f += df
            step += 1

    return False


def is_tactical_uci(board, uci: str) -> bool:
    if len(uci) != 4:
        return True
    ff = ord(uci[0]) - 97
    fr = ord(uci[1]) - 49
    tf = ord(uci[2]) - 97
    tr = ord(uci[3]) - 49
    if not (0 <= ff < 8 and 0 <= fr < 8 and 0 <= tf < 8 and 0 <= tr < 8):
        return True
    from_sq = fr * 8 + ff
    to_sq = tr * 8 + tf
    if board[to_sq] != 0:
        return True
    piece = board[from_sq]
    if (piece == 1 or piece == 9) and ff != tf:
        return True
    return False


def convert_epd_to_bin(epd_path: str, out_path: str, max_positions: int = 0):
    t0 = time.time()
    chunk = np.empty(200_000, dtype=RECORD_DTYPE)
    chunk_n = 0
    total = 0

    with open(epd_path, "r", encoding="utf-8") as fin, open(out_path, "wb") as fout:
        for line in fin:
            if not line or line[0] == "#":
                continue
            parsed = parse_epd_line(line)
            if parsed is None:
                continue
            feats, stm, score_w, wdl_code = parsed
            n = len(feats)
            row = chunk[chunk_n]
            row["feats"][:n] = feats
            if n < 32:
                row["feats"][n:] = 65535
            row["count"] = n
            row["stm"] = stm
            row["score_white"] = score_w
            row["wdl_code"] = wdl_code
            row["pad"] = 0
            chunk_n += 1
            total += 1
            if chunk_n == len(chunk):
                fout.write(chunk[:chunk_n].tobytes())
                chunk_n = 0
                if total % 1_000_000 == 0:
                    print(f"  Converted {total:,} positions ({time.time() - t0:.1f}s)...", flush=True)
            if max_positions > 0 and total >= max_positions:
                break
        if chunk_n > 0:
            fout.write(chunk[:chunk_n].tobytes())

    print(f"Done: {total:,} positions -> {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB in {time.time() - t0:.1f}s)")


def stream_lichess_to_bin(
    out_path: str,
    max_positions: int,
    url: str = LICHESS_EVAL_URL,
    stride: int = 4,
    min_depth: int = 12,
    max_cp: int = 1200,
    quiet_only: bool = True,
):
    import zstandard as zstd

    t0 = time.time()
    chunk = np.empty(200_000, dtype=RECORD_DTYPE)
    chunk_n = 0
    total = 0
    seen = 0
    parsed_n = 0
    skipped_depth = 0
    skipped_cp = 0
    skipped_check = 0
    skipped_tactical = 0

    print(
        f"Streaming Lichess CC0 evals from {url} "
        f"(target={max_positions:,}, stride={stride}, min_depth={min_depth}, "
        f"max_cp={max_cp}, quiet_only={quiet_only})...",
        flush=True,
    )
    req = urllib.request.Request(url, headers={"User-Agent": "AegisChess-NNUE-Trainer/2.0"})
    dctx = zstd.ZstdDecompressor()
    with urllib.request.urlopen(req, timeout=60) as resp, \
         dctx.stream_reader(resp) as zstream, \
         io.TextIOWrapper(zstream, encoding="utf-8") as text_in, \
         open(out_path, "wb") as fout:
        for line in text_in:
            if not line:
                continue
            seen += 1
            if stride > 1 and (seen % stride) != 0:
                continue
            parsed_n += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            fen = obj.get("fen")
            evals = obj.get("evals")
            if not fen or not evals:
                continue
            best = max(evals, key=lambda e: e.get("depth", 0))
            if best.get("depth", 0) < min_depth:
                skipped_depth += 1
                continue
            pvs = best.get("pvs")
            if not pvs:
                continue
            pv = pvs[0]
            if "mate" in pv or "cp" not in pv:
                skipped_cp += 1
                continue
            score_w = int(pv["cp"])
            if abs(score_w) > max_cp:
                skipped_cp += 1
                continue

            parts = fen.split()
            if len(parts) < 2:
                continue
            stm = 0 if parts[1] == "w" else 1
            parsed_board = parse_board_with_kings(parts[0])
            if parsed_board is None:
                continue
            feats, board, wk_sq, bk_sq = parsed_board

            if quiet_only:
                if is_in_check(board, wk_sq if stm == 0 else bk_sq, stm):
                    skipped_check += 1
                    continue
                pv_line = pv.get("line", "")
                if not pv_line:
                    skipped_tactical += 1
                    continue
                first_uci = pv_line.split(" ", 1)[0]
                if is_tactical_uci(board, first_uci):
                    skipped_tactical += 1
                    continue

            n = len(feats)
            row = chunk[chunk_n]
            row["feats"][:n] = feats
            if n < 32:
                row["feats"][n:] = 65535
            row["count"] = n
            row["stm"] = stm
            row["score_white"] = score_w
            row["wdl_code"] = 255
            row["pad"] = 0
            chunk_n += 1
            total += 1
            if chunk_n == len(chunk):
                fout.write(chunk[:chunk_n].tobytes())
                chunk_n = 0
                if total % 1_000_000 == 0:
                    dt = time.time() - t0
                    print(
                        f"  Streamed {total:,} / {max_positions:,} quiet pos "
                        f"(seen={seen:,}, {total / dt:,.0f} pos/s, {dt:.1f}s)...",
                        flush=True,
                    )
            if total >= max_positions:
                break
        if chunk_n > 0:
            fout.write(chunk[:chunk_n].tobytes())

    print(
        f"Done: {total:,} quiet Lichess positions (seen={seen:,}, parsed={parsed_n:,}, "
        f"skip_depth={skipped_depth:,}, skip_cp={skipped_cp:,}, skip_chk={skipped_check:,}, "
        f"skip_tac={skipped_tactical:,}) -> {out_path} "
        f"({os.path.getsize(out_path) / 1e6:.1f} MB in {time.time() - t0:.1f}s)",
        flush=True,
    )


class MultiMemmapDataset:
    def __init__(self, paths, fmt: str = "auto"):
        if fmt == "auto":
            if all(p.endswith(".data") for p in paths):
                fmt = "bullet"
            elif all(os.path.getsize(p) % 32 == 0 and os.path.getsize(p) % 70 != 0 for p in paths):
                fmt = "bullet"
            else:
                fmt = "aegis"
        self.fmt = fmt
        self.dtype = BULLET_DTYPE if fmt == "bullet" else RECORD_DTYPE
        rec_sz = self.dtype.itemsize
        for p in paths:
            sz = os.path.getsize(p)
            if sz == 0 or (sz % rec_sz) != 0:
                raise ValueError(f"Shard {p} size {sz} is not a positive multiple of {rec_sz} bytes ({fmt} format)")
        self.shards = [np.memmap(p, dtype=self.dtype, mode="r") for p in paths]
        self.lengths = np.array([len(s) for s in self.shards], dtype=np.int64)
        self.cum_ends = np.cumsum(self.lengths)
        self.starts = self.cum_ends - self.lengths
        self.total = int(self.cum_ends[-1])

    def __len__(self):
        return self.total

    def __getitem__(self, indices: np.ndarray):
        if len(self.shards) == 1:
            return self.shards[0][indices]
        shard_ids = np.searchsorted(self.cum_ends, indices, side="right")
        out = np.empty(len(indices), dtype=self.dtype)
        for sid in range(len(self.shards)):
            mask = (shard_ids == sid)
            if np.any(mask):
                out[mask] = self.shards[sid][indices[mask] - self.starts[sid]]
        return out


def export_nnue(model, out_path: str, num_kb: int, hidden_sz: int, arch: str, l1_size: int = L1_SIZE, eval_scale: float = 1.0):
    import torch

    is_deep = arch in ("pairwise_l1", "pairwise_l1_psqt")
    has_psqt = (arch == "pairwise_l1_psqt")

    with torch.no_grad():
        ft_shared = model.ft_shared.weight[:BASE_IN_SZ].detach().cpu().numpy()        # (768, hidden_sz)
        ft_res = model.ft_res.weight[:num_kb * BASE_IN_SZ].detach().cpu().numpy()     # (num_kb * 768, hidden_sz)
        ft_b = model.ft_b.detach().cpu().numpy()                                      # (hidden_sz,)
        out_b = model.out_b.detach().cpu().numpy()                                    # (8,)
        if is_deep:
            l1_w = model.l1_w.detach().cpu().numpy()                                  # (8, l1_size, hidden_sz)
            l1_b = model.l1_b.detach().cpu().numpy()                                  # (8, l1_size)
            l2_w = model.l2_w.detach().cpu().numpy()                                  # (8, l1_size)
            skip_w = model.skip_w.detach().cpu().numpy()                              # (8, hidden_sz)
        else:
            out_w = model.out_w.detach().cpu().numpy()                                # (8, out_in)
        if has_psqt:
            psqt_shared = model.psqt_shared.weight[:BASE_IN_SZ].detach().cpu().numpy()        # (768, 8)
            psqt_res = model.psqt_res.weight[:num_kb * BASE_IN_SZ].detach().cpu().numpy()     # (num_kb * 768, 8)

    ft_baked = np.empty((num_kb * BASE_IN_SZ, hidden_sz), dtype=np.float32)
    for kb in range(num_kb):
        s = kb * BASE_IN_SZ
        ft_baked[s:s + BASE_IN_SZ] = ft_shared + ft_res[s:s + BASE_IN_SZ]

    q_ft_w = np.clip(np.rint(ft_baked * QA), -32000, 32000).astype("<i2")
    q_ft_b = np.clip(np.rint(ft_b * QA), -32000, 32000).astype("<i2")

    if is_deep:
        q_l1_w = np.clip(np.rint(l1_w * QB), -127, 127).astype("<i1")
        q_l1_b = np.rint(l1_b * Q_ACT * QB).astype("<i4")
        q_l2_w = np.clip(np.rint(l2_w * eval_scale * QB), -512, 512).astype("<i2")
        q_skip_w = np.clip(np.rint(skip_w * eval_scale * QB), -512, 512).astype("<i2")
        q_out_b = np.rint(out_b * eval_scale * Q_ACT * QB).astype("<i4")
        magic = b"AEGISNN6" if has_psqt else b"AEGISNN5"
        with open(out_path, "wb") as f:
            f.write(magic)
            f.write(struct.pack("<IIIII", num_kb, BASE_IN_SZ, hidden_sz, l1_size, OUT_BUCKETS))
            f.write(q_ft_w.tobytes())
            f.write(q_ft_b.tobytes())
            if has_psqt:
                psqt_baked = np.empty((num_kb * BASE_IN_SZ, OUT_BUCKETS), dtype=np.float32)
                for kb in range(num_kb):
                    s = kb * BASE_IN_SZ
                    psqt_baked[s:s + BASE_IN_SZ] = psqt_shared + psqt_res[s:s + BASE_IN_SZ]
                q_psqt_w = np.clip(np.rint(psqt_baked * eval_scale * Q_PSQT), -32000, 32000).astype("<i2")
                f.write(q_psqt_w.tobytes())
            f.write(q_l1_w.tobytes())
            f.write(q_l1_b.tobytes())
            f.write(q_l2_w.tobytes())
            f.write(q_skip_w.tobytes())
            f.write(q_out_b.tobytes())
    else:
        q_out_w = np.clip(np.rint(out_w * QB), -127, 127).astype("<i2")
        q_out_b = np.rint(out_b * QA * QB).astype("<i4")
        magic = b"AEGISNN4" if arch == "pairwise" else b"AEGISNN3"
        with open(out_path, "wb") as f:
            f.write(magic)
            f.write(struct.pack("<IIII", num_kb, BASE_IN_SZ, hidden_sz, OUT_BUCKETS))
            f.write(q_ft_w.tobytes())
            f.write(q_ft_b.tobytes())
            f.write(q_out_w.tobytes())
            f.write(q_out_b.tobytes())

    l1_tag = f", l1={l1_size}" if is_deep else ""
    print(f"Exported {magic.decode()} ({num_kb}x{BASE_IN_SZ}->{hidden_sz}{l1_tag}, {arch}) -> {out_path} "
          f"({os.path.getsize(out_path):,} bytes)", flush=True)


def train_gpu(args):
    from concurrent.futures import ThreadPoolExecutor
    from collections import deque
    import torch
    import torch.nn as nn

    hidden_sz = args.hidden
    l1_size = args.l1_size
    is_deep = args.arch in ("pairwise_l1", "pairwise_l1_psqt")
    has_psqt = (args.arch == "pairwise_l1_psqt")
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(
        f"=== AegisChess GPU NNUE Trainer | Device: {device} | kb={args.kb} | hidden={hidden_sz} "
        f"| l1={l1_size} | arch={args.arch} | loss_p={args.loss_power} | sched={args.lr_schedule} "
        f"| swa={args.swa_epochs} | workers={args.workers} ===",
        flush=True,
    )

    data = MultiMemmapDataset(args.data, fmt=args.format)
    n_total = len(data)
    for p, ln in zip(args.data, data.lengths):
        print(f"  Shard: {p} ({int(ln):,} positions, fmt={data.fmt})", flush=True)
    print(f"Total mapped: {n_total:,} positions ({data.fmt} format)", flush=True)

    # Use sequential chunk-streamed superbatch mode for large datasets (>300M) or when --positions-per-epoch is set.
    # Reads contiguous 65,536-position (~2 MB) chunks sequentially into a ~128 MB RAM window and shuffles in RAM,
    # eliminating random 4 KB disk page faults across 32 GB of memmapped shards.
    BLOCK_SZ = 64
    CHUNK_BLOCKS = 1024                  # 65,536 positions = 2.0 MiB sequential read per chunk (Bullet)
    CHUNK_SZ = CHUNK_BLOCKS * BLOCK_SZ
    use_superbatch = (args.positions_per_epoch > 0) or (n_total > 300_000_000)
    val_records_ram = None
    seq_chunks = None
    chunks_per_epoch = 0
    if use_superbatch:
        seq_chunks = []
        for sid, shard in enumerate(data.shards):
            s_len = len(shard)
            g_start = int(data.starts[sid])
            for loc0 in range(0, s_len, CHUNK_SZ):
                loc1 = min(s_len, loc0 + CHUNK_SZ)
                n_blk = (loc1 - loc0) // BLOCK_SZ
                if n_blk > 0:
                    seq_chunks.append((sid, loc0, loc0 + n_blk * BLOCK_SZ, g_start + loc0))
        seq_chunks = np.array(seq_chunks, dtype=np.int64)  # (N_chunks, 4)

        def _chunk_val_mask(g_pos0: int, n_pos: int):
            b0 = g_pos0 // BLOCK_SZ
            nb = n_pos // BLOCK_SZ
            b_ids = np.arange(b0, b0 + nb, dtype=np.uint64)
            h = b_ids * np.uint64(0x9E3779B97F4A7C15)
            h ^= (h >> np.uint64(30))
            return np.repeat((h % np.uint64(10)) == 0, BLOCK_SZ)

        # Preload validation set sequentially into RAM (~64 MB for 2M Bullet records)
        val_cap = args.val_positions if args.val_positions > 0 else 2_000_000
        val_parts = []
        val_got = 0
        stride_c = max(1, len(seq_chunks) // max(1, (val_cap // (CHUNK_SZ // 10)) + 4))
        for cid in range(0, len(seq_chunks), stride_c):
            sid, loc0, loc1, g0 = seq_chunks[cid]
            buf = np.array(data.shards[sid][loc0:loc1], copy=True)
            vmask = _chunk_val_mask(int(g0), len(buf))
            vsub = buf[vmask]
            if len(vsub) > 0:
                need = val_cap - val_got
                if len(vsub) > need:
                    vsub = vsub[:need]
                val_parts.append(vsub)
                val_got += len(vsub)
                if val_got >= val_cap:
                    break
        val_records_ram = np.concatenate(val_parts) if val_parts else np.empty(0, dtype=data.dtype)
        val_idx = np.arange(len(val_records_ram), dtype=np.int64)
        train_idx = None
        pos_per_epoch = args.positions_per_epoch if args.positions_per_epoch > 0 else 100_000_000
        approx_train_per_chunk = int(CHUNK_SZ * 0.9)
        chunks_per_epoch = max(1, min(len(seq_chunks), (pos_per_epoch + approx_train_per_chunk - 1) // approx_train_per_chunk))
        eff_train_pos = chunks_per_epoch * approx_train_per_chunk
        print(
            f"Sequential chunk-streamed superbatch: {len(seq_chunks):,} chunks ({CHUNK_SZ:,} pos/chunk) "
            f"| {chunks_per_epoch:,} chunks/epoch (~{eff_train_pos:,} train pos) "
            f"| {len(val_records_ram):,} val cached in RAM ({val_records_ram.nbytes / 1e6:.1f} MB)",
            flush=True,
        )
    else:
        # Game-level 90/10 split matching C++ trainer (chunks of 64 positions hashed by golden ratio)
        gids = (np.arange(n_total, dtype=np.uint64) // BLOCK_SZ)
        h = gids * np.uint64(0x9E3779B97F4A7C15)
        h ^= (h >> np.uint64(30))
        is_val = (h % np.uint64(10)) == 0
        val_idx = np.nonzero(is_val)[0]
        train_idx = np.nonzero(~is_val)[0]
        if args.val_positions > 0 and len(val_idx) > args.val_positions:
            step = max(1, len(val_idx) // args.val_positions)
            val_idx = val_idx[::step][:args.val_positions]
        train_blocks = None
        blocks_per_epoch = 0
        eff_train_pos = len(train_idx)
        print(f"Game-level split: {len(train_idx):,} train / {len(val_idx):,} val", flush=True)

    class AegisNNUE(nn.Module):
        def __init__(self, num_kb: int, hid: int, arch: str, l1_sz: int = L1_SIZE):
            super().__init__()
            self.num_kb = num_kb
            self.hid = hid
            self.arch = arch
            self.l1_sz = l1_sz
            self.is_deep = arch in ("pairwise_l1", "pairwise_l1_psqt")
            self.has_psqt = (arch == "pairwise_l1_psqt")
            self.ft_shared = nn.EmbeddingBag(BASE_IN_SZ + 1, hid, mode="sum", padding_idx=BASE_IN_SZ)
            self.ft_res = nn.EmbeddingBag(num_kb * BASE_IN_SZ + 1, hid, mode="sum", padding_idx=num_kb * BASE_IN_SZ)
            self.ft_b = nn.Parameter(torch.full((hid,), 0.05))
            self.out_b = nn.Parameter(torch.zeros(OUT_BUCKETS))

            nn.init.normal_(self.ft_shared.weight[:BASE_IN_SZ], 0.0, 0.06)
            nn.init.zeros_(self.ft_shared.weight[BASE_IN_SZ:])
            nn.init.zeros_(self.ft_res.weight)

            if self.is_deep:
                self.l1_w = nn.Parameter(torch.empty(OUT_BUCKETS, l1_sz, hid))
                self.l1_b = nn.Parameter(torch.zeros(OUT_BUCKETS, l1_sz))
                self.l2_w = nn.Parameter(torch.empty(OUT_BUCKETS, l1_sz))
                self.skip_w = nn.Parameter(torch.empty(OUT_BUCKETS, hid))
                nn.init.normal_(self.l1_w, 0.0, 1.0 / math.sqrt(hid))
                nn.init.normal_(self.l2_w, 0.0, 0.25)
                nn.init.normal_(self.skip_w, 0.0, 0.05)
            else:
                out_in = hid if arch == "pairwise" else (2 * hid)
                self.out_w = nn.Parameter(torch.empty(OUT_BUCKETS, out_in))
                nn.init.normal_(self.out_w, 0.0, 0.05)

            if self.has_psqt:
                self.psqt_shared = nn.EmbeddingBag(BASE_IN_SZ + 1, OUT_BUCKETS, mode="sum", padding_idx=BASE_IN_SZ)
                self.psqt_res = nn.EmbeddingBag(num_kb * BASE_IN_SZ + 1, OUT_BUCKETS, mode="sum", padding_idx=num_kb * BASE_IN_SZ)
                nn.init.zeros_(self.psqt_shared.weight)
                nn.init.zeros_(self.psqt_res.weight)

        def forward(self, us_base, us_kb_feat, th_base, th_kb_feat, buckets):
            us = self.ft_shared(us_base) + self.ft_res(us_kb_feat) + self.ft_b
            th = self.ft_shared(th_base) + self.ft_res(th_kb_feat) + self.ft_b
            us = torch.clamp(us, 0.0, 1.0)
            th = torch.clamp(th, 0.0, 1.0)
            if self.is_deep:
                half = self.hid // 2
                act = torch.cat([us[:, :half] * us[:, half:], th[:, :half] * th[:, half:]], dim=1)
                z1 = torch.zeros((act.shape[0], self.l1_sz), device=act.device, dtype=act.dtype)
                for b_idx in range(OUT_BUCKETS):
                    m = (buckets == b_idx)
                    if m.any():
                        z1[m] = nn.functional.linear(act[m], self.l1_w[b_idx], self.l1_b[b_idx]).to(z1.dtype)
                h1 = torch.clamp(z1, 0.0, 1.0)
                l2_out = ((h1 * h1) * self.l2_w[buckets]).sum(dim=1)
                skip_out = (act * self.skip_w[buckets]).sum(dim=1)
                out = l2_out + skip_out + self.out_b[buckets]
                if self.has_psqt:
                    psqt_us = self.psqt_shared(us_base) + self.psqt_res(us_kb_feat)
                    psqt_th = self.psqt_shared(th_base) + self.psqt_res(th_kb_feat)
                    row_idx = torch.arange(buckets.shape[0], device=buckets.device)
                    psqt_out = 0.5 * (psqt_us[row_idx, buckets] - psqt_th[row_idx, buckets])
                    out = out + psqt_out
                return out
            if self.arch == "pairwise":
                half = self.hid // 2
                act = torch.cat([us[:, :half] * us[:, half:], th[:, :half] * th[:, half:]], dim=1)
            else:
                act = torch.cat([us * us, th * th], dim=1)
            w = self.out_w[buckets]
            b = self.out_b[buckets]
            return (act * w).sum(dim=1) + b

    model = AegisNNUE(args.kb, hidden_sz, args.arch, l1_size).to(device)
    main_params = [model.ft_shared.weight, model.ft_b, model.out_b]
    res_params = [model.ft_res.weight]
    if is_deep:
        main_params += [model.l1_w, model.l1_b, model.l2_w, model.skip_w]
    else:
        main_params += [model.out_w]
    if has_psqt:
        main_params.append(model.psqt_shared.weight)
        res_params.append(model.psqt_res.weight)
    optimizer = torch.optim.AdamW([
        {"params": main_params, "lr": args.lr, "weight_decay": 1e-4},
        {"params": res_params, "lr": args.lr * 0.5, "weight_decay": 1e-3},
    ])

    start_epoch = 1
    best_val = float("inf")
    best_state = None
    swa_sum = None
    swa_count = 0
    block_cursor = 0
    block_pass = 0

    if args.resume_pt and os.path.exists(args.resume_pt):
        ckpt = torch.load(args.resume_pt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val = float(ckpt.get("best_val", float("inf")))
        best_state = ckpt.get("best_state", None)
        swa_sum = ckpt.get("swa_sum", None)
        swa_count = int(ckpt.get("swa_count", 0))
        block_cursor = int(ckpt.get("block_cursor", 0))
        block_pass = int(ckpt.get("block_pass", 0))
        print(f"Resumed checkpoint {args.resume_pt} at epoch {start_epoch} (best_val_mse={best_val:.6f})", flush=True)

    pad_base = BASE_IN_SZ
    pad_kb = args.kb * BASE_IN_SZ
    pin_mem = (device.type == "cuda")

    def prepare_batch_cpu(batch_or_indices):
        if isinstance(batch_or_indices, np.ndarray) and batch_or_indices.dtype == data.dtype:
            batch = batch_or_indices
        else:
            batch = data[batch_or_indices]
        B = len(batch)
        if data.fmt == "bullet":
            bits = np.unpackbits(batch["occ_bytes"], axis=1, bitorder="little")  # (B, 64)
            counts = bits.sum(axis=1, dtype=np.int32)
            rows, sqs = np.nonzero(bits)
            row_starts = np.empty(B, dtype=np.int64)
            row_starts[0] = 0
            if B > 1:
                np.cumsum(counts[:-1], out=row_starts[1:])
            pidx = np.arange(len(rows), dtype=np.int64) - np.repeat(row_starts, counts)

            pcs = batch["pcs"]
            nibbles = np.empty((B, 32), dtype=np.uint8)
            nibbles[:, 0::2] = pcs & 0x0F
            nibbles[:, 1::2] = pcs >> 4
            nib = nibbles[rows, pidx]
            col = (nib >> 3).astype(np.int32)
            pt = (nib & 7).astype(np.int32)
            stm_feat = col * 384 + pt * 64 + sqs.astype(np.int32)

            wf = np.full((B, 32), 65535, dtype=np.int32)
            wf[rows, pidx] = stm_feat
            valid = wf < 768

            us_k_mask = (wf >= 320) & (wf < 384)
            th_k_mask = (wf >= 704) & (wf < 768)
            us_ksq = np.where(us_k_mask, wf - 320, 0).max(axis=1)
            th_ksq_stm = np.where(th_k_mask, wf - 704, 0).max(axis=1)

            us_kb_id = king_bucket_np(us_ksq, False, args.kb)
            th_kb_id = king_bucket_np(th_ksq_stm, True, args.kb)
            us_m = np.where((us_ksq & 7) < 4, 7, 0)[:, None]
            th_m = np.where((th_ksq_stm & 7) < 4, 7, 0)[:, None]

            bf = np.where(wf < 384, wf + 384, wf - 384) ^ 56
            us_base = np.where(valid, wf ^ us_m, pad_base)
            th_base = np.where(valid, bf ^ th_m, pad_base)
            us_kb = np.where(valid, us_kb_id[:, None] * BASE_IN_SZ + us_base, pad_kb)
            th_kb = np.where(valid, th_kb_id[:, None] * BASE_IN_SZ + th_base, pad_kb)

            buckets = np.clip((counts.astype(np.int64) - 2) // 4, 0, OUT_BUCKETS - 1)
            score_stm = np.clip(batch["score"].astype(np.float32), -2000.0, 2000.0)
            wdl_stm = np.clip(batch["result"].astype(np.float32), 0.0, 2.0) * 0.5
            target = (1.0 - args.wdl) / (1.0 + np.exp(-score_stm / K_SCALE)) + args.wdl * wdl_stm
        else:
            wf = batch["feats"].astype(np.int32)  # (B, 32), 65535 = pad
            valid = wf < 768
            wk_mask = (wf >= 320) & (wf < 384)
            bk_mask = (wf >= 704) & (wf < 768)
            wk_sq = np.where(wk_mask, wf - 320, 0).max(axis=1)
            bk_sq = np.where(bk_mask, wf - 704, 0).max(axis=1)

            w_kb = king_bucket_np(wk_sq, False, args.kb)
            b_kb = king_bucket_np(bk_sq, True, args.kb)
            w_m = np.where((wk_sq & 7) < 4, 7, 0)[:, None]
            b_m = np.where((bk_sq & 7) < 4, 7, 0)[:, None]

            bf = np.where(wf < 384, wf + 384, wf - 384) ^ 56
            wf_m = np.where(valid, wf ^ w_m, pad_base)
            bf_m = np.where(valid, bf ^ b_m, pad_base)

            wf_kb = np.where(valid, w_kb[:, None] * BASE_IN_SZ + wf_m, pad_kb)
            bf_kb = np.where(valid, b_kb[:, None] * BASE_IN_SZ + bf_m, pad_kb)

            stm = batch["stm"].astype(np.bool_)[:, None]
            us_base = np.where(stm, bf_m, wf_m)
            th_base = np.where(stm, wf_m, bf_m)
            us_kb = np.where(stm, bf_kb, wf_kb)
            th_kb = np.where(stm, wf_kb, bf_kb)

            buckets = np.clip((batch["count"].astype(np.int64) - 2) // 4, 0, OUT_BUCKETS - 1)
            score_w = batch["score_white"].astype(np.float32)
            score_stm = np.where(batch["stm"] == 0, score_w, -score_w)
            has_wdl = batch["wdl_code"] <= 2
            wdl_w = np.where(has_wdl, batch["wdl_code"].astype(np.float32) * 0.5, 0.5)
            wdl_stm = np.where(batch["stm"] == 0, wdl_w, 1.0 - wdl_w)
            eff_wdl = np.where(has_wdl, args.wdl, 0.0)
            target = (1.0 - eff_wdl) / (1.0 + np.exp(-score_stm / K_SCALE)) + eff_wdl * wdl_stm

        tensors = (
            torch.from_numpy(us_base),
            torch.from_numpy(us_kb),
            torch.from_numpy(th_base),
            torch.from_numpy(th_kb),
            torch.from_numpy(buckets),
            torch.from_numpy(target.astype(np.float32)),
        )
        if pin_mem:
            tensors = tuple(t.pin_memory() for t in tensors)
        return B, tensors

    def iter_batches(pool, all_indices: np.ndarray, batch_size: int):
        n = len(all_indices)
        if pool is None:
            for i in range(0, n, batch_size):
                bs, tensors = prepare_batch_cpu(all_indices[i:i + batch_size])
                yield bs, tuple(t.to(device, non_blocking=True) for t in tensors)
            return
        max_inflight = max(2, args.workers * 2)
        q = deque()
        pos = 0
        while pos < n and len(q) < max_inflight:
            q.append(pool.submit(prepare_batch_cpu, all_indices[pos:pos + batch_size]))
            pos += batch_size
        while q:
            bs, tensors = q.popleft().result()
            if pos < n:
                q.append(pool.submit(prepare_batch_cpu, all_indices[pos:pos + batch_size]))
                pos += batch_size
            yield bs, tuple(t.to(device, non_blocking=True) for t in tensors)

    def iter_ram_records(pool, records: np.ndarray, batch_size: int):
        n = len(records)
        if pool is None:
            for i in range(0, n, batch_size):
                bs, tensors = prepare_batch_cpu(records[i:i + batch_size])
                yield bs, tuple(t.to(device, non_blocking=True) for t in tensors)
            return
        max_inflight = max(2, args.workers * 2)
        q = deque()
        pos = 0
        while pos < n and len(q) < max_inflight:
            q.append(pool.submit(prepare_batch_cpu, records[pos:pos + batch_size]))
            pos += batch_size
        while q:
            bs, tensors = q.popleft().result()
            if pos < n:
                q.append(pool.submit(prepare_batch_cpu, records[pos:pos + batch_size]))
                pos += batch_size
            yield bs, tuple(t.to(device, non_blocking=True) for t in tensors)

    def iter_seq_chunk_batches(pool, chunk_ids: np.ndarray, batch_size: int, ep_rng):
        # Read 64 sequential ~2 MB chunks (~3.8M train records = ~120 MB RAM), shuffle in RAM, yield from RAM
        win_chunks = 64
        for w0 in range(0, len(chunk_ids), win_chunks):
            cids = chunk_ids[w0:w0 + win_chunks]
            parts = []
            for cid in cids:
                sid, loc0, loc1, g0 = seq_chunks[int(cid)]
                buf = np.array(data.shards[int(sid)][int(loc0):int(loc1)], copy=True)
                vmask = _chunk_val_mask(int(g0), len(buf))
                parts.append(buf[~vmask])
            win_rec = np.concatenate(parts)
            del parts
            perm = ep_rng.permutation(len(win_rec))
            win_rec = win_rec[perm]
            del perm
            yield from iter_ram_records(pool, win_rec, batch_size)

    loss_power = float(args.loss_power)

    def compute_loss(pred, tgt):
        diff = torch.abs(pred - tgt)
        if loss_power == 2.0:
            return (diff * diff).mean()
        return (diff.clamp_min(1e-7) ** loss_power).mean()

    def lr_at_step(step: int, total_steps: int, warmup_steps: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        rem_steps = max(1, total_steps - warmup_steps)
        prog = min(1.0, max(0.0, float(step - warmup_steps) / float(rem_steps)))
        min_frac = 0.03
        if args.lr_schedule == "wsd":
            stable_frac = 0.65
            if prog < stable_frac:
                return args.lr
            decay_prog = (prog - stable_frac) / max(1e-6, 1.0 - stable_frac)
            return args.lr * (min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * decay_prog)))
        return args.lr * (min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def eval_val(pool):
        model.eval()
        tot_mse = 0.0
        tot_p = 0.0
        tot_n = 0
        with torch.no_grad():
            val_iter = iter_ram_records(pool, val_records_ram, args.batch) if val_records_ram is not None else iter_batches(pool, val_idx, args.batch)
            for bs, (ub, uk, tb, tk, bkt, tgt) in val_iter:
                out = model(ub, uk, tb, tk, bkt)
                pred = torch.sigmoid(out * (SCALE / K_SCALE))
                diff = torch.abs(pred - tgt)
                tot_mse += (diff * diff).sum().item()
                tot_p += (diff.clamp_min(1e-7) ** loss_power).sum().item()
                tot_n += bs
        denom = max(1, tot_n)
        return tot_mse / denom, tot_p / denom

    rng = np.random.default_rng(args.seed)
    use_amp = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    steps_per_epoch = (eff_train_pos + args.batch - 1) // args.batch
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = int(round(args.warmup_epochs * steps_per_epoch))
    global_step = (start_epoch - 1) * steps_per_epoch
    swa_start_epoch = args.epochs - args.swa_epochs + 1 if args.swa_epochs > 0 else (args.epochs + 1)

    shuffled_chunks = None
    if use_superbatch:
        pass_rng = np.random.default_rng(args.seed + block_pass * 10007)
        shuffled_chunks = pass_rng.permutation(len(seq_chunks))

    pool = ThreadPoolExecutor(max_workers=args.workers) if args.workers > 0 else None
    try:
        for ep in range(start_epoch, args.epochs + 1):
            t_ep = time.time()
            model.train()
            tr_loss = 0.0
            tr_n = 0
            cur_lr = args.lr

            if use_superbatch:
                need = chunks_per_epoch
                picked = []
                while need > 0:
                    avail = len(shuffled_chunks) - block_cursor
                    if avail <= 0:
                        block_pass += 1
                        block_cursor = 0
                        pass_rng = np.random.default_rng(args.seed + block_pass * 10007)
                        shuffled_chunks = pass_rng.permutation(len(seq_chunks))
                        avail = len(shuffled_chunks)
                    take = min(need, avail)
                    picked.append(shuffled_chunks[block_cursor:block_cursor + take])
                    block_cursor += take
                    need -= take
                ep_chunks = picked[0] if len(picked) == 1 else np.concatenate(picked)
                batch_iter = iter_seq_chunk_batches(pool, ep_chunks, args.batch, rng)
            else:
                perm = rng.permutation(train_idx)
                batch_iter = iter_batches(pool, perm, args.batch)

            for bs, (ub, uk, tb, tk, bkt, tgt) in batch_iter:
                cur_lr = lr_at_step(global_step, total_steps, warmup_steps)
                optimizer.param_groups[0]["lr"] = cur_lr
                optimizer.param_groups[1]["lr"] = cur_lr * 0.5
                global_step += 1

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = model(ub, uk, tb, tk, bkt)
                    pred = torch.sigmoid(out * (SCALE / K_SCALE))
                    loss = compute_loss(pred, tgt)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

                with torch.no_grad():
                    model.ft_shared.weight[:BASE_IN_SZ].clamp_(-1.98, 1.98)
                    model.ft_res.weight[:pad_kb].clamp_(-1.25, 1.25)
                    model.ft_b.clamp_(-1.98, 1.98)
                    if is_deep:
                        model.l1_w.clamp_(-1.98, 1.98)
                        model.l1_b.clamp_(-3.98, 3.98)
                        model.l2_w.clamp_(-7.98, 7.98)
                        model.skip_w.clamp_(-7.98, 7.98)
                    else:
                        model.out_w.clamp_(-1.98, 1.98)
                    if has_psqt:
                        model.psqt_shared.weight[:BASE_IN_SZ].clamp_(-15.0, 15.0)
                        model.psqt_res.weight[:pad_kb].clamp_(-15.0, 15.0)
                    model.out_b.clamp_(-3.98, 3.98)

                tr_loss += loss.item() * bs
                tr_n += bs

            val_mse, val_p = eval_val(pool)
            improved = val_mse < best_val
            if improved:
                best_val = val_mse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                export_nnue(model, args.out, args.kb, hidden_sz, args.arch, l1_size, eval_scale=args.eval_scale)

            if ep >= swa_start_epoch:
                if swa_sum is None:
                    swa_sum = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
                else:
                    for k, v in model.state_dict().items():
                        swa_sum[k].add_(v.detach().cpu().float())
                swa_count += 1

            if args.save_pt:
                torch.save({
                    "epoch": ep,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_val": best_val,
                    "best_state": best_state,
                    "swa_sum": swa_sum,
                    "swa_count": swa_count,
                    "block_cursor": block_cursor,
                    "block_pass": block_pass,
                }, args.save_pt)

            dt = time.time() - t_ep
            pos_s = tr_n / max(1e-3, dt)
            print(
                f"Epoch {ep:3d}/{args.epochs} | lr={cur_lr:.6f} | train_p={tr_loss / max(1, tr_n):.6f} "
                f"| val_mse={val_mse:.6f} | val_p={val_p:.6f}{' *' if improved else ''}"
                f"{' [SWA]' if ep >= swa_start_epoch else ''} | {dt:.1f}s ({pos_s / 1e6:.2f}M pos/s)",
                flush=True,
            )

        if swa_sum is not None and swa_count >= 2:
            swa_state = {k: (v / float(swa_count)).to(dtype=model.state_dict()[k].dtype) for k, v in swa_sum.items()}
            model.load_state_dict(swa_state)
            swa_mse, swa_p = eval_val(pool)
            print(f"SWA ({swa_count} epochs) | val_mse={swa_mse:.6f} | val_p={swa_p:.6f} (best single={best_val:.6f})", flush=True)
            if swa_mse <= best_val:
                best_val = swa_mse
                best_state = swa_state
                print("SWA beat best single epoch -> exporting SWA weights!", flush=True)

        if best_state is not None:
            model.load_state_dict(best_state)
            export_nnue(model, args.out, args.kb, hidden_sz, args.arch, l1_size, eval_scale=args.eval_scale)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def main():
    p = argparse.ArgumentParser(description="AegisChess PyTorch GPU NNUE Trainer")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert", help="Convert .epd dataset to compact binary .bin")
    c.add_argument("--epd", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--max", type=int, default=0)

    s = sub.add_parser("stream-lichess", help="Stream Lichess CC0 evals (.jsonl.zst) into .bin")
    s.add_argument("--out", default="lichess_quiet_30m.bin")
    s.add_argument("--max", type=int, default=30_000_000)
    s.add_argument("--stride", type=int, default=4, help="Sample every Nth line before JSON parsing")
    s.add_argument("--min-depth", type=int, default=12, help="Minimum Stockfish eval depth")
    s.add_argument("--max-cp", type=int, default=1200, help="Maximum |centipawns| to keep")
    s.add_argument("--no-quiet-filter", action="store_true", help="Disable in-check/capture/promotion filtering")
    s.add_argument("--url", default=LICHESS_EVAL_URL)

    t = sub.add_parser("train", help="Train NNUE on GPU and export .nnue")
    t.add_argument("--data", nargs="+", required=True, help="One or more .bin (Aegis 70B) or .data (Bullet 32B) shards")
    t.add_argument("--format", choices=["auto", "aegis", "bullet"], default="auto", help="Shard binary record format")
    t.add_argument("--kb", type=int, choices=[4, 8, 16], default=16)
    t.add_argument("--hidden", type=int, choices=[128, 256, 512, 768, 1024], default=512)
    t.add_argument("--l1-size", type=int, choices=[16, 32], default=16)
    t.add_argument("--arch", choices=["screlu", "pairwise", "pairwise_l1", "pairwise_l1_psqt"], default="pairwise")
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--positions-per-epoch", type=int, default=0, help="Positions per superbatch epoch (0=all, auto=100M when >300M total)")
    t.add_argument("--val-positions", type=int, default=0, help="Cap validation positions for fast eval (0=all, auto=2M in superbatch mode)")
    t.add_argument("--batch", type=int, default=16384)
    t.add_argument("--lr", type=float, default=0.0012)
    t.add_argument("--lr-schedule", choices=["wsd", "cosine"], default="wsd")
    t.add_argument("--warmup-epochs", type=float, default=1.0)
    t.add_argument("--loss-power", type=float, default=2.5, help="WDL error exponent (2.5 standard for NNUE)")
    t.add_argument("--swa-epochs", type=int, default=4, help="Average weights over final N epochs (0 to disable)")
    t.add_argument("--workers", type=int, default=4, help="Background CPU prefetch threads for batch prep")
    t.add_argument("--wdl", type=float, default=0.10)
    t.add_argument("--eval-scale", type=float, default=1.0, help="Output head multiplier on export (e.g. 0.45 for Bullet S2 Leela cp calibration)")
    t.add_argument("--seed", type=int, default=2026)
    t.add_argument("--save-pt", default="", help="Optional PyTorch checkpoint path for resume")
    t.add_argument("--resume-pt", default="", help="Resume training from a saved .pt checkpoint")
    t.add_argument("--out", default="aegis-v11.nnue")

    args = p.parse_args()
    if args.cmd == "convert":
        convert_epd_to_bin(args.epd, args.out, args.max)
    elif args.cmd == "stream-lichess":
        stream_lichess_to_bin(
            args.out,
            args.max,
            args.url,
            stride=args.stride,
            min_depth=args.min_depth,
            max_cp=args.max_cp,
            quiet_only=(not args.no_quiet_filter),
        )
    else:
        train_gpu(args)


if __name__ == "__main__":
    main()
