#!/usr/bin/env python3
"""
PyTorch GPU NNUE Trainer for AegisChess (Google Colab Pro L4 / A100 / T4).

Supports:
  - Converting .epd ("FEN | score_white | wdl_white") to compact binary shards (.bin).
  - Streaming Lichess CC0 Stockfish evaluations (.jsonl.zst) directly into .bin.
  - Training (kb x 768 -> 256|512)x2 -> 8 networks on CUDA GPUs across one or more
    memmapped .bin shards with factorized shared + per-king-bucket FT weights.
  - Exporting bit-exact quantized AEGISNN3 (SCReLU) or AEGISNN4 (Pairwise u0*u1)
    binary .nnue files directly compatible with AegisChess src/nnue.cpp.

Usage:
  python3 tools/train_nnue_gpu.py convert --epd data/gen8/gen8_all_sf19.epd --out gen8.bin
  python3 tools/train_nnue_gpu.py stream-lichess --max 50000000 --out lichess_50m.bin
  python3 tools/train_nnue_gpu.py train --data gen8.bin lichess_50m.bin --kb 8 --hidden 256 --arch pairwise --epochs 12 --out aegis-v9.nnue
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
QA = 255
QB = 64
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


def stream_lichess_to_bin(out_path: str, max_positions: int, url: str = LICHESS_EVAL_URL):
    import zstandard as zstd

    t0 = time.time()
    chunk = np.empty(200_000, dtype=RECORD_DTYPE)
    chunk_n = 0
    total = 0
    seen = 0

    print(f"Streaming Lichess CC0 evals from {url} (target {max_positions:,} positions)...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "AegisChess-NNUE-Trainer/1.0"})
    dctx = zstd.ZstdDecompressor()
    with urllib.request.urlopen(req, timeout=60) as resp, \
         dctx.stream_reader(resp) as zstream, \
         io.TextIOWrapper(zstream, encoding="utf-8") as text_in, \
         open(out_path, "wb") as fout:
        for line in text_in:
            if not line:
                continue
            seen += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            fen = obj.get("fen")
            evals = obj.get("evals")
            if not fen or not evals:
                continue
            parts = fen.split()
            if len(parts) < 2:
                continue
            feats = encode_board_str(parts[0])
            if feats is None or len(feats) < 4:
                continue
            best = max(evals, key=lambda e: e.get("depth", 0))
            pvs = best.get("pvs")
            if not pvs:
                continue
            pv = pvs[0]
            if "mate" in pv:
                score_w = 2000 if pv["mate"] > 0 else -2000
            elif "cp" in pv:
                score_w = max(-2000, min(2000, int(pv["cp"])))
            else:
                continue

            stm = 0 if parts[1] == "w" else 1
            wdl_f = 1.0 / (1.0 + math.exp(-score_w / K_SCALE))
            wdl_code = 2 if wdl_f > 0.75 else (0 if wdl_f < 0.25 else 1)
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
                    dt = time.time() - t0
                    print(f"  Streamed {total:,} / {max_positions:,} positions ({total / dt:,.0f} pos/s, {dt:.1f}s)...", flush=True)
            if total >= max_positions:
                break
        if chunk_n > 0:
            fout.write(chunk[:chunk_n].tobytes())

    print(f"Done: {total:,} Lichess positions (from {seen:,} lines) -> {out_path} "
          f"({os.path.getsize(out_path) / 1e6:.1f} MB in {time.time() - t0:.1f}s)", flush=True)


class MultiMemmapDataset:
    def __init__(self, paths):
        self.shards = [np.memmap(p, dtype=RECORD_DTYPE, mode="r") for p in paths]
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
        out = np.empty(len(indices), dtype=RECORD_DTYPE)
        for sid in range(len(self.shards)):
            mask = (shard_ids == sid)
            if np.any(mask):
                out[mask] = self.shards[sid][indices[mask] - self.starts[sid]]
        return out


def export_nnue(model, out_path: str, num_kb: int, hidden_sz: int, arch: str):
    import torch

    with torch.no_grad():
        ft_shared = model.ft_shared.weight[:BASE_IN_SZ].detach().cpu().numpy()        # (768, hidden_sz)
        ft_res = model.ft_res.weight[:num_kb * BASE_IN_SZ].detach().cpu().numpy()     # (num_kb * 768, hidden_sz)
        ft_b = model.ft_b.detach().cpu().numpy()                                      # (hidden_sz,)
        out_w = model.out_w.detach().cpu().numpy()                                    # (8, out_in)
        out_b = model.out_b.detach().cpu().numpy()                                    # (8,)

    ft_baked = np.empty((num_kb * BASE_IN_SZ, hidden_sz), dtype=np.float32)
    for kb in range(num_kb):
        s = kb * BASE_IN_SZ
        ft_baked[s:s + BASE_IN_SZ] = ft_shared + ft_res[s:s + BASE_IN_SZ]

    q_ft_w = np.clip(np.rint(ft_baked * QA), -32000, 32000).astype("<i2")
    q_ft_b = np.clip(np.rint(ft_b * QA), -32000, 32000).astype("<i2")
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

    print(f"Exported {magic.decode()} ({num_kb}x{BASE_IN_SZ}->{hidden_sz}, {arch}) -> {out_path} "
          f"({os.path.getsize(out_path):,} bytes)", flush=True)


def train_gpu(args):
    import torch
    import torch.nn as nn

    hidden_sz = args.hidden
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"=== AegisChess GPU NNUE Trainer | Device: {device} | kb={args.kb} | hidden={hidden_sz} | arch={args.arch} ===", flush=True)

    data = MultiMemmapDataset(args.data)
    n_total = len(data)
    for p, ln in zip(args.data, data.lengths):
        print(f"  Shard: {p} ({int(ln):,} positions)", flush=True)
    print(f"Total mapped: {n_total:,} positions", flush=True)

    # Game-level 90/10 split matching C++ trainer (chunks of 64 positions hashed by golden ratio)
    gids = (np.arange(n_total, dtype=np.uint64) // 64)
    h = gids * np.uint64(0x9E3779B97F4A7C15)
    h ^= (h >> np.uint64(30))
    is_val = (h % np.uint64(10)) == 0
    val_idx = np.nonzero(is_val)[0]
    train_idx = np.nonzero(~is_val)[0]
    print(f"Game-level split: {len(train_idx):,} train / {len(val_idx):,} val", flush=True)

    class AegisNNUE(nn.Module):
        def __init__(self, num_kb: int, hid: int, arch: str):
            super().__init__()
            self.num_kb = num_kb
            self.hid = hid
            self.arch = arch
            self.ft_shared = nn.EmbeddingBag(BASE_IN_SZ + 1, hid, mode="sum", padding_idx=BASE_IN_SZ)
            self.ft_res = nn.EmbeddingBag(num_kb * BASE_IN_SZ + 1, hid, mode="sum", padding_idx=num_kb * BASE_IN_SZ)
            self.ft_b = nn.Parameter(torch.full((hid,), 0.05))
            out_in = hid if arch == "pairwise" else (2 * hid)
            self.out_w = nn.Parameter(torch.empty(OUT_BUCKETS, out_in))
            self.out_b = nn.Parameter(torch.zeros(OUT_BUCKETS))

            nn.init.normal_(self.ft_shared.weight[:BASE_IN_SZ], 0.0, 0.06)
            nn.init.zeros_(self.ft_shared.weight[BASE_IN_SZ:])
            nn.init.zeros_(self.ft_res.weight)
            nn.init.normal_(self.out_w, 0.0, 0.05)

        def forward(self, us_base, us_kb_feat, th_base, th_kb_feat, buckets):
            us = self.ft_shared(us_base) + self.ft_res(us_kb_feat) + self.ft_b
            th = self.ft_shared(th_base) + self.ft_res(th_kb_feat) + self.ft_b
            us = torch.clamp(us, 0.0, 1.0)
            th = torch.clamp(th, 0.0, 1.0)
            if self.arch == "pairwise":
                half = self.hid // 2
                act = torch.cat([us[:, :half] * us[:, half:], th[:, :half] * th[:, half:]], dim=1)
            else:
                act = torch.cat([us * us, th * th], dim=1)
            w = self.out_w[buckets]
            b = self.out_b[buckets]
            return (act * w).sum(dim=1) + b

    model = AegisNNUE(args.kb, hidden_sz, args.arch).to(device)
    optimizer = torch.optim.AdamW([
        {"params": [model.ft_shared.weight, model.ft_b, model.out_w, model.out_b], "lr": args.lr, "weight_decay": 1e-4},
        {"params": [model.ft_res.weight], "lr": args.lr * 0.5, "weight_decay": 1e-3},
    ])

    pad_base = BASE_IN_SZ
    pad_kb = args.kb * BASE_IN_SZ

    def prepare_batch(indices: np.ndarray):
        batch = data[indices]
        wf = batch["feats"].astype(np.int32)  # (B, 32), 65535 = pad
        valid = wf < 768
        # Extract king squares from White king (320..383) and Black king (704..767)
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
        wdl_w = batch["wdl_code"].astype(np.float32) * 0.5
        wdl_stm = np.where(batch["stm"] == 0, wdl_w, 1.0 - wdl_w)
        target = (1.0 - args.wdl) / (1.0 + np.exp(-score_stm / K_SCALE)) + args.wdl * wdl_stm

        return (
            torch.from_numpy(us_base).to(device, non_blocking=True),
            torch.from_numpy(us_kb).to(device, non_blocking=True),
            torch.from_numpy(th_base).to(device, non_blocking=True),
            torch.from_numpy(th_kb).to(device, non_blocking=True),
            torch.from_numpy(buckets).to(device, non_blocking=True),
            torch.from_numpy(target.astype(np.float32)).to(device, non_blocking=True),
        )

    def eval_val():
        model.eval()
        tot_loss = 0.0
        tot_n = 0
        with torch.no_grad():
            for i in range(0, len(val_idx), args.batch):
                idx = val_idx[i:i + args.batch]
                ub, uk, tb, tk, bkt, tgt = prepare_batch(idx)
                out = model(ub, uk, tb, tk, bkt)
                pred = torch.sigmoid(out * (SCALE / K_SCALE))
                tot_loss += ((pred - tgt) ** 2).sum().item()
                tot_n += len(idx)
        return tot_loss / max(1, tot_n)

    rng = np.random.default_rng(args.seed)
    best_val = float("inf")
    best_state = None
    use_amp = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        progress = (ep - 1) / max(1, args.epochs - 1)
        cur_lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        optimizer.param_groups[0]["lr"] = cur_lr
        optimizer.param_groups[1]["lr"] = cur_lr * 0.5

        perm = rng.permutation(train_idx)
        model.train()
        tr_loss = 0.0
        tr_n = 0

        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            ub, uk, tb, tk, bkt, tgt = prepare_batch(idx)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(ub, uk, tb, tk, bkt)
                pred = torch.sigmoid(out * (SCALE / K_SCALE))
                loss = ((pred - tgt) ** 2).mean()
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
                model.out_w.clamp_(-1.98, 1.98)
                model.out_b.clamp_(-3.98, 3.98)

            tr_loss += loss.item() * len(idx)
            tr_n += len(idx)

        val_mse = eval_val()
        improved = val_mse < best_val
        if improved:
            best_val = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            export_nnue(model, args.out, args.kb, hidden_sz, args.arch)
        print(f"Epoch {ep:3d}/{args.epochs} | lr={cur_lr:.6f} | train_mse={tr_loss / tr_n:.6f} "
              f"| val_mse={val_mse:.6f}{' *' if improved else ''} | {time.time() - t_ep:.1f}s", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
        export_nnue(model, args.out, args.kb, hidden_sz, args.arch)


def main():
    p = argparse.ArgumentParser(description="AegisChess PyTorch GPU NNUE Trainer")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert", help="Convert .epd dataset to compact binary .bin")
    c.add_argument("--epd", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--max", type=int, default=0)

    s = sub.add_parser("stream-lichess", help="Stream Lichess CC0 evals (.jsonl.zst) into .bin")
    s.add_argument("--out", default="lichess_50m.bin")
    s.add_argument("--max", type=int, default=50_000_000)
    s.add_argument("--url", default=LICHESS_EVAL_URL)

    t = sub.add_parser("train", help="Train NNUE on GPU and export .nnue")
    t.add_argument("--data", nargs="+", required=True, help="One or more .bin files")
    t.add_argument("--kb", type=int, choices=[4, 8, 16], default=8)
    t.add_argument("--hidden", type=int, choices=[256, 512], default=256)
    t.add_argument("--arch", choices=["screlu", "pairwise"], default="pairwise")
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch", type=int, default=16384)
    t.add_argument("--lr", type=float, default=0.0015)
    t.add_argument("--wdl", type=float, default=0.05)
    t.add_argument("--seed", type=int, default=2026)
    t.add_argument("--out", default="aegis-v9.nnue")

    args = p.parse_args()
    if args.cmd == "convert":
        convert_epd_to_bin(args.epd, args.out, args.max)
    elif args.cmd == "stream-lichess":
        stream_lichess_to_bin(args.out, args.max, args.url)
    else:
        train_gpu(args)


if __name__ == "__main__":
    main()
