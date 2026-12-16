#!/usr/bin/env python3
"""
Automated SPSA Search Parameter Tuner for AegisChess.
Uses ./aegis-tune (-DAEGIS_TUNE) and ./tools/bin/fastchess.
"""

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time


def load_params(engine_bin: str):
    proc = subprocess.run(
        [engine_bin],
        input="spsa\nquit\n",
        text=True,
        capture_output=True,
        check=True,
    )
    params = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line or "," not in line:
            continue
        parts = line.split(",")
        if len(parts) != 5:
            continue
        name, val, mn, mx, step = parts
        params.append({
            "name": name.strip(),
            "val": float(val),
            "init": float(val),
            "min": float(mn),
            "max": float(mx),
            "step": float(step),
        })
    return params


def run_match(fastchess_bin, engine_bin, openings, plus_opts, minus_opts, rounds, tc, concurrency, hash_mb):
    cmd = [
        fastchess_bin,
        "-engine", f"cmd={engine_bin}", "name=Plus", f"option.Hash={hash_mb}", "option.OwnBook=false",
    ]
    for k, v in plus_opts.items():
        cmd.append(f"option.{k}={v}")

    cmd += [
        "-engine", f"cmd={engine_bin}", "name=Minus", f"option.Hash={hash_mb}", "option.OwnBook=false",
    ]
    for k, v in minus_opts.items():
        cmd.append(f"option.{k}={v}")

    cmd += [
        "-each", f"tc={tc}",
        "-rounds", str(rounds),
        "-repeat",
        "-concurrency", str(concurrency),
        "-openings", f"file={openings}", "format=epd", "order=random",
        "-recover",
    ]

    proc = subprocess.run(cmd, text=True, capture_output=True)
    out = proc.stdout + "\n" + proc.stderr

    # Parse: Games: 12, Wins: 4, Losses: 2, Draws: 6, Points: 7.0 (58.33 %)
    m = re.search(r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+)", out)
    if not m:
        # Fallback: parse Score of Plus vs Minus: W - L - D
        m2 = re.search(r"Score of Plus vs Minus:\s*(\d+)\s*-\s*(\d+)\s*-\s*(\d+)", out)
        if not m2:
            print("WARNING: Could not parse fastchess output:\n", out[-600:], file=sys.stderr)
            return 0, 0, 0
        w, l, d = int(m2.group(1)), int(m2.group(2)), int(m2.group(3))
        return w, l, d

    w, l, d = int(m.group(2)), int(m.group(3)), int(m.group(4))
    return w, l, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="./aegis-tune")
    ap.add_argument("--fastchess", default="./tools/bin/fastchess")
    ap.add_argument("--openings", default="./books/UHO_Lichess_4852_v1.epd")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=6, help="Opening pairs per iter (2*rounds games)")
    ap.add_argument("--tc", default="1.2+0.02")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--hash", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--state", default="tools/spsa_state.json")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    params = load_params(args.engine)
    if not params:
        print("ERROR: No SPSA parameters returned by", args.engine, file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(params)} tunable parameters from {args.engine}.")
    print(f"Running {args.iters} SPSA iterations x {2 * args.rounds} games @ tc={args.tc}, concurrency={args.concurrency}")

    A = 0.1 * args.iters
    t0 = time.time()

    for k in range(args.iters):
        c_scale = 1.0 / ((k + 1) ** 0.101)
        lr_k = args.lr * (((1.0 + A) / (k + 1.0 + A)) ** 0.602)

        deltas = [1.0 if rng.random() < 0.5 else -1.0 for _ in params]
        plus_opts = {}
        minus_opts = {}
        for p, d in zip(params, deltas):
            ck = max(1.0, p["step"] * c_scale)
            pv = int(round(max(p["min"], min(p["max"], p["val"] + ck * d))))
            mv = int(round(max(p["min"], min(p["max"], p["val"] - ck * d))))
            if pv == mv:
                pv = int(round(max(p["min"], min(p["max"], p["val"] + d))))
                mv = int(round(max(p["min"], min(p["max"], p["val"] - d))))
            plus_opts[p["name"]] = pv
            minus_opts[p["name"]] = mv

        w, l, dr = run_match(
            args.fastchess, args.engine, args.openings,
            plus_opts, minus_opts, args.rounds, args.tc, args.concurrency, args.hash
        )
        total = w + l + dr
        if total == 0:
            continue
        net_score = (w - l) / float(total)  # in [-1.0, +1.0]

        for p, d in zip(params, deltas):
            delta_val = lr_k * p["step"] * net_score * d
            p["val"] = max(p["min"], min(p["max"], p["val"] + delta_val))

        elapsed = time.time() - t0
        if (k + 1) % 5 == 0 or k == 0 or k == args.iters - 1:
            print(
                f"Iter {k+1:3d}/{args.iters} | +{w} -{l} ={dr} (net={net_score:+.3f}) | "
                f"lr={lr_k:.3f} c={c_scale:.3f} | {elapsed:.1f}s",
                flush=True,
            )

        with open(args.state, "w") as f:
            json.dump({"iter": k + 1, "params": params}, f, indent=2)

    print("\n=== Final SPSA Tuned Parameters ===")
    for p in params:
        iv = int(round(p["init"]))
        fv = int(round(p["val"]))
        diff = fv - iv
        print(f"  {p['name']:22s}: {iv:5d} -> {fv:5d}  ({diff:+d})")


if __name__ == "__main__":
    main()
