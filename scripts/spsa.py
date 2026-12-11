#!/usr/bin/env python3
"""
Automated SPSA search parameter tuner for AegisChess using fastchess.

Usage:
    make tune
    python3 scripts/spsa.py --iters 200 --games 16 --tc 4+0.04 --concurrency 4
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import match as uci_match


def load_params_from_engine(engine_bin: str):
    proc = subprocess.run(
        [engine_bin],
        input="spsa\nquit\n",
        text=True,
        capture_output=True,
        check=True,
    )
    params = []
    for line in proc.stdout.splitlines():
        parts = line.strip().split(",")
        if len(parts) == 5:
            name, val, mn, mx, step = parts
            params.append(
                {
                    "name": name,
                    "val": float(val),
                    "default": int(val),
                    "min": float(mn),
                    "max": float(mx),
                    "step": float(step),
                }
            )
    if not params:
        raise RuntimeError(
            f"No SPSA parameters returned by {engine_bin}. Did you build with `make tune`?"
        )
    return params


def run_fastchess_batch(
    fastchess_bin: str,
    engine_bin: str,
    book_path: str,
    tc: str,
    fixed_nodes: int,
    games: int,
    concurrency: int,
    hash_mb: int,
    plus_opts: dict,
    minus_opts: dict,
):
    rounds = max(1, games // 2)
    book_fmt = "pgn" if book_path.endswith(".pgn") else "epd"

    cmd = [
        fastchess_bin,
        "-engine",
        f"cmd={engine_bin}",
        "name=Plus",
    ]
    for k, v in plus_opts.items():
        cmd.append(f"option.{k}={v}")

    cmd += [
        "-engine",
        f"cmd={engine_bin}",
        "name=Minus",
    ]
    for k, v in minus_opts.items():
        cmd.append(f"option.{k}={v}")

    each_args = [
        "-each",
        f"tc={'inf' if fixed_nodes > 0 else tc}",
        f"option.Hash={hash_mb}",
        "option.Threads=1",
        "option.OwnBook=false",
    ]
    if fixed_nodes > 0:
        each_args.append(f"nodes={fixed_nodes}")

    cmd += each_args + [
        "-openings",
        f"file={book_path}",
        f"format={book_fmt}",
        "order=random",
        "-rounds",
        str(rounds),
        "-repeat",
        "-concurrency",
        str(concurrency),
        "-draw",
        "movenumber=40",
        "movecount=8",
        "score=10",
        "-resign",
        "movecount=3",
        "score=600",
        "-recover",
    ]

    proc = subprocess.run(cmd, text=True, capture_output=True)
    output = proc.stdout + "\n" + proc.stderr

    # Parse: Games: 16, Wins: 5, Losses: 3, Draws: 8, Points: 9.0 (56.25 %)
    m = re.search(
        r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+)",
        output,
    )
    if not m:
        raise RuntimeError(f"Failed to parse fastchess output:\n{output[-1200:]}")
    total, wins, losses, draws = map(int, m.groups())
    return total, wins, losses, draws


def run_internal_batch(
    engine_bin: str,
    movetime_ms: int,
    fixed_nodes: int,
    games: int,
    concurrency: int,
    hash_mb: int,
    plus_opts: dict,
    minus_opts: dict,
):
    pairs = max(1, games // 2)
    base_opts = [f"Hash={hash_mb}", "Threads=1", "OwnBook=false"]
    opts_a = base_opts + [f"{k}={v}" for k, v in plus_opts.items()]
    opts_b = base_opts + [f"{k}={v}" for k, v in minus_opts.items()]
    openings = [random.choice(uci_match.OPENINGS) for _ in range(pairs)]

    def play_pair(opening):
        ea = uci_match.UCIEngineProc(engine_bin, opts_a)
        eb = uci_match.UCIEngineProc(engine_bin, opts_b)
        w = l = d = 0
        try:
            r1 = uci_match.play_game(ea, eb, opening, movetime_ms, fixed_nodes=fixed_nodes)
            if r1 == 1:
                w += 1
            elif r1 == -1:
                l += 1
            else:
                d += 1
            r2 = uci_match.play_game(eb, ea, opening, movetime_ms, fixed_nodes=fixed_nodes)
            if r2 == -1:
                w += 1
            elif r2 == 1:
                l += 1
            else:
                d += 1
        finally:
            ea.close()
            eb.close()
        return w, l, d

    wins = losses = draws = 0
    workers = max(1, min(concurrency, pairs))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for w, l, d in ex.map(play_pair, openings):
            wins += w
            losses += l
            draws += d
    return wins + losses + draws, wins, losses, draws


def print_macro_block(params):
    print("\n// Copy into include/search_params.hpp:")
    print("#define AEGIS_SEARCH_PARAMS(X) \\")
    for i, p in enumerate(params):
        suffix = " \\" if i + 1 < len(params) else ""
        print(
            f"    X({p['name']:<20s}, {int(round(p['val'])):4d}, "
            f"{int(p['min']):4d}, {int(p['max']):5d}, {int(p['step']):3d}){suffix}"
        )


def main():
    parser = argparse.ArgumentParser(description="SPSA Search Parameter Tuner for AegisChess")
    parser.add_argument("--engine", default=str(REPO_ROOT / "aegis-tune"))
    parser.add_argument("--fastchess", default=str(REPO_ROOT / "tools/bin/fastchess"))
    parser.add_argument("--internal", action="store_true", help="Use built-in zero-dependency Python UCI runner")
    parser.add_argument("--book", default=str(REPO_ROOT / "books/8moves_v3.pgn"))
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--games", type=int, default=16, help="Paired games per iteration (even)")
    parser.add_argument("--tc", default="4+0.04")
    parser.add_argument("--movetime", type=int, default=40, help="Movetime (ms) for internal runner when --nodes=0")
    parser.add_argument("--nodes", type=int, default=0, help="Fixed nodes/move (overrides --tc/--movetime)")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--hash", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=0.602)
    parser.add_argument("--gamma", type=float, default=0.101)
    parser.add_argument("--lr", type=float, default=0.15, help="Base learning rate multiplier")
    parser.add_argument("--state", default=str(REPO_ROOT / "spsa_state.json"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", default="", help="Comma-separated subset of parameter names to tune")
    args = parser.parse_args()

    random.seed(args.seed)

    if args.resume and os.path.exists(args.state):
        with open(args.state, "r") as f:
            state = json.load(f)
        params = state["params"]
        start_iter = state["iter"] + 1
        print(f"Resuming SPSA from iteration {start_iter} ({args.state})")
    else:
        params = load_params_from_engine(args.engine)
        start_iter = 1
        print(f"Loaded {len(params)} tunable parameters from {args.engine}")

    only_set = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    active_params = [p for p in params if only_set is None or p["name"] in only_set]
    if only_set is not None:
        print(f"Tuning focused subset ({len(active_params)} params): {[p['name'] for p in active_params]}")

    A = 0.1 * args.iters

    for k in range(start_iter, args.iters + 1):
        c_scale = 1.0 / (k ** args.gamma)
        a_scale = args.lr * ((A + 1.0) ** args.alpha) / ((A + k) ** args.alpha)

        deltas = {}
        plus_opts = {}
        minus_opts = {}

        for p in active_params:
            d = 1 if random.random() < 0.5 else -1
            deltas[p["name"]] = d
            c_i = max(1.0, p["step"] * c_scale)
            v_plus = int(round(max(p["min"], min(p["max"], p["val"] + c_i * d))))
            v_minus = int(round(max(p["min"], min(p["max"], p["val"] - c_i * d))))
            if v_plus == v_minus:
                v_plus = int(round(max(p["min"], min(p["max"], p["val"] + d))))
                v_minus = int(round(max(p["min"], min(p["max"], p["val"] - d))))
            plus_opts[p["name"]] = v_plus
            minus_opts[p["name"]] = v_minus

        use_internal = args.internal or not (os.path.isfile(args.fastchess) or shutil.which(args.fastchess))
        if use_internal:
            total, wins, losses, draws = run_internal_batch(
                args.engine,
                args.movetime,
                args.nodes,
                args.games,
                args.concurrency,
                args.hash,
                plus_opts,
                minus_opts,
            )
        else:
            total, wins, losses, draws = run_fastchess_batch(
                args.fastchess,
                args.engine,
                args.book,
                args.tc,
                args.nodes,
                args.games,
                args.concurrency,
                args.hash,
                plus_opts,
                minus_opts,
            )

        # Normalized score differential in [-1, +1]
        score_diff = (wins - losses) / max(1, total)

        for p in active_params:
            d = deltas[p["name"]]
            step_update = a_scale * p["step"] * score_diff * d
            p["val"] = max(p["min"], min(p["max"], p["val"] + step_update))

        print(
            f"[Iter {k:4d}/{args.iters}] +{wins} -{losses} ={draws} "
            f"(diff={score_diff:+.3f}, c={c_scale:.3f}, a={a_scale:.4f})",
            flush=True,
        )

        with open(args.state, "w") as f:
            json.dump({"iter": k, "params": params}, f, indent=2)

    print_macro_block(params)


if __name__ == "__main__":
    main()
