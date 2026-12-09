#!/usr/bin/env python3
"""
Multi-threaded Stockfish teacher relabeling pipeline for AegisChess NNUE training.

Reads positions in Aegis EPD format (`<fen> | <old_score_w> | <wdl_w>`),
re-evaluates each position using persistent Stockfish UCI workers at a fixed
node budget (or depth), and writes teacher-labeled EPD ready for
`./aegis-nnue-trainer --load <out.epd>`.

Usage:
    ./aegis-nnue-trainer --selfplay-net networks/aegis-v4.nnue --games 4000 \
        --nodes 5000 --threads 6 --epochs 0 --save-epd /tmp/raw.epd
    python3 tools/relabel_sf.py --in /tmp/raw.epd --out /tmp/sf_labeled.epd \
        --nodes 10000 --workers 6
"""

import argparse
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time


SCORE_CP_RE = re.compile(r"\bscore cp (-?\d+)\b")
SCORE_MATE_RE = re.compile(r"\bscore mate (-?\d+)\b")


def find_stockfish(explicit: str) -> str:
    if explicit and os.path.isfile(explicit):
        return explicit
    repo_sf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", "stockfish")
    for cand in [repo_sf, shutil.which("stockfish"), "/opt/homebrew/bin/stockfish", "/usr/local/bin/stockfish"]:
        if cand and os.path.isfile(cand):
            return cand
    raise FileNotFoundError("Stockfish binary not found. Place it in tools/bin/stockfish or install with: brew install stockfish")


class StockfishWorker:
    def __init__(self, sf_bin: str, hash_mb: int = 16):
        self.proc = subprocess.Popen(
            [sf_bin],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        self._wait_for("uciok")
        self._send(f"setoption name Hash value {hash_mb}")
        self._send("setoption name Threads value 1")
        self._send("isready")
        self._wait_for("readyok")

    def _send(self, cmd: str):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _wait_for(self, token: str):
        for line in self.proc.stdout:
            if line.strip().startswith(token):
                return

    def evaluate(self, fen: str, nodes: int, depth: int):
        self._send(f"position fen {fen}")
        if nodes > 0:
            self._send(f"go nodes {nodes}")
        else:
            self._send(f"go depth {depth}")

        last_cp = None
        is_mate = False
        for line in self.proc.stdout:
            if line.startswith("info "):
                m_cp = SCORE_CP_RE.search(line)
                if m_cp:
                    last_cp = int(m_cp.group(1))
                    is_mate = False
                else:
                    m_mate = SCORE_MATE_RE.search(line)
                    if m_mate:
                        is_mate = True
            elif line.startswith("bestmove"):
                break

        if is_mate or last_cp is None:
            return None

        # Stockfish reports score from side-to-move POV; convert to White POV
        parts = fen.split()
        stm = parts[1] if len(parts) > 1 else "w"
        return last_cp if stm == "w" else -last_cp

    def close(self):
        try:
            self._send("quit")
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


def main():
    parser = argparse.ArgumentParser(description="Multi-threaded Stockfish teacher relabeler")
    parser.add_argument("--in", dest="in_path", required=True, help="Input EPD file")
    parser.add_argument("--out", dest="out_path", required=True, help="Output teacher-labeled EPD")
    parser.add_argument("--stockfish", default="", help="Path to Stockfish binary")
    parser.add_argument("--nodes", type=int, default=10000, help="Fixed nodes per position (0 to use --depth)")
    parser.add_argument("--depth", type=int, default=10, help="Fixed depth if --nodes 0")
    parser.add_argument("--workers", type=int, default=6, help="Parallel Stockfish workers")
    parser.add_argument("--hash", type=int, default=16, help="Hash MB per worker")
    parser.add_argument("--max-cp", type=int, default=1500, help="Drop positions with |score| > max-cp")
    parser.add_argument("--limit", type=int, default=0, help="Max positions to relabel (0 = all)")
    args = parser.parse_args()

    sf_bin = find_stockfish(args.stockfish)
    print(f"Teacher: {sf_bin} | Workers: {args.workers} | Budget: "
          f"{f'{args.nodes} nodes' if args.nodes > 0 else f'depth {args.depth}'}")

    # Load input EPD lines
    jobs = []
    with open(args.in_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 2:
                continue
            fen = parts[0]
            wdl = parts[2] if len(parts) >= 3 else parts[1]
            jobs.append((fen, wdl))
            if args.limit > 0 and len(jobs) >= args.limit:
                break

    total = len(jobs)
    if total == 0:
        print("No input positions found.", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {total:,} positions from {args.in_path}")

    # Partition jobs across workers preserving contiguous game order per chunk
    out_results = [None] * total
    progress_lock = threading.Lock()
    done_count = [0]
    kept_count = [0]
    t0 = time.time()

    def worker_fn(wid: int):
        sf = StockfishWorker(sf_bin, hash_mb=args.hash)
        try:
            start = (total * wid) // args.workers
            end = (total * (wid + 1)) // args.workers
            local_done = 0
            local_kept = 0
            for idx in range(start, end):
                fen, wdl = jobs[idx]
                sc = sf.evaluate(fen, args.nodes, args.depth)
                local_done += 1
                if sc is not None and abs(sc) <= args.max_cp:
                    out_results[idx] = f"{fen} | {sc} | {wdl}\n"
                    local_kept += 1
                if local_done % 250 == 0:
                    with progress_lock:
                        done_count[0] += local_done
                        kept_count[0] += local_kept
                        d = done_count[0]
                        k = kept_count[0]
                        elapsed = max(0.1, time.time() - t0)
                        rate = d / elapsed
                        eta = (total - d) / max(1.0, rate)
                        if d % 2500 < 250 or d == total:
                            print(
                                f"  Relabeled {d:,}/{total:,} ({100.0*d/total:.1f}%) | "
                                f"kept {k:,} | {rate:.0f} pos/s | ETA {eta:.0f}s",
                                flush=True,
                            )
                    local_done = 0
                    local_kept = 0
            if local_done > 0:
                with progress_lock:
                    done_count[0] += local_done
                    kept_count[0] += local_kept
        finally:
            sf.close()

    threads = [threading.Thread(target=worker_fn, args=(i,)) for i in range(args.workers)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    written = 0
    with open(args.out_path, "w") as out:
        for line in out_results:
            if line is not None:
                out.write(line)
                written += 1

    elapsed = max(0.1, time.time() - t0)
    print(f"Done! Wrote {written:,} teacher-labeled positions to {args.out_path} "
          f"in {elapsed:.1f}s ({total/elapsed:.0f} pos/s).")


if __name__ == "__main__":
    main()
