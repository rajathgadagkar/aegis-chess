#!/usr/bin/env python3
"""Zero-dependency parallel UCI head-to-head match runner for AegisChess."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import subprocess
import threading

OPENINGS = [
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4"],
    ["e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "d7d6"],
    ["e2e4", "e7e5", "b1c3", "g8f6", "f2f4", "d7d5"],
    ["e2e4", "e7e5", "f2f4", "e5f4", "g1f3", "g7g5"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "b1c3", "g8f6"],
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4"],
    ["e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4"],
    ["e2e4", "c7c5", "g1f3", "e7e6", "d2d4", "c5d4"],
    ["e2e4", "c7c5", "c2c3", "g8f6", "e4e5", "f6d5"],
    ["e2e4", "c7c5", "b1c3", "b8c6", "g2g3", "g7g6"],
    ["e2e4", "c7c5", "g1f3", "b8c6", "f1b5", "g7g6"],
    ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6"],
    ["e2e4", "e7e6", "d2d4", "d7d5", "b1d2", "c7c5"],
    ["e2e4", "e7e6", "d2d4", "d7d5", "e4e5", "c7c5"],
    ["e2e4", "e7e6", "d2d4", "d7d5", "e4d5", "e6d5"],
    ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4"],
    ["e2e4", "c7c6", "d2d4", "d7d5", "e4e5", "c8f5"],
    ["e2e4", "c7c6", "d2d4", "d7d5", "e4d5", "c6d5"],
    ["e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5"],
    ["e2e4", "g8f6", "e4e5", "f6d5", "d2d4", "d7d6"],
    ["e2e4", "d7d6", "d2d4", "g8f6", "b1c3", "g7g6"],
    ["e2e4", "g7g6", "d2d4", "f8g7", "b1c3", "d7d6"],
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"],
    ["d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6"],
    ["d2d4", "d7d5", "c2c4", "d5c4", "g1f3", "g8f6"],
    ["d2d4", "d7d5", "g1f3", "g8f6", "c1f4", "e7e6"],
    ["d2d4", "d7d5", "c1f4", "g8f6", "e2e3", "c7c5"],
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7"],
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5"],
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"],
    ["d2d4", "g8f6", "c2c4", "e7e6", "g1f3", "b7b6"],
    ["d2d4", "g8f6", "c2c4", "e7e6", "g2g3", "d7d5"],
    ["d2d4", "g8f6", "c2c4", "c7c5", "d4d5", "e7e6"],
    ["d2d4", "g8f6", "c2c4", "c7c5", "d4d5", "b7b5"],
    ["d2d4", "g8f6", "c1g5", "d7d5", "e2e3", "c7c5"],
    ["d2d4", "f7f5", "g2g3", "g8f6", "f1g2", "e7e6"],
    ["d2d4", "e7e6", "c2c4", "f8b4", "c1d2", "d8e7"],
    ["c2c4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6"],
    ["c2c4", "c7c5", "b1c3", "b8c6", "g2g3", "g7g6"],
    ["c2c4", "g8f6", "b1c3", "e7e6", "e2e4", "d7d5"],
    ["c2c4", "e7e6", "g1f3", "d7d5", "d2d4", "g8f6"],
    ["g1f3", "d7d5", "g2g3", "g8f6", "f1g2", "c7c6"],
    ["g1f3", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7"],
    ["g1f3", "d7d5", "d2d4", "g8f6", "c2c4", "e7e6"],
    ["g1f3", "c7c5", "c2c4", "b8c6", "b1c3", "g8f6"],
    ["b2b3", "e7e5", "c1b2", "b8c6", "e2e3", "g8f6"],
    ["f2f4", "d7d5", "g1f3", "g8f6", "e2e3", "g7g6"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "g8f6"],
    ["e2e4", "c7c5", "g1f3", "d7d6", "f1b5", "c8d7"],
    ["d2d4", "g8f6", "c2c4", "d7d6", "b1c3", "e7e5"],
    ["e2e4", "b7b6", "d2d4", "c8b7", "f1d3", "e7e6"],
    ["d2d4", "d7d5", "c2c4", "e7e6", "g1f3", "c7c5"],
    ["e2e4", "e7e5", "g1f3", "d7d6", "d2d4", "e5d4"],
    ["e2e4", "c7c5", "d2d4", "c5d4", "c2c3", "d4c3"],
    ["d2d4", "g8f6", "g1f3", "e7e6", "c1g5", "h7h6"],
    ["c2c4", "c7c5", "g1f3", "g8f6", "d2d4", "c5d4"],
    ["g1f3", "d7d5", "c2c4", "d5d4", "b2b4", "f7f6"],
]


class UCIEngineProc:
    def __init__(self, path, options=None):
        self.proc = subprocess.Popen(
            [path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.send("uci")
        self.wait_for("uciok")
        for opt in (options or []):
            if "=" in opt:
                k, v = opt.split("=", 1)
                self.send(f"setoption name {k} value {v}")
        self.send("isready")
        self.wait_for("readyok")

    def send(self, cmd):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def wait_for(self, token):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Engine exited unexpectedly")
            if line.strip().startswith(token):
                return line.strip()

    def new_game(self):
        self.send("ucinewgame")
        self.send("isready")
        self.wait_for("readyok")

    def best_move(self, moves, movetime_ms, fixed_nodes=0):
        pos_cmd = "position startpos"
        if moves:
            pos_cmd += " moves " + " ".join(moves)
        self.send(pos_cmd)
        if fixed_nodes > 0:
            self.send(f"go nodes {fixed_nodes}")
        else:
            self.send(f"go movetime {movetime_ms}")
        last_score = None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Engine crashed during search")
            s = line.strip()
            if s.startswith("info ") and " score " in s:
                parts = s.split()
                idx = parts.index("score")
                if idx + 2 < len(parts):
                    last_score = (parts[idx + 1], int(parts[idx + 2]))
            elif s.startswith("bestmove "):
                mv = s.split()[1]
                return mv, last_score

    def close(self):
        try:
            self.send("quit")
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


def play_game(eng_w, eng_b, opening, movetime_ms, max_plies=220, fixed_nodes=0):
    eng_w.new_game()
    eng_b.new_game()
    moves = list(opening)
    high_eval_streak = 0
    low_eval_streak = 0
    draw_eval_streak = 0

    for ply in range(max_plies):
        white_to_move = (len(moves) % 2) == 0
        eng = eng_w if white_to_move else eng_b
        mv, score = eng.best_move(moves, movetime_ms, fixed_nodes=fixed_nodes)
        if mv == "0000" or mv == "(none)":
            if score and score[0] == "mate":
                return -1 if white_to_move else 1
            return 0

        if score:
            kind, val = score
            white_cp = (val if white_to_move else -val) if kind == "cp" else (
                (10000 if val > 0 else -10000) * (1 if white_to_move else -1)
            )
            if kind == "mate" and abs(val) == 1:
                return 1 if (val > 0) == white_to_move else -1
            if white_cp >= 700:
                high_eval_streak += 1
                low_eval_streak = 0
                draw_eval_streak = 0
            elif white_cp <= -700:
                low_eval_streak += 1
                high_eval_streak = 0
                draw_eval_streak = 0
            elif ply >= 70 and abs(white_cp) <= 10:
                draw_eval_streak += 1
                high_eval_streak = 0
                low_eval_streak = 0
            else:
                high_eval_streak = 0
                low_eval_streak = 0
                draw_eval_streak = 0

            if high_eval_streak >= 6:
                return 1
            if low_eval_streak >= 6:
                return -1
            if draw_eval_streak >= 14:
                return 0

        moves.append(mv)
    return 0


def elo_stats(wins, draws, losses):
    total = wins + draws + losses
    if total == 0:
        return 0.0, 0.0, 0.0, 50.0
    p = (wins + 0.5 * draws) / total
    w_f = wins / total
    d_f = draws / total
    l_f = losses / total
    var = w_f * (1.0 - p) ** 2 + d_f * (0.5 - p) ** 2 + l_f * (0.0 - p) ** 2
    se = math.sqrt(max(var, 1e-12) / total)
    z = (p - 0.5) / se
    los = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))) * 100.0

    def to_elo(s):
        s = min(max(s, 1e-6), 1.0 - 1e-6)
        return -400.0 * math.log10(1.0 / s - 1.0)

    elo = to_elo(p)
    elo_lo = to_elo(p - 1.96 * se)
    elo_hi = to_elo(p + 1.96 * se)
    err = 0.5 * (elo_hi - elo_lo)
    return p, elo, err, los


def main():
    parser = argparse.ArgumentParser(description="Run parallel UCI head-to-head match")
    parser.add_argument("engine_a", help="Path to new engine binary")
    parser.add_argument("engine_b", help="Path to baseline engine binary")
    parser.add_argument("--games", type=int, default=200, help="Total games (even number)")
    parser.add_argument("--movetime", type=int, default=50, help="Time per move in ms")
    parser.add_argument("--nodes", type=int, default=0, help="Fixed nodes per move (overrides --movetime)")
    parser.add_argument("--concurrency", type=int, default=6, help="Concurrent game pairs")
    parser.add_argument("--opt-a", action="append", default=[], help="UCI option for engine A (Name=Value)")
    parser.add_argument("--opt-b", action="append", default=[], help="UCI option for engine B (Name=Value)")
    args = parser.parse_args()

    pairs = max(1, args.games // 2)
    conc = max(1, min(args.concurrency, pairs))

    lock = threading.Lock()
    wins = draws = losses = 0
    next_pair = 0

    def worker():
        nonlocal wins, draws, losses, next_pair
        ea = UCIEngineProc(args.engine_a, args.opt_a)
        eb = UCIEngineProc(args.engine_b, args.opt_b)
        try:
            while True:
                with lock:
                    if next_pair >= pairs:
                        return
                    p_idx = next_pair
                    next_pair += 1

                opening = OPENINGS[p_idx % len(OPENINGS)]
                r1 = play_game(ea, eb, opening, args.movetime, fixed_nodes=args.nodes)
                r2 = play_game(eb, ea, opening, args.movetime, fixed_nodes=args.nodes)

                dw = (1 if r1 == 1 else 0) + (1 if r2 == -1 else 0)
                dl = (1 if r1 == -1 else 0) + (1 if r2 == 1 else 0)
                dd = 2 - dw - dl

                with lock:
                    wins += dw
                    draws += dd
                    losses += dl
                    done = wins + draws + losses
                    if done % 20 == 0 or done == pairs * 2:
                        p, elo, err, los = elo_stats(wins, draws, losses)
                        print(
                            f"Games: {done}/{pairs * 2} | +{wins} ={draws} -{losses} "
                            f"| {p * 100:.1f}% | {elo:+.1f} ± {err:.1f} Elo | LOS {los:.1f}%",
                            flush=True,
                        )
        finally:
            ea.close()
            eb.close()

    with ThreadPoolExecutor(max_workers=conc) as pool:
        futs = [pool.submit(worker) for _ in range(conc)]
        for f in as_completed(futs):
            f.result()

    p, elo, err, los = elo_stats(wins, draws, losses)
    print(
        f"\nFinal Result (New vs Base): +{wins} ={draws} -{losses} "
        f"({p * 100:.1f}%, {elo:+.1f} ± {err:.1f} Elo, LOS {los:.1f}%)"
    )


if __name__ == "__main__":
    main()
