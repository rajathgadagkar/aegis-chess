#!/usr/bin/env python3
"""Zero-dependency UCI head-to-head match runner for AegisChess."""

import argparse
import math
import subprocess
import sys

OPENINGS = [
    ["e2e4", "e7e5", "g1f3", "b8c6"],
    ["e2e4", "c7c5", "g1f3", "d7d6"],
    ["d2d4", "d7d5", "c2c4", "e7e6"],
    ["d2d4", "g8f6", "c2c4", "g7g6"],
    ["c2c4", "e7e5", "b1c3", "g8f6"],
    ["e2e4", "e7e6", "d2d4", "d7d5"],
    ["e2e4", "c7c6", "d2d4", "d7d5"],
    ["g1f3", "d7d5", "d2d4", "g8f6"],
    ["e2e4", "e7e5", "f1c4", "g8f6"],
    ["d2d4", "d7d5", "g1f3", "g8f6"],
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

    for _ in range(max_plies):
        white_to_move = (len(moves) % 2) == 0
        eng = eng_w if white_to_move else eng_b
        mv, score = eng.best_move(moves, movetime_ms, fixed_nodes=fixed_nodes)
        if mv == "0000" or mv == "(none)":
            # Side to move has no legal moves; use mate score if known else draw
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
            elif white_cp <= -700:
                low_eval_streak += 1
                high_eval_streak = 0
            else:
                high_eval_streak = 0
                low_eval_streak = 0

            if high_eval_streak >= 6:
                return 1
            if low_eval_streak >= 6:
                return -1

        moves.append(mv)
    return 0


def main():
    parser = argparse.ArgumentParser(description="Run UCI head-to-head match")
    parser.add_argument("engine_a", help="Path to new engine binary")
    parser.add_argument("engine_b", help="Path to baseline engine binary")
    parser.add_argument("--games", type=int, default=20, help="Total games (even number)")
    parser.add_argument("--movetime", type=int, default=80, help="Time per move in ms")
    parser.add_argument("--nodes", type=int, default=0, help="Fixed nodes per move (overrides --movetime)")
    parser.add_argument("--opt-a", action="append", default=[], help="UCI option for engine A (Name=Value)")
    parser.add_argument("--opt-b", action="append", default=[], help="UCI option for engine B (Name=Value)")
    args = parser.parse_args()

    ea = UCIEngineProc(args.engine_a, args.opt_a)
    eb = UCIEngineProc(args.engine_b, args.opt_b)

    wins = draws = losses = 0
    pairs = max(1, args.games // 2)

    try:
        for p in range(pairs):
            opening = OPENINGS[p % len(OPENINGS)]
            r1 = play_game(ea, eb, opening, args.movetime, fixed_nodes=args.nodes)
            if r1 == 1:
                wins += 1
            elif r1 == -1:
                losses += 1
            else:
                draws += 1

            r2 = play_game(eb, ea, opening, args.movetime, fixed_nodes=args.nodes)
            if r2 == -1:
                wins += 1
            elif r2 == 1:
                losses += 1
            else:
                draws += 1

            done = wins + draws + losses
            print(f"Games: {done}/{pairs * 2} | +{wins} ={draws} -{losses}", flush=True)
    finally:
        ea.close()
        eb.close()

    total = wins + draws + losses
    score = (wins + 0.5 * draws) / total
    if 0.0 < score < 1.0:
        elo = -400.0 * math.log10(1.0 / score - 1.0)
        elo_str = f"{elo:+.1f} Elo"
    else:
        elo_str = "+inf Elo" if score == 1.0 else "-inf Elo"

    print(f"\nFinal Result (New vs Base): +{wins} ={draws} -{losses} ({score * 100:.1f}%, {elo_str})")


if __name__ == "__main__":
    main()
