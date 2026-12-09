#!/usr/bin/env python3
"""
Convert any PGN opening book (e.g., official-stockfish/books UHO or GM PGNs)
into an AegisChess plain-text UCI repertoire file ready for:
  setoption name BookFile value <output.txt>

Zero external dependencies (pure Python 3). Uses ./aegis-chess only if you
optionally want to export a sorted binary AEGISBK1 .bin book.
"""

import argparse
import re
import sys
from collections import Counter

START_BOARD = list("rnbqkbnrpppppppp................................PPPPPPPPRNBQKBNR")

def sq_idx(name):
    return (8 - int(name[1])) * 8 + (ord(name[0]) - ord('a'))

def sq_name(idx):
    return chr(ord('a') + (idx & 7)) + str(8 - (idx >> 3))

def parse_pgn_games(path, max_plies, max_games):
    games = []
    cur_lines = []
    in_moves = False
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                if in_moves and cur_lines:
                    games.append(" ".join(cur_lines))
                    cur_lines = []
                    in_moves = False
                    if max_games and len(games) >= max_games:
                        break
                continue
            if line.startswith("["):
                continue
            in_moves = True
            cur_lines.append(line)
        if cur_lines and (not max_games or len(games) < max_games):
            games.append(" ".join(cur_lines))

    cleaned = []
    for g in games:
        g = re.sub(r"\{[^}]*\}", " ", g)
        g = re.sub(r"\([^)]*\)", " ", g)
        g = re.sub(r"\d+\.(\.\.)?", " ", g)
        g = re.sub(r"\b(1-0|0-1|1/2-1/2|\*)\b", " ", g)
        toks = [t.rstrip("!?+#") for t in g.split() if t.strip()]
        if toks:
            cleaned.append(toks[:max_plies])
    return cleaned

def can_reach(board, piece, fr, to):
    pt = piece.lower()
    r1, c1 = fr >> 3, fr & 7
    r2, c2 = to >> 3, to & 7
    dr, dc = r2 - r1, c2 - c1
    if pt == 'n':
        return (abs(dr), abs(dc)) in ((1, 2), (2, 1))
    if pt == 'k':
        return abs(dr) <= 1 and abs(dc) <= 1
    if pt == 'b':
        if abs(dr) != abs(dc) or dr == 0:
            return False
    elif pt == 'r':
        if dr != 0 and dc != 0:
            return False
    elif pt == 'q':
        if dr != 0 and dc != 0 and abs(dr) != abs(dc):
            return False
    else:
        return False
    sr = 0 if dr == 0 else (1 if dr > 0 else -1)
    sc = 0 if dc == 0 else (1 if dc > 0 else -1)
    r, c = r1 + sr, c1 + sc
    while (r, c) != (r2, c2):
        if board[r * 8 + c] != '.':
            return False
        r += sr
        c += sc
    return True

def san_line_to_uci(sans):
    board = START_BOARD.copy()
    turn = 'w'
    uci_moves = []

    for san in sans:
        if san in ("O-O", "0-0"):
            if turn == 'w':
                uci_moves.append("e1g1")
                board[60], board[62], board[63], board[61] = '.', 'K', '.', 'R'
            else:
                uci_moves.append("e8g8")
                board[4], board[6], board[7], board[5] = '.', 'k', '.', 'r'
            turn = 'b' if turn == 'w' else 'w'
            continue
        if san in ("O-O-O", "0-0-0"):
            if turn == 'w':
                uci_moves.append("e1c1")
                board[60], board[58], board[56], board[59] = '.', 'K', '.', 'R'
            else:
                uci_moves.append("e8c8")
                board[4], board[2], board[0], board[3] = '.', 'k', '.', 'r'
            turn = 'b' if turn == 'w' else 'w'
            continue

        promo = ""
        if "=" in san:
            san, promo = san.split("=", 1)
            promo = promo[0].lower()

        m = re.match(r"^([NBRQK])?([a-h])?([1-8])?x?([a-h][1-8])$", san)
        if not m:
            break
        pt_ch, dis_f, dis_r, dst_s = m.groups()
        to = sq_idx(dst_s)
        piece = (pt_ch or 'P') if turn == 'w' else (pt_ch or 'P').lower()

        fr = -1
        if piece.lower() == 'p':
            dir_r = -1 if turn == 'w' else 1
            r2, c2 = to >> 3, to & 7
            if dis_f:
                c1 = ord(dis_f) - ord('a')
                r1 = r2 - dir_r
                cand = r1 * 8 + c1
                if 0 <= cand < 64 and board[cand] == piece:
                    fr = cand
            else:
                one = (r2 - dir_r) * 8 + c2
                two = (r2 - 2 * dir_r) * 8 + c2
                if 0 <= one < 64 and board[one] == piece:
                    fr = one
                elif 0 <= two < 64 and board[two] == piece and board[one] == '.':
                    fr = two
        else:
            for i in range(64):
                if board[i] != piece:
                    continue
                if dis_f and (i & 7) != (ord(dis_f) - ord('a')):
                    continue
                if dis_r and (8 - (i >> 3)) != int(dis_r):
                    continue
                if can_reach(board, piece, i, to):
                    fr = i
                    break

        if fr < 0:
            break

        # Handle en passant capture
        if piece.lower() == 'p' and (fr & 7) != (to & 7) and board[to] == '.':
            ep_cap = (fr >> 3) * 8 + (to & 7)
            board[ep_cap] = '.'

        board[fr] = '.'
        board[to] = (promo.upper() if turn == 'w' else promo) if promo else piece
        uci_moves.append(sq_name(fr) + dst_s + promo)
        turn = 'b' if turn == 'w' else 'w'

    return tuple(uci_moves)

def main():
    ap = argparse.ArgumentParser(description="Convert PGN opening book to AegisChess UCI BookFile")
    ap.add_argument("pgn", help="Input .pgn file")
    ap.add_argument("-o", "--out", required=True, help="Output .txt BookFile path")
    ap.add_argument("--max-plies", type=int, default=16, help="Maximum plies per line (default: 16)")
    ap.add_argument("--max-games", type=int, default=50000, help="Maximum games to parse")
    ap.add_argument("--min-count", type=int, default=1, help="Minimum line frequency")
    args = ap.parse_args()

    games = parse_pgn_games(args.pgn, args.max_plies, args.max_games)
    counts = Counter()
    for g in games:
        uci = san_line_to_uci(g)
        if len(uci) >= 4:
            counts[uci] += 1

    written = 0
    with open(args.out, "w", encoding="utf-8") as out:
        out.write("# AegisChess External UCI Opening Book\n")
        for line, cnt in counts.most_common():
            if cnt < args.min_count:
                continue
            out.write(" ".join(line) + f" | {min(cnt, 60000)}\n")
            written += 1

    print(f"Converted {len(games)} PGN games -> {written} weighted UCI lines in {args.out}")

if __name__ == "__main__":
    main()
