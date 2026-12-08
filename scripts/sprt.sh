#!/usr/bin/env bash
set -euo pipefail

BASE_BIN="${1:?Usage: ./scripts/sprt.sh <baseline_binary> <new_binary> [concurrency]}"
NEW_BIN="${2:?Usage: ./scripts/sprt.sh <baseline_binary> <new_binary> [concurrency]}"
CONCURRENCY="${3:-4}"

if command -v fastchess >/dev/null 2>&1; then
    fastchess \
        -engine cmd="$NEW_BIN" name=New \
        -engine cmd="$BASE_BIN" name=Base \
        -each tc=8+0.08 \
        -rounds 500 -repeat \
        -concurrency "$CONCURRENCY" \
        -sprt elo0=0 elo1=10 alpha=0.05 beta=0.05
elif command -v cutechess-cli >/dev/null 2>&1; then
    cutechess-cli \
        -engine cmd="$NEW_BIN" name=New \
        -engine cmd="$BASE_BIN" name=Base \
        -each proto=uci tc=8+0.08 \
        -rounds 500 -repeat \
        -concurrency "$CONCURRENCY" \
        -sprt elo0=0 elo1=10 alpha=0.05 beta=0.05 \
        -recover
else
    echo "Neither fastchess nor cutechess-cli found. Falling back to scripts/match.py..."
    python3 "$(dirname "$0")/match.py" "$NEW_BIN" "$BASE_BIN" --games 40 --movetime 100
fi
