#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

ENGINE="${1:-$REPO_ROOT/aegis-chess}"
SF_ELO="${2:-2500}"
ROUNDS="${3:-50}"
TC="${4:-8+0.08}"
CONCURRENCY="${5:-4}"

FASTCHESS_BIN="$REPO_ROOT/tools/bin/fastchess"
if [[ ! -x "$FASTCHESS_BIN" ]]; then
    FASTCHESS_BIN="$(command -v fastchess || true)"
fi
if [[ -z "$FASTCHESS_BIN" ]]; then
    echo "Error: fastchess not found." >&2
    exit 1
fi

SF_BIN="$REPO_ROOT/tools/bin/stockfish"
if [[ ! -x "$SF_BIN" ]]; then
    SF_BIN="$(command -v stockfish || echo /opt/homebrew/bin/stockfish)"
fi
if [[ ! -x "$SF_BIN" ]]; then
    echo "Error: stockfish not found. Install with: brew install stockfish" >&2
    exit 1
fi

BOOK="$REPO_ROOT/books/8moves_v3.pgn"
if [[ ! -f "$BOOK" ]]; then
    echo "Error: opening book not found at $BOOK" >&2
    exit 1
fi

echo "Running calibrated gauntlet:"
echo "  Engine:      $ENGINE"
echo "  Opponent:    Stockfish (UCI_LimitStrength=true, UCI_Elo=$SF_ELO)"
echo "  Games:       $((ROUNDS * 2)) ($ROUNDS pairs) | TC: $TC | Concurrency: $CONCURRENCY"
echo

exec "$FASTCHESS_BIN" \
    -engine "cmd=$ENGINE" "name=AegisChess" "option.OwnBook=false" \
    -engine "cmd=$SF_BIN" "name=SF_${SF_ELO}" "option.UCI_LimitStrength=true" "option.UCI_Elo=$SF_ELO" \
    -each "tc=$TC" "option.Hash=16" "option.Threads=1" \
    -openings "file=$BOOK" "format=pgn" "order=random" \
    -rounds "$ROUNDS" -repeat \
    -concurrency "$CONCURRENCY" \
    -draw movenumber=40 movecount=8 score=10 \
    -resign movecount=3 score=600 \
    -ratinginterval 10 \
    -recover
