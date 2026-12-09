#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

usage() {
    cat <<'EOF'
Usage: ./scripts/sprt.sh <baseline_binary> <new_binary> [options]

Options:
  --stc                 Short time control: 8+0.08 (default)
  --ltc                 Long time control: 40+0.4
  --tc <tc>             Custom time control (e.g. 10+0.1, 0/5+0.05)
  --nodes <n>           Fixed nodes per move (sets tc=inf, great for eval/search tests)
  --gainer              SPRT bounds elo0=0, elo1=5 (default)
  --simplify            Non-regression SPRT bounds elo0=-5, elo1=0
  --elo0 <val>          Custom H0 Elo bound
  --elo1 <val>          Custom H1 Elo bound
  --alpha <val>         Type I error rate (default: 0.05)
  --beta <val>          Type II error rate (default: 0.05)
  --book <path>         Opening book (.epd or .pgn; default: books/8moves_v3.pgn)
  --concurrency <n>     Concurrent games (default: 4)
  --hash <mb>           Hash size per engine in MB (default: 16)
  --threads <n>         Threads per engine (default: 1)
  --rounds <n>          Max game pairs (default: 20000)
  --pgn <path>          Save played games to PGN file
  -h, --help            Show this help message
EOF
}

if [[ $# -lt 2 ]]; then
    usage
    exit 1
fi

BASE_BIN="$1"
NEW_BIN="$2"
shift 2

TC="8+0.08"
FIXED_NODES=""
ELO0="0"
ELO1="5"
ALPHA="0.05"
BETA="0.05"
BOOK="$REPO_ROOT/books/8moves_v3.pgn"
CONCURRENCY="4"
HASH_MB="16"
THREADS="1"
ROUNDS="20000"
PGN_OUT=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --stc)         TC="8+0.08"; shift ;;
        --ltc)         TC="40+0.4"; shift ;;
        --tc)          TC="$2"; shift 2 ;;
        --nodes)       FIXED_NODES="$2"; TC="inf"; shift 2 ;;
        --gainer)      ELO0="0"; ELO1="5"; shift ;;
        --simplify)    ELO0="-5"; ELO1="0"; shift ;;
        --elo0)        ELO0="$2"; shift 2 ;;
        --elo1)        ELO1="$2"; shift 2 ;;
        --alpha)       ALPHA="$2"; shift 2 ;;
        --beta)        BETA="$2"; shift 2 ;;
        --book)        BOOK="$2"; shift 2 ;;
        --concurrency) CONCURRENCY="$2"; shift 2 ;;
        --hash)        HASH_MB="$2"; shift 2 ;;
        --threads)     THREADS="$2"; shift 2 ;;
        --rounds)      ROUNDS="$2"; shift 2 ;;
        --pgn)         PGN_OUT="$2"; shift 2 ;;
        -h|--help)     usage; exit 0 ;;
        *)
            # Backward-compatible positional concurrency arg
            if [[ "$1" =~ ^[0-9]+$ ]]; then
                CONCURRENCY="$1"
                shift
            else
                echo "Unknown argument: $1" >&2
                usage >&2
                exit 1
            fi
            ;;
    esac
done

# Resolve fastchess binary
FASTCHESS_BIN=""
if [[ -x "$REPO_ROOT/tools/bin/fastchess" ]]; then
    FASTCHESS_BIN="$REPO_ROOT/tools/bin/fastchess"
elif command -v fastchess >/dev/null 2>&1; then
    FASTCHESS_BIN="$(command -v fastchess)"
else
    echo "Error: fastchess not found in tools/bin/fastchess or PATH." >&2
    echo "Build it with: git clone --depth 1 https://github.com/Disservin/fastchess /tmp/fc && make -C /tmp/fc -j && cp /tmp/fc/fastchess tools/bin/" >&2
    exit 1
fi

if [[ ! -f "$BOOK" ]]; then
    echo "Error: opening book not found at $BOOK" >&2
    echo "Download 8moves_v3.pgn.zip from official-stockfish/books into books/ or pass --book <path>." >&2
    exit 1
fi

BOOK_FMT="epd"
if [[ "$BOOK" == *.pgn ]]; then
    BOOK_FMT="pgn"
fi

EACH_OPTS=("tc=$TC" "option.Hash=$HASH_MB" "option.Threads=$THREADS" "option.OwnBook=false")
if [[ -n "$FIXED_NODES" ]]; then
    EACH_OPTS+=("nodes=$FIXED_NODES")
fi

CMD=(
    "$FASTCHESS_BIN"
    -engine "cmd=$NEW_BIN" "name=New"
    -engine "cmd=$BASE_BIN" "name=Base"
    -each "${EACH_OPTS[@]}"
    -openings "file=$BOOK" "format=$BOOK_FMT" "order=random"
    -rounds "$ROUNDS" -repeat
    -concurrency "$CONCURRENCY"
    -sprt "elo0=$ELO0" "elo1=$ELO1" "alpha=$ALPHA" "beta=$BETA"
    -draw movenumber=40 movecount=8 score=10
    -resign movecount=3 score=600
    -ratinginterval 10
    -recover
)

if [[ -n "$PGN_OUT" ]]; then
    mkdir -p "$(dirname "$PGN_OUT")"
    CMD+=(-pgnout "file=$PGN_OUT")
fi

echo "Running fastchess SPRT:"
echo "  Base:        $BASE_BIN"
echo "  New:         $NEW_BIN"
echo "  TC:          $TC | Hash: ${HASH_MB}MB | Threads: $THREADS | Concurrency: $CONCURRENCY"
echo "  SPRT:        elo0=$ELO0 elo1=$ELO1 alpha=$ALPHA beta=$BETA"
echo "  Book:        $BOOK ($BOOK_FMT)"
echo

exec "${CMD[@]}"
