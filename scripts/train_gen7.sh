#!/usr/bin/env bash
set -euo pipefail

SHARDS="${SHARDS:-8}"
GAMES_PER_SHARD="${GAMES_PER_SHARD:-10000}"
SELFPLAY_NODES="${SELFPLAY_NODES:-2500}"
SF_NODES="${SF_NODES:-600}"
THREADS="${THREADS:-6}"
EPOCHS="${EPOCHS:-30}"
LR="${LR:-0.0012}"
WDL="${WDL:-0.10}"
OUT_NET="${OUT_NET:-networks/aegis-v7.nnue}"
DATA_DIR="${DATA_DIR:-data/gen7}"

mkdir -p "$DATA_DIR"

if [ ! -x "./aegis-nnue-trainer" ]; then
    echo "Building aegis-nnue-trainer..."
    make nnue-trainer
fi

echo "=== AegisChess Gen 7 NNUE Pipeline ==="
echo "Shards: $SHARDS x $GAMES_PER_SHARD games (~5.8M quiet positions target)"
echo "Self-play: $SELFPLAY_NODES nodes/move | Teacher: Stockfish 19 @ $SF_NODES nodes/pos"
echo "Threads: $THREADS | Epochs: $EPOCHS | Output: $OUT_NET"

for s in $(seq -w 1 "$SHARDS"); do
    RAW_EPD="$DATA_DIR/shard_${s}_raw.epd"
    SF_EPD="$DATA_DIR/shard_${s}_sf19.epd"
    SEED=$((7000 + 10#$s))

    if [ -f "$SF_EPD.done" ]; then
        echo "[Shard $s/$SHARDS] Already relabeled ($SF_EPD), skipping."
        continue
    fi

    if [ ! -f "$RAW_EPD.done" ]; then
        echo "[Shard $s/$SHARDS] Generating $GAMES_PER_SHARD self-play games (seed $SEED)..."
        ./aegis-nnue-trainer \
            --selfplay-net networks/aegis-v6.nnue \
            --games "$GAMES_PER_SHARD" \
            --nodes "$SELFPLAY_NODES" \
            --threads "$THREADS" \
            --epochs 0 \
            --save-epd "$RAW_EPD" \
            --seed "$SEED"
        touch "$RAW_EPD.done"
    else
        echo "[Shard $s/$SHARDS] Raw self-play already complete ($RAW_EPD)."
    fi

    echo "[Shard $s/$SHARDS] Relabeling with Stockfish 19 ($SF_NODES nodes/pos, $THREADS workers)..."
    python3 -u tools/relabel_sf.py \
        --in "$RAW_EPD" \
        --out "$SF_EPD" \
        --nodes "$SF_NODES" \
        --workers "$THREADS"
    touch "$SF_EPD.done"
    rm -f "$RAW_EPD" "$RAW_EPD.done"
done

MERGED_EPD="$DATA_DIR/gen7_all_sf19.epd"
echo "Merging all relabeled shards into $MERGED_EPD..."
cat "$DATA_DIR"/shard_*_sf19.epd > "$MERGED_EPD"
TOTAL_POS=$(wc -l < "$MERGED_EPD" | tr -d ' ')
echo "Total Stockfish-19-labeled positions: $TOTAL_POS"

echo "Training Gen 7 (8x768 -> 512)x2 -> 8 SCReLU NNUE -> $OUT_NET..."
./aegis-nnue-trainer \
    --load "$MERGED_EPD" \
    --epochs "$EPOCHS" \
    --threads "$THREADS" \
    --lr "$LR" \
    --wdl "$WDL" \
    --out "$OUT_NET"

echo "=== Gen 7 NNUE Training Complete: $OUT_NET ==="
