#!/usr/bin/env bash
set -euo pipefail

SHARDS="${SHARDS:-12}"
GAMES_PER_SHARD="${GAMES_PER_SHARD:-12000}"
SELFPLAY_NET="${SELFPLAY_NET:-networks/aegis-v7.nnue}"
SELFPLAY_NODES="${SELFPLAY_NODES:-3000}"
SF_NODES="${SF_NODES:-1000}"
THREADS="${THREADS:-6}"
EPOCHS="${EPOCHS:-25}"
BATCH="${BATCH:-8192}"
LR="${LR:-0.0012}"
WDL="${WDL:-0.10}"
INCLUDE_GEN7="${INCLUDE_GEN7:-1}"
GEN7_EPD="${GEN7_EPD:-data/gen7/gen7_all_sf19.epd}"
OUT_NET="${OUT_NET:-networks/aegis-v8.nnue}"
DATA_DIR="${DATA_DIR:-data/gen8}"

mkdir -p "$DATA_DIR"

if [ ! -x "./aegis-nnue-trainer" ]; then
    echo "Building aegis-nnue-trainer..."
    make nnue-trainer
fi

echo "=== AegisChess Gen 8 NNUE Pipeline ==="
echo "Shards: $SHARDS x $GAMES_PER_SHARD games (fresh ~10M + Gen 7 5.16M -> ~15M quiet positions)"
echo "Self-play: $SELFPLAY_NET @ $SELFPLAY_NODES nodes/move | Teacher: Stockfish 19 @ $SF_NODES nodes/pos"
echo "Threads: $THREADS | Epochs: $EPOCHS | Batch: $BATCH | Output: $OUT_NET"

for s in $(seq -w 1 "$SHARDS"); do
    RAW_EPD="$DATA_DIR/shard_${s}_raw.epd"
    SF_EPD="$DATA_DIR/shard_${s}_sf19.epd"
    SEED=$((8000 + 10#$s))

    if [ -f "$SF_EPD.done" ]; then
        echo "[Shard $s/$SHARDS] Already relabeled ($SF_EPD), skipping."
        continue
    fi

    if [ ! -f "$RAW_EPD.done" ]; then
        echo "[Shard $s/$SHARDS] Generating $GAMES_PER_SHARD self-play games (seed $SEED)..."
        ./aegis-nnue-trainer \
            --selfplay-net "$SELFPLAY_NET" \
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

MERGED_EPD="$DATA_DIR/gen8_all_sf19.epd"
echo "Merging all relabeled shards into $MERGED_EPD..."
if [ "$INCLUDE_GEN7" = "1" ] && [ -f "$GEN7_EPD" ]; then
    echo "Including Gen 7 dataset ($GEN7_EPD)..."
    cat "$GEN7_EPD" "$DATA_DIR"/shard_*_sf19.epd > "$MERGED_EPD"
else
    cat "$DATA_DIR"/shard_*_sf19.epd > "$MERGED_EPD"
fi

TOTAL_POS=$(wc -l < "$MERGED_EPD" | tr -d ' ')
echo "Total Stockfish-19-labeled positions: $TOTAL_POS"

echo "Training Gen 8 (8x768 -> 512)x2 -> 8 SCReLU NNUE -> $OUT_NET..."
./aegis-nnue-trainer \
    --load "$MERGED_EPD" \
    --epochs "$EPOCHS" \
    --batch "$BATCH" \
    --threads "$THREADS" \
    --lr "$LR" \
    --wdl "$WDL" \
    --out "$OUT_NET"

echo "=== Gen 8 NNUE Training Complete: $OUT_NET ==="
