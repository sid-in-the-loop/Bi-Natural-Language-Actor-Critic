#!/bin/bash
# BiNAC Benchmark: Score Training (Baseline)

GPU_MODEL=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
if [[ "$GPU_MODEL" == *"A6000"* || "$GPU_MODEL" == *"L40S"* ]]; then
    export NCCL_P2P_DISABLE=1
fi

MODEL_PATH=${1:-"Qwen/Qwen3-0.6B"}
SAVE_DIR=${2:-"checkpoints/math/score"}

echo "🚀 Launching Score training for $MODEL_PATH"

bash configs/binac/ScoRe.sh "$MODEL_PATH" "$SAVE_DIR"
