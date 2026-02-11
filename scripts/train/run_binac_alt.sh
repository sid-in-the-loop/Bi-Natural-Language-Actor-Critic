#!/bin/bash
# BiNAC Benchmark: BiNAC Alternative (Combined LoRA)

GPU_MODEL=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
if [[ "$GPU_MODEL" == *"A6000"* || "$GPU_MODEL" == *"L40S"* ]]; then
    export NCCL_P2P_DISABLE=1
fi

MODEL_PATH=${1:-"Qwen/Qwen3-0.6B"}
SAVE_DIR=${2:-"checkpoints/math/binac_alt"}

echo "🚀 Launching BiNAC Alternative training for $MODEL_PATH"

bash configs/binac/HLT_LLT_RR_1_50_combined_lora.sh "$MODEL_PATH" "$SAVE_DIR"
