#!/bin/bash
# BiNAC Benchmark: Pure GRPO Training

GPU_MODEL=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
if [[ "$GPU_MODEL" == *"A6000"* || "$GPU_MODEL" == *"L40S"* ]]; then
    export NCCL_P2P_DISABLE=1
fi

MODEL_PATH=${1:-"Qwen/Qwen3-0.6B"}
EXPERIMENT_NAME="grpo_math_$(date +%Y%m%d_%H%M%S)"

echo "🚀 Launching GRPO training for $MODEL_PATH"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    env.env_name=math \
    env.max_steps=1 \
    env.rollout.n=8 \
    data.train_files=data/math/dapo/train.parquet \
    data.val_files=data/math/math500/test.parquet \
    data.prompt_key=source_prompt \
    data.train_batch_size=32 \
    data.val_batch_size=16 \
    data.max_prompt_length=1024 \
    data.max_response_length=2048 \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    trainer.project_name='BiNAC_Benchmarks' \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.n_gpus_per_node=$(nvidia-smi -L | wc -l) \
    trainer.total_training_steps=1000 \
    reward_model.reward_manager=dapo \
    2>&1 | tee "logs/${EXPERIMENT_NAME}.log"
