#!/bin/bash
set -euo pipefail

# Stage 2: Upsampled (1000 samples) - Bi-Level Optimization
# Usage: This script expects S1_CHECKPOINT_PATH as argument or modify the resume_from_path below

SHARED_MODEL=${1:-meta-llama/Llama-3.2-1B-Instruct}
S1_CHECKPOINT_PATH=${2:-/path/to/stage1/checkpoint}  # Modify this path after S1 completes
VALUE_MODEL=${3:-roberta-base}
SAVE_DIR=${4:-/home/ssmurali/binac/checkpoints/math/HLT_LLT_RR_1_50_S2}
mkdir -p "$SAVE_DIR"

export OPENAI_API_KEY=${OPENAI_API_KEY}
export VLLM_ATTENTION_BACKEND=XFORMERS
export WANDB_MODE=online

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RUN_NAME="HLT_LLT_RR_1_50_S2_${TIMESTAMP}"
LOG_DIR="logs/binac/math/${RUN_NAME}"
mkdir -p "$LOG_DIR"

python -m verl.trainer.main_ppo \
    data.train_files=/home/ssmurali/binac/data/binac/math/train_1020.parquet \
    data.val_files=/home/ssmurali/binac/data/binac/math/test.parquet \
    data.train_batch_size=128 \
    data.max_prompt_length=4096 \
    data.max_response_length=1024 \
    data.truncation=right \
    data.return_raw_chat=true \
    +data.dataloader_num_workers=4 \
    trainer.project_name=binac_math \
    trainer.experiment_name=${RUN_NAME} \
    trainer.default_local_dir=${SAVE_DIR}/${RUN_NAME} \
    trainer.total_epochs=10 \
    trainer.resume_mode=resume_path \
    trainer.resume_from_path=${S1_CHECKPOINT_PATH} \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    +trainer.lora_only_save=false \
    actor_rollout_ref.model.path=$SHARED_MODEL \
    actor_rollout_ref.model.use_lora=false \
    actor_rollout_ref.model.lora_rank=0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.actor.optim.total_training_steps=500 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    critic.model.path=$SHARED_MODEL \
    critic.model.use_lora=false \
    critic.model.lora_rank=0 \
    algorithm.adv_estimator=reinforce \
    env.env_name=math \
    env.rollout.n=1 \
    binac_rl.enable=true \
    binac_rl.shared_actor=false \
    binac_rl.high_level.model_path=$SHARED_MODEL \
    +binac_rl.high_level.use_lora=false \
    +binac_rl.high_level.lora_rank=0 \
    binac_rl.high_level.algorithm=reinforce \
    binac_rl.high_level.freeze=false \
    binac_rl.low_level.model_path=$SHARED_MODEL \
    +binac_rl.low_level.use_lora=false \
    +binac_rl.low_level.lora_rank=0 \
    binac_rl.low_level.algorithm=reinforce \
    binac_rl.low_level.freeze=false \
    +binac_rl.high_level.update_frequency=1 \
    +binac_rl.low_level.update_frequency=50 \
    +binac_rl.high_level.max_tokens=512 \
    binac_rl.value_fn.model_path=$VALUE_MODEL \
    binac_rl.use_llm_success_eval=true \
    +binac_rl.stage_control.stage_id=2 \
    2>&1 | tee ${LOG_DIR}/train.log