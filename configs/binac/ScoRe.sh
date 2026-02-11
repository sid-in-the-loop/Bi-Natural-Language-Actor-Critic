#!/bin/bash
set -euo pipefail

SHARED_MODEL=${1:-meta-llama/Llama-3.2-1B-Instruct}
SAVE_DIR=${2:-/home/ssmurali/binac/checkpoints/math/ScoRe}
VALUE_MODEL=${3:-roberta-base}
mkdir -p "$SAVE_DIR"

export OPENAI_API_KEY=${OPENAI_API_KEY}
export VLLM_ATTENTION_BACKEND=XFORMERS
export WANDB_MODE=online
export RAY_INCLUDE_DASHBOARD=0

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RUN_NAME=${4:-"ScoRe_${TIMESTAMP}"}
RESUME_PATH=${5:-"none"}
LOG_DIR="logs/binac/math/${RUN_NAME}"
mkdir -p "$LOG_DIR"

RESUME_CMD=""
if [ "$RESUME_PATH" != "none" ]; then
    RESUME_CMD="trainer.resume_mode=resume_path trainer.resume_from_path=$RESUME_PATH"
fi

python -m verl.trainer.main_ppo \
    data.train_files=/home/ssmurali/binac/data/binac/math/train.parquet \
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
    trainer.total_epochs=999 \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.total_training_steps=500 \
    $RESUME_CMD \
    actor_rollout_ref.model.path=$SHARED_MODEL \
    actor_rollout_ref.model.use_lora=false \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.actor.optim.total_training_steps=500 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    critic.model.path=$SHARED_MODEL \
    algorithm.adv_estimator=reinforce \
    env.env_name=math \
    env.rollout.n=1 \
    binac_rl.enable=true \
    binac_rl.shared_actor=true \
    binac_rl.use_llm_success_eval=true \
    binac_rl.value_fn.model_path=$VALUE_MODEL \
    binac_rl.score_mode.enable=true \
    binac_rl.score_mode.batch_size=128 \
    binac_rl.score_mode.stages="[{name:stage1,steps:250},{name:stage2,steps:250}]" \
    binac_rl.score_mode.alpha=10.0 \
    binac_rl.score_mode.beta_turn1_stage1=0.1 \
    binac_rl.score_mode.beta_turn1_stage2=0.01 \
    binac_rl.score_mode.beta_turn2=0.01 \
    binac_rl.score_mode.reward_turn1_stage2=true \
    2>&1 | tee ${LOG_DIR}/train.log


