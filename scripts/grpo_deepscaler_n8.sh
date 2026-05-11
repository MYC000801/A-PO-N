#!/bin/bash
# GRPO baseline on DeepScaleR — mirrors apo_deepscaler_n8.sh on the same
# model / data / batch sizes so the two runs are directly comparable.
#
# Differences from apo_deepscaler_n8.sh:
#   * algorithm.adv_estimator=grpo  (uses the standard advantage path, not the
#     APO no-op estimator)
#   * no APO loss_type / beta2          (default PPO/GRPO update path)
#   * Uses the same merged.parquet as APO and applies the same
#     filter_correct/filter_incorrect so the prompt set is identical.
#     v_star/v_ref get injected but GRPO doesn't read them.
#   * No KL: use_kl_loss=False, use_kl_in_reward=False (matches apo's setup)
set -x

cd "$(dirname "$0")/../verl"

GPUS_PER_NODE=2
MICRO_BATCH_SIZE_PER_GPU=8
MODEL_SIZE=1.7

MAX_PROMPT_LENGTH=1024
MAX_RESPONSE_LENGTH=8192

batch_size=64
mini_batch_size=128
lr=1e-6
EPOCH=10
rollout_n=8
num_gen_to_use=8

TRAIN_FILES=../data/deepscaler_qwen3_1.7b_eval/merged.parquet
VAL_FILES=../data/deepscaler/test.parquet

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.num_gen_to_use=${num_gen_to_use} \
    data.filter_incorrect=True \
    data.filter_correct=True \
    data.train_files="${TRAIN_FILES}" \
    data.val_files="${VAL_FILES}" \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESPONSE_LENGTH \
    data.filter_overlong_prompts=True \
    data.truncation=left \
    data.train_batch_size=${batch_size} \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.path=Qwen/Qwen3-${MODEL_SIZE}B \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.optim.lr=$lr \
    actor_rollout_ref.actor.ppo_mini_batch_size=${mini_batch_size} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.n=${rollout_n} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${MICRO_BATCH_SIZE_PER_GPU} \
    trainer.logger=['wandb'] \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=$GPUS_PER_NODE \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=50 \
    trainer.project_name=apo \
    trainer.experiment_name=grpo_deepscaler_${MODEL_SIZE}b_n${rollout_n} \
    trainer.total_epochs=${EPOCH}
