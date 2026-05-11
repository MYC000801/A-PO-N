#!/bin/bash
# A*PO (per-sample squared regression) on MATH-style offline rollouts.
# Uses the standard verl.trainer.main_ppo entry — APO is dispatched by
# actor.loss_type=apo + algorithm.adv_estimator=apo (no-op estimator).
set -x

# Let vLLM 0.11 pick the default attention backend (FlashAttention).
# Forcing VLLM_ATTENTION_BACKEND=XFORMERS asserts at init because vLLM 0.11's
# XFormersAttentionBackend reports XFORMERS_AVAILABLE=False on this env even
# though `import xformers` works (version / kernel mismatch).
# NOTE: do NOT export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True here.
# vLLM 0.11's CuMemAllocator is incompatible with expandable segments and
# asserts at engine init. See https://github.com/pytorch/pytorch/issues/147851

# Run from A-PO-N/verl so that "python -m verl.trainer.main_ppo" resolves
# and the relative ../data/... paths line up.
cd "$(dirname "$0")/../verl"

GPUS_PER_NODE=2
MICRO_BATCH_SIZE_PER_GPU=8
MODEL_SIZE=1.7

MAX_PROMPT_LENGTH=1024
MAX_RESPONSE_LENGTH=8192

batch_size=64
mini_batch_size=128
lr=1e-6
EPOCH=25
beta1=0.5          # offline V* soft-Bellman temperature (dataset)
beta2=1e-3            # APO loss temperature; 0 -> REINFORCE with V* baseline
num_gen_to_use=8
rollout_n=8

TRAIN_FILES=../data/math_qwen3_1.7b_eval/merged.parquet
VAL_FILES=../data/math/test.parquet

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=apo \
    algorithm.use_kl_in_reward=False \
    data.beta1=${beta1} \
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
    actor_rollout_ref.actor.loss_type=apo \
    actor_rollout_ref.actor.beta2=${beta2} \
    actor_rollout_ref.actor.use_kl_loss=False \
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
    trainer.val_before_train=True \
    trainer.n_gpus_per_node=$GPUS_PER_NODE \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=50 \
    trainer.project_name=apo \
    trainer.experiment_name=apo_math_${MODEL_SIZE}b_n${rollout_n}beta2${beta2} \
    trainer.total_epochs=${EPOCH}
