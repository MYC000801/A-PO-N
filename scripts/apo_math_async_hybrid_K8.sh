#!/bin/bash
# APO loss + AsyncLLM rollout + hybrid_engine=True.
#
#   * rollout.mode=async  -> vLLM AsyncLLM engine (continuous batching, chunked prefill).
#   * hybrid_engine=True  -> actor + rollout share GPUs (default for verl.trainer.main_ppo).
#   * loss_type=apo       -> APO squared log-ratio loss against online V*(x).
#   * V*(x) is computed online from each prompt's n rollouts (no pre-eval'd dataset
#     required). See inject_online_apo_values() in verl/trainer/ppo/ray_trainer.py.
#
# K-step weight-push semantics: K = train_batch_size * n / mini_batch_size.
# For K=8 smoke: train_batch_size=128, mini=128, n=8 -> K=8.
# Scale up by raising train_batch_size (e.g. 800 -> K=50).
set -x

cd "$(dirname "$0")/../verl"

source /projectnb/replearn/mingyu/anaconda/etc/profile.d/conda.sh
conda activate verl
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export VLLM_USE_V1=1
# Avoid 20+ minute "all-archs" compile -- A100 only.
export TORCH_CUDA_ARCH_LIST="8.0"

GPUS_PER_NODE=4
MICRO_BATCH_SIZE_PER_GPU=4

MAX_PROMPT_LENGTH=512
MAX_RESPONSE_LENGTH=1024

batch_size=128       # K * mini_batch_size / n with K=8, mini=128, n=8
mini_batch_size=128
rollout_n=8

lr=1e-6
EPOCH=1
beta1=1.0
beta2=1e-2

TRAIN_FILES=../data/math/train.parquet
VAL_FILES=../data/math/test.parquet

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=apo \
    algorithm.use_kl_in_reward=False \
    data.beta1=${beta1} \
    data.train_files="${TRAIN_FILES}" \
    data.val_files="${VAL_FILES}" \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESPONSE_LENGTH \
    data.filter_overlong_prompts=True \
    data.truncation=left \
    data.return_raw_chat=True \
    data.train_batch_size=${batch_size} \
    actor_rollout_ref.actor.loss_type=apo \
    actor_rollout_ref.actor.beta2=${beta2} \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-3B \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.optim.lr=$lr \
    actor_rollout_ref.actor.ppo_mini_batch_size=${mini_batch_size} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.n=${rollout_n} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${MICRO_BATCH_SIZE_PER_GPU} \
    trainer.logger=['console'] \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=$GPUS_PER_NODE \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.project_name=apo_async_hybrid \
    trainer.experiment_name=apo_qwen25_3b_async_hybrid_K8 \
    trainer.total_epochs=${EPOCH} \
    trainer.total_training_steps=3
