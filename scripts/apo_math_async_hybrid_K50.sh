#!/bin/bash
# APO loss + AsyncLLM rollout + hybrid_engine=True, K=50.
#
# K-step weight-push semantics: K = train_batch_size * n / mini_batch_size.
# For K=50:  train_batch_size=800, mini=128, n=8 -> K=50 trainer updates per gen round.
#
# Same code path as the K=8 smoke test (apo_math_async_hybrid_K8.sh) — only
# the batch sizes and durations change.
set -x

cd "$(dirname "$0")/../verl"

source /projectnb/replearn/mingyu/anaconda/etc/profile.d/conda.sh
conda activate verl
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export VLLM_USE_V1=1
# A100 only — skip "all-archs" cpp extension compile (saves ~10 min on first run).
export TORCH_CUDA_ARCH_LIST="8.0"

GPUS_PER_NODE=4
MICRO_BATCH_SIZE_PER_GPU=4

MAX_PROMPT_LENGTH=512
MAX_RESPONSE_LENGTH=1024

# K = train_batch_size * n / mini_batch_size = 1600 * 8 / 256 = 50.
batch_size=1600
mini_batch_size=256
rollout_n=8

lr=1e-6
# Training data is the correct_1_incorrect_1 subset of MATH (5201 prompts that
# Qwen2.5-3B base gets neither always right nor always wrong out of 8 samples).
# With batch_size=1600 that's ~3 train batches per epoch (drop_last). Need
# EPOCH >= ceil(TOTAL_STEPS / 3) or the loop quietly ends at end of an epoch.
EPOCH=17
TOTAL_STEPS=50         # 50 outer rounds  =>  50 weight pushes from actor to vLLM
beta1=1.0
beta2=1e-2

PROJECT=apo_async_hybrid
EXP=apo_qwen25_3b_async_hybrid_K50_b1-${beta1}_b2-${beta2}

TRAIN_FILES=../data/math_qwen25_3b_correct1_incorrect1/train.parquet
VAL_FILES=../data/math/test.parquet

# Checkpoint dir, kept under A-PO-N/verl/ to align with the cd above
CKPT_DIR=checkpoints/${PROJECT}/${EXP}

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
    actor_rollout_ref.actor.shuffle_mini_batch=True \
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
    trainer.logger=['console','wandb'] \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=$GPUS_PER_NODE \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=1 \
    trainer.default_local_dir="${CKPT_DIR}" \
    trainer.project_name="${PROJECT}" \
    trainer.experiment_name="${EXP}" \
    trainer.total_epochs=${EPOCH} \
    trainer.total_training_steps=${TOTAL_STEPS}
