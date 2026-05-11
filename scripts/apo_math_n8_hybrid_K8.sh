#!/bin/bash
# APO (per-sample squared regression) with hybrid_engine=True (rollout+actor colocated).
# K-step weight-push semantics achieved via: data.train_batch_size = K * mini / n + ppo_epochs=1.
#
# This is a smoke-test version (K=8). Once verified, scale up by increasing
# data.train_batch_size to K * mini / n for larger K (K=50 -> train_batch_size=800).
set -x

cd "$(dirname "$0")/../verl"

# Activate the 'verl' conda env (has ray/vllm/torch/etc.), but force PYTHONPATH
# to A-PO-N's verl source so APO modifications (loss_type=apo, data.beta1, etc.)
# are picked up instead of the pip-installed upstream verl061.
source /projectnb/replearn/mingyu/anaconda/etc/profile.d/conda.sh
conda activate verl
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

GPUS_PER_NODE=4
MICRO_BATCH_SIZE_PER_GPU=4

MAX_PROMPT_LENGTH=512
MAX_RESPONSE_LENGTH=1024

# K-step semantics: K = train_batch_size * n / mini_batch_size
# For K=8 (smoke test): train_batch_size = 8 * 128 / 8 = 128
batch_size=128
mini_batch_size=128
rollout_n=8

lr=1e-6
EPOCH=1
beta1=1.0           # offline V* soft-Bellman temperature (dataset)
beta2=1e-2          # APO loss temperature
num_gen_to_use=8

# Pre-eval'd dataset (eval_0..eval_7 columns -> v_star precomputed from Qwen3-1.7B
# rollouts on MATH; binary correctness so V* is valid for any policy).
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
    trainer.project_name=apo_hybrid_smoke \
    trainer.experiment_name=apo_qwen25_3b_hybrid_K8 \
    trainer.total_epochs=${EPOCH} \
    trainer.total_training_steps=5
