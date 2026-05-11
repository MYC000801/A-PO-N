#!/bin/bash
# Grouped A*PO with beta2=0 (REINFORCE-with-V*-baseline surrogate) on
# DeepScaleR offline rollouts. Mirrors apo_grouped_deepscaler_n8.sh except
# beta2 is fixed to 0, which collapses the bucket squared regression to
#   L_C(x) = -(1 - V_target(x)) * logmean_C(log pi/pi_old)
#   L_F(x) =        V_target(x) * logmean_F(log pi/pi_old)
# i.e. -(r_bucket - V_target) * log(sum_{y in bucket} pi(y)/pi_old(y)) up to
# a per-bucket constant log k. v_ref is unused on this branch.
set -x

# Let vLLM 0.11 pick the default attention backend (FlashAttention).
# Forcing XFORMERS asserts at init because XFORMERS_AVAILABLE=False in this env.
# NOTE: also do NOT export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True;
# vLLM 0.11's CuMemAllocator is incompatible with it and will assert at init.
# See https://github.com/pytorch/pytorch/issues/147851

cd "$(dirname "$0")/../verl"

GPUS_PER_NODE=4
MICRO_BATCH_SIZE_PER_GPU=4
MODEL_SIZE=1.7

MAX_PROMPT_LENGTH=1024
MAX_RESPONSE_LENGTH=8192

batch_size=64
mini_batch_size=128
lr=1e-6
EPOCH=10
beta1=0.5
beta2=0                   # beta2=0 -> REINFORCE-with-V* surrogate on bucket log-ratio
num_gen_to_use=8
v_target_type=offline     # offline V* | online empirical mean
rollout_n=8

TRAIN_FILES=../data/deepscaler_qwen3_1.7b_eval/merged.parquet
VAL_FILES=../data/deepscaler/test.parquet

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
    actor_rollout_ref.actor.loss_type=apo_grouped \
    actor_rollout_ref.actor.beta2=${beta2} \
    actor_rollout_ref.actor.v_target_type=${v_target_type} \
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
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.n=${rollout_n} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${MICRO_BATCH_SIZE_PER_GPU} \
    trainer.logger=['wandb'] \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=$GPUS_PER_NODE \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=50 \
    trainer.project_name=apo \
    trainer.experiment_name=apo_grouped_deepscaler_${MODEL_SIZE}b_n${rollout_n}beta2${beta2}_${v_target_type} \
    trainer.total_epochs=${EPOCH}
