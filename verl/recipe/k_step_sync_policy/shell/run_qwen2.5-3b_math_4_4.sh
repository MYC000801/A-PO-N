#!/usr/bin/env bash
# Example launcher for k_step_sync_policy: 4 trainer GPUs + 4 rollout GPUs.
#
# Layout (FSDP2 + vLLM AsyncLLM):
#   trainer pool : 4 GPUs (actor + critic + ref)
#   rollout pool : 4 GPUs (vllm)
#   K            : every 16 trainer mini-batch updates → broadcast π to rollouter
#   queue size   : 2 batches
set -xeuo pipefail

project_name=${PROJECT_NAME:-"K_STEP_SYNC_TEST"}
exp_name=${EXP_NAME:-"qwen2.5-3b-math_k16_q2_fsdp2_4_4"}

# Paths
RAY_DATA_HOME=${RAY_DATA_HOME:-"${HOME}/verl"}
MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen2.5-3B"}
CKPTS_DIR=${CKPTS_DIR:-"${RAY_DATA_HOME}/ckpts/${project_name}/${exp_name}"}
TRAIN_FILE=${TRAIN_FILE:-"${RAY_DATA_HOME}/data/math/train.parquet"}
TEST_FILE=${TEST_FILE:-"${RAY_DATA_HOME}/data/math/test.parquet"}

# vLLM v1 with AsyncLLM
export VLLM_USE_V1=1
rollout_mode="async"
rollout_name="vllm"

# Algorithm
adv_estimator=${ADV_ESTIMATOR:-grpo}
use_kl_in_reward=${USE_KL_IN_REWARD:-False}
kl_coef=${KL_COEF:-0.0}
use_kl_loss=${USE_KL_LOSS:-True}
kl_loss_coef=${KL_LOSS_COEF:-0.0}

# Model / tokenizer
max_prompt_length=${MAX_PROMPT_LEN:-1024}
max_response_length=${MAX_RESPONSE_LEN:-3072}

# Batches
train_prompt_bsz=${TRAIN_PROMPT_BSZ:-256}
n_resp_per_prompt=${N_RESP:-8}
ppo_mini_batch_size=${PPO_MINI:-256}
ppo_max_token_len_per_gpu=${PPO_MAX_TOK:-16384}
log_prob_max_token_len_per_gpu=${LOGP_MAX_TOK:-16384}

# K-step sync knobs
k_step_sync_k=${K_STEP_SYNC_K:-16}
queue_maxsize=${QUEUE_MAXSIZE:-2}

# Resource layout
trainer_gpus=${TRAINER_GPUS:-4}
rollout_gpus=${ROLLOUT_GPUS:-4}
trainer_nodes=${TRAINER_NODES:-1}
rollout_nodes=${ROLLOUT_NODES:-1}

# LR / training
total_epochs=${TOTAL_EPOCHS:-1}
lr=${LR:-1e-6}

cd "$(dirname "$0")/../../.."

python -m recipe.k_step_sync_policy.k_step_main \
    algorithm.adv_estimator=${adv_estimator} \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILE}" \
    data.train_batch_size=${train_prompt_bsz} \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.filter_overlong_prompts=True \
    data.truncation='right' \
    data.return_raw_chat=True \
    \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=${lr} \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ppo_max_token_len_per_gpu} \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.rollout.name=${rollout_name} \
    actor_rollout_ref.rollout.mode=${rollout_mode} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.85 \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${log_prob_max_token_len_per_gpu} \
    actor_rollout_ref.ref.strategy=fsdp2 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${log_prob_max_token_len_per_gpu} \
    \
    critic.strategy=fsdp2 \
    critic.model.path="${MODEL_PATH}" \
    \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.logger='["console","wandb"]' \
    trainer.n_gpus_per_node=${trainer_gpus} \
    trainer.nnodes=${trainer_nodes} \
    trainer.total_epochs=${total_epochs} \
    trainer.default_local_dir="${CKPTS_DIR}" \
    \
    rollout.n_gpus_per_node=${rollout_gpus} \
    rollout.nnodes=${rollout_nodes} \
    \
    k_step_sync.k=${k_step_sync_k} \
    k_step_sync.queue_maxsize=${queue_maxsize} \
    k_step_sync.on_sync_in_flight=finish_current \
    k_step_sync.consume_strategy=fifo \
    \
    "$@"
