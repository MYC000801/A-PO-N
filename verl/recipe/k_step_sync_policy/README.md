# Recipe: K-Step Sync Policy Trainer

Continuous-overlap async PPO with **deterministic K-step weight sync schedule**.

Sits between `one_step_off_policy` (always 1-step stale) and `fully_async_policy`
(per-sample streaming + freshness-driven throttling). The Trainer and Rollouter
run on separate GPU pools, both continuously, and the Rollouter receives new
weights every `K` Trainer mini-batch updates via NCCL broadcast.

## Semantics

- **Trainer**: counts `K` mini-batch updates, then triggers a parameter sync.
  Loops forever (or until `total_train_steps`) consuming batches from a FIFO
  `BatchQueue`.
- **Rollouter**: continuously generates `train_batch_size`-sized batches with
  the most-recently-synced weights, pushes to the queue. Blocks when queue is
  full (natural back-pressure).
- **In-flight rollouts at sync time**: `finish_current` policy — rollouter
  finishes the current `generate(...)` call with old weights, the *next* batch
  uses the freshly-broadcast weights. No partial-resume machinery.
- **Consume order**: strict FIFO. The trainer doesn't filter by version; mixed
  versions in a mini-batch are fine. The OAPL/posneg squared log-ratio term
  naturally penalizes drift, so K-step staleness is accommodated by the loss.

## Difference vs the two existing recipes

| Aspect | one_step_off_policy | **k_step_sync_policy** | fully_async_policy |
|---|---|---|---|
| Sync frequency | every step (forced 1-step lag) | **every K Trainer steps** | every `trigger_parameter_sync_step` |
| Sync trigger | implicit per-step | **Trainer-counter** | trainer-counter + freshness throttle |
| Queue unit | per-batch | **per-batch** | per-sample (streaming) |
| Staleness control | fixed 1 | **0 ~ K** (driven by sync schedule + queue) | bounded by `staleness_threshold` |
| Partial rollout | no | no (`finish_current`) | yes |
| Code reuse from fully_async | no | param_sync, fsdp_workers | self |

## Config knobs (under `k_step_sync.*`)

| Param | Default | Meaning |
|---|---|---|
| `k` | 16 | Sync every K Trainer mini-batch updates |
| `queue_maxsize` | 2 | BatchQueue capacity (in #train_batches) |
| `on_sync_in_flight` | `finish_current` | What to do when sync arrives mid-generation. Currently only `finish_current` implemented |
| `consume_strategy` | `fifo` | How Trainer pulls from queue. Currently only `fifo` implemented |

## Files

```
recipe/k_step_sync_policy/
├── README.md                 ← this file
├── config/
│   └── k_step_sync_ppo_trainer.yaml
├── batch_queue.py            ← bounded FIFO ray queue with version tags
├── param_sync.py             ← thin wrapper / re-export of fully_async ParameterSynchronizer
├── fsdp_workers.py           ← imports DetachActorWorker / DetachAsyncRolloutWorker from fully_async
├── k_step_rollouter.py       ← continuous gen loop + sync hook
├── k_step_trainer.py         ← K-step inner loop, sync trigger
├── k_step_main.py            ← Ray bootstrap (mirrors fully_async_main.py)
├── shell/
│   └── run_qwen2.5-3b_math.sh
└── unittest/
    └── test_batch_queue.py
```

## Quick start

```bash
bash recipe/k_step_sync_policy/shell/run_qwen2.5-3b_math.sh
```

See the example shell script for full hyperparameter list. Key knobs:

```bash
trainer.n_gpus_per_node=4 \
rollout.n_gpus_per_node=4 \
k_step_sync.k=16 \
k_step_sync.queue_maxsize=2
```

## Design notes

- **Queue back-pressure** = the only flow-control mechanism. If gen is faster
  than train, rollouter blocks on full queue. If train is faster than gen,
  trainer blocks on empty queue. Neither is throttled by config; speeds are
  paced by each other through the queue.
- **Worst-case staleness** ≈ `K + queue_maxsize` Trainer steps (samples in the
  queue when sync fires were generated up to `queue_maxsize` Trainer steps
  before sync, plus `K` more during the next round before being consumed).
- **Loss compatibility**: this recipe only handles infrastructure. Your actor
  loss must be tolerant to log-prob ratio between `π_θ` (training) and
  `π_vllm` (rollout-time). PPO with importance ratio clipping or OAPL/posneg
  with squared log-ratio reg both qualify.
