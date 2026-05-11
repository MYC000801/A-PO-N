# Copyright 2026
# Licensed under the Apache License, Version 2.0
"""KStepTrainer: trains for K mini-batch updates per parameter sync.

Subclasses `FullyAsyncRayPPOTrainer` to reuse all the PPO machinery
(_process_batch_common, _check_save_checkpoint, _log_rollout, _collect_metrics).
The only thing we replace is the source of batches: instead of generating
in-process, we pop pre-generated `DataProto` objects from `BatchQueue`,
and we trigger weight sync every K mini-batch updates instead of every
`trigger_parameter_sync_step` like fully_async does.
"""

import logging
import time
from datetime import datetime
from pprint import pprint

import ray
from omegaconf import OmegaConf
from tqdm import tqdm

from recipe.fully_async_policy.detach_utils import MetricsAggregator
from recipe.fully_async_policy.ray_trainer import FullyAsyncRayPPOTrainer
from verl.single_controller.ray import RayWorkerGroup
from verl.trainer.ppo.core_algos import get_kl_controller
from verl.trainer.ppo.ray_trainer import ResourcePoolManager
from verl.trainer.ppo.utils import Role, WorkerType, need_critic, need_reference_policy, need_reward_model
from verl.utils.debug import marked_timer

logger = logging.getLogger(__name__)


@ray.remote(num_cpus=10)
class KStepTrainer(FullyAsyncRayPPOTrainer):
    """Ray actor that owns the actor (+ critic + ref) WorkerGroups and runs
    a K-step inner loop over batches popped from BatchQueue.
    """

    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict,
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        device_name=None,
    ):
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert not self.hybrid_engine

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = need_reference_policy(self.role_worker_mapping)
        self.use_rm = need_reward_model(self.role_worker_mapping)
        self.use_critic = need_critic(self.config)
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device

        self.ref_in_actor = config.actor_rollout_ref.model.get("lora_rank", 0) > 0

        if self.config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = get_kl_controller(self.config.algorithm.kl_ctrl)

        # ==================== k-step sync config ====================
        self.batch_queue = None
        self.param_synchronizer = None

        # Stats
        self.global_steps = 1                  # global mini-batch update counter
        self.local_step_in_round = 1           # 1..K within a sync round
        self.current_param_version = 0
        self.total_train_steps = None
        self.progress_bar = None

        self.k = int(config.k_step_sync.k)
        assert self.k >= 1, f"k must be >= 1, got {self.k}"

        total_gpus = (
            config.trainer.nnodes * config.trainer.n_gpus_per_node
            + config.rollout.nnodes * config.rollout.n_gpus_per_node
        )
        self.metrics_aggregator = MetricsAggregator(total_gpus=total_gpus)

        # Whether to skip recomputing log_probs at training time
        self.use_rollout_log_probs = bool(
            config.k_step_sync.get("use_rollout_log_probs", True)
        )
        # Disable compute_prox_log_prob path -- not used in k_step_sync
        self.compute_prox_log_prob = False

    # ------------------------------------------------------------------
    # External setters (called by main bootstrap)
    # ------------------------------------------------------------------

    def set_batch_queue(self, batch_queue):
        self.batch_queue = batch_queue

    def set_parameter_synchronizer(self, param_synchronizer):
        self.param_synchronizer = param_synchronizer

    def set_total_train_steps(self, total_train_steps):
        self.total_train_steps = int(total_train_steps)
        self.progress_bar = tqdm(total=self.total_train_steps, initial=0, desc="K-Step Training")

    def get_actor_wg(self):
        return self.actor_wg

    def load_checkpoint(self):
        return self._load_checkpoint()

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def fit(self):
        if self.batch_queue is None:
            raise ValueError("batch_queue not set. Call set_batch_queue() first.")
        if self.param_synchronizer is None:
            raise ValueError("param_synchronizer not set. Call set_parameter_synchronizer() first.")

        from verl.utils.tracking import Tracking

        self.logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        logger.info(
            f"[KStepTrainer] starting fit(), k={self.k}, total_train_steps={self.total_train_steps}"
        )

        while True:
            metrics = {}
            timing_raw = {}

            with marked_timer("step", timing_raw):
                # 1) Pop batch from BatchQueue (blocks if empty)
                with marked_timer("dequeue", timing_raw, color="cyan"):
                    batch = self._get_batch_from_queue()
                    if batch is None:
                        break  # rollouter signaled stop
                    self._record_staleness(batch, metrics)

                # 2) Standard PPO post-rollout pipeline (compute logp / advantage / update_actor)
                batch, reward_extra_infos_dict = self._process_batch_common(
                    batch, metrics, timing_raw, local_trigger_step=None
                )
                self._log_rollout(batch, reward_extra_infos_dict, timing_raw)

                # 3) Save checkpoint at boundaries
                self._check_save_checkpoint(False, timing_raw)

            # 4) Collect & aggregate metrics
            self._collect_metrics(batch, 0, metrics, timing_raw)
            self.metrics_aggregator.add_step_metrics(
                metrics=metrics,
                sample_count=self.config.actor_rollout_ref.actor.ppo_mini_batch_size,
                timestamp=time.time(),
            )

            # 5) Maybe sync weights (every K)
            time_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            logger.info(
                f"[KStepTrainer] global={self.global_steps} local={self.local_step_in_round}/{self.k} {time_str}"
            )
            self._maybe_trigger_sync(global_steps=self.global_steps)

            self.global_steps += 1

            if self.total_train_steps is not None and self.global_steps > self.total_train_steps:
                logger.info(
                    f"[KStepTrainer] reached total_train_steps={self.total_train_steps}, exiting"
                )
                break

        # Final sync + checkpoint
        self._maybe_trigger_sync(global_steps=self.global_steps - 1, force=True)
        self._check_save_checkpoint(True, timing_raw)
        if self.progress_bar:
            self.progress_bar.close()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_batch_from_queue(self):
        """Pop one DataProto batch from the queue (FIFO). Blocks until available."""
        try:
            batch = ray.get(self.batch_queue.get.remote())
        except Exception as e:
            logger.warning(f"[KStepTrainer] queue get failed: {e}")
            return None
        return batch

    def _record_staleness(self, batch, metrics: dict) -> None:
        """Log how stale this batch is vs the current trainer parameter version."""
        rollout_version = int(batch.meta_info.get("k_step_version", -1))
        staleness = self.current_param_version - rollout_version
        metrics.update(
            {
                "k_step_sync/rollout_version": rollout_version,
                "k_step_sync/trainer_version": self.current_param_version,
                "k_step_sync/staleness_steps": staleness,
                "k_step_sync/local_step_in_round": self.local_step_in_round,
            }
        )

    def _maybe_trigger_sync(self, global_steps: int, force: bool = False) -> None:
        """Increment local counter; if we've hit K (or force=True), broadcast new weights."""
        if not force and self.local_step_in_round < self.k:
            self.local_step_in_round += 1
            return

        # Reached K; do the sync
        self.current_param_version += 1
        self.local_step_in_round = 1

        # Log step-aggregated metrics under the new version's step number
        self.logger.log(
            data=self.metrics_aggregator.get_aggregated_metrics(),
            step=self.current_param_version,
        )
        if self.progress_bar:
            self.progress_bar.update(1)
        self.metrics_aggregator.reset()

        timing_param_sync = {}
        with marked_timer("timing_s/param_sync", timing_param_sync):
            ray.get(
                self.param_synchronizer.sync_weights.remote(
                    self.current_param_version, validate=False, global_steps=global_steps
                )
            )
        self.logger.log(data=timing_param_sync, step=self.current_param_version)
        logger.info(
            f"[KStepTrainer] param sync done, version={self.current_param_version}, "
            f"sync_time={timing_param_sync.get('timing_s/param_sync', 0):.2f}s"
        )
