# Copyright 2026
# Licensed under the Apache License, Version 2.0
"""Slim parameter synchronizer for k_step_sync_policy.

Modeled on `recipe/fully_async_policy/param_sync.py`, but without the
MessageQueue dependency (we use a much simpler BatchQueue that doesn't
need version updates beyond the rollouter's own counter).

The actual NCCL machinery is identical: collective.create_collective_group
across (actor_wg + rollout_wg).workers, then DetachActorWorker /
DetachAsyncRolloutWorker call collective.broadcast tensor-by-tensor inside
their `sync_rollout_weights` method.
"""

import logging
import time

import ray
from ray.util.collective import collective

from verl.utils.device import get_nccl_backend

logger = logging.getLogger(__name__)


@ray.remote
class KStepParameterSynchronizer:
    """Simplified version of fully_async_policy.ParameterSynchronizer.

    Differences:
        - No MessageQueue: we don't push version updates downstream.
          The rollouter tracks its own version internally after
          `update_param_version` is called.
        - No `wait_last_*` async tracking: each `sync_weights` call is
          synchronous from the trainer's POV (returns when broadcast +
          rollouter resume both complete). For k_step_sync, the trainer
          isn't producing rollout work concurrently anyway -- it's about
          to start a new K-step training round.
    """

    def __init__(self, config, trainer, rollouter):
        self.config = config
        self.trainer = trainer
        self.rollouter = rollouter
        self.actor_wg = ray.get(trainer.get_actor_wg.remote())
        self.rollout_wg = ray.get(rollouter.get_rollout_wg.remote())

        self.weights_info = None
        self.sync_group_initialized = False
        self.sync_group_name = "actor_rollout"
        self.current_version = 0

        self._init_weights_info()
        self._init_sync_group()

    def get_current_param_version(self) -> int:
        return self.current_version

    def get_weights_info(self):
        return self.weights_info

    def _init_weights_info(self):
        self.weights_info = self.actor_wg.get_actor_weights_info()[0]
        self.rollout_wg.set_actor_weights_info(self.weights_info)

    def _init_sync_group(self):
        logger.info("[KStepParamSync] initializing NCCL sync group...")
        actor_rollout_workers = self.actor_wg.workers + self.rollout_wg.workers
        collective.create_collective_group(
            actor_rollout_workers,
            len(actor_rollout_workers),
            list(range(0, len(actor_rollout_workers))),
            backend=get_nccl_backend(),
            group_name=self.sync_group_name,
        )
        self.sync_group_initialized = True

    def sync_weights(self, version: int, validate: bool = False, global_steps: int = 0):
        """Broadcast actor's current weights to rollouter and update version.

        This call is fully synchronous (blocks until both sides finish).
        Trainer should be paused while this is in progress (it would be
        anyway since trainer just finished a K-step round and needs new
        rollout data before continuing).
        """
        start_time = time.time()
        self.current_version = int(version)
        logger.info(f"[KStepParamSync] sync version={self.current_version}, validate={validate}")

        # Pause rollouter at next batch boundary (finish_current).
        ray.get(self.rollouter.pause.remote())

        # NCCL broadcast: actor sends, rollout receives.
        self.actor_wg.sync_rollout_weights()
        ray.get(self.rollout_wg.sync_rollout_weights())
        elapsed = time.time() - start_time
        logger.info(f"[KStepParamSync] broadcast done in {elapsed:.2f}s")

        # Tell rollouter the new version + run optional validation.
        ray.get(self.rollouter.update_param_version.remote(version, validate, global_steps))
        ray.get(self.rollouter.resume.remote())
        logger.info(f"[KStepParamSync] sync_weights completed (total {time.time() - start_time:.2f}s)")
