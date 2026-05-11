# Copyright 2026
# Licensed under the Apache License, Version 2.0
"""KStepRollouter: continuous batch-mode rollout actor for k_step_sync_policy.

Differences from `recipe/fully_async_policy/fully_async_rollouter.py`:
    - Generates per-batch (not per-sample streaming)
    - No staleness throttling, no partial_rollout, no pending/cancel queues
    - `pause()` is `finish_current`: sets a flag that the gen loop checks
      between batches; the in-flight `generate_sequences()` call always runs
      to completion with old weights
    - Uses upstream `AgentLoopManager` directly (no custom subclass)
"""

import logging
import threading
import time

import numpy as np
import ray
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.experimental.agent_loop.agent_loop import AgentLoopManager
from verl.single_controller.ray.base import RayClassWithInitArgs
from verl.trainer.ppo.core_algos import compute_online_apo_values
from verl.trainer.ppo.ray_trainer import ResourcePoolManager
from verl.trainer.ppo.utils import Role, WorkerType

logger = logging.getLogger(__name__)


@ray.remote(num_cpus=1, max_concurrency=8)
class KStepRollouter:
    """Ray actor that owns the rollout WorkerGroup and runs a continuous
    generate-and-push loop. Trainer-side ParameterSynchronizer calls
    `pause()` / `update_param_version()` / `resume()` to swap weights at
    batch boundaries.
    """

    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict,
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls,
        processor=None,
        device_name=None,
    ):
        self.config = config
        self.tokenizer = tokenizer
        self.processor = processor
        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device

        assert not self.config.actor_rollout_ref.hybrid_engine, (
            "k_step_sync_policy requires hybrid_engine=False (rollout and trainer on separate GPU pools)"
        )
        assert self.config.actor_rollout_ref.rollout.mode == "async", "k_step_sync_policy needs rollout.mode=async"

        # Build dataset / dataloader
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler
        from verl.utils.dataset.rl_dataset import collate_fn

        train_dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, processor)
        val_dataset = create_rl_dataset(config.data.val_files, config.data, tokenizer, processor)
        train_sampler = create_rl_sampler(config.data, train_dataset)
        self._collate_fn = collate_fn
        self._train_dataset = train_dataset
        self._val_dataset = val_dataset
        self._train_sampler = train_sampler

        # Worker group + manager (set in init_workers)
        self.rollout_wg = None
        self.async_rollout_manager: AgentLoopManager = None

        # Bookkeeping
        self.batch_queue = None
        self.current_param_version = 0
        self.global_steps = 0  # # batches generated
        self.total_rollout_steps = self._compute_total_rollout_steps()

        # Concurrency: pause/resume use a threading.Event since the gen loop is sync
        self._stop = threading.Event()
        self._paused = threading.Event()           # set ⇒ paused
        self._resumed = threading.Event()          # set ⇒ ok to run
        self._resumed.set()                        # start unpaused
        self._pause_ack = threading.Event()        # set by gen loop after it observes pause
        self._lock = threading.Lock()              # guards version updates

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _compute_total_rollout_steps(self):
        from torch.utils.data import DataLoader

        # Build a dummy loader to count batches
        loader = DataLoader(
            dataset=self._train_dataset,
            batch_size=self.config.data.train_batch_size,
            num_workers=0,
            sampler=self._train_sampler,
            collate_fn=self._collate_fn,
            drop_last=True,
        )
        per_epoch = len(loader)
        configured = self.config.rollout.get("total_rollout_steps", -1)
        epochs = self.config.trainer.total_epochs
        max_total = per_epoch * epochs
        if configured is None or int(configured) <= 0:
            return max_total
        return min(int(configured), max_total)

    def init_workers(self):
        """Build rollout WorkerGroup + AgentLoopManager."""
        # Init resource pools
        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {p: {} for p in self.resource_pool_manager.resource_pool_dict.values()}

        # Register rollout worker class
        resource_pool = self.resource_pool_manager.get_resource_pool(Role.Rollout)
        role_cls = RayClassWithInitArgs(
            cls=self.role_worker_mapping[Role.Rollout],
            config=self.config.actor_rollout_ref,
            role=str(Role.Rollout),
        )
        self.resource_pool_to_cls[resource_pool][str(Role.Rollout)] = role_cls

        # Spawn worker group
        from verl.single_controller.ray.base import create_colocated_worker_cls

        all_wg = {}
        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            cls_with_init = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool, ray_cls_with_init=cls_with_init, device_name=self.device_name
            )
            spawn = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn)
        self.rollout_wg = all_wg[str(Role.Rollout)]
        self.rollout_wg.init_model()

        # AgentLoopManager — drives AsyncLLM via the worker group
        self.async_rollout_manager = AgentLoopManager(config=self.config, worker_group=self.rollout_wg)
        logger.info(f"[KStepRollouter] init_workers done. total_rollout_steps={self.total_rollout_steps}")

    # ------------------------------------------------------------------
    # Public API consumed by the bootstrap & ParameterSynchronizer
    # ------------------------------------------------------------------

    def get_rollout_wg(self):
        return self.rollout_wg

    def get_total_rollout_steps(self) -> int:
        return self.total_rollout_steps

    def set_batch_queue(self, batch_queue):
        self.batch_queue = batch_queue

    def pause(self) -> None:
        """finish_current: signal the gen loop to stop after the next batch boundary."""
        with self._lock:
            self._pause_ack.clear()
            self._resumed.clear()
            self._paused.set()
        # Wait until the gen loop actually sees the pause and stops at a boundary.
        # If no gen is running (idle), this returns immediately because the gen
        # loop sets _pause_ack each time it checks the flag.
        self._pause_ack.wait(timeout=600.0)
        logger.info("[KStepRollouter] paused")

    def resume(self) -> None:
        with self._lock:
            self._paused.clear()
            self._resumed.set()
        logger.info("[KStepRollouter] resumed")

    def update_param_version(self, version: int, validate: bool = False, global_steps: int = 0):
        """Called by ParameterSynchronizer after the NCCL broadcast completes."""
        with self._lock:
            self.current_param_version = int(version)
        logger.info(f"[KStepRollouter] new param version: {self.current_param_version}")
        # Validation hook deferred to a later pass; we rely on the trainer
        # for val for now.

    def stop(self) -> None:
        self._stop.set()
        self._resumed.set()  # unblock if waiting

    # ------------------------------------------------------------------
    # Main generation loop
    # ------------------------------------------------------------------

    def fit(self):
        """Continuous batch generation loop. Runs until total_rollout_steps
        is reached or stop() is called."""
        assert self.batch_queue is not None, "batch_queue must be set before fit() (call set_batch_queue)"

        train_iter = self._make_train_iter()
        n = self.config.actor_rollout_ref.rollout.n

        logger.info(f"[KStepRollouter] fit() starting. n={n}, total_rollout_steps={self.total_rollout_steps}")

        while not self._stop.is_set():
            # Honor pause/resume at batch boundary
            if self._paused.is_set():
                self._pause_ack.set()
                self._resumed.wait()
                if self._stop.is_set():
                    break

            # Stop after configured total
            if self.global_steps >= self.total_rollout_steps:
                logger.info(
                    f"[KStepRollouter] reached total_rollout_steps={self.total_rollout_steps}, exiting fit()"
                )
                break

            # Pull next batch of prompts
            try:
                batch_dict = next(train_iter)
            except StopIteration:
                train_iter = self._make_train_iter()
                batch_dict = next(train_iter)

            t0 = time.time()
            prompts = self._prepare_prompts(batch_dict, n=n)
            outputs = self.async_rollout_manager.generate_sequences(prompts)
            gen_time = time.time() - t0

            # Online APO V* / V_ref injection
            #
            # AgentLoopManager already computes per-response reward and writes
            # it to outputs.batch["rm_scores"] (token-level scalar at the EOS
            # position; see agent_loop.py _postprocess). For APO we additionally
            # need per-prompt V*(x) and V_ref(x) computed across the K rollouts,
            # mirroring what OAPL fork's ray_trainer.py:484-489 does offline.
            self._inject_apo_vstar(outputs, n=n)

            with self._lock:
                version = self.current_param_version
            outputs.meta_info = outputs.meta_info or {}
            outputs.meta_info["k_step_version"] = int(version)
            outputs.meta_info["gen_time"] = gen_time

            # Push to queue (blocks if queue full -> natural back-pressure)
            ray.get(self.batch_queue.put.remote(outputs, version=version))

            self.global_steps += 1
            if self.global_steps % 10 == 0:
                logger.info(
                    f"[KStepRollouter] pushed batch {self.global_steps}/{self.total_rollout_steps} "
                    f"version={version} gen={gen_time:.1f}s"
                )

        logger.info(f"[KStepRollouter] fit() exited. global_steps={self.global_steps}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_train_iter(self):
        from torch.utils.data import DataLoader

        loader = DataLoader(
            dataset=self._train_dataset,
            batch_size=self.config.data.train_batch_size,
            num_workers=0,
            sampler=self._train_sampler,
            collate_fn=self._collate_fn,
            drop_last=True,
        )
        return iter(loader)

    def _prepare_prompts(self, batch_dict, n: int) -> DataProto:
        """Convert a dataloader batch_dict into the DataProto AgentLoopManager expects.

        Important: uid is generated per-prompt BEFORE repeating, so the K
        rollouts of one prompt share the same uid. apo_grouped (and any
        other group-aware loss) derives group_id from uid; if uids were
        unique per row the grouping would collapse to size-1 groups.
        """
        import uuid

        proto = DataProto.from_single_dict(batch_dict)
        # Per-prompt uid (one per prompt, before repeat)
        proto.non_tensor_batch["uid"] = np.array(
            [str(uuid.uuid4()) for _ in range(len(proto.batch))], dtype=object
        )
        if n > 1:
            # repeat with interleave=True -> K consecutive rows share same uid
            proto = proto.repeat(repeat_times=n, interleave=True)
        return proto

    def _inject_apo_vstar(self, outputs: DataProto, n: int) -> None:
        """Compute per-prompt V*(x) / V_ref(x) from the K rollout rewards and
        attach them as per-row tensors on outputs.batch.

        Mirrors `recipe/fully_async_policy/.../ray_trainer.py:484-489` and the
        OAPL fork's offline V* derivation, but runs online from the
        rm_scores AgentLoopManager just computed.

        Skips when the loss isn't APO (no need for V*) or when rm_scores
        is missing (e.g., reward computation failed / disabled).
        """
        adv_estimator = self.config.algorithm.get("adv_estimator", None)
        if adv_estimator != "apo":
            return  # other losses (grpo, gae, ...) don't need V*

        if "rm_scores" not in outputs.batch:
            logger.warning(
                "[KStepRollouter] adv_estimator=apo but outputs.batch has no rm_scores; "
                "skipping V* injection. Make sure agent_loop_manager computes rewards "
                "(reward_model.enable=False for rule-based, or reward_router_address set)."
            )
            return

        rm_scores = outputs.batch["rm_scores"]                   # (B*K, response_len)
        per_response_reward = rm_scores.sum(dim=-1).float()      # (B*K,)
        total_rows = per_response_reward.shape[0]
        if total_rows % n != 0:
            logger.warning(
                f"[KStepRollouter] rollout rows {total_rows} not divisible by n={n}; "
                f"skipping V* injection."
            )
            return
        per_prompt_rewards = per_response_reward.view(-1, n)     # (B_prompts, K)

        beta1 = float(self.config.data.get("beta1", 0.5) or 0.5)
        v_star, v_ref = compute_online_apo_values(per_prompt_rewards, beta1)

        outputs.batch["v_star"] = v_star.repeat_interleave(n, dim=0).to(rm_scores.device)
        outputs.batch["v_ref"] = v_ref.repeat_interleave(n, dim=0).to(rm_scores.device)
        # Also keep the per-response scalar reward; some downstream code
        # (e.g. logging) expects a "values" field. Mirror it from per-prompt mean.
        outputs.batch["values"] = per_prompt_rewards.mean(dim=-1).repeat_interleave(n, dim=0).to(rm_scores.device)
