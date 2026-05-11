# Copyright 2026
# Licensed under the Apache License, Version 2.0
"""Entry point for k_step_sync_policy recipe.

Mirrors `recipe/fully_async_policy/fully_async_main.py` but:
  - Uses BatchQueue instead of MessageQueue
  - Uses KStepParameterSynchronizer instead of fully_async ParameterSynchronizer
  - Uses KStepRollouter / KStepTrainer

Layout:
  TaskRunner.run() initializes the components and starts the two long-running
  futures (rollouter.fit, trainer.fit) concurrently. The rollouter pushes
  batches into BatchQueue; the trainer pops and trains; every K trainer
  mini-batch updates, the trainer triggers ParameterSynchronizer to NCCL
  broadcast new weights to the rollouter (which finishes its current batch
  with old weights, then continues with new).
"""

import os
import socket
import threading
from pprint import pprint

import hydra
import ray
from omegaconf import OmegaConf

from recipe.k_step_sync_policy.batch_queue import BatchQueue
from recipe.k_step_sync_policy.fsdp_workers import (
    CriticWorker,
    DetachActorWorker,
    DetachAsyncRolloutWorker,
)
from recipe.k_step_sync_policy.k_step_rollouter import KStepRollouter
from recipe.k_step_sync_policy.k_step_trainer import KStepTrainer
from recipe.k_step_sync_policy.param_sync import KStepParameterSynchronizer
from verl.trainer.ppo.ray_trainer import ResourcePoolManager
from verl.trainer.ppo.reward import load_reward_manager
from verl.trainer.ppo.utils import Role
from verl.utils.fs import copy_to_local


def create_resource_pool_manager(config, roles: list) -> ResourcePoolManager:
    """Two pools: trainer_pool (actor/critic/ref/rm) and rollout_pool."""
    resource_pool_spec = {}
    mapping = {}

    if any(r in roles for r in [Role.Actor, Role.Critic, Role.RefPolicy, Role.RewardModel]):
        assert config.trainer.n_gpus_per_node > 0
        assert config.trainer.nnodes > 0
        resource_pool_spec["trainer_pool"] = [config.trainer.n_gpus_per_node] * config.trainer.nnodes
        for role in [Role.Actor, Role.Critic, Role.RefPolicy, Role.RewardModel]:
            if role in roles:
                mapping[role] = "trainer_pool"

    if Role.Rollout in roles:
        assert config.rollout.n_gpus_per_node > 0
        assert config.rollout.nnodes > 0
        resource_pool_spec["rollout_pool"] = [config.rollout.n_gpus_per_node] * config.rollout.nnodes
        mapping[Role.Rollout] = "rollout_pool"

    return ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)


def create_role_worker_mapping(config):
    """Map roles to ray.remote-decorated worker classes."""
    if config.actor_rollout_ref.actor.strategy in ["fsdp", "fsdp2"]:
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.single_controller.ray import RayWorkerGroup

        ray_worker_group_cls = RayWorkerGroup
    else:
        raise NotImplementedError(
            f"k_step_sync_policy currently only supports fsdp/fsdp2; got {config.actor_rollout_ref.actor.strategy}. "
            f"Megatron support: copy the megatron_worker.py from fully_async_policy."
        )

    role_worker_mapping = {
        Role.Actor: ray.remote(DetachActorWorker),
        Role.Rollout: ray.remote(DetachAsyncRolloutWorker),
        Role.Critic: ray.remote(CriticWorker),
    }

    if config.reward_model.enable:
        if config.reward_model.strategy in ["fsdp", "fsdp2"]:
            from verl.workers.fsdp_workers import RewardModelWorker
        else:
            raise NotImplementedError(f"reward model strategy {config.reward_model.strategy}")
        role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)

    if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
        role_worker_mapping[Role.RefPolicy] = ray.remote(DetachActorWorker)

    return role_worker_mapping, ray_worker_group_cls


@ray.remote(num_cpus=1)
class KStepSyncTaskRunner:
    """Ray remote class for orchestrating the k_step_sync_policy training run."""

    def __init__(self):
        self.components = {}
        self.shutdown_event = threading.Event()

    def run(self, config):
        print("[K_STEP_SYNC MAIN] starting...")
        self._initialize_components(config)
        self._run_training_loop()

    def _initialize_components(self, config) -> None:
        print(f"[K_STEP_SYNC MAIN] hostname: {socket.gethostname()}, PID: {os.getpid()}")
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        local_path = copy_to_local(
            config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get("use_shm", False)
        )
        from verl.utils import hf_processor, hf_tokenizer

        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        self.components["tokenizer"] = tokenizer
        self.components["processor"] = processor
        self.components["config"] = config

        role_worker_mapping, ray_worker_group_cls = create_role_worker_mapping(config)
        self.components["role_worker_mapping"] = role_worker_mapping
        self.components["ray_worker_group_cls"] = ray_worker_group_cls

        reward_fn = load_reward_manager(
            config, tokenizer, num_examine=0, **config.reward_model.get("reward_kwargs", {})
        )
        val_reward_fn = load_reward_manager(
            config, tokenizer, num_examine=1, **config.reward_model.get("reward_kwargs", {})
        )
        self.components["reward_fn"] = reward_fn
        self.components["val_reward_fn"] = val_reward_fn

        self._create_rollouter(config)
        self._create_trainer(config)

        # BatchQueue is the only piece between them
        queue_maxsize = int(config.k_step_sync.queue_maxsize)
        print(f"[K_STEP_SYNC MAIN] creating BatchQueue maxsize={queue_maxsize}")
        batch_queue = BatchQueue.options(num_cpus=1).remote(maxsize=queue_maxsize)
        self.components["batch_queue"] = batch_queue
        ray.get(self.components["rollouter"].set_batch_queue.remote(batch_queue))
        ray.get(self.components["trainer"].set_batch_queue.remote(batch_queue))

        # Sync total_train_steps from rollouter (it knows # batches)
        total_rollout_steps = ray.get(self.components["rollouter"].get_total_rollout_steps.remote())
        # trainer typically has total_train_steps == total_rollout_steps in this setup
        # (one batch popped == one mini-batch update. ppo_epochs is handled inside _process_batch_common.)
        ray.get(self.components["trainer"].set_total_train_steps.remote(total_rollout_steps))

        print("[K_STEP_SYNC MAIN] setting up parameter synchronizer...")
        param_sync = KStepParameterSynchronizer.remote(
            config=config,
            trainer=self.components["trainer"],
            rollouter=self.components["rollouter"],
        )
        ray.get(self.components["trainer"].set_parameter_synchronizer.remote(param_sync))
        ray.get(self.components["trainer"].load_checkpoint.remote())

        # Initial broadcast: trainer's π_0 -> rollouter
        ray.get(param_sync.sync_weights.remote(version=0, validate=False))

        self.components["param_synchronizer"] = param_sync
        print("[K_STEP_SYNC MAIN] all components initialized")

    def _create_rollouter(self, config) -> None:
        rollouter = KStepRollouter.remote(
            config=config,
            tokenizer=self.components["tokenizer"],
            role_worker_mapping={Role.Rollout: self.components["role_worker_mapping"][Role.Rollout]},
            resource_pool_manager=create_resource_pool_manager(config, roles=[Role.Rollout]),
            ray_worker_group_cls=self.components["ray_worker_group_cls"],
            processor=self.components["processor"],
            device_name=config.trainer.device,
        )
        ray.get(rollouter.init_workers.remote())
        self.components["rollouter"] = rollouter
        print("[K_STEP_SYNC MAIN] rollouter ready")

    def _create_trainer(self, config) -> None:
        trainer_role_mapping = {
            role: cls
            for role, cls in self.components["role_worker_mapping"].items()
            if role != Role.Rollout
        }
        trainer = KStepTrainer.remote(
            config=config,
            tokenizer=self.components["tokenizer"],
            role_worker_mapping=trainer_role_mapping,
            resource_pool_manager=create_resource_pool_manager(config, roles=list(trainer_role_mapping.keys())),
            ray_worker_group_cls=self.components["ray_worker_group_cls"],
            processor=self.components["processor"],
            reward_fn=self.components["reward_fn"],
            val_reward_fn=self.components["val_reward_fn"],
            device_name=config.trainer.device,
        )
        ray.get(trainer.init_workers.remote())
        self.components["trainer"] = trainer
        print("[K_STEP_SYNC MAIN] trainer ready")

    def _run_training_loop(self):
        print("[K_STEP_SYNC MAIN] launching rollouter.fit + trainer.fit ...")
        rollouter_fut = self.components["rollouter"].fit.remote()
        trainer_fut = self.components["trainer"].fit.remote()
        futures = [rollouter_fut, trainer_fut]

        try:
            while futures:
                done, remaining = ray.wait(futures, num_returns=1, timeout=None)
                for f in done:
                    try:
                        ray.get(f)
                        print("[K_STEP_SYNC MAIN] one component completed")
                    except Exception as e:
                        print(f"[K_STEP_SYNC MAIN] component failed: {e}")
                        for r in remaining:
                            ray.cancel(r)
                        raise
                futures = remaining
        except Exception as e:
            print(f"[K_STEP_SYNC MAIN] aborting due to error: {e}")
            for f in futures:
                ray.cancel(f)
            raise
        finally:
            ray.get(self.components["batch_queue"].clear.remote())
            print("[K_STEP_SYNC MAIN] training finished")


@hydra.main(config_path="config", config_name="k_step_sync_ppo_trainer", version_base=None)
def main(config):
    from time import time

    from verl.trainer.main_ppo import run_ppo

    if not hasattr(config, "k_step_sync"):
        raise RuntimeError("missing k_step_sync section in config")

    start = time()
    run_ppo(config, task_runner_class=KStepSyncTaskRunner)
    print(f"total time: {time() - start:.2f}s")


if __name__ == "__main__":
    main()
