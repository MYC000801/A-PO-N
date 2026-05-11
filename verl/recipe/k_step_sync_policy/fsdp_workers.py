# Copyright 2026
# Licensed under the Apache License, Version 2.0
"""K-step sync policy reuses fully_async_policy's detached FSDP workers.

`DetachActorWorker` and `DetachAsyncRolloutWorker` are subclasses of the
standard verl worker classes that disable hybrid_engine and add NCCL
sync_rollout_weights / get_actor_weights_info / set_actor_weights_info
methods. The k_step_sync recipe doesn't need to modify them.

We re-export them here so the main bootstrap can import from a single
module local to this recipe.
"""

from recipe.fully_async_policy.fsdp_workers import (
    CriticWorker,
    DetachActorWorker,
    DetachAsyncRolloutWorker,
)

__all__ = ["DetachActorWorker", "DetachAsyncRolloutWorker", "CriticWorker"]
