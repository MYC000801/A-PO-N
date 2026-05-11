# Copyright 2026
# Licensed under the Apache License, Version 2.0
"""Bounded FIFO queue for k_step_sync_policy.

Holds full-sized batches (each = one train_batch_size worth of rollouts)
tagged with the rollouter's parameter version at the moment they were
generated. Rollouter pushes; Trainer pops in strict FIFO order. Mixed
versions in consecutive pops are expected and handled by the actor loss
(squared log-ratio reg).

Wraps the standard Ray async queue so we get back-pressure for free:
  - put() blocks the rollouter when queue is full
  - get() blocks the trainer when queue is empty
"""

import logging
from typing import Any, Dict, Optional

import ray
from ray.util.queue import Empty, Full, Queue

from verl import DataProto

logger = logging.getLogger(__name__)


@ray.remote(num_cpus=1)
class BatchQueue:
    """Ray actor wrapping a bounded queue of (DataProto, version) tuples.

    The version is stored in the DataProto's `meta_info["k_step_version"]` so
    the trainer can read it without unpacking. We don't filter on version --
    the FIFO order plus the loss's squared-log-ratio reg are the staleness
    handlers.
    """

    def __init__(self, maxsize: int = 2):
        assert maxsize >= 1, f"queue maxsize must be >=1, got {maxsize}"
        self._q: Queue = Queue(maxsize=maxsize)
        self._maxsize = int(maxsize)
        self._n_pushed = 0
        self._n_popped = 0
        # Per-version push/pop stats (lightweight; just for diagnostic logs)
        self._push_by_version: Dict[int, int] = {}
        self._pop_by_version: Dict[int, int] = {}

    def maxsize(self) -> int:
        return self._maxsize

    def qsize(self) -> int:
        return self._q.qsize()

    def empty(self) -> bool:
        return self._q.empty()

    def full(self) -> bool:
        return self._q.full()

    def put(self, batch: DataProto, version: int, timeout: Optional[float] = None) -> None:
        """Push one batch. Blocks (or raises Full after timeout) when queue is full."""
        if "meta_info" not in dir(batch) or batch.meta_info is None:
            batch.meta_info = {}
        batch.meta_info["k_step_version"] = int(version)
        try:
            self._q.put(batch, block=True, timeout=timeout)
        except Full:
            raise
        self._n_pushed += 1
        self._push_by_version[version] = self._push_by_version.get(version, 0) + 1

    def get(self, timeout: Optional[float] = None) -> DataProto:
        """Pop one batch in FIFO order. Blocks (or raises Empty after timeout) when empty."""
        try:
            batch = self._q.get(block=True, timeout=timeout)
        except Empty:
            raise
        self._n_popped += 1
        version = int(batch.meta_info.get("k_step_version", -1))
        self._pop_by_version[version] = self._pop_by_version.get(version, 0) + 1
        return batch

    def stats(self) -> Dict[str, Any]:
        return {
            "qsize": self._q.qsize(),
            "maxsize": self._maxsize,
            "n_pushed": self._n_pushed,
            "n_popped": self._n_popped,
            "push_by_version": dict(self._push_by_version),
            "pop_by_version": dict(self._pop_by_version),
        }

    def clear(self) -> None:
        """Drain the queue. Used at shutdown."""
        while not self._q.empty():
            try:
                self._q.get(block=False)
            except Empty:
                break
