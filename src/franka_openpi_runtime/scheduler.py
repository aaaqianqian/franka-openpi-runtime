"""Bounded consumption of already decoded canonical command chunks."""

from collections import deque

from franka_openpi_runtime.types import CanonicalTarget, CommandChunk


class DecodedChunkScheduler:
    def __init__(self, *, execution_horizon: int = 1, policy_horizon: int) -> None:
        if policy_horizon < 1:
            raise ValueError("policy_horizon must be positive")
        if not 1 <= execution_horizon <= policy_horizon:
            raise ValueError("execution_horizon must be in [1, policy_horizon]")
        self._execution_horizon = int(execution_horizon)
        self._policy_horizon = int(policy_horizon)
        self._pending: deque[CanonicalTarget] = deque()
        self._budget = 0

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def load(self, chunk: CommandChunk) -> None:
        if len(chunk.targets) > self._policy_horizon:
            raise ValueError("decoded chunk exceeds policy horizon")
        self.reset()
        self._pending.extend(chunk.targets)
        self._budget = min(self._execution_horizon, len(self._pending))

    def next_target(self) -> CanonicalTarget | None:
        if self._budget == 0 or not self._pending:
            return None
        target = self._pending.popleft()
        self._budget -= 1
        if self._budget == 0:
            self._pending.clear()
        return target

    def reset(self) -> None:
        self._pending.clear()
        self._budget = 0
