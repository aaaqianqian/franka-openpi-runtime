"""Hardware-independent policy adapter protocol."""

from typing import Protocol

import numpy as np

from franka_openpi_runtime.types import CommandChunk, HardwareSnapshot, PolicyContract


class PolicyAdapter(Protocol):
    contract: PolicyContract

    def build_observation(self, snapshot: HardwareSnapshot, prompt: str) -> dict: ...

    def decode_actions(self, actions: np.ndarray, snapshot: HardwareSnapshot) -> CommandChunk: ...

