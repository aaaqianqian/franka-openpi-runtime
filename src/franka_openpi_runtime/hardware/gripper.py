"""Convert model closedness into deduplicated logical gripper commands."""

from dataclasses import dataclass
from enum import Enum

import numpy as np


class GripperState(str, Enum):
    UNKNOWN = "unknown"
    OPEN = "open"
    CLOSED = "closed"


@dataclass
class GripperStateMachine:
    open_threshold: float = 0.3
    close_threshold: float = 0.7
    state: GripperState = GripperState.UNKNOWN

    def __post_init__(self) -> None:
        if not 0.0 <= self.open_threshold < self.close_threshold <= 1.0:
            raise ValueError("gripper thresholds must satisfy 0 <= open < close <= 1")

    def update(self, closedness: float) -> GripperState | None:
        value = float(closedness)
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("closedness must be finite and in [0, 1]")
        requested = None
        if value <= self.open_threshold:
            requested = GripperState.OPEN
        elif value >= self.close_threshold:
            requested = GripperState.CLOSED
        if requested is None or requested == self.state:
            return None
        self.state = requested
        return requested

    def reset(self) -> None:
        self.state = GripperState.UNKNOWN
