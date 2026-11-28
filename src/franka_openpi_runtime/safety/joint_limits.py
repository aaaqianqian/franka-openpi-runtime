"""Joint-space command validation."""

from dataclasses import dataclass

import numpy as np

from franka_openpi_runtime.types import HardwareSnapshot, JointTarget


@dataclass(frozen=True)
class JointSafetyLimits:
    lower: np.ndarray
    upper: np.ndarray
    max_delta_rad: float

    def __post_init__(self) -> None:
        lower = np.asarray(self.lower, dtype=np.float64)
        upper = np.asarray(self.upper, dtype=np.float64)
        if lower.shape != (7,) or upper.shape != (7,):
            raise ValueError("joint limits must each have shape (7,)")
        if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
            raise ValueError("joint limits must be finite")
        if np.any(lower >= upper):
            raise ValueError("each lower joint limit must be below its upper limit")
        if not np.isfinite(self.max_delta_rad) or self.max_delta_rad <= 0.0:
            raise ValueError("max_delta_rad must be finite and positive")
        lower = lower.copy()
        upper = upper.copy()
        lower.setflags(write=False)
        upper.setflags(write=False)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "max_delta_rad", float(self.max_delta_rad))


def validate_joint_target(
    snapshot: HardwareSnapshot,
    target: JointTarget,
    limits: JointSafetyLimits,
) -> tuple[str, str] | None:
    joints = np.asarray(target.joint_positions)
    if not np.all(np.isfinite(joints)):
        return "joint_nonfinite", "joint target contains a non-finite value"
    if np.any(joints < limits.lower) or np.any(joints > limits.upper):
        return "joint_limits", "joint target is outside configured limits"
    if np.max(np.abs(joints - snapshot.joint_positions)) > limits.max_delta_rad:
        return "joint_delta", "joint target exceeds maximum per-command delta"
    return None
