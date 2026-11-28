"""Cartesian command validation in Franky XYZW convention."""

from dataclasses import dataclass

import numpy as np

from franka_openpi_runtime.types import CartesianTarget, HardwareSnapshot


@dataclass(frozen=True)
class CartesianSafetyLimits:
    workspace_min_m: np.ndarray
    workspace_max_m: np.ndarray
    max_translation_m: float
    max_rotation_rad: float
    quaternion_norm_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        minimum = np.asarray(self.workspace_min_m, dtype=np.float64)
        maximum = np.asarray(self.workspace_max_m, dtype=np.float64)
        if minimum.shape != (3,) or maximum.shape != (3,):
            raise ValueError("workspace bounds must each have shape (3,)")
        if not np.all(np.isfinite(minimum)) or not np.all(np.isfinite(maximum)):
            raise ValueError("workspace bounds must be finite")
        if np.any(minimum >= maximum):
            raise ValueError("workspace minimum must be below maximum")
        for name in ("max_translation_m", "max_rotation_rad", "quaternion_norm_tolerance"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        minimum = minimum.copy()
        maximum = maximum.copy()
        minimum.setflags(write=False)
        maximum.setflags(write=False)
        object.__setattr__(self, "workspace_min_m", minimum)
        object.__setattr__(self, "workspace_max_m", maximum)


def _rotation_distance_rad(left_xyzw: np.ndarray, right_xyzw: np.ndarray) -> float:
    left = left_xyzw / np.linalg.norm(left_xyzw)
    right = right_xyzw / np.linalg.norm(right_xyzw)
    cosine = float(np.clip(abs(np.dot(left, right)), 0.0, 1.0))
    return float(2.0 * np.arccos(cosine))


def validate_cartesian_target(
    snapshot: HardwareSnapshot,
    target: CartesianTarget,
    limits: CartesianSafetyLimits,
) -> tuple[str, str] | None:
    position = np.asarray(target.position)
    quaternion = np.asarray(target.quaternion_xyzw)
    if not np.all(np.isfinite(position)) or not np.all(np.isfinite(quaternion)):
        return "cartesian_nonfinite", "Cartesian target contains a non-finite value"
    quaternion_norm = float(np.linalg.norm(quaternion))
    if abs(quaternion_norm - 1.0) > limits.quaternion_norm_tolerance:
        return "quaternion_norm", "Cartesian target quaternion is not normalized"
    if np.any(position < limits.workspace_min_m) or np.any(position > limits.workspace_max_m):
        return "workspace", "Cartesian target is outside configured workspace"
    if np.linalg.norm(position - snapshot.ee_position) > limits.max_translation_m:
        return "translation_delta", "Cartesian target exceeds maximum translation delta"
    anchor_norm = float(np.linalg.norm(snapshot.ee_quaternion_xyzw))
    if anchor_norm < 1e-8 or not np.isfinite(anchor_norm):
        return "anchor_quaternion", "snapshot anchor quaternion is invalid"
    if _rotation_distance_rad(quaternion, snapshot.ee_quaternion_xyzw) > limits.max_rotation_rad:
        return "rotation_delta", "Cartesian target exceeds maximum rotation delta"
    return None
