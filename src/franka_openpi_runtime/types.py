"""Validated canonical values shared by policy, safety, and hardware layers."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping

import numpy as np


PolicyType = Literal["joint", "ee_anchor"]
ObservationSchema = Literal["doomon_franka", "h100_ee_anchor"]


def _array(
    value: np.ndarray,
    *,
    name: str,
    shape: tuple[int, ...],
    dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True)
    if result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    result.setflags(write=False)
    return result


def _closedness(value: float, *, name: str) -> float:
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {result}")
    return result


@dataclass(frozen=True)
class HardwareSnapshot:
    monotonic_time_s: float
    joint_positions: np.ndarray
    ee_position: np.ndarray
    ee_quaternion_xyzw: np.ndarray
    gripper_width_m: float
    images_rgb: Mapping[str, np.ndarray]

    def __post_init__(self) -> None:
        timestamp = float(self.monotonic_time_s)
        width = float(self.gripper_width_m)
        if not np.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("monotonic_time_s must be finite and non-negative")
        if not np.isfinite(width) or width < 0.0:
            raise ValueError("gripper_width_m must be finite and non-negative")
        images: dict[str, np.ndarray] = {}
        if not self.images_rgb:
            raise ValueError("images_rgb must not be empty")
        for name, image in self.images_rgb.items():
            parsed = np.array(image, copy=True)
            if parsed.dtype != np.uint8:
                raise ValueError(f"image {name} must have dtype uint8, got {parsed.dtype}")
            if parsed.ndim != 3 or parsed.shape[-1] != 3:
                raise ValueError(f"image {name} must be HWC RGB, got shape {parsed.shape}")
            parsed.setflags(write=False)
            images[str(name)] = parsed
        object.__setattr__(self, "monotonic_time_s", timestamp)
        object.__setattr__(self, "joint_positions", _array(self.joint_positions, name="joint_positions", shape=(7,)))
        object.__setattr__(self, "ee_position", _array(self.ee_position, name="ee_position", shape=(3,)))
        object.__setattr__(
            self,
            "ee_quaternion_xyzw",
            _array(self.ee_quaternion_xyzw, name="ee_quaternion_xyzw", shape=(4,)),
        )
        object.__setattr__(self, "gripper_width_m", width)
        object.__setattr__(self, "images_rgb", MappingProxyType(images))


@dataclass(frozen=True)
class PolicyContract:
    adapter_kind: PolicyType
    observation_schema: ObservationSchema
    state_dim: int
    action_dim: int
    action_horizon: int
    num_views: int
    state_quaternion_order: str | None
    hardware_quaternion_order: str | None
    gripper_state: str
    gripper_action: str

    def __post_init__(self) -> None:
        if self.adapter_kind not in ("joint", "ee_anchor"):
            raise ValueError(f"unsupported adapter_kind: {self.adapter_kind}")
        if self.state_dim < 1 or self.action_dim < 1 or self.action_horizon < 1:
            raise ValueError("state_dim, action_dim, and action_horizon must be positive")
        if self.num_views not in (2, 3):
            raise ValueError("num_views must be 2 or 3")


@dataclass(frozen=True)
class JointTarget:
    joint_positions: np.ndarray
    gripper_closedness: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "joint_positions", _array(self.joint_positions, name="joint_positions", shape=(7,)))
        object.__setattr__(
            self,
            "gripper_closedness",
            _closedness(self.gripper_closedness, name="gripper_closedness"),
        )


@dataclass(frozen=True)
class CartesianTarget:
    position: np.ndarray
    quaternion_xyzw: np.ndarray
    gripper_closedness: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _array(self.position, name="position", shape=(3,)))
        object.__setattr__(
            self,
            "quaternion_xyzw",
            _array(self.quaternion_xyzw, name="quaternion_xyzw", shape=(4,)),
        )
        object.__setattr__(
            self,
            "gripper_closedness",
            _closedness(self.gripper_closedness, name="gripper_closedness"),
        )


CanonicalTarget = JointTarget | CartesianTarget


@dataclass(frozen=True)
class CommandChunk:
    targets: tuple[CanonicalTarget, ...]
    source_monotonic_time_s: float
    raw_actions: np.ndarray

    def __post_init__(self) -> None:
        targets = tuple(self.targets)
        if not targets:
            raise ValueError("command chunk must contain at least one target")
        if len({type(target) for target in targets}) != 1:
            raise ValueError("all command chunk targets must share one type")
        timestamp = float(self.source_monotonic_time_s)
        if not np.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("source_monotonic_time_s must be finite and non-negative")
        actions = np.array(self.raw_actions, dtype=np.float32, copy=True)
        if actions.ndim != 2 or not np.all(np.isfinite(actions)):
            raise ValueError("raw_actions must be a finite rank-2 array")
        actions.setflags(write=False)
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "source_monotonic_time_s", timestamp)
        object.__setattr__(self, "raw_actions", actions)

