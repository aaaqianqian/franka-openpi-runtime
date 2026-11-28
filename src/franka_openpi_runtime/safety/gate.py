"""Atomic, fail-closed safety gate for decoded command chunks."""

from dataclasses import dataclass

import numpy as np

from franka_openpi_runtime.safety.cartesian_limits import CartesianSafetyLimits, validate_cartesian_target
from franka_openpi_runtime.safety.joint_limits import JointSafetyLimits, validate_joint_target
from franka_openpi_runtime.types import CanonicalTarget, CartesianTarget, CommandChunk, HardwareSnapshot, JointTarget


@dataclass(frozen=True)
class SafetyResult:
    allowed: bool
    code: str
    message: str


@dataclass(frozen=True)
class ValidatedTarget:
    target: CanonicalTarget
    safety: SafetyResult

    def __post_init__(self) -> None:
        if not self.safety.allowed:
            raise ValueError("cannot authorize a target from a rejected safety result")


@dataclass(frozen=True)
class SafetyGate:
    joint_limits: JointSafetyLimits
    cartesian_limits: CartesianSafetyLimits
    max_snapshot_age_s: float
    max_command_age_s: float
    max_anchor_age_s: float

    def __post_init__(self) -> None:
        for name in ("max_snapshot_age_s", "max_command_age_s", "max_anchor_age_s"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)

    def validate_chunk(
        self,
        snapshot: HardwareSnapshot,
        chunk: CommandChunk,
        *,
        now_s: float,
        authorization_horizon: int | None = None,
    ) -> SafetyResult:
        if authorization_horizon is None:
            targets = chunk.targets
        else:
            if (
                isinstance(authorization_horizon, bool)
                or not isinstance(authorization_horizon, int)
                or not 1 <= authorization_horizon <= len(chunk.targets)
            ):
                raise ValueError("authorization_horizon must be in [1, chunk horizon]")
            targets = chunk.targets[:authorization_horizon]
        now = float(now_s)
        if not np.isfinite(now):
            return SafetyResult(False, "invalid_time", "current monotonic time is not finite")
        snapshot_age = now - snapshot.monotonic_time_s
        command_age = now - chunk.source_monotonic_time_s
        if snapshot_age < 0.0 or command_age < 0.0:
            return SafetyResult(False, "future_timestamp", "snapshot or command timestamp is in the future")
        if snapshot_age > self.max_snapshot_age_s:
            return SafetyResult(False, "stale_snapshot", "hardware snapshot is too old")
        if command_age > self.max_command_age_s:
            return SafetyResult(False, "stale_command", "decoded command chunk is too old")
        if isinstance(chunk.targets[0], CartesianTarget) and command_age > self.max_anchor_age_s:
            return SafetyResult(False, "stale_anchor", "EE anchor used for decoding is too old")

        for index, target in enumerate(targets):
            if isinstance(target, JointTarget):
                failure = validate_joint_target(snapshot, target, self.joint_limits)
            elif isinstance(target, CartesianTarget):
                failure = validate_cartesian_target(snapshot, target, self.cartesian_limits)
            else:
                failure = ("unsupported_target", f"unsupported canonical target {type(target).__name__}")
            if failure is not None:
                code, message = failure
                return SafetyResult(False, code, f"target[{index}]: {message}")
        message = (
            "all canonical targets passed safety validation"
            if authorization_horizon is None
            else "authorized target prefix passed safety validation"
        )
        return SafetyResult(True, "ok", message)

    def validate_and_authorize(
        self,
        snapshot: HardwareSnapshot,
        chunk: CommandChunk,
        *,
        now_s: float,
        authorization_horizon: int | None = None,
    ) -> tuple[SafetyResult, tuple[ValidatedTarget, ...]]:
        result = self.validate_chunk(
            snapshot,
            chunk,
            now_s=now_s,
            authorization_horizon=authorization_horizon,
        )
        if not result.allowed:
            return result, ()
        targets = chunk.targets if authorization_horizon is None else chunk.targets[:authorization_horizon]
        return result, tuple(ValidatedTarget(target, result) for target in targets)
