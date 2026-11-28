"""Adapter for the current fixed-EE-anchor training and inference contract."""

from dataclasses import dataclass

import numpy as np

from franka_openpi_runtime.types import CartesianTarget, CommandChunk, HardwareSnapshot, PolicyContract
from franka_openpi_runtime.adapters.ee_frames import hardware_to_model_pose, model_to_hardware_pose


DEFAULT_MAX_GRIPPER_WIDTH_M = 0.08
_CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def _normalize_quaternion(quaternion: np.ndarray, *, name: str) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float64)
    if quaternion.shape[-1] != 4:
        raise ValueError(f"{name} must end in four quaternion values")
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if np.any(norm < 1e-8) or not np.all(np.isfinite(norm)):
        raise ValueError(f"{name} contains an invalid quaternion")
    return quaternion / norm


def xyzw_to_wxyz(quaternion_xyzw: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion_xyzw)
    if quaternion.shape[-1] != 4:
        raise ValueError("XYZW quaternion must end in dimension four")
    return np.concatenate([quaternion[..., 3:4], quaternion[..., :3]], axis=-1)


def wxyz_to_xyzw(quaternion_wxyz: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion_wxyz)
    if quaternion.shape[-1] != 4:
        raise ValueError("WXYZ quaternion must end in dimension four")
    return np.concatenate([quaternion[..., 1:], quaternion[..., :1]], axis=-1)


def width_to_closedness(width_m: float, *, max_width_m: float = DEFAULT_MAX_GRIPPER_WIDTH_M) -> float:
    if max_width_m <= 0.0:
        raise ValueError("max_width_m must be positive")
    return float(1.0 - np.clip(float(width_m) / max_width_m, 0.0, 1.0))


def width_to_training_closedness(width_m: float) -> float:
    """Match PKL width/0.09 followed by training encoder_to_closedness.

    These are dataset calibration constants, not physical gripper commands.
    Keep width_to_closedness unchanged for joint-mode policies.
    """
    width_m = float(width_m)
    if not np.isfinite(width_m) or width_m < 0.0:
        raise ValueError("gripper width must be finite and non-negative")
    recorded_position = width_m / 0.09
    return float(np.clip((0.8919 - recorded_position) / (0.8919 - 0.5295), 0.0, 1.0))


def _quaternion_multiply_wxyz(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_w, left_xyz = left[..., :1], left[..., 1:]
    right_w, right_xyz = right[..., :1], right[..., 1:]
    return np.concatenate(
        [
            left_w * right_w - np.sum(left_xyz * right_xyz, axis=-1, keepdims=True),
            left_w * right_xyz + right_w * left_xyz + np.cross(left_xyz, right_xyz),
        ],
        axis=-1,
    )


def _rotvec_to_quaternion_wxyz(rotvec: np.ndarray) -> np.ndarray:
    rotvec = np.asarray(rotvec, dtype=np.float64)
    if rotvec.shape[-1] != 3:
        raise ValueError("rotation vector must end in dimension three")
    angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    half_angle = 0.5 * angle
    scale = np.empty_like(angle)
    np.divide(np.sin(half_angle), angle, out=scale, where=angle > 1e-8)
    scale = np.where(angle > 1e-8, scale, 0.5 - angle**2 / 48.0)
    return np.concatenate([np.cos(half_angle), rotvec * scale], axis=-1)


@dataclass(frozen=True)
class EEAnchorPolicyAdapter:
    contract: PolicyContract

    def __post_init__(self) -> None:
        if self.contract.adapter_kind != "ee_anchor":
            raise ValueError("EEAnchorPolicyAdapter requires an ee_anchor contract")

    def make_model_state(self, snapshot: HardwareSnapshot) -> np.ndarray:
        position, quaternion_xyzw = hardware_to_model_pose(
            snapshot.ee_position, snapshot.ee_quaternion_xyzw
        )
        quaternion_wxyz = _normalize_quaternion(
            xyzw_to_wxyz(quaternion_xyzw),
            name="hardware quaternion",
        )
        return np.concatenate(
            [
                position,
                quaternion_wxyz,
                [width_to_training_closedness(snapshot.gripper_width_m)],
            ]
        ).astype(np.float32)

    def build_observation(self, snapshot: HardwareSnapshot, prompt: str) -> dict:
        missing = [name for name in _CAMERAS if name not in snapshot.images_rgb]
        if missing:
            raise ValueError(f"EE-anchor observation is missing cameras: {missing}")
        return {
            "state": self.make_model_state(snapshot),
            "images": {name: snapshot.images_rgb[name] for name in _CAMERAS},
            "prompt": str(prompt),
        }

    def decode_actions(self, actions: np.ndarray, snapshot: HardwareSnapshot) -> CommandChunk:
        raw = np.asarray(actions, dtype=np.float64)
        expected = (self.contract.action_horizon, self.contract.action_dim)
        if raw.shape != expected:
            raise ValueError(f"EE-anchor actions must have shape {expected}, got {raw.shape}")
        if not np.all(np.isfinite(raw)):
            raise ValueError("EE-anchor actions must contain only finite values")

        anchor_position, anchor_xyzw = hardware_to_model_pose(
            snapshot.ee_position, snapshot.ee_quaternion_xyzw
        )
        anchor_quaternion = _normalize_quaternion(
            xyzw_to_wxyz(anchor_xyzw),
            name="anchor quaternion",
        )
        relative_quaternions = _rotvec_to_quaternion_wxyz(raw[:, 3:6])
        target_wxyz = _normalize_quaternion(
            _quaternion_multiply_wxyz(relative_quaternions, anchor_quaternion[None, :]),
            name="target quaternion",
        )
        target_xyzw = wxyz_to_xyzw(target_wxyz)
        positions = anchor_position[None, :] + raw[:, :3]
        positions, target_xyzw = model_to_hardware_pose(positions, target_xyzw)
        targets = tuple(
            CartesianTarget(positions[index], target_xyzw[index], np.clip(raw[index, 6], 0.0, 1.0))
            for index in range(raw.shape[0])
        )
        return CommandChunk(targets, snapshot.monotonic_time_s, raw.astype(np.float32))

