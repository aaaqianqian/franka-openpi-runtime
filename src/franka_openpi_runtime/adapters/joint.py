"""Adapter for Doo-mon-style absolute Franka joint policy output."""

from dataclasses import dataclass

import numpy as np

from franka_openpi_runtime.adapters.ee_anchor import width_to_closedness
from franka_openpi_runtime.types import CommandChunk, HardwareSnapshot, JointTarget, PolicyContract


@dataclass(frozen=True)
class JointPolicyAdapter:
    contract: PolicyContract

    def __post_init__(self) -> None:
        if self.contract.adapter_kind != "joint":
            raise ValueError("JointPolicyAdapter requires a joint contract")

    def build_observation(self, snapshot: HardwareSnapshot, prompt: str) -> dict:
        required = ("cam_high", "cam_left_wrist")
        missing = [name for name in required if name not in snapshot.images_rgb]
        if missing:
            raise ValueError(f"joint observation is missing cameras: {missing}")
        gripper_state = (
            snapshot.gripper_width_m
            if self.contract.gripper_state == "width_m"
            else width_to_closedness(snapshot.gripper_width_m)
        )
        observation = {
            "observation/state": np.concatenate([snapshot.joint_positions, [gripper_state]]).astype(np.float32),
            "observation/image": snapshot.images_rgb["cam_high"],
            "observation/wrist_image": snapshot.images_rgb["cam_left_wrist"],
            "prompt": str(prompt),
        }
        if self.contract.num_views == 3:
            if "cam_right_wrist" not in snapshot.images_rgb:
                raise ValueError("three-view joint observation is missing cam_right_wrist")
            observation["observation/second_image"] = snapshot.images_rgb["cam_right_wrist"]
        return observation

    def decode_actions(self, actions: np.ndarray, snapshot: HardwareSnapshot) -> CommandChunk:
        raw = np.asarray(actions, dtype=np.float64)
        expected = (self.contract.action_horizon, self.contract.action_dim)
        if raw.shape != expected:
            raise ValueError(f"joint actions must have shape {expected}, got {raw.shape}")
        if not np.all(np.isfinite(raw)):
            raise ValueError("joint actions must contain only finite values")
        targets = tuple(
            JointTarget(raw[index, :7], np.clip(raw[index, 7], 0.0, 1.0)) for index in range(raw.shape[0])
        )
        return CommandChunk(targets, snapshot.monotonic_time_s, raw.astype(np.float32))

