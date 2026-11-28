"""zzh-shaped reset facade over the guarded Franka hardware backend."""

from collections.abc import Callable
import time
from typing import Any

import numpy as np

from franka_openpi_runtime.hardware.gripper import GripperState
from franka_openpi_runtime.types import JointTarget, CartesianTarget
from franka_openpi_runtime.adapters.ee_frames import hardware_to_model_pose, model_to_hardware_pose
from scipy.spatial.transform import Rotation
from utils import get_start_joints, offset_start_pose


class FrankaRealEnvironment:
    """Provide task reset semantics without replacing the current policy runtime."""

    def __init__(
        self,
        *,
        hardware: Any,
        task_name: str,
        joint_lower_rad,
        joint_upper_rad,
        settle_s: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
        start_variant=None,
        cartesian_limits=None,
    ) -> None:
        lower = np.asarray(joint_lower_rad, dtype=np.float64)
        upper = np.asarray(joint_upper_rad, dtype=np.float64)
        if lower.shape != (7,) or upper.shape != (7,):
            raise ValueError("joint reset limits must each contain seven values")
        if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)) or np.any(lower >= upper):
            raise ValueError("joint reset limits must be finite and lower than upper")
        settle = float(settle_s)
        if not np.isfinite(settle) or settle <= 0.0:
            raise ValueError("settle_s must be finite and positive")
        self.hardware = hardware
        self.task_name = str(task_name)
        self._joint_lower_rad = lower
        self._joint_upper_rad = upper
        self._settle_s = settle
        self._sleep = sleep
        self.start_variant = start_variant or {"name": "nominal", "translation_m": [0., 0., 0.], "yaw_deg": 0.}
        self.cartesian_limits = cartesian_limits
        self.logger = None

    def _log(self, event, **fields):
        if self.logger is not None:
            self.logger.log_event(event, task_name=self.task_name, start_variant=self.start_variant, **fields)

    def _pose(self):
        snapshot = self.hardware.capture_snapshot()
        if np.any(snapshot.joint_positions < self._joint_lower_rad) or np.any(snapshot.joint_positions > self._joint_upper_rad):
            raise ValueError("measured reset joints outside configured limits")
        p, q = hardware_to_model_pose(snapshot.ee_position, snapshot.ee_quaternion_xyzw)
        return p, q, {"link8_position": p, "link8_quaternion_xyzw": q,
                      "hardware_position": snapshot.ee_position, "hardware_quaternion_xyzw": snapshot.ee_quaternion_xyzw,
                      "joint_positions": snapshot.joint_positions, "gripper_width_m": snapshot.gripper_width_m}

    def _apply_start_variant(self):
        p, q, nominal = self._pose()
        target_p, target_q = offset_start_pose(p, q, self.start_variant)
        self._log("reset_target", nominal=nominal, target_link8_position=target_p, target_link8_quaternion_xyzw=target_q)
        if self.cartesian_limits is None:
            raise ValueError("OOD reset requires Cartesian workspace limits")
        limits = self.cartesian_limits
        # Subdivide the requested link8 path. This is a workspace check, not IK/collision checking.
        count = max(1, int(np.ceil(np.linalg.norm(target_p - p) / .01)),
                    int(np.ceil(abs(self.start_variant["yaw_deg"]) / 3.)))
        if count > 100:
            raise ValueError("OOD reset offset exceeds 100 initialization waypoints")
        targets = []
        for fraction in np.linspace(0., 1., count + 1):
            partial = {"translation_m": np.asarray(self.start_variant["translation_m"]) * fraction,
                       "yaw_deg": self.start_variant["yaw_deg"] * fraction}
            lp, lq = offset_start_pose(p, q, partial)
            hp, hq = model_to_hardware_pose(lp, lq)
            if np.any(hp < limits["workspace_min_m"]) or np.any(hp > limits["workspace_max_m"]):
                raise ValueError("OOD reset path outside configured TCP workspace")
            targets.append(CartesianTarget(hp, hq, 0.0))
        for target in targets[1:]:
            current = self.hardware.capture_snapshot()
            distance = np.linalg.norm(target.position - current.ee_position)
            angle = (Rotation.from_quat(target.quaternion_xyzw) * Rotation.from_quat(current.ee_quaternion_xyzw).inv()).magnitude()
            if distance > limits["max_translation_m"] or angle > limits["max_rotation_rad"]:
                raise ValueError("OOD reset waypoint exceeds configured step limits")
            self.hardware.move_cartesian(target)
        self._sleep(self._settle_s)
        actual_p, actual_q, achieved = self._pose()
        position_error = float(np.linalg.norm(actual_p - target_p))
        rotation_error_deg = float(np.rad2deg((Rotation.from_quat(actual_q) * Rotation.from_quat(target_q).inv()).magnitude()))
        self._log("reset_achieved", actual=achieved, position_error_m=position_error, rotation_error_deg=rotation_error_deg)
        if position_error > .005 or rotation_error_deg > 2.:
            raise ValueError("OOD reset did not reach target within 5 mm / 2 degrees")

    def reset(self, *, fake: bool = False) -> None:
        """Reset joints and gripper unless the operator selected current-pose mode."""
        if fake:
            if self.start_variant["name"] != "nominal":
                raise ValueError("--start-wo-reset cannot be combined with an OOD start variant")
            self._log("reset_skipped")
            return
        self._log("reset_started")
        joints = get_start_joints(self.task_name)
        if np.any(joints < self._joint_lower_rad) or np.any(joints > self._joint_upper_rad):
            raise ValueError(f"start pose for {self.task_name} is outside configured joint limits")
        self.hardware.move_joint(JointTarget(joints, gripper_closedness=0.0))
        self.hardware.command_gripper(GripperState.OPEN)
        self._sleep(self._settle_s)
        if self.start_variant["name"] != "nominal":
            self._apply_start_variant()
        elif self.logger is not None:
            _, _, actual = self._pose()
            self._log("reset_achieved", actual=actual)
