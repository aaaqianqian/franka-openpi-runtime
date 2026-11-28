"""Guarded Franky hardware backend with no automatic recovery or retry."""

from collections.abc import Callable
from time import monotonic
from typing import Any

import numpy as np

from franka_openpi_runtime.hardware.gripper import GripperState
from franka_openpi_runtime.adapters.ee_frames import validate_hardware_tool_transform
from franka_openpi_runtime.types import CartesianTarget, HardwareSnapshot, JointTarget


class FrankyHardwareError(RuntimeError):
    pass


class FrankyHardware:
    def __init__(
        self,
        *,
        robot_ip: str,
        cameras: Any,
        motion_enabled: bool,
        relative_velocity: float,
        relative_acceleration: float,
        gripper_open_width_m: float,
        gripper_grasp_width_m: float,
        gripper_speed_m_s: float,
        gripper_force_n: float,
        gripper_epsilon_outer: float = 0.1,
        franky_module: Any | None = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if franky_module is None:
            import franky

            franky_module = franky
        if not robot_ip:
            raise ValueError("robot_ip must not be empty")
        self._franky = franky_module
        self._cameras = cameras
        self._motion_enabled = bool(motion_enabled)
        self._clock = clock
        self._open_width_m = float(gripper_open_width_m)
        self._grasp_width_m = float(gripper_grasp_width_m)
        self._gripper_speed_m_s = float(gripper_speed_m_s)
        self._gripper_force_n = float(gripper_force_n)
        self._gripper_epsilon_outer = float(gripper_epsilon_outer)
        if not np.isfinite(self._gripper_epsilon_outer) or self._gripper_epsilon_outer <= 0.0:
            raise ValueError("gripper epsilon_outer must be finite and positive")
        if not 0.0 < relative_velocity <= 1.0 or not 0.0 < relative_acceleration <= 1.0:
            raise ValueError("relative velocity and acceleration must be in (0, 1]")
        if not 0.0 <= self._grasp_width_m <= self._open_width_m <= 0.08:
            raise ValueError("gripper widths must satisfy 0 <= grasp <= open <= 0.08 meters")
        if self._gripper_speed_m_s <= 0.0 or self._gripper_force_n <= 0.0:
            raise ValueError("gripper speed and force must be positive")
        self.robot = franky_module.Robot(robot_ip)
        self.gripper = franky_module.Gripper(robot_ip)
        dynamics = franky_module.RelativeDynamicsFactor(
            float(relative_velocity),
            float(relative_acceleration),
            float(relative_acceleration),
        )
        self.robot.relative_dynamics_factor = dynamics

    @property
    def motion_enabled(self) -> bool:
        return self._motion_enabled

    def _require_motion(self) -> None:
        if not self._motion_enabled:
            raise PermissionError("Franky motion is disabled; pass the explicit live motion gate")

    def capture_snapshot(self) -> HardwareSnapshot:
        try:
            tool = self.robot.state.F_T_EE
            validate_hardware_tool_transform(tool.translation, tool.quaternion)
            pose = self.robot.current_pose.end_effector_pose
            return HardwareSnapshot(
                monotonic_time_s=self._clock(),
                joint_positions=np.asarray(self.robot.current_joint_positions, dtype=np.float64),
                ee_position=np.asarray(pose.translation, dtype=np.float64),
                ee_quaternion_xyzw=np.asarray(pose.quaternion, dtype=np.float64),
                gripper_width_m=float(self.gripper.width),
                images_rgb=self._cameras.capture(),
            )
        except Exception as error:
            raise FrankyHardwareError(f"failed to capture Franky state: {error}") from error

    def move_joint(self, target: JointTarget) -> None:
        self._require_motion()
        try:
            state = self._franky.JointState(position=np.asarray(target.joint_positions, dtype=np.float64))
            self.robot.move(self._franky.JointMotion(target=state), asynchronous=False)
        except Exception as error:
            raise FrankyHardwareError(f"Franky joint motion failed: {error}") from error

    def move_cartesian(self, target: CartesianTarget) -> None:
        self._require_motion()
        try:
            pose = self._franky.Affine(
                translation=np.asarray(target.position, dtype=np.float64),
                quaternion=np.asarray(target.quaternion_xyzw, dtype=np.float64),
            )
            self.robot.move(self._franky.CartesianMotion(target=pose), asynchronous=False)
        except Exception as error:
            raise FrankyHardwareError(f"Franky Cartesian motion failed: {error}") from error

    def command_gripper(self, command: GripperState) -> bool:
        self._require_motion()
        try:
            if command == GripperState.OPEN:
                success = self.gripper.move(width=self._open_width_m, speed=self._gripper_speed_m_s)
            elif command == GripperState.CLOSED:
                success = self.gripper.grasp(
                    width=self._grasp_width_m,
                    speed=self._gripper_speed_m_s,
                    force=self._gripper_force_n,
                    epsilon_outer=self._gripper_epsilon_outer,
                )
            else:
                raise ValueError(f"unsupported gripper command: {command}")
            if not success:
                if command == GripperState.CLOSED:
                    reopened = self.gripper.move(width=self._open_width_m, speed=self._gripper_speed_m_s)
                    if not reopened:
                        raise FrankyHardwareError("Franky gripper failed to reopen after an unconfirmed grasp")
                    return False
                raise FrankyHardwareError(f"Franky gripper command reported failure: {command.value}")
            return True
        except FrankyHardwareError:
            raise
        except Exception as error:
            raise FrankyHardwareError(f"Franky gripper command failed: {error}") from error

    def stop(self) -> None:
        errors = []
        for device in (self.robot, self.gripper):
            try:
                device.stop()
            except Exception as error:
                errors.append(error)
        if errors:
            raise FrankyHardwareError(f"failed to stop all Franky devices: {errors}")

    def shutdown(self) -> None:
        camera_error = None
        try:
            self._cameras.stop()
        except Exception as error:
            camera_error = error
        try:
            self.stop()
        finally:
            if camera_error is not None:
                raise FrankyHardwareError(f"failed to stop cameras: {camera_error}") from camera_error
