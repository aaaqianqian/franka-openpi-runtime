"""Shared constructors for CLI and zzh-aligned experiment entry points."""

from typing import Any

from franka_openpi_runtime.config import RuntimeConfig
from franka_openpi_runtime.executors.dry_run import DryRunExecutor
from franka_openpi_runtime.executors.franky import FrankyExecutor
from franka_openpi_runtime.hardware.franky_backend import FrankyHardware
from franka_openpi_runtime.hardware.realsense_backend import RealSenseBackend
from franka_openpi_runtime.policy_client import OpenPIWebsocketTransport
from franka_openpi_runtime.safety.cartesian_limits import CartesianSafetyLimits
from franka_openpi_runtime.safety.gate import SafetyGate
from franka_openpi_runtime.safety.joint_limits import JointSafetyLimits


def build_safety_gate(config: RuntimeConfig) -> SafetyGate:
    joint = config.safety["joint"]
    cartesian = config.safety["cartesian"]
    timing = config.safety["time"]
    return SafetyGate(
        JointSafetyLimits(joint["lower_rad"], joint["upper_rad"], joint["max_delta_rad"]),
        CartesianSafetyLimits(
            cartesian["workspace_min_m"],
            cartesian["workspace_max_m"],
            cartesian["max_translation_m"],
            cartesian["max_rotation_rad"],
            cartesian["quaternion_norm_tolerance"],
        ),
        timing["max_snapshot_age_s"],
        timing["max_command_age_s"],
        timing["max_anchor_age_s"],
    )


def build_transport(host: str, port: int) -> OpenPIWebsocketTransport:
    return OpenPIWebsocketTransport(host, port)


def start_hardware(config: RuntimeConfig, *, motion_enabled: bool) -> FrankyHardware:
    cameras = RealSenseBackend(config.cameras)
    cameras.start()
    robot = config.robot
    gripper = robot["gripper"]
    try:
        return FrankyHardware(
            robot_ip=robot["robot_ip"],
            cameras=cameras,
            motion_enabled=motion_enabled,
            relative_velocity=robot["relative_velocity"],
            relative_acceleration=robot["relative_acceleration"],
            gripper_open_width_m=gripper["open_width_m"],
            gripper_grasp_width_m=gripper["grasp_width_m"],
            gripper_speed_m_s=gripper["speed_m_s"],
            gripper_force_n=gripper["force_n"],
            gripper_epsilon_outer=gripper["epsilon_outer"],
        )
    except Exception:
        cameras.stop()
        raise


def build_executor(*, live: bool, hardware: Any | None = None):
    if not live:
        return DryRunExecutor()
    if hardware is None:
        raise ValueError("live executor requires hardware")
    return FrankyExecutor(hardware)
