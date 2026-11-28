"""Deterministic hardware double for offline runtime verification."""

from dataclasses import dataclass, field

from franka_openpi_runtime.hardware.gripper import GripperState
from franka_openpi_runtime.types import CartesianTarget, HardwareSnapshot, JointTarget


@dataclass
class FakeFrankaHardware:
    snapshot: HardwareSnapshot
    motion_calls: list[object] = field(default_factory=list)
    capture_count: int = 0
    stop_count: int = 0
    shutdown_count: int = 0

    def capture_snapshot(self) -> HardwareSnapshot:
        self.capture_count += 1
        return self.snapshot

    def move_joint(self, target: JointTarget) -> None:
        self.motion_calls.append(("joint", target))

    def move_cartesian(self, target: CartesianTarget) -> None:
        self.motion_calls.append(("cartesian", target))

    def command_gripper(self, command: GripperState) -> None:
        self.motion_calls.append(("gripper", command))

    def stop(self) -> None:
        self.stop_count += 1

    def shutdown(self) -> None:
        self.shutdown_count += 1
