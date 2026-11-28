"""Hardware protocol kept independent from Franky and RealSense imports."""

from typing import Protocol

from franka_openpi_runtime.hardware.gripper import GripperState
from franka_openpi_runtime.types import CartesianTarget, HardwareSnapshot, JointTarget


class FrankaHardware(Protocol):
    def capture_snapshot(self) -> HardwareSnapshot: ...

    def move_joint(self, target: JointTarget) -> None: ...

    def move_cartesian(self, target: CartesianTarget) -> None: ...

    def command_gripper(self, command: GripperState) -> bool: ...

    def stop(self) -> None: ...

    def shutdown(self) -> None: ...
