"""Live executor accepting only SafetyGate-authorized targets."""

from dataclasses import dataclass, field

from franka_openpi_runtime.hardware.base import FrankaHardware
from franka_openpi_runtime.hardware.gripper import GripperStateMachine
from franka_openpi_runtime.safety.gate import ValidatedTarget
from franka_openpi_runtime.types import CartesianTarget, JointTarget


@dataclass
class FrankyExecutor:
    hardware: FrankaHardware
    gripper: GripperStateMachine = field(default_factory=GripperStateMachine)
    status: str = "executed"

    def execute(self, validated: ValidatedTarget) -> None:
        if not isinstance(validated, ValidatedTarget):
            raise TypeError("FrankyExecutor requires a ValidatedTarget from SafetyGate")
        target = validated.target
        if isinstance(target, JointTarget):
            self.hardware.move_joint(target)
        elif isinstance(target, CartesianTarget):
            self.hardware.move_cartesian(target)
        else:
            raise TypeError(f"unsupported validated target: {type(target).__name__}")
        gripper_command = self.gripper.update(target.gripper_closedness)
        if gripper_command is not None:
            grasp_confirmed = self.hardware.command_gripper(gripper_command)
            if gripper_command.value == "closed" and grasp_confirmed is False:
                self.gripper.reset()
