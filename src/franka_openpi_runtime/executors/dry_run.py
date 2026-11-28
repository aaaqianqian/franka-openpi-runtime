"""Executor that records canonical targets and cannot access robot hardware."""

from dataclasses import dataclass, field

from franka_openpi_runtime.safety.gate import ValidatedTarget
from franka_openpi_runtime.types import CanonicalTarget


@dataclass
class DryRunExecutor:
    executed_targets: list[CanonicalTarget] = field(default_factory=list)
    status: str = "dry_run"

    def execute(self, validated: ValidatedTarget) -> None:
        if not isinstance(validated, ValidatedTarget):
            raise TypeError("DryRunExecutor requires a ValidatedTarget")
        self.executed_targets.append(validated.target)
