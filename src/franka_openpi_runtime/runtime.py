"""Fail-closed capture/infer/decode/validate/execute state machine."""

from dataclasses import dataclass
from time import monotonic
from typing import Any, Callable, Protocol

import numpy as np

from franka_openpi_runtime.adapters.base import PolicyAdapter
from franka_openpi_runtime.adapters.registry import create_policy_adapter
from franka_openpi_runtime.hardware.base import FrankaHardware
from franka_openpi_runtime.metadata import normalize_policy_metadata
from franka_openpi_runtime.policy_client import PolicyTransport
from franka_openpi_runtime.safety.gate import SafetyGate, SafetyResult, ValidatedTarget
from franka_openpi_runtime.scheduler import DecodedChunkScheduler
from franka_openpi_runtime.types import CanonicalTarget, PolicyContract, PolicyType


class TargetExecutor(Protocol):
    status: str

    def execute(self, target: ValidatedTarget) -> None: ...


class EventLogger(Protocol):
    def log_event(self, event: str, **fields: Any) -> None: ...

    def record_chunk(self, index: int, chunk: Any) -> Any: ...


@dataclass(frozen=True)
class StepResult:
    status: str
    executed_count: int
    safety_code: str
    error: str | None = None


class PolicyRuntime:
    def __init__(
        self,
        *,
        policy_type: PolicyType,
        transport: PolicyTransport,
        hardware: FrankaHardware,
        safety_gate: SafetyGate,
        executor: TargetExecutor,
        prompt: str,
        execution_horizon: int = 1,
        logger: EventLogger | None = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        metadata = transport.get_server_metadata()
        self.contract: PolicyContract = normalize_policy_metadata(
            metadata,
            requested_policy_type=policy_type,
        )
        self.adapter: PolicyAdapter = create_policy_adapter(policy_type, self.contract)
        self.transport = transport
        self.hardware = hardware
        self.safety_gate = safety_gate
        self.executor = executor
        self.prompt = str(prompt)
        self.scheduler = DecodedChunkScheduler(
            execution_horizon=execution_horizon,
            policy_horizon=self.contract.action_horizon,
        )
        self.execution_horizon = int(execution_horizon)
        self.logger = logger
        self.clock = clock
        self._chunk_index = 0
        self.terminal = False

    def _event(self, event: str, **fields: Any) -> None:
        if self.logger is not None:
            self.logger.log_event(event, **fields)

    def _fail(self, error: Exception | str, *, code: str) -> StepResult:
        self.scheduler.reset()
        try:
            self.hardware.stop()
        except Exception as stop_error:
            self._event("stop_failed", error=repr(stop_error))
        self.terminal = True
        message = str(error)
        self._event("runtime_failed", code=code, error=message)
        return StepResult("failed", 0, code, message)

    def run_step(self) -> StepResult:
        if self.terminal:
            return StepResult("failed", 0, "terminal", "runtime is terminal after a previous failure")
        try:
            snapshot = self.hardware.capture_snapshot()
            observation = self.adapter.build_observation(snapshot, self.prompt)
            if self.contract.adapter_kind == "ee_anchor":
                self._event(
                    "ee_frame_observation",
                    chunk_index=self._chunk_index,
                    prompt=self.prompt,
                    model_frame="panda_link8",
                    hardware_frame="franky_ee",
                    model_state=observation["state"],
                    hardware_position=snapshot.ee_position,
                    hardware_quaternion_xyzw=snapshot.ee_quaternion_xyzw,
                    gripper_width_m=snapshot.gripper_width_m,
                )
            response = self.transport.infer(observation)
            actions = np.asarray(response["actions"])
            chunk = self.adapter.decode_actions(actions, snapshot)
            safety, authorized = self.safety_gate.validate_and_authorize(
                snapshot,
                chunk,
                now_s=self.clock(),
                authorization_horizon=self.execution_horizon,
            )
            self._event("safety", allowed=safety.allowed, code=safety.code, message=safety.message)
            if not safety.allowed:
                return self._fail(safety.message, code=safety.code)
            if self.logger is not None:
                self.logger.record_chunk(self._chunk_index, chunk)
            self._chunk_index += 1
            self.scheduler.load(chunk)
            executed = 0
            while (target := self.scheduler.next_target()) is not None:
                self.executor.execute(authorized[executed])
                executed += 1
            status = getattr(self.executor, "status", "executed")
            self._event("step_complete", status=status, executed_count=executed)
            return StepResult(status, executed, "ok")
        except Exception as error:
            return self._fail(error, code="runtime_exception")
