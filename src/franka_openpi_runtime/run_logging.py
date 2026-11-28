"""Auditable per-run records constrained to the user's project directory."""

from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np

from franka_openpi_runtime.types import CartesianTarget, CommandChunk, JointTarget, PolicyContract


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _ensure_inside(root: Path, path: Path) -> Path:
    root = root.resolve()
    path = path.resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"run path must remain inside project root: {path}")
    return path


@dataclass
class RunLogger:
    project_root: Path
    run_dir: Path

    @classmethod
    def create(
        cls,
        *,
        project_root: Path,
        output_root: Path,
        now: datetime | None = None,
    ) -> "RunLogger":
        root = Path(project_root).resolve()
        output = _ensure_inside(root, Path(output_root))
        output.mkdir(parents=True, exist_ok=True)
        timestamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S_%f")
        run_dir = _ensure_inside(root, output / timestamp)
        run_dir.mkdir(parents=False, exist_ok=False)
        return cls(root, run_dir)

    def _write_json(self, name: str, value: Any) -> None:
        destination = _ensure_inside(self.project_root, self.run_dir / name)
        with destination.open("x", encoding="utf-8") as stream:
            json.dump(_jsonable(value), stream, indent=2, sort_keys=True)
            stream.write("\n")

    def write_contract(self, contract: PolicyContract) -> None:
        self._write_json("contract.json", contract)

    def write_effective_config(self, config: Any) -> None:
        value = config.as_dict() if hasattr(config, "as_dict") else config
        self._write_json("effective_config.json", value)

    def log_event(self, event: str, **fields: Any) -> None:
        destination = _ensure_inside(self.project_root, self.run_dir / "events.jsonl")
        record = {"event": str(event), **fields}
        with destination.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(_jsonable(record), sort_keys=True) + "\n")

    def record_chunk(self, index: int, chunk: CommandChunk) -> Path:
        if index < 0:
            raise ValueError("chunk index must be non-negative")
        destination = _ensure_inside(self.project_root, self.run_dir / f"chunk_{index:06d}.npz")
        first = chunk.targets[0]
        closedness = np.array([target.gripper_closedness for target in chunk.targets], dtype=np.float32)
        values: dict[str, Any] = {
            "raw_actions": chunk.raw_actions,
            "source_monotonic_time_s": np.array(chunk.source_monotonic_time_s),
            "gripper_closedness": closedness,
        }
        if isinstance(first, CartesianTarget):
            values["target_kind"] = np.array("cartesian")
            values["positions"] = np.stack([target.position for target in chunk.targets])
            values["quaternions_xyzw"] = np.stack([target.quaternion_xyzw for target in chunk.targets])
        elif isinstance(first, JointTarget):
            values["target_kind"] = np.array("joint")
            values["joint_positions"] = np.stack([target.joint_positions for target in chunk.targets])
        else:
            raise TypeError(f"unsupported command target: {type(first).__name__}")
        np.savez_compressed(destination, **values)
        return destination
