"""Load and validate project-local runtime configuration."""

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
_SERIAL_PLACEHOLDER_PREFIX = "REPLACE_WITH_SERIAL_"


def _mapping(value: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return dict(value)


def _positive(value: Any, *, name: str, maximum: float | None = None) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric") from error
    if parsed <= 0.0 or (maximum is not None and parsed > maximum):
        suffix = f" and <= {maximum}" if maximum is not None else ""
        raise ValueError(f"{name} must be positive{suffix}")
    return parsed


def _inside(root: Path, candidate: Path) -> Path:
    root = root.resolve()
    candidate = candidate.resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"path must remain inside project root: {candidate}")
    return candidate


@dataclass(frozen=True)
class RuntimeConfig:
    project_root: Path
    output_root: Path
    robot: Mapping[str, Any]
    cameras: Mapping[str, Mapping[str, Any]]
    safety: Mapping[str, Any]
    rollout: Mapping[str, Any]

    @property
    def camera_serials_configured(self) -> bool:
        return all(
            bool(camera["serial"]) and not str(camera["serial"]).startswith(_SERIAL_PLACEHOLDER_PREFIX)
            for camera in self.cameras.values()
        )

    def require_live_ready(self, *, enable_motion: bool) -> None:
        if not enable_motion:
            raise ValueError("live execution requires --enable-motion")
        if not bool(self.robot["motion_enabled"]):
            raise ValueError("robot.yaml motion_enabled must be true for live execution")
        if not bool(self.safety["confirmed"]):
            raise ValueError("safety limits must be measured and confirmed before live execution")
        if not self.camera_serials_configured:
            raise ValueError("camera serial placeholders must be replaced before live execution")

    def as_dict(self) -> dict[str, Any]:
        return {
            "project_root": str(self.project_root),
            "output_root": str(self.output_root),
            "robot": dict(self.robot),
            "cameras": {name: dict(value) for name, value in self.cameras.items()},
            "safety": dict(self.safety),
            "rollout": dict(self.rollout),
        }


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"missing configuration file: {path}")
    with path.open("r", encoding="utf-8") as stream:
        return _mapping(yaml.safe_load(stream), name=path.name)


def load_runtime_config(config_dir: Path, *, project_root: Path = PROJECT_ROOT) -> RuntimeConfig:
    config_dir = Path(config_dir)
    return load_runtime_config_files(
        robot_path=config_dir / "robot.yaml",
        cameras_path=config_dir / "cameras.yaml",
        safety_path=config_dir / "safety.yaml",
        rollout_path=config_dir / "rollout.yaml",
        project_root=project_root,
    )


def load_runtime_config_files(
    *,
    robot_path: Path,
    cameras_path: Path,
    safety_path: Path,
    rollout_path: Path,
    project_root: Path = PROJECT_ROOT,
) -> RuntimeConfig:
    project_root = Path(project_root).resolve()
    robot = _load_yaml(Path(robot_path))
    camera_document = _load_yaml(Path(cameras_path))
    safety = _load_yaml(Path(safety_path))
    rollout = _load_yaml(Path(rollout_path))

    if robot.get("hardware_quaternion_order") != "xyzw":
        raise ValueError("Franky hardware_quaternion_order must be xyzw")
    _positive(robot.get("relative_velocity"), name="relative_velocity", maximum=1.0)
    _positive(robot.get("relative_acceleration"), name="relative_acceleration", maximum=1.0)
    if not isinstance(robot.get("motion_enabled"), bool):
        raise ValueError("motion_enabled must be boolean")

    cameras = _mapping(camera_document.get("cameras"), name="cameras")
    if set(cameras) != set(REQUIRED_CAMERAS):
        raise ValueError(f"cameras must contain exactly {REQUIRED_CAMERAS}")
    serials: list[str] = []
    normalized_cameras: dict[str, Mapping[str, Any]] = {}
    for name in REQUIRED_CAMERAS:
        camera = _mapping(cameras[name], name=name)
        serial = camera.get("serial")
        if not isinstance(serial, str) or not serial.strip():
            raise ValueError(f"camera {name} is missing a serial")
        serials.append(serial)
        for field in ("width", "height", "fps"):
            _positive(camera.get(field), name=f"{name}.{field}")
        normalized_cameras[name] = MappingProxyType(camera)
    if len(set(serials)) != len(serials):
        raise ValueError("camera serials must be unique")

    if not isinstance(safety.get("confirmed"), bool):
        raise ValueError("safety.confirmed must be boolean")
    execution_horizon = rollout.get("execution_horizon")
    max_episode_steps = rollout.get("max_episode_steps")
    if isinstance(execution_horizon, bool) or not isinstance(execution_horizon, int) or execution_horizon < 1:
        raise ValueError("execution_horizon must be a positive integer")
    if isinstance(max_episode_steps, bool) or not isinstance(max_episode_steps, int) or max_episode_steps < 1:
        raise ValueError("max_episode_steps must be a positive integer")
    output_value = rollout.get("output_dir")
    if not isinstance(output_value, str) or not output_value:
        raise ValueError("output_dir must be a non-empty string")
    output_candidate = Path(output_value)
    if not output_candidate.is_absolute():
        output_candidate = project_root / output_candidate
    output_root = _inside(project_root, output_candidate)

    return RuntimeConfig(
        project_root=project_root,
        output_root=output_root,
        robot=MappingProxyType(robot),
        cameras=MappingProxyType(normalized_cameras),
        safety=MappingProxyType(safety),
        rollout=MappingProxyType(rollout),
    )
