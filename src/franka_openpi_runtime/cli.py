"""Staged CLI for metadata, offline checks, shadowing, and guarded live motion."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import monotonic
from typing import Any

import numpy as np

from franka_openpi_runtime.adapters.registry import create_policy_adapter
from franka_openpi_runtime import bootstrap
from franka_openpi_runtime.config import PROJECT_ROOT, RuntimeConfig, load_runtime_config_files
from franka_openpi_runtime.executors.dry_run import DryRunExecutor
from franka_openpi_runtime.executors.franky import FrankyExecutor
from franka_openpi_runtime.hardware.franky_backend import FrankyHardware
from franka_openpi_runtime.hardware.realsense_backend import RealSenseBackend
from franka_openpi_runtime.metadata import normalize_policy_metadata
from franka_openpi_runtime.policy_client import OpenPIWebsocketTransport
from franka_openpi_runtime.run_logging import RunLogger
from franka_openpi_runtime.runtime import PolicyRuntime
from franka_openpi_runtime.safety.cartesian_limits import CartesianSafetyLimits
from franka_openpi_runtime.safety.gate import SafetyGate
from franka_openpi_runtime.safety.joint_limits import JointSafetyLimits
from franka_openpi_runtime.types import HardwareSnapshot


LIVE_COMMANDS = frozenset({"execute-one", "rollout"})
POLICY_COMMANDS = frozenset({"inspect-metadata", "infer-recorded", "shadow", "execute-one", "rollout"})


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--policy-type", choices=("joint", "ee_anchor"), required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--robot-config", type=Path, default=PROJECT_ROOT / "configs/robot.yaml")
    parser.add_argument("--cameras-config", type=Path, default=PROJECT_ROOT / "configs/cameras.yaml")
    parser.add_argument("--safety-config", type=Path, default=PROJECT_ROOT / "configs/safety.yaml")
    parser.add_argument("--rollout-config", type=Path, default=PROJECT_ROOT / "configs/rollout.yaml")
    parser.add_argument("--enable-motion", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="franka-openpi")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in (
        "inspect-metadata",
        "check-cameras",
        "capture-state",
        "infer-recorded",
        "shadow",
        "execute-one",
        "rollout",
    ):
        command = commands.add_parser(name)
        _add_common(command)
        if name == "infer-recorded":
            command.add_argument("--capture", type=Path, required=True)
        if name == "shadow":
            command.add_argument("--steps", type=int, default=1)
    return parser


def _load_config(args: argparse.Namespace) -> RuntimeConfig:
    return load_runtime_config_files(
        robot_path=args.robot_config,
        cameras_path=args.cameras_config,
        safety_path=args.safety_config,
        rollout_path=args.rollout_config,
        project_root=PROJECT_ROOT,
    )


def _safety_gate(config: RuntimeConfig) -> SafetyGate:
    return bootstrap.build_safety_gate(config)


def _transport(args: argparse.Namespace) -> OpenPIWebsocketTransport:
    return bootstrap.build_transport(args.host, args.port)


def _start_hardware(config: RuntimeConfig, *, motion_enabled: bool) -> FrankyHardware:
    return bootstrap.start_hardware(config, motion_enabled=motion_enabled)


def _make_executor(command: str, hardware: Any | None = None):
    if command in LIVE_COMMANDS:
        if hardware is None:
            raise ValueError("live executor requires hardware")
        return bootstrap.build_executor(live=True, hardware=hardware)
    if command == "shadow":
        return bootstrap.build_executor(live=False)
    return None


def _snapshot_from_npz(path: Path) -> HardwareSnapshot:
    with np.load(path, allow_pickle=False) as saved:
        images = {
            name: saved[f"image_{name}"]
            for name in ("cam_high", "cam_left_wrist", "cam_right_wrist")
        }
        return HardwareSnapshot(
            monotonic_time_s=float(saved["monotonic_time_s"]),
            joint_positions=saved["joint_positions"],
            ee_position=saved["ee_position"],
            ee_quaternion_xyzw=saved["ee_quaternion_xyzw"],
            gripper_width_m=float(saved["gripper_width_m"]),
            images_rgb=images,
        )


def _save_snapshot(path: Path, snapshot: HardwareSnapshot) -> None:
    np.savez_compressed(
        path,
        monotonic_time_s=np.array(snapshot.monotonic_time_s),
        joint_positions=snapshot.joint_positions,
        ee_position=snapshot.ee_position,
        ee_quaternion_xyzw=snapshot.ee_quaternion_xyzw,
        gripper_width_m=np.array(snapshot.gripper_width_m),
        **{f"image_{name}": image for name, image in snapshot.images_rgb.items()},
    )


def _inspect_metadata(args: argparse.Namespace) -> int:
    contract = normalize_policy_metadata(
        _transport(args).get_server_metadata(),
        requested_policy_type=args.policy_type,
    )
    print(json.dumps(asdict(contract), indent=2, sort_keys=True))
    return 0


def _check_cameras(args: argparse.Namespace, config: RuntimeConfig) -> int:
    logger = RunLogger.create(project_root=config.project_root, output_root=config.output_root)
    cameras = RealSenseBackend(config.cameras)
    try:
        cameras.start()
        manifest = cameras.save_check_images(logger.run_dir)
    finally:
        cameras.stop()
    print(manifest)
    return 0


def _capture_state(args: argparse.Namespace, config: RuntimeConfig) -> int:
    logger = RunLogger.create(project_root=config.project_root, output_root=config.output_root)
    hardware = _start_hardware(config, motion_enabled=False)
    try:
        snapshot = hardware.capture_snapshot()
        destination = logger.run_dir / "snapshot.npz"
        _save_snapshot(destination, snapshot)
    finally:
        hardware.shutdown()
    print(destination)
    return 0


def _infer_recorded(args: argparse.Namespace, config: RuntimeConfig) -> int:
    transport = _transport(args)
    contract = normalize_policy_metadata(transport.get_server_metadata(), requested_policy_type=args.policy_type)
    adapter = create_policy_adapter(args.policy_type, contract)
    snapshot = _snapshot_from_npz(args.capture)
    response = transport.infer(adapter.build_observation(snapshot, args.prompt))
    chunk = adapter.decode_actions(np.asarray(response["actions"]), snapshot)
    logger = RunLogger.create(project_root=config.project_root, output_root=config.output_root)
    logger.write_contract(contract)
    logger.write_effective_config(config)
    destination = logger.record_chunk(0, chunk)
    print(destination)
    return 0


def _run_robot(args: argparse.Namespace, config: RuntimeConfig, *, live: bool) -> int:
    logger = RunLogger.create(project_root=config.project_root, output_root=config.output_root)
    hardware = _start_hardware(config, motion_enabled=live)
    try:
        executor = _make_executor(args.command, hardware)
        runtime = PolicyRuntime(
            policy_type=args.policy_type,
            transport=_transport(args),
            hardware=hardware,
            safety_gate=_safety_gate(config),
            executor=executor,
            prompt=args.prompt,
            execution_horizon=int(config.rollout["execution_horizon"]),
            logger=logger,
        )
        logger.write_contract(runtime.contract)
        logger.write_effective_config(config)
        if args.command == "execute-one":
            steps = 1
        elif args.command == "shadow":
            steps = args.steps
        else:
            steps = int(config.rollout["max_episode_steps"])
        if steps < 1:
            raise ValueError("steps must be positive")
        for _ in range(steps):
            result = runtime.run_step()
            if result.status == "failed":
                print(json.dumps(asdict(result)), file=sys.stderr)
                return 1
        return 0
    finally:
        hardware.shutdown()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in LIVE_COMMANDS and not args.enable_motion:
        parser.error(f"{args.command} requires --enable-motion")
    try:
        if args.command == "inspect-metadata":
            return _inspect_metadata(args)
        config = _load_config(args)
        if args.command == "check-cameras":
            return _check_cameras(args, config)
        if args.command == "capture-state":
            return _capture_state(args, config)
        if args.command == "infer-recorded":
            return _infer_recorded(args, config)
        if args.command in LIVE_COMMANDS:
            config.require_live_ready(enable_motion=args.enable_motion)
            if args.command == "execute-one":
                confirmation = input("Type EXECUTE ONE SAFE TARGET to continue: ")
                if confirmation != "EXECUTE ONE SAFE TARGET":
                    raise ValueError("operator confirmation did not match")
            return _run_robot(args, config, live=True)
        return _run_robot(args, config, live=False)
    except KeyboardInterrupt:
        print("Interrupted by operator", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
