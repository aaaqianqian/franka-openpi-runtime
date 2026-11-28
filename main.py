"""zzh-shaped real-robot entry point backed by the guarded OpenPI runtime."""

import argparse
from pathlib import Path
import sys
from typing import Callable

from env import FrankaRealEnvironment
from franka_openpi_runtime import bootstrap
from franka_openpi_runtime.config import PROJECT_ROOT, load_runtime_config_files
from franka_openpi_runtime.run_logging import RunLogger
from franka_openpi_runtime.runtime import PolicyRuntime
from utils import get_task_prompt, load_start_variant


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python main.py")
    parser.add_argument("--task-name", default="default")
    parser.add_argument("--policy-type", choices=("joint", "ee_anchor"), default="ee_anchor")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--num-episodes", type=_positive_int, default=1)
    parser.add_argument("--start-wo-reset", action="store_true")
    parser.add_argument("--start-config", type=Path, default=PROJECT_ROOT / "configs/start_poses.yaml")
    parser.add_argument("--start-variant", default="nominal")
    parser.add_argument("--robot-config", type=Path, default=PROJECT_ROOT / "configs/robot.yaml")
    parser.add_argument("--cameras-config", type=Path, default=PROJECT_ROOT / "configs/cameras.yaml")
    parser.add_argument("--safety-config", type=Path, default=PROJECT_ROOT / "configs/safety.yaml")
    parser.add_argument("--rollout-config", type=Path, default=PROJECT_ROOT / "configs/rollout.yaml")
    parser.add_argument("--enable-motion", action="store_true")
    return parser


def run_experiment(
    *,
    environment,
    runtime_factory: Callable[[int], PolicyRuntime],
    num_episodes: int,
    steps_per_episode: int,
    start_wo_reset: bool,
    confirm: Callable[[str], str] = input,
    before_reset=None,
) -> int:
    if num_episodes < 1 or steps_per_episode < 1:
        raise ValueError("episode and step counts must be positive")
    for episode in range(1, num_episodes + 1):
        expected = f"RESET AND RUN EPISODE {episode}"
        if confirm(expected) != expected:
            raise ValueError("operator confirmation did not match")
        logger = before_reset(episode) if before_reset is not None else None
        try:
            environment.reset(fake=start_wo_reset)
        except Exception as error:
            if logger is not None:
                logger.log_event("reset_failed", error=str(error))
            raise
        runtime = runtime_factory(episode)
        for _ in range(steps_per_episode):
            result = runtime.run_step()
            if result.status == "failed":
                print(f"episode {episode} failed: {result}", file=sys.stderr)
                return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.enable_motion:
        parser.error("real-robot main requires --enable-motion")
    if args.start_wo_reset and args.start_variant != "nominal":
        parser.error("--start-wo-reset cannot be combined with --start-variant other than nominal")

    hardware = None
    try:
        start_variant = load_start_variant(args.start_config, args.start_variant)
        config = load_runtime_config_files(
            robot_path=args.robot_config,
            cameras_path=args.cameras_config,
            safety_path=args.safety_config,
            rollout_path=args.rollout_config,
            project_root=PROJECT_ROOT,
        )
        config.require_live_ready(enable_motion=args.enable_motion)
        prompt = args.prompt if args.prompt is not None else get_task_prompt(args.task_name)
        transport = bootstrap.build_transport(args.host, args.port)
        safety_gate = bootstrap.build_safety_gate(config)
        hardware = bootstrap.start_hardware(config, motion_enabled=True)
        joint_limits = config.safety["joint"]
        environment = FrankaRealEnvironment(
            hardware=hardware,
            task_name=args.task_name,
            joint_lower_rad=joint_limits["lower_rad"],
            joint_upper_rad=joint_limits["upper_rad"],
            start_variant=start_variant,
            cartesian_limits=config.safety["cartesian"],
        )

        episode_loggers = {}

        def before_reset(episode: int):
            logger = RunLogger.create(project_root=config.project_root, output_root=config.output_root)
            logger.write_effective_config(config)
            logger.log_event("episode_start", episode=episode, task_name=args.task_name,
                             start_config=str(args.start_config), start_variant=start_variant)
            environment.logger = logger
            episode_loggers[episode] = logger
            return logger

        def runtime_factory(_episode: int) -> PolicyRuntime:
            logger = episode_loggers[_episode]
            runtime = PolicyRuntime(
                policy_type=args.policy_type,
                transport=transport,
                hardware=hardware,
                safety_gate=safety_gate,
                executor=bootstrap.build_executor(live=True, hardware=hardware),
                prompt=prompt,
                execution_horizon=int(config.rollout["execution_horizon"]),
                logger=logger,
            )
            logger.write_contract(runtime.contract)
            return runtime

        return run_experiment(
            environment=environment,
            runtime_factory=runtime_factory,
            num_episodes=args.num_episodes,
            steps_per_episode=int(config.rollout["max_episode_steps"]),
            start_wo_reset=args.start_wo_reset,
            before_reset=before_reset,
        )
    except KeyboardInterrupt:
        print("Interrupted by operator", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    finally:
        if hardware is not None:
            hardware.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
