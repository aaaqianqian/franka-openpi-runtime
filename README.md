# Franka OpenPI Runtime

[English](README.md) | [简体中文](README.zh-CN.md)

A fail-closed, safety-gated robot-side runtime for deploying OpenPI policies on a Franka robot arm with three Intel RealSense RGB cameras. It supports both fixed end-effector anchor (`ee_anchor`) and 7-DoF joint-space (`joint`) action formats, with a staged bring-up CLI to validate metadata, cameras, robot state, and policy outputs before enabling live motion.

## Features

- **Dual Action Formats**: Supports `ee_anchor` (Cartesian control with `panda_link8` ↔ `franky_ee` frame conversion and WXYZ/XYZW quaternion handling) and `joint` (7-DoF joint-space control).
- **Fail-Closed Safety Gate**: Atomically validates every authorized action chunk before execution—checking joint limits, per-step joint deltas, Cartesian TCP workspace bounds, max translation/rotation steps, quaternion norm tolerance, and snapshot/command/anchor freshness timeouts. Any violation or hardware error immediately stops the robot without automatic retry.
- **Staged Bring-Up CLI (`franka-openpi`)**: Step-by-step verification commands (`inspect-metadata`, `check-cameras`, `capture-state`, `infer-recorded`, `shadow`, `execute-one`, `rollout`) to test each component safely before live execution.
- **Multi-Episode Rollout Runner (`main.py`)**: Supports preset task prompts and start poses (`utils.py`), manual starting poses (`--start-wo-reset`), out-of-distribution (OOD) start-pose offsets (`configs/start_poses.yaml`), and explicit per-episode operator confirmation.
- **Structured Run Logging**: Saves effective configurations, policy contracts, decoded action chunks, and runtime/safety events under `outputs/`.

## Requirements

- **Python**: `3.10` (`>=3.10,<3.11`)
- **System Packages** (exposed to the virtual environment via `--system-site-packages`):
  - `franky` (Franka robot & gripper control)
  - `pyrealsense2` (Intel RealSense RGB capture)
  - `opencv-python` (`cv2`, used by `check-cameras`)
- **Python Dependencies** (installed automatically via `pyproject.toml`):
  - `numpy`, `scipy`, `PyYAML`, `openpi-client==0.1.2`
- **Hardware**: A Franka robot arm reachable over IP, three Intel RealSense cameras (`cam_high`, `cam_left_wrist`, `cam_right_wrist`), and a GPU host running the OpenPI policy server.

## Installation

Create a Python 3.10 virtual environment that inherits the system hardware packages and install the runtime in editable mode:

```bash
python3.10 -m venv --system-site-packages .venv
.venv/bin/pip install -e .
```

## Configuration

All runtime settings live in `configs/`. Update these files to match your physical setup before running:

| File | Purpose & Key Fields |
| --- | --- |
| `configs/robot.yaml` | Set `robot_ip` to your Franka controller IP. Configure `relative_velocity`, `relative_acceleration`, `motion_enabled`, and gripper parameters (`open_width_m`, `grasp_width_m`, `speed_m_s`, `force_n`, `epsilon_outer`). |
| `configs/cameras.yaml` | Replace the three `REPLACE_WITH_SERIAL_*` placeholders with the actual serial numbers for `cam_high`, `cam_left_wrist`, and `cam_right_wrist`, and set resolution/FPS. |
| `configs/safety.yaml` | Measure and verify `joint` limits (`lower_rad`, `upper_rad`, `max_delta_rad`), `cartesian` workspace bounds (`workspace_min_m`, `workspace_max_m`, `max_translation_m`, `max_rotation_rad`), and freshness timeouts (`time.*`). Set `confirmed: true` only after verification. |
| `configs/rollout.yaml` | Set `execution_horizon`, `max_episode_steps`, `output_dir`, and `require_operator_confirmation`. |
| `configs/start_poses.yaml` | Optional base-frame (`robot_base`) / `panda_link8` start-pose offsets (`nominal`, `left_rotated`, `right_rotated`, `forward_elevated`). Each non-nominal variant requires `confirmed: true`. |

## Staged Bring-Up (Recommended)

Before running full rollouts on a new robot setup, validate each stage in order using the `franka-openpi` CLI (keep `motion_enabled: false` and `confirmed: false` until stages 1–5 pass):

```bash
# 1. Verify policy server metadata contract (no hardware)
.venv/bin/franka-openpi inspect-metadata --policy-type ee_anchor --host 127.0.0.1 --port 8000

# 2. Verify camera serials, logical names, and RGB orientation (no motion)
.venv/bin/franka-openpi check-cameras --policy-type ee_anchor

# 3. Capture and inspect a hardware state snapshot (no motion)
.venv/bin/franka-openpi capture-state --policy-type ee_anchor

# 4. Run offline inference on a recorded snapshot (or use scripts/run_offline_check.sh)
.venv/bin/franka-openpi infer-recorded --policy-type ee_anchor --capture outputs/<run_dir>/snapshot.npz --prompt "TASK"

# 5. Shadow mode: live capture + inference + safety validation with dry-run execution (no motion)
.venv/bin/franka-openpi shadow --policy-type ee_anchor --steps 20 --prompt "TASK"

# 6. Execute a single validated target (requires --enable-motion and typing "EXECUTE ONE SAFE TARGET")
.venv/bin/franka-openpi execute-one --policy-type ee_anchor --prompt "TASK" --enable-motion
```

Run `.venv/bin/franka-openpi --help` for full CLI usage.

## Running Real-Robot Rollouts (`main.py`)

### 1. Forward the OpenPI Policy Server

Start the OpenPI model server on your GPU machine listening on port `8000`. On the robot computer, open an SSH tunnel forwarding local `127.0.0.1:8000` to the GPU machine:

```bash
ssh -N -L 8000:127.0.0.1:8000 YOUR_GPU_HOST
```

### 2. Launch a Rollout

In another terminal on the robot computer, place the arm at the desired start pose and run:

```bash
.venv/bin/python main.py \
  --task-name my_task \
  --prompt "Pick up the object and place it in the bowl." \
  --start-wo-reset \
  --num-episodes 1 \
  --enable-motion
```

- With `--start-wo-reset`, the arm starts from its current pose without calling the preset joint reset in `utils.py`, and `--task-name` is used as a label in the run log.
- Omit `--start-wo-reset` to automatically reset to a task's preset joint pose defined in `utils.py` (optionally adding `--start-variant <name>` from `configs/start_poses.yaml`).
- Before each episode, you will be prompted to type `RESET AND RUN EPISODE <N>` to confirm.
- Logs, configs, contracts, and decoded chunks are written to `outputs/`.

### `main.py` CLI Options

| Option | Default | Description |
| --- | --- | --- |
| `--task-name` | `default` | Task name for logging; if `--prompt` is omitted, must exist in `TASK_DICT` in `utils.py`. |
| `--prompt` | `None` | Natural-language instruction sent to the policy server (overrides `TASK_DICT`). |
| `--policy-type` | `ee_anchor` | Action format: `ee_anchor` or `joint`. |
| `--host` / `--port` | `127.0.0.1` / `8000` | OpenPI policy server address and port. |
| `--num-episodes` | `1` | Number of episodes to run. |
| `--start-wo-reset` | `False` | Skip automatic joint reset when the arm is already manually positioned. |
| `--start-variant` | `nominal` | Start-pose offset variant from `--start-config` (cannot be combined with `--start-wo-reset`). |
| `--start-config` | `configs/start_poses.yaml` | Path to start-pose offset YAML. |
| `--robot-config` / `--cameras-config` / `--safety-config` / `--rollout-config` | `configs/*.yaml` | Override paths to individual YAML config files. |
| `--enable-motion` | `False` | Explicitly allow live robot motion (required by `main.py`). |

## Project Structure

```text
franka-openpi-runtime/
├── main.py                        # Multi-episode real-robot entry point
├── env.py                         # Reset facade & OOD start-pose interpolation
├── utils.py                       # Task prompts, preset start joints, and pose offset helpers
├── pyproject.toml                 # Package metadata and franka-openpi console entry point
├── configs/
│   ├── robot.yaml                 # Robot IP, dynamics scaling, motion gate, gripper settings
│   ├── cameras.yaml               # RealSense serials and stream settings
│   ├── safety.yaml                # Joint/Cartesian limits and timestamp freshness bounds
│   ├── rollout.yaml               # Execution horizon, max steps, output directory
│   └── start_poses.yaml           # Optional OOD start-pose variants
├── scripts/
│   └── run_offline_check.sh       # Helper script for infer-recorded checks
└── src/franka_openpi_runtime/
    ├── cli.py                     # Staged franka-openpi CLI
    ├── runtime.py                 # Capture → infer → decode → validate → execute loop
    ├── bootstrap.py               # Hardware, transport, safety gate, and executor wiring
    ├── config.py                  # Config loading and live-readiness checks
    ├── metadata.py                # Policy server metadata contract validation
    ├── policy_client.py           # OpenPI WebSocket client wrapper
    ├── scheduler.py               # Decoded action chunk scheduler
    ├── run_logging.py             # Structured run artifact logger
    ├── adapters/                  # ee_anchor, joint, and frame conversion adapters
    ├── executors/                 # Live Franky executor and dry-run executor
    ├── hardware/                  # Franky robot/gripper, RealSense cameras, and fake backend
    └── safety/                    # SafetyGate, joint limits, and Cartesian limits
```

## Safety Notice

This software controls a physical robotic manipulator. Always keep the physical emergency stop (E-stop) within reach, verify your workspace bounds and camera serial mappings before setting `motion_enabled: true` and `confirmed: true`, and start with conservative dynamics scaling (`relative_velocity` / `relative_acceleration`) and `execution_horizon: 1`.
