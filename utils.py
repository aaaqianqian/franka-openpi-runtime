"""Task prompts and reset poses shared by the zzh-aligned real-robot entry point."""

import numpy as np
from pathlib import Path
import yaml
from scipy.spatial.transform import Rotation


def load_start_variant(path: Path, name: str) -> dict:
    """Load a base-frame/link8 reset offset before opening hardware."""
    if name == "nominal":
        return {"name": name, "translation_m": [0.0, 0.0, 0.0], "yaw_deg": 0.0}
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or config.get("reference_frame") != "robot_base" or config.get("eef_frame") != "panda_link8":
        raise ValueError("start config must use robot_base and panda_link8")
    variants = config.get("variants", {})
    if name not in variants:
        raise ValueError(f"unknown start variant: {name}")
    spec = variants[name]
    if spec.get("confirmed") is not True:
        raise ValueError(f"start variant {name} is a draft; verify its direction and magnitude, then set confirmed: true")
    delta = np.asarray(spec["translation_m"], dtype=float)
    yaw = float(spec["yaw_deg"])
    if delta.shape != (3,) or not np.isfinite(delta).all() or not np.isfinite(yaw):
        raise ValueError("start offset must contain three finite translations and a finite yaw")
    return {"name": name, "translation_m": delta.tolist(), "yaw_deg": yaw}


def offset_start_pose(position, quaternion_xyzw, variant):
    """Rotate about base Z at the translated link8 origin (left multiplication)."""
    position = np.asarray(position, dtype=float) + np.asarray(variant["translation_m"], dtype=float)
    rotation = Rotation.from_euler("z", variant["yaw_deg"], degrees=True) * Rotation.from_quat(quaternion_xyzw)
    return position, rotation.as_quat()


# Replace the default entry below with your own task name and prompt.
TASK_DICT = {
    "default": "REPLACE_WITH_YOUR_TASK_PROMPT",
    # "erase_x": "Pick up the whiteboard eraser and erase the black X on the whiteboard.",
    # "pick_cucumber": "Pick up the cucumber and place it into the blue bowl.",
    # "pick_and_place_carrot": "pick the carrot and place it on the plate",
    # "stack_block": "Stack the red cube on the blue cube.",
    # "stack_cup": "Stack all the cups on the leftmost cup.",
    # "close_drawer2": "Place the orange block into the open drawer, and then close the drawer.",
    # "hanging_mug": "Hang the mug on the mug rack.",
}

# Replace the default 7-DoF start joint positions (radians) with your own task start pose.
START_DICT = {
    # Standard Franka ready pose [0, -pi/4, 0, -3*pi/4, 0, pi/2, pi/4]; replace before use.
    "default": [0.0, -0.785398, 0.0, -2.356194, 0.0, 1.570796, 0.785398],
    # # Representative start among 50 demos: 0915_205044, first frame.
    # "erase_x": [
    #     0.033988311886787415,
    #     -0.07370498776435852,
    #     -0.15769238770008087,
    #     -1.9121636152267456,
    #     -0.008762345649302006,
    #     1.9122037887573242,
    #     0.7800002694129944,
    # ],
    # # Representative start among 50 demos: 0910_204906, first frame.
    # "pick_cucumber": [
    #     -0.02684299647808075,
    #     -0.04941210150718689,
    #     0.16324546933174133,
    #     -1.7529546022415161,
    #     -0.028744036331772804,
    #     1.7405093908309937,
    #     0.9478774666786194,
    # ],
    # # Representative EEF start among 50 training demos: 0918_202621, first frame.
    # # Recorded seven arm joints (radians); the eighth raw value is not an arm joint.
    # "close_drawer2": [
    #     -0.14225880801677704,
    #     -0.2561798691749573,
    #     0.0002504501026123762,
    #     -2.0012803077697754,
    #     0.025752147659659386,
    #     1.8069226741790771,
    #     0.7971951365470886,
    # ],
    # # First frame of training demo 0921_223536 from the 49-demo hanging dataset.
    # # The eighth recorded value is the gripper encoder, not an arm joint.
    # "hanging_mug": [
    #     -0.33106941,
    #     -0.09441073,
    #     0.29564485,
    #     -1.76607156,
    #     -0.01722903,
    #     1.77768266,
    #     1.06372511,
    # ],
    # "pick_and_place_carrot": [
    #     0.04185046,
    #     -0.75454473,
    #     -0.02820081,
    #     -2.58884311,
    #     -0.08841001,
    #     1.86726820,
    #     0.94976807,
    # ],
    # "stack_block": [
    #     -0.03972146,
    #     -0.33390975,
    #     -0.08584613,
    #     -2.03341341,
    #     0.04736712,
    #     1.81282699,
    #     0.72899616,
    # ],
    # "stack_cup": [
    #     -0.024948088452219963,
    #     -0.3688126802444458,
    #     0.03595465421676636,
    #     -1.9660953283309937,
    #     0.047143660485744476,
    #     1.6738777160644531,
    #     0.8693006634712219,
    # ],
}


def get_task_prompt(task_name: str) -> str:
    """Return the prompt for a known real-robot task."""
    if task_name not in TASK_DICT:
        raise ValueError(f"unknown task: {task_name}")
    return TASK_DICT[task_name]


def get_start_joints(task_name: str) -> np.ndarray:
    """Return a validated, immutable copy of a task's seven-joint reset pose."""
    if task_name not in START_DICT:
        raise ValueError(f"unknown task: {task_name}")
    joints = np.array(START_DICT[task_name], dtype=np.float64, copy=True)
    if joints.shape != (7,) or not np.all(np.isfinite(joints)):
        raise ValueError(f"task {task_name} must define seven finite joint positions")
    joints.setflags(write=False)
    return joints
