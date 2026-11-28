"""Polymetis panda_link8 <-> verified Franky EEF frame conversion.

F_T_EE was measured on the deployment robot on 2026-09-07. Positions are
base-frame metres, quaternions XYZW. Hardware capture validates this transform.
"""

import numpy as np
from scipy.spatial.transform import Rotation

LINK8_T_EEF_TRANSLATION = (0.0, 0.0, 0.1034)
LINK8_T_EEF_QUATERNION_XYZW = (0.0, 0.0, -np.sin(np.pi / 8), np.cos(np.pi / 8))


def validate_hardware_tool_transform(translation, quaternion_xyzw) -> None:
    translation = np.asarray(translation, dtype=np.float64)
    quaternion = np.asarray(quaternion_xyzw, dtype=np.float64)
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError("Invalid F_T_EE translation")
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("Invalid F_T_EE quaternion")
    expected = Rotation.from_quat(LINK8_T_EEF_QUATERNION_XYZW)
    angle = (expected.inv() * Rotation.from_quat(quaternion)).magnitude()
    if not np.allclose(translation, LINK8_T_EEF_TRANSLATION, rtol=0, atol=1e-6) or angle > 1e-6:
        raise ValueError("F_T_EE differs from verified panda_link8-to-EEF transform; recalibrate before rollout")


def hardware_to_model_pose(position, quaternion_xyzw):
    """Convert Franky EEF pose to training link8 pose (single or batched)."""
    rotation = Rotation.from_quat(quaternion_xyzw) * Rotation.from_quat(LINK8_T_EEF_QUATERNION_XYZW).inv()
    position = np.asarray(position, dtype=np.float64) - rotation.apply(LINK8_T_EEF_TRANSLATION)
    return position, rotation.as_quat()


def model_to_hardware_pose(position, quaternion_xyzw):
    """Convert decoded training link8 target to absolute Franky EEF target."""
    rotation = Rotation.from_quat(quaternion_xyzw)
    position = np.asarray(position, dtype=np.float64) + rotation.apply(LINK8_T_EEF_TRANSLATION)
    rotation = rotation * Rotation.from_quat(LINK8_T_EEF_QUATERNION_XYZW)
    return position, rotation.as_quat()
