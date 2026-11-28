"""Strict server metadata normalization with explicit operator selection."""

from collections.abc import Mapping
from typing import Any

from franka_openpi_runtime.types import PolicyContract, PolicyType


class MetadataError(ValueError):
    """The server contract does not match the explicitly requested policy type."""


_CLOSEDNESS = "closedness_0_open_1_closed"


def _integer(metadata: Mapping[str, Any], name: str, default: int | None = None) -> int:
    value = metadata.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise MetadataError(f"metadata {name} must be an integer, got {value!r}")
    return value


def normalize_policy_metadata(
    metadata: Mapping[str, Any],
    *,
    requested_policy_type: PolicyType,
) -> PolicyContract:
    if requested_policy_type not in ("joint", "ee_anchor"):
        raise MetadataError(f"--policy-type must be joint or ee_anchor, got {requested_policy_type!r}")
    if metadata.get("robot") != "franka":
        raise MetadataError(f"expected robot=franka, got {metadata.get('robot')!r}")

    action_space = metadata.get("action_space")
    representation = metadata.get("action_representation")
    horizon = _integer(metadata, "action_horizon")
    num_views = _integer(metadata, "num_views", 3 if requested_policy_type == "ee_anchor" else 2)

    if requested_policy_type == "ee_anchor":
        if not (action_space == "ee_anchor" or (action_space == "ee" and representation == "ee_anchor")):
            raise MetadataError("--policy-type ee_anchor does not match server action metadata")
        state_dim = _integer(metadata, "state_dim")
        action_dim = _integer(metadata, "action_dim")
        if (state_dim, action_dim) != (8, 7):
            raise MetadataError(f"EE-anchor requires state_dim=8 and action_dim=7, got {state_dim}/{action_dim}")
        state_order = metadata.get("state_quaternion_order")
        hardware_order = metadata.get("hardware_quaternion_order")
        if state_order != "wxyz" or hardware_order != "xyzw":
            raise MetadataError("EE-anchor requires model wxyz and hardware xyzw quaternion orders")
        gripper_state = metadata.get("gripper_state")
        gripper_action = metadata.get("gripper_action")
        if gripper_state != _CLOSEDNESS or gripper_action != _CLOSEDNESS:
            raise MetadataError("EE-anchor requires closedness_0_open_1_closed gripper semantics")
        return PolicyContract(
            adapter_kind="ee_anchor",
            observation_schema="h100_ee_anchor",
            state_dim=state_dim,
            action_dim=action_dim,
            action_horizon=horizon,
            num_views=num_views,
            state_quaternion_order=state_order,
            hardware_quaternion_order=hardware_order,
            gripper_state=gripper_state,
            gripper_action=gripper_action,
        )

    if action_space != "joint":
        raise MetadataError("--policy-type joint does not match server action metadata")
    state_dim = _integer(metadata, "state_dim", 8)
    action_dim = _integer(metadata, "action_dim")
    if (state_dim, action_dim) != (8, 8):
        raise MetadataError(f"joint policy requires state_dim=8 and action_dim=8, got {state_dim}/{action_dim}")
    if representation not in (None, "joint_absolute"):
        raise MetadataError(f"unsupported joint action representation: {representation!r}")
    return PolicyContract(
        adapter_kind="joint",
        observation_schema="doomon_franka",
        state_dim=state_dim,
        action_dim=action_dim,
        action_horizon=horizon,
        num_views=num_views,
        state_quaternion_order=None,
        hardware_quaternion_order=None,
        gripper_state=str(metadata.get("gripper_state", "width_m")),
        gripper_action=str(metadata.get("gripper_action", _CLOSEDNESS)),
    )

