"""Explicit adapter registry; server metadata validates but never overrides CLI intent."""

from franka_openpi_runtime.adapters.base import PolicyAdapter
from franka_openpi_runtime.adapters.ee_anchor import EEAnchorPolicyAdapter
from franka_openpi_runtime.adapters.joint import JointPolicyAdapter
from franka_openpi_runtime.types import PolicyContract, PolicyType


def create_policy_adapter(policy_type: PolicyType, contract: PolicyContract) -> PolicyAdapter:
    if policy_type != contract.adapter_kind:
        raise ValueError("CLI policy type does not match server metadata")
    if policy_type == "ee_anchor":
        return EEAnchorPolicyAdapter(contract)
    if policy_type == "joint":
        return JointPolicyAdapter(contract)
    raise ValueError(f"unsupported policy type: {policy_type}")

