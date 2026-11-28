"""Fail-closed validation for canonical Franka commands."""

from franka_openpi_runtime.safety.gate import SafetyGate, SafetyResult

__all__ = ["SafetyGate", "SafetyResult"]
