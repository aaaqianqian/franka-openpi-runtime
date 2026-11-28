#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 1 || "$#" -gt 3 ]]; then
  echo "usage: $0 SNAPSHOT_NPZ [HOST] [PORT]" >&2
  exit 2
fi

runtime_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
capture_path="$1"
policy_host="${2:-127.0.0.1}"
policy_port="${3:-8000}"

exec "${runtime_root}/.venv/bin/franka-openpi" infer-recorded \
  --policy-type ee_anchor \
  --host "${policy_host}" \
  --port "${policy_port}" \
  --capture "${capture_path}"
