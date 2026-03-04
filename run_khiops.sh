#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)

if [[ ! -x "$ROOT_DIR/.venv/bin/python" ]]; then
  echo "Missing virtualenv: $ROOT_DIR/.venv" >&2
  exit 1
fi

export PATH="$ROOT_DIR/.local_khiops/bin:$PATH"

exec "$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/train_khiops_wifi.py" "$@"
