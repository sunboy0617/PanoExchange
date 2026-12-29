#!/usr/bin/env bash
# Create a NEW environment; never update an existing prefix.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
PREFIX="${1:?Usage: bash scripts/setup/create_environment.sh /absolute/path/to/panoexchange}"
if [[ "$PREFIX" != /* || -e "$PREFIX" ]]; then
  echo 'Choose an absolute environment path that does not already exist.' >&2
  exit 1
fi
conda create --prefix "$PREFIX" python=3.10.20 pip -y
"$PREFIX/bin/python" -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
"$PREFIX/bin/python" -m pip install -r "$ROOT/requirements/unified-py310-cu124.lock.txt"
"$PREFIX/bin/python" -m pip check
printf '\nActivate with: conda activate %s\n' "$PREFIX"
printf 'Then configure both stage Python paths and model paths; see README.md.\n'
