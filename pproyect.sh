#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# Prefer a toolkit install at /opt/cuda when present (harmless elsewhere).
[[ -d /opt/cuda/bin ]] && export PATH="/opt/cuda/bin:${PATH}"
[[ -d /opt/cuda/lib64 ]] && export LD_LIBRARY_PATH="/opt/cuda/lib64:${LD_LIBRARY_PATH:-}"

if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PY="${ROOT}/.venv/bin/python"
else
  PY="$(command -v python3 || command -v python)"
fi

HOST="${PPROYECT_HOST:-127.0.0.1}"
PORT="${PPROYECT_PORT:-18000}"
CONFIG="${PPROYECT_CONFIG:-docs/inkling2-mini/pproyect-text.json}"
# Keep existing Maya-L installations on their vision profile. The quick start
# downloads only the UD-Q4 model and drafter, and builds no image encoder.
if [[ -z "${PPROYECT_CONFIG:-}" && -x build-vision/bin/maya-vision &&
      -f models/mmproj-BF16.gguf &&
      -f models/Maya-L/Inkling-2-Mini-Uncensored-Maya-L-NVFP4.gguf ]]; then
  CONFIG=docs/inkling2-mini/pproyect.json
fi

exec "$PY" serve/server.py \
  --engine maya \
  --config "$CONFIG" \
  --host "$HOST" \
  --port "$PORT" \
  "$@"
