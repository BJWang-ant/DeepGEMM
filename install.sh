#!/usr/bin/env bash
# Install the fork's unified wheel; avoid overlapping deep-gemm ownership.
set -euo pipefail
ROOT_DIR=$(realpath "$(dirname "$0")")
PYTHON_EXE=$(command -v python3 || command -v python)
DG_DIST_DIR=${DG_DIST_DIR:-${ROOT_DIR}/dist}
cd "$ROOT_DIR"
DG_BUILD_DIR="${DG_BUILD_DIR:-${ROOT_DIR}/build}/wheel" bash build_sgl_deep_gemm.sh
mapfile -t WHEELS < <(find "$DG_DIST_DIR" -maxdepth 1 -type f -name 'sgl_deep_gemm-*.whl' | sort)
if [[ ${#WHEELS[@]} -ne 1 ]]; then
    echo "Expected exactly one sgl-deep-gemm wheel in ${DG_DIST_DIR}" >&2
    exit 1
fi
"$PYTHON_EXE" -m pip uninstall -y deep-gemm
"$PYTHON_EXE" -m pip install --no-deps --force-reinstall "${WHEELS[0]}"
