#!/usr/bin/env bash
# Build the same TORCH_LIBRARY extension used by the sgl-deep-gemm wheel.
set -euo pipefail
ROOT_DIR=$(realpath "$(dirname "$0")")
PYTHON_EXE=$(command -v python3 || command -v python)
DG_BUILD_DIR=${DG_BUILD_DIR:-${ROOT_DIR}/build}
cd "$ROOT_DIR"
git submodule update --init --recursive
for dependency in cutlass cute; do
    ln -sfn "${ROOT_DIR}/third-party/cutlass/include/${dependency}" "deep_gemm/include/${dependency}"
done
ln -sfn "${ROOT_DIR}/third-party/deep_jit/include/deep_jit" deep_gemm/include/deep_jit
mkdir -p "${DG_BUILD_DIR}/develop"
"$PYTHON_EXE" sgl_deep_gemm/build_ext.py "$ROOT_DIR" "${DG_BUILD_DIR}/develop/_C.so"
ln -sfn "${DG_BUILD_DIR}/develop/_C.so" deep_gemm/_C.so
