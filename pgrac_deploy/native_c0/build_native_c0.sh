#!/usr/bin/env bash
# ==============================================================================
# Build standalone C++ nonlinear C0 SQP single-rotor-loss allocator shared lib
# Supports Ubuntu 20.04/22.04/24.04 (x86_64 & Jetson Orin ARM64) and macOS
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

EIGEN_INC=""
for candidate in \
  "/usr/include/eigen3" \
  "/usr/local/include/eigen3" \
  "/opt/homebrew/include/eigen3" \
  "${CONDA_PREFIX:-/nonexistent}/include/eigen3"; do
  if [[ -d "${candidate}/Eigen" ]]; then
    EIGEN_INC="${candidate}"
    break
  fi
done

if [[ -z "${EIGEN_INC}" ]]; then
  echo "[ERROR] Eigen3 headers not found! Install via: sudo apt-get install -y libeigen3-dev" >&2
  exit 1
fi

OS_NAME="$(uname -s)"
if [[ "${OS_NAME}" == "Darwin" ]]; then
  EXT="dylib"
  SHARED_FLAGS="-dynamiclib"
else
  EXT="so"
  SHARED_FLAGS="-shared"
fi

echo "[BUILD] Using Eigen3 from: ${EIGEN_INC}"
cc -O2 -fPIC -c inner_value_v4.c -o inner_value_v4.o
cc -O1 -fPIC -c native_vjp.c -o native_vjp.o
c++ -std=c++17 -O3 -fPIC -I"${SCRIPT_DIR}" -I"${EIGEN_INC}" -c native_api.cpp -o native_api.o
c++ ${SHARED_FLAGS} -O3 native_api.o inner_value_v4.o native_vjp.o -o "libnative_api.${EXT}"
rm -f inner_value_v4.o native_vjp.o native_api.o

echo "[OK] Built ${SCRIPT_DIR}/libnative_api.${EXT}"
