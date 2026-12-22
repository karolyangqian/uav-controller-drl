#!/usr/bin/env bash
# Package Vivado bitstream + Device Tree Overlay into Kria KR260 firmware bundle.
# Run this on the build PC/server (requires AMD `bootgen` and Linux `dtc`).
#
# Usage:
#   ./scripts/package_kria_fw.sh [path/to/uav_drl.bit]
#
# Output in deployment/fpga/firmware/:
#   uav_drl.bit.bin
#   uav_drl.dtbo
#   shell.json (already checked into repo)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP_NAME="uav_drl"
BIT_IN="${1:-${REPO_ROOT}/build_vivado/${APP_NAME}.bit}"
FW_DIR="${REPO_ROOT}/deployment/fpga/firmware"
DTSI_IN="${FW_DIR}/${APP_NAME}.dtsi"
SHELL_JSON="${FW_DIR}/shell.json"

if [[ ! -f "${BIT_IN}" ]]; then
    echo "[ERROR] Bitstream not found: ${BIT_IN}"
    echo "        Run scripts/build_vivado.tcl first, or pass the .bit path as arg 1."
    exit 1
fi

for tool in bootgen dtc; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "[ERROR] Required tool '${tool}' not found in PATH."
        exit 1
    fi
done

if [[ ! -f "${DTSI_IN}" ]]; then
    echo "[ERROR] Device Tree source not found: ${DTSI_IN}"
    exit 1
fi

if [[ ! -f "${SHELL_JSON}" ]]; then
    echo "[ERROR] shell.json not found: ${SHELL_JSON}"
    exit 1
fi

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

BIT_COPY="${WORK_DIR}/${APP_NAME}.bit"
BIF_FILE="${WORK_DIR}/${APP_NAME}.bif"
cp -f "${BIT_IN}" "${BIT_COPY}"

cat > "${BIF_FILE}" <<EOF
all: {
    ${BIT_COPY}
}
EOF

echo "[1/2] Converting .bit -> ${APP_NAME}.bit.bin via bootgen..."
(cd "${WORK_DIR}" && bootgen -w -arch zynqmp -process_bitstream bin -image "${BIF_FILE}")
mv -f "${WORK_DIR}/${APP_NAME}.bit.bin" "${FW_DIR}/${APP_NAME}.bit.bin"

echo "[2/2] Compiling ${APP_NAME}.dtsi -> ${APP_NAME}.dtbo via dtc..."
dtc -@ -I dts -O dtb -o "${FW_DIR}/${APP_NAME}.dtbo" "${DTSI_IN}"

echo "============================================================"
echo " [OK] Firmware bundle ready in ${FW_DIR}/"
ls -lh "${FW_DIR}/${APP_NAME}.bit.bin" "${FW_DIR}/${APP_NAME}.dtbo" "${SHELL_JSON}"
if [[ -f "${REPO_ROOT}/deployment/fpga/xquadrotor_hls_hw.h" ]]; then
    echo " [OK] xquadrotor_hls_hw.h present in deployment/fpga/"
else
    echo " [WARN] deployment/fpga/xquadrotor_hls_hw.h is missing!"
    echo "        Copy it from build_hls/.../drivers/quadrotor_hls_v1_0/src/ before building kria_client with PL support."
fi
echo "============================================================"
