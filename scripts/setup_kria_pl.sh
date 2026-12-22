#!/usr/bin/env bash
# Single-command Kria KR260 PL deployment & ARM64 client build script.
# Run on the Kria KR260 PS (Ubuntu 24.04) after cloning/pulling the repo:
#
#   sudo ./scripts/setup_kria_pl.sh
#
# Optional flags:
#   --skip-pl     Only compile kria_client (PS-only / skip xmutil loadapp)
#   --cpu-only    Load PL check skipped and build CPU Q8.8 client only
#
# SAFETY NOTE:
#   Always SSH via PS Ethernet port J10C (GEM1) or J10D (GEM0), NOT PL ports
#   J10A/J10B — `xmutil unloadapp` wipes the PL and drops PL-routed Ethernet.

set -euo pipefail

APP_NAME="uav_drl"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FW_SRC="${REPO_ROOT}/deployment/fpga/firmware"
FW_DST="/lib/firmware/xilinx/${APP_NAME}"
HW_HDR="${REPO_ROOT}/deployment/fpga/xquadrotor_hls_hw.h"

SKIP_PL=0
CPU_ONLY=0
for arg in "$@"; do
    case "${arg}" in
        --skip-pl)  SKIP_PL=1 ;;
        --cpu-only) CPU_ONLY=1; SKIP_PL=1 ;;
        -h|--help)
            echo "Usage: sudo $0 [--skip-pl] [--cpu-only]"
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: ${arg}"
            exit 1
            ;;
    esac
done

echo "============================================================"
echo "  AMD Kria KR260 PL Setup & HIL Client Build (${APP_NAME})"
echo "============================================================"

if [[ "${SKIP_PL}" -eq 0 ]]; then
    if [[ "$(id -u)" -ne 0 ]]; then
        echo "[ERROR] Must run with sudo to install firmware and invoke xmutil."
        exit 1
    fi

    # Validate firmware bundle exists
    for f in "${APP_NAME}.bit.bin" "${APP_NAME}.dtbo" "shell.json"; do
        if [[ ! -f "${FW_SRC}/${f}" ]]; then
            echo "[ERROR] Missing firmware artifact: ${FW_SRC}/${f}"
            echo "        Build on a Vivado/Vitis HLS host first (see scripts/build_hls.tcl,"
            echo "        scripts/build_vivado.tcl, and scripts/package_kria_fw.sh), or run"
            echo "        with --cpu-only for PS software-only HIL."
            exit 1
        fi
    done

    # Check UIO kernel driver availability
    if [[ -f /sys/module/uio_pdrv_genirq/parameters/of_id ]]; then
        OF_ID="$(cat /sys/module/uio_pdrv_genirq/parameters/of_id)"
        if [[ "${OF_ID}" != *"generic-uio"* ]]; then
            echo "[WARN] uio_pdrv_genirq.of_id is '${OF_ID}' (expected 'generic-uio')."
            echo "       Reloading uio_pdrv_genirq with of_id=generic-uio if unused..."
            modprobe -r uio_pdrv_genirq 2>/dev/null || true
            modprobe uio_pdrv_genirq of_id=generic-uio 2>/dev/null || true
        fi
    else
        modprobe uio_pdrv_genirq of_id=generic-uio 2>/dev/null || true
    fi

    echo "[1/5] Installing firmware bundle to ${FW_DST}..."
    mkdir -p "${FW_DST}"
    cp -f "${FW_SRC}/${APP_NAME}.bit.bin" "${FW_SRC}/${APP_NAME}.dtbo" "${FW_SRC}/shell.json" "${FW_DST}/"

    echo "[2/5] Ensuring dfx-mgrd is active & checking app registration..."
    if command -v systemctl >/dev/null 2>&1; then
        systemctl is-active --quiet dfx-mgrd || systemctl start dfx-mgrd
    fi
    xmutil listapps

    echo "[3/5] Loading ${APP_NAME} into PL..."
    xmutil unloadapp || true
    xmutil loadapp "${APP_NAME}"

    echo "[4/5] Verifying fpga_manager & UIO device node..."
    FPGA_STATE="$(cat /sys/class/fpga_manager/fpga0/state 2>/dev/null || echo 'unknown')"
    echo "  fpga0 state: ${FPGA_STATE}"
    if [[ "${FPGA_STATE}" != "operating" ]]; then
        echo "[ERROR] FPGA manager did not reach 'operating' state."
        exit 1
    fi

    if ls /dev/uio* >/dev/null 2>&1; then
        ls -l /dev/uio*
        grep -H . /sys/class/uio/uio*/name 2>/dev/null || true
    else
        echo "[WARN] No /dev/uio* device found! Check dmesg and uav_drl.dtbo target-path (/axi vs /amba_pl)."
    fi
else
    echo "[INFO] Skipping PL programming (--skip-pl)."
fi

echo "[5/5] Compiling deployment/kria_client natively..."
CFLAGS=(-O3 -Wall -Wextra)
if [[ "${CPU_ONLY}" -eq 0 && -f "${HW_HDR}" ]]; then
    echo "  Detected ${HW_HDR} -> enabling AXI4-Lite UIO PL backend (-DUSE_VITIS_HW_H)."
    CFLAGS+=(-DUSE_VITIS_HW_H -I"${REPO_ROOT}/deployment/fpga")
elif [[ "${CPU_ONLY}" -eq 0 ]]; then
    echo "  [WARN] ${HW_HDR} not found -> compiling CPU Q8.8 fallback only."
fi

gcc "${CFLAGS[@]}" "${REPO_ROOT}/deployment/kria_client.c" -o "${REPO_ROOT}/deployment/kria_client"

echo "============================================================"
echo " [OK] Ready! Launch client with:"
if [[ "${CPU_ONLY}" -eq 0 && -f "${HW_HDR}" ]]; then
    echo "   sudo ${REPO_ROOT}/deployment/kria_client --hw -p 5005 -s <HOST_IP> -r 5006"
else
    echo "   ${REPO_ROOT}/deployment/kria_client -p 5005 -s <HOST_IP> -r 5006"
fi
echo "============================================================"
