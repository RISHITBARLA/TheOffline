#!/usr/bin/env bash
# SKYCON / CADE Offline Model & Pipeline Safe Restoration Script for Raspberry Pi 4
# Usage (run on Raspberry Pi after scp of skycon_restore_bundle.tar.gz + skycon_restore_sha256.txt):
#   bash ~/skycon_restore/apply_skycon_restore.sh
#
# SAFETY:
# - Never connects to or writes Pixhawk parameters.
# - Never arms or sends flight commands.
# - Never overwrites config/boundary.json, data/map_tiles/, logs/, or NetworkManager hotspot profiles.
# - Aborts immediately if SHA-256 checksums do not match 100%.

set -euo pipefail

RESTORE_ROOT="${HOME}/skycon_restore"
APP_ROOT="${HOME}/autonomous_drone"
ARCHIVE="${RESTORE_ROOT}/skycon_restore_bundle.tar.gz"
SHA_FILE="${RESTORE_ROOT}/skycon_restore_sha256.txt"
EXTRACT_DIR="${RESTORE_ROOT}/extracted"
TS="$(date +%Y%m%d_%H%M%S)"
BACKUP_DIR="${RESTORE_ROOT}/backup_${TS}"

echo "========================================================================"
echo "1. RASPBERRY PI SYSTEM & HARDWARE DIAGNOSTICS"
echo "========================================================================"
echo "Hostname : $(hostname)"
echo "IPs      : $(hostname -I || true)"
echo "Kernel   : $(uname -a)"
echo "Userland : $(dpkg --print-architecture 2>/dev/null || uname -m)"
if [ -f /etc/os-release ]; then
  grep -E "^(PRETTY_NAME|VERSION_CODENAME)=" /etc/os-release || true
fi
echo "Python   : $(python3 --version)"
free -h || true
df -h "${HOME}" || true
vcgencmd measure_temp 2>/dev/null || true
vcgencmd get_throttled 2>/dev/null || true
rpicam-hello --list-cameras 2>/dev/null || echo "WARNING: rpicam-hello returned non-zero (check IMX477 ribbon / cold boot)."

echo ""
echo "========================================================================"
echo "2. VERIFYING UPLOADED ARCHIVE SHA-256 INTEGRITY"
echo "========================================================================"
if [ ! -f "${ARCHIVE}" ] || [ ! -f "${SHA_FILE}" ]; then
  echo "ERROR: Missing ${ARCHIVE} or ${SHA_FILE}" >&2
  exit 1
fi
(cd "${RESTORE_ROOT}" && sha256sum -c "$(basename "${SHA_FILE}")")

echo ""
echo "========================================================================"
echo "3. INSPECTING ARCHIVE FOR UNSAFE PATHS & STAGING EXTRACTION"
echo "========================================================================"
if tar -tzf "${ARCHIVE}" | grep -E '^(/|\.\./)'; then
  echo "ERROR: Archive contains unsafe absolute or parent-traversal paths! Aborting." >&2
  exit 1
fi
rm -rf "${EXTRACT_DIR}"
mkdir -p "${EXTRACT_DIR}"
tar -xzf "${ARCHIVE}" -C "${EXTRACT_DIR}"
(cd "${EXTRACT_DIR}" && sha256sum -c MODEL_SHA256SUMS.txt)

echo ""
echo "========================================================================"
echo "4. BACKING UP CURRENT SKYCON / CADE INSTALLATION -> ${BACKUP_DIR}"
echo "========================================================================"
sudo systemctl stop drone-mission.service 2>/dev/null || true
pkill -f "main.py" 2>/dev/null || true
mkdir -p "${BACKUP_DIR}"
if [ -d "${APP_ROOT}" ]; then
  for item in main.py requirements.txt config core flight mission models navigation scripts systemd tools vision; do
    if [ -e "${APP_ROOT}/${item}" ]; then
      cp -a "${APP_ROOT}/${item}" "${BACKUP_DIR}/"
    fi
  done
  echo "Backup complete at ${BACKUP_DIR} (flight logs & map_tiles left intact in ${APP_ROOT})."
else
  mkdir -p "${APP_ROOT}"
fi

echo ""
echo "========================================================================"
echo "5. RESTORING VERIFIED MODELS, PIPELINE & 28-DEG CAMERA CONFIG"
echo "========================================================================"
for item in main.py requirements.txt core flight mission navigation scripts systemd tools vision; do
  if [ -e "${EXTRACT_DIR}/${item}" ]; then
    cp -a "${EXTRACT_DIR}/${item}" "${APP_ROOT}/"
  fi
done

# Restore all trained model directories (active box_oblique_320, archived box_gpu_416, active qr320-2, archived qr_pilot)
mkdir -p "${APP_ROOT}/models"
cp -a "${EXTRACT_DIR}/models/"* "${APP_ROOT}/models/"

# Restore settings.json (28 deg downward = camera_pitch_deg 62.0) while preserving field boundary.json, qr_rule.json, camera_calib.json
mkdir -p "${APP_ROOT}/config"
cp -a "${EXTRACT_DIR}/config/settings.json" "${APP_ROOT}/config/settings.json"
for cfg_keep in boundary.json qr_rule.json camera_calib.json; do
  if [ ! -f "${APP_ROOT}/config/${cfg_keep}" ] && [ -f "${EXTRACT_DIR}/config/${cfg_keep}" ]; then
    cp -a "${EXTRACT_DIR}/config/${cfg_keep}" "${APP_ROOT}/config/${cfg_keep}"
  fi
done

echo ""
echo "========================================================================"
echo "6. VERIFYING PYTHON VENV, DEPENDENCIES & LOADED MODEL SHA-256 LOGS"
echo "========================================================================"
cd "${APP_ROOT}"
if [ ! -x ".venv/bin/python" ]; then
  python3 -m venv --system-site-packages .venv
fi

.venv/bin/python -B -c "
import sys, platform, numpy, cv2, ncnn, zxingcpp, pymavlink
from core.config_loader import load_settings
from vision.box_detection import create_box_detector
from vision.qr_scanner import QRScanner

print('Python      :', sys.version.split()[0], '| Arch:', platform.machine())
print('NumPy       :', numpy.__version__, '| OpenCV:', cv2.__version__)
print('zxing-cpp   :', getattr(zxingcpp, '__version__', 'installed'), '| ncnn: installed')

s = load_settings('config/settings.json')
assert abs(s.vision.camera_pitch_deg - 62.0) < 1e-6, f'Expected 62.0 deg (28 deg downward), got {s.vision.camera_pitch_deg}'
det = create_box_detector(s.vision)
try:
    qr = QRScanner(s.vision)
    print('BOX MODEL   :', det.model_info)
    print('QR  RUNTIME :', qr.runtime_info)
finally:
    det.close()
"

echo ""
echo "========================================================================"
echo "7. RUNNING OFFLINE CONFIG & BENCHMARK VALIDATION (PROPS OFF)"
echo "========================================================================"
.venv/bin/python -B main.py --check-config || true
.venv/bin/python -B -m tools.yolo_pipeline benchmark-pi --backend yolo_ncnn --frames 60 || true

echo ""
echo "RESTORATION COMPLETE."
echo "Rollback command if ever needed:"
echo "  cp -a ${BACKUP_DIR}/* ${APP_ROOT}/"
