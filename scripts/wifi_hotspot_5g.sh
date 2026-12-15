#!/usr/bin/env bash
# Configure Raspberry Pi 4 wlan0 as a dedicated 5 GHz Wi-Fi Hotspot (100% offline).
# Uses NetworkManager (nmcli), keeping wlan0 completely off the 2.4 GHz band used
# by FlySky FS-i6S RC transmitters and avoiding phone-hotspot double-hop lag.
#
# Verified supported non-DFS 5 GHz AP channels on Pi (regdom=IN): 36, 40, 44, 48, 149-165.
#
# Usage:
#   sudo bash scripts/wifi_hotspot_5g.sh up
#   sudo bash scripts/wifi_hotspot_5g.sh down
#   bash scripts/wifi_hotspot_5g.sh status

set -euo pipefail

CON_NAME="${DRONE_AP_CON:-DroneGCS-5G}"
SSID="${DRONE_AP_SSID:-DroneGCS-5G}"
PASSWORD="${DRONE_AP_PASS:-DroneOffline5G}"
CHANNEL="${DRONE_AP_CHAN:-36}"
IFACE="${DRONE_AP_IFACE:-wlan0}"
AP_IP="10.42.0.1/24"

ACTION="${1:-up}"

if ! command -v nmcli >/dev/null 2>&1; then
  echo "ERROR: nmcli (NetworkManager) not found. On Raspberry Pi OS Bookworm/Trixie use NetworkManager." >&2
  exit 1
fi

case "$ACTION" in
  up|--up)
    echo "Bringing UP 5 GHz offline Pi hotspot '${SSID}' on ${IFACE} (channel ${CHANNEL}, IP ${AP_IP})..."
    echo "NOTE: If you are currently connected via Wi-Fi SSH, switching ${IFACE} to AP will drop"
    echo "      this SSH session. Reconnect your laptop to Wi-Fi '${SSID}' and open:"
    echo "        Web GCS : http://10.42.0.1:8080"
    echo "        SSH     : ssh drone@10.42.0.1"

    nmcli radio wifi on || true
    if nmcli -t -f NAME connection show | grep -qxF "${CON_NAME}"; then
      nmcli connection delete "${CON_NAME}" >/dev/null || true
    fi

    nmcli connection add type wifi ifname "${IFACE}" con-name "${CON_NAME}" autoconnect no \
      ssid "${SSID}" \
      802-11-wireless.mode ap \
      802-11-wireless.band a \
      802-11-wireless.channel "${CHANNEL}" \
      ipv4.method shared \
      ipv4.addresses "${AP_IP}" \
      wifi-sec.key-mgmt wpa-psk \
      wifi-sec.psk "${PASSWORD}"

    nmcli connection up "${CON_NAME}"
    echo "5 GHz Hotspot ACTIVE: SSID='${SSID}' PASS='${PASSWORD}' IP=10.42.0.1"
    ;;
  down|--down)
    echo "Stopping hotspot '${CON_NAME}' and restoring normal managed Wi-Fi..."
    nmcli connection down "${CON_NAME}" 2>/dev/null || true
    nmcli device connect "${IFACE}" 2>/dev/null || true
    echo "Hotspot stopped."
    ;;
  status|--status)
    nmcli -f NAME,TYPE,DEVICE,STATE connection show --active
    ip -4 -br addr show "${IFACE}" || true
    ;;
  *)
    echo "Usage: $0 {up|down|status}" >&2
    exit 2
    ;;
esac
