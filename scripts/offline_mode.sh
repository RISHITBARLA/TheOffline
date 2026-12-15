#!/usr/bin/env bash
# Competition-day radio lock script for Raspberry Pi 4.
# Blocks Wi-Fi and Bluetooth via rfkill so the aircraft runs 100% radio-quiet
# alongside Pixhawk/RC links, then verifies `rfkill list` status explicitly.
#
# Usage:
#   bash scripts/offline_mode.sh            # Block Wi-Fi and Bluetooth & verify
#   bash scripts/offline_mode.sh --unblock  # Re-enable Wi-Fi/BT on the bench later

set -u

ACTION="block"
if [[ "${1:-}" == "--unblock" ]]; then
    ACTION="unblock"
elif [[ "${1:-}" != "" && "${1:-}" != "--block" ]]; then
    echo "Usage: $0 [--block | --unblock]" >&2
    exit 2
fi

if ! command -v rfkill >/dev/null 2>&1; then
    echo "ERROR: 'rfkill' command not found. Install via: sudo apt install -y rfkill" >&2
    exit 1
fi

run_rfkill() {
    if [[ "$(id -u)" -eq 0 ]]; then
        rfkill "$@"
    else
        sudo rfkill "$@"
    fi
}

echo "Running: rfkill ${ACTION} wifi bluetooth ..."
if ! run_rfkill "${ACTION}" wifi; then
    echo "ERROR: Failed to ${ACTION} wifi via rfkill." >&2
    exit 1
fi
if ! run_rfkill "${ACTION}" bluetooth; then
    echo "ERROR: Failed to ${ACTION} bluetooth via rfkill." >&2
    exit 1
fi

echo ""
echo "=== RFKILL STATUS ==="
RF_OUT="$(rfkill list)"
echo "${RF_OUT}"

check_radio_state() {
    local target="$1"
    local expect_blocked="$2"
    local lines
    lines="$(rfkill list "${target}" 2>/dev/null || true)"
    if [[ -z "${lines}" ]]; then
        echo "INFO: No '${target}' rfkill device present on this host."
        return 0
    fi
    if [[ "${expect_blocked}" == "yes" ]]; then
        if echo "${lines}" | grep -qE "Soft blocked: yes|Hard blocked: yes"; then
            echo "PASS: ${target} is BLOCKED."
            return 0
        else
            echo "FAIL: ${target} is STILL UNBLOCKED!" >&2
            return 1
        fi
    else
        if echo "${lines}" | grep -q "Soft blocked: no"; then
            echo "PASS: ${target} is UNBLOCKED."
            return 0
        else
            echo "WARN: ${target} may still be blocked (check hard switch)." >&2
            return 0
        fi
    fi
}

echo ""
echo "=== VERIFICATION RESULT ==="
if [[ "${ACTION}" == "block" ]]; then
    EXPECT="yes"
else
    EXPECT="no"
fi

rc=0
check_radio_state wifi "${EXPECT}" || rc=1
check_radio_state bluetooth "${EXPECT}" || rc=1

if [[ "${ACTION}" == "block" ]]; then
    if [[ "${rc}" -eq 0 ]]; then
        echo "ALL RADIOS BLOCKED (100% OFFLINE READY)."
    else
        echo "FAILED: One or more radios did not block!" >&2
    fi
fi

exit "${rc}"
