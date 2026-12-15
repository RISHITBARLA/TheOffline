"""Unit tests for Task 5 non-blocking LED and buzzer StatusIndicator."""

from __future__ import annotations

import dataclasses
import time
import unittest

from core.config_loader import load_settings
from mission.mission_states import MissionState
from mission.status_indicator import STATE_PATTERNS, StatusIndicator


class _FakeGpioDevice:
    def __init__(self, pin: int, active_high: bool = True) -> None:
        self.pin = pin
        self.active_high = active_high
        self.is_on = False
        self.closed = False
        self.events: list[bool] = []

    def on(self) -> None:
        self.is_on = True
        self.events.append(True)

    def off(self) -> None:
        self.is_on = False
        self.events.append(False)

    def close(self) -> None:
        self.closed = True


class StatusIndicatorTest(unittest.TestCase):
    """Verify distinct patterns per state, non-blocking updates, 3-beep QR burst, and missing GPIO safety."""

    def setUp(self) -> None:
        self.settings = load_settings("config/settings.json")
        self.mis_cfg = self.settings.mission

    def test_every_mission_state_has_distinct_pattern(self) -> None:
        self.assertEqual(set(STATE_PATTERNS.keys()), set(MissionState))
        names = [pat.name for pat in STATE_PATTERNS.values()]
        self.assertEqual(len(names), len(set(names)))
        # Ensure LED/buzzer sequences match requested behavior
        self.assertEqual(STATE_PATTERNS[MissionState.BOX_DETECTED].led_steps, ((True, 1.0),))
        self.assertTrue(len(STATE_PATTERNS[MissionState.READY].led_steps) > 1)
        self.assertTrue(any(on for on, _ in STATE_PATTERNS[MissionState.FAILSAFE].buzzer_steps))
        self.assertTrue(any(on for on, _ in STATE_PATTERNS[MissionState.EMERGENCY].buzzer_steps))

    def test_drives_mocked_led_and_buzzer_without_blocking(self) -> None:
        leds: list[_FakeGpioDevice] = []
        buzzers: list[_FakeGpioDevice] = []

        def led_factory(pin: int) -> _FakeGpioDevice:
            d = _FakeGpioDevice(pin)
            leds.append(d)
            return d

        def buzzer_factory(pin: int, active_high: bool) -> _FakeGpioDevice:
            d = _FakeGpioDevice(pin, active_high=active_high)
            buzzers.append(d)
            return d

        ind = StatusIndicator(
            self.mis_cfg,
            led_factory=led_factory,
            buzzer_factory=buzzer_factory,
            time_scale=0.05,  # 20x faster for deterministic test execution
        )
        t0 = time.monotonic()
        ind.start()
        try:
            self.assertTrue(ind.is_hardware_active)
            self.assertEqual(leds[0].pin, self.mis_cfg.status_led_gpio)
            self.assertEqual(buzzers[0].pin, self.mis_cfg.status_buzzer_gpio)

            # Non-blocking calls must return in milliseconds
            ind.set_state(MissionState.READY)
            ind.set_state(MissionState.SEARCHING)
            ind.set_state(MissionState.BOX_DETECTED)
            self.assertLess(time.monotonic() - t0, 0.2)

            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline and not leds[0].is_on:
                time.sleep(0.01)
            self.assertTrue(leds[0].is_on)  # BOX_DETECTED steady ON

            # QR decoded -> 3 beeps on buzzer
            before_on_count = buzzers[0].events.count(True)
            ind.notify_qr_decoded()
            deadline = time.monotonic() + 0.6
            while time.monotonic() < deadline and (buzzers[0].events.count(True) - before_on_count) < 3:
                time.sleep(0.01)
            after_on_count = buzzers[0].events.count(True)
            self.assertGreaterEqual(after_on_count - before_on_count, 3)

            # EMERGENCY rapid alarm beep
            ind.set_state(MissionState.EMERGENCY)
            before_emg = len(buzzers[0].events)
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline and len(buzzers[0].events) <= before_emg:
                time.sleep(0.01)
            self.assertGreater(len(buzzers[0].events), before_emg)
        finally:
            ind.close()

        self.assertTrue(leds[0].closed)
        self.assertTrue(buzzers[0].closed)
        self.assertFalse(leds[0].is_on)
        self.assertFalse(buzzers[0].is_on)

    def test_fails_safe_when_gpio_missing_or_errors(self) -> None:
        def broken_factory(*_args: object) -> None:
            raise RuntimeError("No /dev/gpiomem access in test environment")

        ind = StatusIndicator(
            self.mis_cfg,
            led_factory=broken_factory,
            buzzer_factory=broken_factory,
            time_scale=0.05,
        )
        # Must NOT raise even when hardware fails
        ind.start()
        self.assertFalse(ind.is_hardware_active)
        ind.set_state(MissionState.SEARCHING)
        ind.notify_qr_decoded()
        self.assertEqual(ind.current_state, MissionState.SEARCHING)
        self.assertEqual(ind.qr_beep_notifications, 1)
        ind.close()

    def test_disabled_flag_skips_gpio_calls(self) -> None:
        called = False

        def fail_if_called(*_args: object) -> None:
            nonlocal called
            called = True
            raise AssertionError("Should not touch GPIO when disabled")

        disabled_cfg = dataclasses.replace(self.mis_cfg, status_indicator_enabled=False)
        ind = StatusIndicator(
            disabled_cfg,
            led_factory=fail_if_called,
            buzzer_factory=fail_if_called,
        )
        ind.start()
        ind.set_state(MissionState.READY)
        ind.close()
        self.assertFalse(called)


if __name__ == "__main__":
    unittest.main()
