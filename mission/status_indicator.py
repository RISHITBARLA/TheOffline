"""Non-blocking status LED and buzzer controller using gpiozero.

Safety & resilience guarantees:
- Runs all blink/beep timing in a single background daemon thread. Calling
  ``set_state()``, ``notify_qr_decoded()``, or ``close()`` NEVER sleeps or
  blocks the 10 Hz flight-control loop.
- Fails safe if GPIO/gpiozero is missing or raises a hardware error: logs a
  warning, disables hardware writes gracefully, and lets the mission continue.
- Assigns a distinct pattern per mission state and plays a 3-beep confirmation
  burst when a QR payload is decoded.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

try:
    from gpiozero import Buzzer, LED
except ImportError:  # pragma: no cover - installed via apt python3-gpiozero on Pi
    Buzzer = None
    LED = None

from core.config_loader import MissionConfig
from mission.mission_states import INSPECTION_STAGES, MissionState

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SignalPattern:
    """Repeating non-blocking LED and buzzer ON/OFF step sequences."""

    name: str
    led_steps: tuple[tuple[bool, float], ...]
    buzzer_steps: tuple[tuple[bool, float], ...]


_SILENT_STEPS: tuple[tuple[bool, float], ...] = ((False, 1.0),)

QR_DECODED_BEEP_BURST: tuple[tuple[bool, float], ...] = (
    (True, 0.12),
    (False, 0.10),
    (True, 0.12),
    (False, 0.10),
    (True, 0.12),
    (False, 0.25),
)

BOX_DETECTED_CHIRP_BURST: tuple[tuple[bool, float], ...] = (
    (True, 0.10),
    (False, 0.15),
)

STATE_PATTERNS: dict[MissionState, SignalPattern] = {
    MissionState.BOOT: SignalPattern(
        name="boot_pulse",
        led_steps=((True, 0.15), (False, 0.35)),
        buzzer_steps=_SILENT_STEPS,
    ),
    MissionState.SELF_CHECK: SignalPattern(
        name="self_check_double_blink",
        led_steps=((True, 0.12), (False, 0.12), (True, 0.12), (False, 0.60)),
        buzzer_steps=_SILENT_STEPS,
    ),
    MissionState.READY: SignalPattern(
        name="ready_slow_blink",
        led_steps=((True, 0.80), (False, 0.80)),
        buzzer_steps=_SILENT_STEPS,
    ),
    MissionState.ARMED: SignalPattern(
        name="armed_double_pulse",
        led_steps=((True, 0.15), (False, 0.15), (True, 0.15), (False, 0.90)),
        buzzer_steps=_SILENT_STEPS,
    ),
    MissionState.AWAIT_START: SignalPattern(
        name="await_start_prompt",
        led_steps=((True, 0.40), (False, 0.20), (True, 0.12), (False, 0.28)),
        buzzer_steps=((True, 0.08), (False, 2.92)),
    ),
    MissionState.SEARCHING: SignalPattern(
        name="searching_fast_blink",
        led_steps=((True, 0.20), (False, 0.20)),
        buzzer_steps=_SILENT_STEPS,
    ),
    MissionState.BOX_DETECTED: SignalPattern(
        name="box_detected_steady",
        led_steps=((True, 1.0),),
        buzzer_steps=_SILENT_STEPS,
    ),
    MissionState.TARGET_ALIGNMENT: SignalPattern(
        name="target_alignment_long_on",
        led_steps=((True, 0.45), (False, 0.12)),
        buzzer_steps=_SILENT_STEPS,
    ),
    MissionState.QR_SCANNING: SignalPattern(
        name="qr_scanning_strobe",
        led_steps=((True, 0.08), (False, 0.08)),
        buzzer_steps=_SILENT_STEPS,
    ),
    MissionState.RESULT_VALIDATION: SignalPattern(
        name="result_validation_triple_flash",
        led_steps=((True, 0.10), (False, 0.10), (True, 0.10), (False, 0.10), (True, 0.10), (False, 0.30)),
        buzzer_steps=_SILENT_STEPS,
    ),
    MissionState.MISSION_COMPLETE: SignalPattern(
        name="mission_complete_steady",
        led_steps=((True, 1.0),),
        buzzer_steps=_SILENT_STEPS,
    ),
    MissionState.RETURN_OR_LAND: SignalPattern(
        name="return_or_land_slow_chirp",
        led_steps=((True, 1.00), (False, 0.25)),
        buzzer_steps=((True, 0.15), (False, 1.85)),
    ),
    MissionState.FAILSAFE: SignalPattern(
        name="failsafe_rapid_beep",
        led_steps=((True, 0.15), (False, 0.15)),
        buzzer_steps=((True, 0.15), (False, 0.15)),
    ),
    MissionState.EMERGENCY: SignalPattern(
        name="emergency_alarm_beep",
        led_steps=((True, 0.08), (False, 0.08)),
        buzzer_steps=((True, 0.08), (False, 0.08)),
    ),
}


for index, stage in enumerate(INSPECTION_STAGES):
    STATE_PATTERNS[stage] = SignalPattern(stage.value.lower(), ((True, .20 + .05*index), (False, .20)), _SILENT_STEPS)
STATE_PATTERNS[MissionState.RTL] = SignalPattern("rtl", ((True, .75), (False, .25)), _SILENT_STEPS)


def _default_led_factory(pin: int) -> Any:
    if LED is None:
        raise RuntimeError("gpiozero LED is unavailable")
    return LED(pin)


def _default_buzzer_factory(pin: int, active_high: bool) -> Any:
    if Buzzer is None:
        raise RuntimeError("gpiozero Buzzer is unavailable")
    return Buzzer(pin, active_high=active_high)


class StatusIndicator:
    """Non-blocking background driver for status LED + buzzer mission feedback."""

    def __init__(
        self,
        config: MissionConfig,
        led_factory: Callable[[int], Any] | None = None,
        buzzer_factory: Callable[[int, bool], Any] | None = None,
        simulate_only: bool = False,
        time_scale: float = 1.0,
    ) -> None:
        self._config = config
        self._led_factory = led_factory or _default_led_factory
        self._buzzer_factory = buzzer_factory or _default_buzzer_factory
        self._simulate_only = simulate_only or (not config.status_indicator_enabled)
        self._time_scale = max(0.01, float(time_scale))

        self._led: Any = None
        self._buzzer: Any = None
        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._state = MissionState.BOOT
        self._pattern_dirty = True
        self._burst_queue: list[tuple[bool, float]] = []
        self._led_on: bool = False
        self._buzzer_on: bool = False
        self._qr_beep_notifications = 0
        self._started = False

    @property
    def current_state(self) -> MissionState:
        """Latest mission state assigned to the status indicator."""
        with self._lock:
            return self._state

    @property
    def is_hardware_active(self) -> bool:
        """Return True if at least one real/mocked GPIO device is attached."""
        return (self._led is not None) or (self._buzzer is not None)

    @property
    def led_is_on(self) -> bool:
        """Current logical state of the status LED."""
        with self._lock:
            return self._led_on

    @property
    def buzzer_is_on(self) -> bool:
        """Current logical state of the status buzzer."""
        with self._lock:
            return self._buzzer_on

    @property
    def qr_beep_notifications(self) -> int:
        """Total times notify_qr_decoded() was triggered."""
        with self._lock:
            return self._qr_beep_notifications

    def start(self) -> None:
        """Initialize GPIO devices safely (never raises if GPIO unavailable) and start worker thread."""
        if self._started:
            return
        self._stop_event.clear()

        if self._simulate_only:
            LOGGER.info(
                "StatusIndicator running in simulated/disabled mode (LED=GPIO%s, Buzzer=GPIO%s).",
                self._config.status_led_gpio,
                self._config.status_buzzer_gpio,
            )
        else:
            if self._config.status_led_gpio is not None:
                try:
                    self._led = self._led_factory(self._config.status_led_gpio)
                    LOGGER.info("Status LED initialized on GPIO%d.", self._config.status_led_gpio)
                except Exception as exc:
                    LOGGER.warning(
                        "Status LED GPIO%s unavailable (%s); continuing without LED.",
                        self._config.status_led_gpio,
                        exc,
                    )
                    self._led = None

            if self._config.status_buzzer_gpio is not None:
                try:
                    self._buzzer = self._buzzer_factory(
                        self._config.status_buzzer_gpio,
                        self._config.status_buzzer_active_high,
                    )
                    LOGGER.info(
                        "Status buzzer initialized on GPIO%d (active_high=%s).",
                        self._config.status_buzzer_gpio,
                        self._config.status_buzzer_active_high,
                    )
                except Exception as exc:
                    LOGGER.warning(
                        "Status buzzer GPIO%s unavailable (%s); continuing without buzzer.",
                        self._config.status_buzzer_gpio,
                        exc,
                    )
                    self._buzzer = None

        self._started = True
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="status-indicator",
            daemon=True,
        )
        self._thread.start()
        self._wake_event.set()

    def set_state(self, state: MissionState) -> None:
        """Update indicator pattern immediately without blocking caller."""
        play_box_chirp = False
        with self._lock:
            if state == self._state:
                return
            self._state = state
            self._pattern_dirty = True
            if state == MissionState.BOX_DETECTED:
                play_box_chirp = True
        if play_box_chirp:
            self._enqueue_burst(BOX_DETECTED_CHIRP_BURST)
        self._wake_event.set()

    def notify_qr_decoded(self) -> None:
        """Play non-blocking three-beep QR confirmation burst."""
        with self._lock:
            self._qr_beep_notifications += 1
        self._enqueue_burst(QR_DECODED_BEEP_BURST)

    def _enqueue_burst(self, steps: tuple[tuple[bool, float], ...]) -> None:
        with self._lock:
            self._burst_queue = list(steps)
        self._wake_event.set()

    def close(self) -> None:
        """Turn off LED and buzzer, stop background thread, and release GPIO safely."""
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._set_led_output(False, force=True)
        self._set_buzzer_output(False, force=True)

        for attr in ("_led", "_buzzer"):
            dev = getattr(self, attr)
            if dev is not None:
                try:
                    dev.close()
                except Exception:
                    pass
                setattr(self, attr, None)
        self._started = False

    def _set_led_output(self, on: bool, force: bool = False) -> None:
        with self._lock:
            if not force and self._led_on == on:
                return
            self._led_on = on
        dev = self._led
        if dev is None:
            return
        try:
            if on:
                dev.on()
            else:
                dev.off()
        except Exception as exc:
            LOGGER.warning("Status LED write error (%s); disabling LED device cleanly.", exc)
            self._led = None

    def _set_buzzer_output(self, on: bool, force: bool = False) -> None:
        with self._lock:
            if not force and self._buzzer_on == on:
                return
            self._buzzer_on = on
        dev = self._buzzer
        if dev is None:
            return
        try:
            if on:
                dev.on()
            else:
                dev.off()
        except Exception as exc:
            LOGGER.warning("Status buzzer write error (%s); disabling buzzer device cleanly.", exc)
            self._buzzer = None

    def _worker_loop(self) -> None:
        led_idx = 0
        buz_idx = 0
        led_next = 0.0
        buz_next = 0.0
        burst_idx = 0
        active_burst: list[tuple[bool, float]] = []
        active_pattern = STATE_PATTERNS[MissionState.BOOT]

        while not self._stop_event.is_set():
            self._wake_event.clear()
            now = time.monotonic()
            with self._lock:
                state = self._state
                dirty = self._pattern_dirty
                if dirty:
                    self._pattern_dirty = False
                if self._burst_queue:
                    active_burst = list(self._burst_queue)
                    self._burst_queue.clear()
                    burst_idx = 0
                    buz_next = 0.0

            if dirty:
                active_pattern = STATE_PATTERNS.get(state, STATE_PATTERNS[MissionState.BOOT])
                led_idx = 0
                buz_idx = 0
                led_next = now
                if state in {MissionState.FAILSAFE, MissionState.EMERGENCY}:
                    active_burst = []
                    buz_next = now
                elif not active_burst:
                    buz_next = now

            if now >= led_next:
                led_val, led_dur = active_pattern.led_steps[led_idx]
                self._set_led_output(led_val)
                led_idx = (led_idx + 1) % len(active_pattern.led_steps)
                led_next = now + led_dur * self._time_scale

            if now >= buz_next:
                if active_burst:
                    if burst_idx < len(active_burst):
                        buz_val, buz_dur = active_burst[burst_idx]
                        self._set_buzzer_output(buz_val)
                        burst_idx += 1
                        buz_next = now + buz_dur * self._time_scale
                    else:
                        active_burst = []
                        buz_idx = 0
                        buz_next = now
                if not active_burst and now >= buz_next:
                    buz_val, buz_dur = active_pattern.buzzer_steps[buz_idx]
                    self._set_buzzer_output(buz_val)
                    buz_idx = (buz_idx + 1) % len(active_pattern.buzzer_steps)
                    buz_next = now + buz_dur * self._time_scale

            wait_s = max(0.005, min(led_next, buz_next) - time.monotonic())
            self._wake_event.wait(timeout=wait_s)
