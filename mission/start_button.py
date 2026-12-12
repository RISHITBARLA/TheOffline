"""Hardware start button listener using gpiozero on GPIO17 (hold 1 s -> queue event).

References:
- gpiozero Button documentation (hold_time & when_held):
  https://gpiozero.readthedocs.io/en/stable/api_input.html#button

Design:
- This module ONLY detects a 1-second hold on GPIO17 and posts a
  ``StartButtonEvent`` onto a queue.
- It NEVER commands the drone or validates mission readiness; the state machine
  decides whether the event is acceptable in its current state.
"""

from __future__ import annotations

import logging
import queue
import time
from typing import Any, Callable

try:
    from gpiozero import Button
except ImportError:  # pragma: no cover - installed via apt python3-gpiozero on Pi
    Button = None

from core.config_loader import MissionConfig
from mission.mission_states import StartButtonEvent

LOGGER = logging.getLogger(__name__)


class StartButtonError(Exception):
    """Raised when the hardware GPIO button cannot be initialized."""


def _default_button_factory(
    pin: int,
    pull_up: bool,
    bounce_time: float,
    hold_time: float,
) -> Any:
    if Button is None:
        raise StartButtonError(
            "gpiozero is not installed in this environment. "
            "Install `python3-gpiozero` via apt inside a `--system-site-packages` venv on the Pi."
        )
    return Button(
        pin=pin,
        pull_up=pull_up,
        bounce_time=bounce_time,
        hold_time=hold_time,
        hold_repeat=False,
    )


class StartButtonListener:
    """Monitors GPIO17 (default) for a sustained hold and enqueues StartButtonEvents."""

    def __init__(
        self,
        config: MissionConfig,
        event_queue: queue.Queue[StartButtonEvent] | None = None,
        button_factory: Callable[[int, bool, float, float], Any] | None = None,
        simulate_only: bool = False,
    ) -> None:
        self._config = config
        self._queue: queue.Queue[StartButtonEvent] = (
            event_queue if event_queue is not None else queue.Queue(maxsize=16)
        )
        self._factory = button_factory or _default_button_factory
        self._simulate_only = simulate_only
        self._button: Any = None

    @property
    def event_queue(self) -> queue.Queue[StartButtonEvent]:
        """Thread-safe queue receiving ``StartButtonEvent`` objects."""
        return self._queue

    @property
    def is_started(self) -> bool:
        """Return True if GPIO listener is active (or simulation mode started)."""
        return self._button is not None or self._simulate_only

    def start(self) -> None:
        """Initialize the gpiozero Button and attach the ``when_held`` callback."""
        if self._simulate_only:
            LOGGER.info(
                "StartButtonListener running in simulated mode (GPIO%d, hold=%.1fs).",
                self._config.start_button_gpio,
                self._config.start_button_hold_s,
            )
            return

        if self._button is not None:
            return

        try:
            btn = self._factory(
                self._config.start_button_gpio,
                self._config.start_button_pull_up,
                self._config.start_button_bounce_s,
                self._config.start_button_hold_s,
            )
            btn.when_held = self._on_held
            self._button = btn
            LOGGER.info(
                "Start button armed on GPIO%d (pull_up=%s, hold=%.2fs).",
                self._config.start_button_gpio,
                self._config.start_button_pull_up,
                self._config.start_button_hold_s,
            )
        except StartButtonError:
            raise
        except Exception as exc:
            raise StartButtonError(
                f"Failed to initialize start button on GPIO{self._config.start_button_gpio}: {exc}"
            ) from exc

    def _on_held(self) -> None:
        """Callback invoked by gpiozero background thread after hold_time seconds."""
        event = StartButtonEvent(
            timestamp_mono=time.monotonic(),
            gpio_pin=self._config.start_button_gpio,
            hold_duration_s=self._config.start_button_hold_s,
        )
        self._enqueue_event(event)

    def trigger_simulated_hold(self) -> StartButtonEvent:
        """Enqueue a synthetic hold event (for SITL or unit tests without hardware GPIO)."""
        event = StartButtonEvent(
            timestamp_mono=time.monotonic(),
            gpio_pin=self._config.start_button_gpio,
            hold_duration_s=self._config.start_button_hold_s,
        )
        self._enqueue_event(event)
        return event

    def _enqueue_event(self, event: StartButtonEvent) -> None:
        try:
            self._queue.put_nowait(event)
            LOGGER.info(
                "Start button hold event queued (GPIO%d, hold=%.2fs).",
                event.gpio_pin,
                event.hold_duration_s,
            )
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(event)
            except queue.Empty:
                pass

    def pop_event(self) -> StartButtonEvent | None:
        """Non-blocking pop of next queued button event, or None if empty."""
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def close(self) -> None:
        """Release GPIO resources cleanly."""
        btn = self._button
        self._button = None
        if btn is not None and hasattr(btn, "close"):
            try:
                btn.close()
                LOGGER.info("StartButtonListener closed.")
            except Exception as exc:  # pragma: no cover - defensive cleanup
                LOGGER.warning("Error closing start button: %s", exc)
