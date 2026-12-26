"""Dedicated multiprocessing BoxDetector worker with shared-memory single-slot input.

WP2 Architecture:
- Runs ``YoloNcnnBoxDetector`` in an isolated child process pinned to CPU cores 1-3 (leaving
  core 0 free for the 10 Hz MAVLink control loop, FastCamera capture, and Web GCS).
- Transfers each 640x480x3 BGR frame through a single-slot ``multiprocessing.shared_memory``
  buffer (zero pickling of image bytes) and returns tiny ``BoxCandidate`` tuples over a Pipe.
- Eliminates any Python GIL contention between NCNN inference and the 10 Hz flight loop.
- Implements the exact ``BoxDetector`` protocol (``name``, ``detect(image)``) plus ``close()``.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
from multiprocessing import shared_memory
import os
from pathlib import Path
import threading
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

from core.config_loader import VisionConfig
from vision.box_detection import BoxCandidate, BoxDetectionError, YoloNcnnBoxDetector

LOGGER = logging.getLogger(__name__)


def _worker_main(
    config: VisionConfig,
    shm_name: str,
    max_h: int,
    max_w: int,
    conn: Any,
    cpu_cores: tuple[int, ...],
) -> None:
    """Child process loop: pin CPU affinity, load NCNN once, and serve detect() requests."""
    # Avoid OpenMP active spin-wait contention with FastCamera / WebGCS / RunRecorder on Pi 4.
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    if cpu_cores and hasattr(os, "sched_setaffinity"):
        try:
            avail = os.sched_getaffinity(0)
            chosen = set(cpu_cores) & avail
            if chosen:
                os.sched_setaffinity(0, chosen)
        except Exception:
            pass

    shm: shared_memory.SharedMemory | None = None
    try:
        detector = YoloNcnnBoxDetector(config)
        shm = shared_memory.SharedMemory(name=shm_name)
        buf = np.ndarray((max_h, max_w, 3), dtype=np.uint8, buffer=shm.buf)
        conn.send(("READY", detector.name, getattr(detector, "model_info", {})))
    except Exception as exc:
        try:
            conn.send(("ERR", f"{type(exc).__name__}: {exc}"))
        except Exception:
            pass
        if shm is not None:
            shm.close()
        return

    try:
        while True:
            try:
                msg = conn.recv()
            except EOFError:
                break
            if msg is None or msg[0] == "STOP":
                break
            if msg[0] == "DETECT":
                h, w = int(msg[1]), int(msg[2])
                try:
                    cands = detector.detect(buf[:h, :w, :])
                    conn.send(("OK", cands))
                except Exception as exc:
                    conn.send(("ERR", f"{type(exc).__name__}: {exc}"))
    finally:
        if shm is not None:
            shm.close()
        try:
            conn.close()
        except Exception:
            pass


class DetectorProcess:
    """Process-isolated ``BoxDetector`` using shared memory for zero-pickle frame input."""

    def __init__(
        self,
        config: VisionConfig,
        max_height: int = 640,
        max_width: int = 640,
        startup_timeout_s: float = 15.0,
    ) -> None:
        if np is None:
            raise BoxDetectionError("NumPy is required for DetectorProcess.")
        self._config = config
        self._max_h = max(480, int(max_height))
        self._max_w = max(640, int(max_width))
        self._lock = threading.Lock()
        self._closed = False
        self._backend_name = "yolo_ncnn"

        # Validate model presence eagerly before spawning child process so NotImplementedError stays fast & clean
        model_dir = Path(config.box_model_path)
        has_model = model_dir.is_dir() and (
            (any(model_dir.glob("*.param")) and any(model_dir.glob("*.bin")))
            or any(model_dir.glob("*.onnx"))
        )
        if not has_model:
            raise NotImplementedError(
                f"No offline NCNN (.param + .bin) or ONNX (.onnx) model found in {model_dir}. "
                "Keep vision.box_detector_backend='classical' until a trained offline model is placed there."
            )

        ctx = mp.get_context("spawn")
        nbytes = self._max_h * self._max_w * 3
        self._shm = shared_memory.SharedMemory(create=True, size=nbytes)
        self._buf = np.ndarray((self._max_h, self._max_w, 3), dtype=np.uint8, buffer=self._shm.buf)
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        self._conn = parent_conn
        self._proc = ctx.Process(
            target=_worker_main,
            args=(
                config,
                self._shm.name,
                self._max_h,
                self._max_w,
                child_conn,
                tuple(getattr(config, "detector_cpu_cores", (1, 2, 3))),
            ),
            name="box-detector-proc",
            daemon=True,
        )
        self._proc.start()
        child_conn.close()

        if not self._conn.poll(startup_timeout_s):
            self.close()
            raise BoxDetectionError("DetectorProcess timed out during model startup.")
        recv_msg = self._conn.recv()
        tag = recv_msg[0]
        payload = recv_msg[1]
        self.model_info: dict[str, Any] = recv_msg[2] if len(recv_msg) > 2 and isinstance(recv_msg[2], dict) else {}
        if tag != "READY":
            self.close()
            if "NotImplementedError" in str(payload):
                raise NotImplementedError(str(payload))
            raise BoxDetectionError(f"DetectorProcess failed to initialize: {payload}")
        self._backend_name = f"{payload}_mp"
        LOGGER.info(
            "DetectorProcess started (pid=%s, backend=%s, cores=%s, dir=%s, files=%s, input=%s, conf=%s, sha256=%s).",
            self._proc.pid,
            self._backend_name,
            getattr(config, "detector_cpu_cores", (1, 2, 3)),
            self.model_info.get("model_dir", str(model_dir.resolve())),
            self.model_info.get("filenames"),
            self.model_info.get("input_resolution"),
            self.model_info.get("conf_threshold"),
            self.model_info.get("sha256"),
        )

    @property
    def name(self) -> str:
        return self._backend_name

    def is_alive(self) -> bool:
        """Report worker liveness separately from inference freshness."""
        return not self._closed and self._proc.is_alive()

    def detect(self, image: Any) -> list[BoxCandidate]:
        if self._closed:
            return []
        shape = getattr(image, "shape", None)
        if shape is None or len(shape) != 3 or int(shape[2]) < 3:
            raise BoxDetectionError("DetectorProcess expects an HxWx3 BGR image.")
        h, w = int(shape[0]), int(shape[1])
        if h > self._max_h or w > self._max_w:
            raise BoxDetectionError(f"Frame {w}x{h} exceeds DetectorProcess shared buffer {self._max_w}x{self._max_h}.")

        with self._lock:
            if self._closed:
                return []
            np.copyto(self._buf[:h, :w, :], image[:, :, :3])
            self._conn.send(("DETECT", h, w))
            if not self._conn.poll(5.0):
                raise BoxDetectionError("DetectorProcess timed out waiting for detection result.")
            tag, payload = self._conn.recv()
            if tag != "OK":
                raise BoxDetectionError(f"DetectorProcess worker error: {payload}")
            return list(payload)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._conn.send(("STOP",))
            except Exception:
                pass
            try:
                self._conn.close()
            except Exception:
                pass
            try:
                self._proc.join(timeout=2.0)
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(timeout=1.0)
            except Exception:
                pass
            try:
                self._shm.close()
            except Exception:
                pass
            try:
                self._shm.unlink()
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
