"""Capture identity, independent votes and bounded evidence storage. No hardware imports."""
from __future__ import annotations

import hashlib
import json
import math
import queue
import shutil
import threading
from dataclasses import replace
from pathlib import Path

from mission.qr_payload_parser import QRPayloadParseError, extract_two_digit_code
from mission.qr_trial import MAX_IMAGE_AGE_S
from vision.qr_scanner import QRBurstVoter, cv2

MAX_BURST_S = 2.0


def pixel_fingerprint(image):
    """Check original active pixels, never a decoder variant or browser overlay."""
    if not hasattr(image, "dtype"):
        return None
    data = image if image.flags.c_contiguous else image.tobytes()
    return hashlib.sha256(data).hexdigest()


class Burst:
    """Only one vote per distinct sensor capture, independent of decoder and crop count."""

    def __init__(self, rule, frames=5, votes=2):
        self.rule = rule
        self.voter = QRBurstVoter(min(5, frames), max(2, votes))
        self.invalid = QRBurstVoter(min(5, frames), max(2, votes))
        self.rejected = None
        self.first = self.last = None
        self.ids = set()
        self.pixels = set()
        self._can_vote = False
        self.outcome = None
        self.reason = "NO_FRAME"

    def admit(self, frame_id, capture, now):
        self._can_vote = False
        if (frame_id is None or not math.isfinite(capture) or not 0 <= now - capture <= MAX_IMAGE_AGE_S
                or (self.last is not None and capture <= self.last) or frame_id in self.ids):
            self.reason = "STALE_FRAME"
            return False
        if self.first is None or capture - self.first > MAX_BURST_S:
            self.voter.reset()
            self.invalid.reset()
            self.outcome = None
            self.rejected = None
            self.first = capture
        self.last = capture
        self.ids.add(frame_id)
        self._can_vote = True
        return True

    def vote(self, result, miss="DECODE_FAILED", fingerprint=None):
        if not self._can_vote:
            raise ValueError("A new admitted sensor capture is required for each QR vote")
        self._can_vote = False
        if result is not None and fingerprint is not None:
            if fingerprint in self.pixels:
                self.reason = "STALE_FRAME"
                return self.outcome
            self.pixels.add(fingerprint)
        rejected = None
        self.reason = miss
        if result is not None:
            try:
                extract_two_digit_code(result.payload, self.rule)
                self.reason = "NO_CONSENSUS"
            except QRPayloadParseError:
                self.reason = "INVALID_PAYLOAD"
                rejected, result = result, None
        outcome = self.voter.add(result)
        self.rejected = self.invalid.add(rejected)
        # Never resolve contradictory codes on the target by picking the first seen.
        if len(outcome.vote_counts) > 1:
            outcome = replace(outcome, confirmed_payload=None, winning_result=None, consensus_reached=False)
        if outcome.consensus_reached:
            self.reason = "SUCCESS"
        self.outcome = outcome
        return outcome


class TraceWriter:
    """One producer hands off immutable frame references. No compression or I/O on submit."""

    def __init__(self, directory, max_bytes=128 << 20, capacity=4, reserve_bytes=256 << 20):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=False)
        self.max_bytes, self.reserve_bytes = max_bytes, reserve_bytes
        self.used = self.written = self.full = self.disk = self.errors = 0
        self.queue = queue.Queue(maxsize=capacity)
        self.thread = threading.Thread(target=self._run, daemon=True, name="qr-evidence")
        self.thread.start()

    def submit(self, record, **images):
        try:
            self.queue.put_nowait((record, images))
        except queue.Full:
            self.full += 1

    def stats(self):
        return dict(written=self.written, bytes=self.used, queue_full=self.full,
                    disk_limit=self.disk, errors=self.errors, dropped=self.full + self.disk + self.errors)

    def close(self):
        self.queue.put(None)
        self.thread.join()

    def _run(self):
        while (job := self.queue.get()) is not None:
            try:
                self._write(*job)
            except Exception:
                self.errors += 1

    def _write(self, record, images):
        if self.used >= self.max_bytes:
            self.disk += 1
            return
        prefix = f"{self.written + self.errors:06d}"
        blobs = {}
        files = {}
        for key, image in images.items():
            if image is None:
                continue
            ok, data = cv2.imencode(".png", image)
            if not ok:
                raise ValueError("Cannot encode trace")
            files[key] = f"{prefix}-{key}.png"
            blobs[files[key]] = data.tobytes()
        blobs[prefix + ".json"] = json.dumps(dict(record, files=files), allow_nan=False).encode()
        needed = sum(map(len, blobs.values()))
        if (self.used + needed > self.max_bytes
                or shutil.disk_usage(self.root).free < needed + self.reserve_bytes):
            self.disk += 1
            return
        self.used += needed
        for name, blob in blobs.items():
            (self.root / name).write_bytes(blob)
        self.written += 1
