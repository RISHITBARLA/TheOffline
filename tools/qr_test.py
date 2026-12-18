"""Stage 4 QR scanner, burst voting, payload parser, and PPM calculator tool.

Usage examples on the Raspberry Pi:
  # 1. Print expected pixels-per-module for altitudes 2m, 3m, 5m, 8m (no hardware needed)
  python3 -m tools.qr_test --altitudes 2 3 5 8

  # 2. Decode a saved image file
  python3 -m tools.qr_test --image results/camera_test/still_fullres.jpg

  # 3. Live burst test with the IMX477 camera (640x480 stream, 5-frame burst vote)
  python3 -m tools.qr_test --camera --burst 5

  # 4. Live high-res still QR scan (4056x3040)
  python3 -m tools.qr_test --camera --still --burst 3
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import cv2
except ImportError:  # pragma: no cover - installed on Raspberry Pi
    cv2 = None

from core.config_loader import ConfigError, load_settings, resolve_project_path
from core.logging_setup import close_logging, setup_logging
from mission.qr_payload_parser import (
    QRPayloadParseError,
    QrRuleConfig,
    extract_two_digit_code,
    load_qr_rule,
)
from vision.camera import CameraError, DownwardCamera, save_frame
from vision.qr_scanner import (
    QRBurstVoter,
    QRDecodeResult,
    QRScanner,
    QRScannerError,
    format_qr_resolution_report,
)

LOGGER = logging.getLogger("tools.qr_test")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Stage 4 QR diagnostics."""
    parser = argparse.ArgumentParser(
        description="Test QR detection (pyzbar + OpenCV fallback), burst voting, payload rule, and PPM sizing."
    )
    parser.add_argument(
        "--config",
        default="config/settings.json",
        help="Path to settings.json (default: config/settings.json)",
    )
    parser.add_argument(
        "--altitudes",
        type=float,
        nargs="+",
        default=[2.0, 3.0, 5.0, 8.0],
        help="Altitudes (metres) for the pixels-per-module helper table (default: 2 3 5 8)",
    )
    parser.add_argument(
        "--qr-size",
        type=float,
        default=None,
        help="Override QR side length in metres (default from config/settings.json)",
    )
    parser.add_argument(
        "--modules",
        type=int,
        default=None,
        help="Override QR module count across width (default from config/settings.json)",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Path to an image file to decode offline.",
    )
    parser.add_argument(
        "--camera",
        action="store_true",
        help="Capture frames live from the IMX477 camera and run burst voting.",
    )
    parser.add_argument(
        "--still",
        action="store_true",
        help="With --camera, capture 4056x3040 stills instead of 640x480 stream frames.",
    )
    parser.add_argument(
        "--burst",
        type=int,
        default=None,
        help="Number of frames in a burst vote (default: vision.qr_burst_frames from settings.json)",
    )
    parser.add_argument(
        "--test-regex",
        default=None,
        help="Optional temporary regex (with 2-digit capture group) to preview payload extraction.",
    )
    parser.add_argument(
        "--save-frame",
        default=None,
        help="Optional output path to save the winning/last captured frame.",
    )
    return parser.parse_args(argv)


def _try_extract_digits(payload: str, rule: QrRuleConfig, test_regex: str | None) -> None:
    active_rule = (
        QrRuleConfig(
            regex=test_regex,
            capture_group=rule.capture_group,
            case_sensitive=rule.case_sensitive,
            example_payload=rule.example_payload,
        )
        if test_regex is not None
        else rule
    )
    try:
        parsed = extract_two_digit_code(payload, active_rule)
        print(f"  Extracted 2-digit code : {parsed.two_digit_code}")
    except NotImplementedError as exc:
        print(f"  Two-digit extractor    : NotImplementedError (expected until qr_rule.json is set: {exc})")
    except QRPayloadParseError as exc:
        print(f"  Two-digit extractor    : NO MATCH ({exc})")


def _print_decode_result(res: QRDecodeResult | None, label: str) -> None:
    if res is None:
        print(f"  {label}: NO QR FOUND")
        return
    print(
        f"  {label}: payload={res.payload!r} | decoder={res.decoder} | "
        f"variant={res.variant} | time={res.decode_time_ms:.1f}ms | bbox={res.bbox}"
    )


def main(argv: list[str] | None = None) -> int:
    """Run Stage 4 QR diagnostics."""
    args = parse_args(argv)

    try:
        settings = load_settings(args.config)
        qr_rule = load_qr_rule(settings.project.qr_rule_config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    run_log = setup_logging(settings.logging, run_tag="qr_test")
    scanner = QRScanner(settings.vision)

    try:
        print("=" * 72)
        print("QR PIXELS-PER-MODULE HELPER (6 mm lens, IMX477)")
        print("=" * 72)
        for alt in args.altitudes:
            if alt > 0:
                print(
                    format_qr_resolution_report(
                        altitude_m=alt,
                        camera_cfg=settings.camera,
                        vision_cfg=settings.vision,
                        qr_size_m=args.qr_size,
                        qr_modules=args.modules,
                    )
                )
                print("-" * 72)

        if args.image:
            if cv2 is None:
                print("ERROR: OpenCV (cv2) is required to read image files.", file=sys.stderr)
                return 1
            img_path = resolve_project_path(args.image, project_root=settings.project_root)
            image = cv2.imread(str(img_path))
            if image is None:
                print(f"ERROR: Could not read image file: {img_path}", file=sys.stderr)
                return 1
            print(f"\nScanning image file: {img_path} ({image.shape[1]}x{image.shape[0]})")
            # Saved box crops should use the same recovery as a stationary burst.
            h, w = image.shape[:2]
            res = scanner.scan_roi(image, (0, 0, w, h), padding_px=0)
            _print_decode_result(res, "Image decode")
            if res is not None:
                _try_extract_digits(res.payload, qr_rule, args.test_regex)
                return 0
            return 1

        if args.camera:
            burst_len = args.burst if args.burst is not None else settings.vision.qr_burst_frames
            min_votes = settings.vision.qr_burst_min_votes
            voter = QRBurstVoter(window_size=burst_len, min_votes=min_votes)
            mode_label = "4056x3040 still" if args.still else "640x480 detection stream"
            print(f"\nStarting live camera QR burst ({burst_len} frames via {mode_label}, min_votes={min_votes})...")

            last_captured = None
            with DownwardCamera(settings.camera) as cam:
                # Warm up a couple of detection frames so AE settles
                for _ in range(3):
                    cam.capture_detection_frame()

                for idx in range(1, burst_len + 1):
                    frame = cam.capture_full_res_still() if args.still else cam.capture_detection_frame()
                    last_captured = frame
                    res = scanner.scan_frame(frame.image)
                    _print_decode_result(res, f"Frame {idx}/{burst_len}")
                    vote_state = voter.add(res)

            if args.save_frame and last_captured is not None:
                saved = save_frame(
                    last_captured,
                    resolve_project_path(args.save_frame, project_root=settings.project_root),
                    jpeg_quality=settings.camera.jpeg_quality,
                )
                print(f"Saved last frame to: {saved}")

            print("\n" + "=" * 72)
            print("QR BURST VOTE SUMMARY")
            print("=" * 72)
            print(f"  Decoded frames : {vote_state.decoded_frames}/{vote_state.total_frames}")
            print(f"  Vote counts    : {vote_state.vote_counts}")
            print(f"  Consensus      : {vote_state.consensus_reached} (min_votes={min_votes})")
            if vote_state.confirmed_payload is not None:
                print(f"  Confirmed QR   : {vote_state.confirmed_payload!r} ({vote_state.votes} votes)")
                _try_extract_digits(vote_state.confirmed_payload, qr_rule, args.test_regex)
            else:
                print("  Confirmed QR   : NONE (hold a QR code ~30-100 cm under the lens and retry)")
            print("=" * 72)
            return 0 if vote_state.consensus_reached else 1

        print(
            f"\nNo --image or --camera flag passed; PPM helper printed above (log: {run_log.name}).\n"
            "Try: python3 -m tools.qr_test --camera --burst 5"
        )
        return 0

    except (CameraError, QRScannerError) as exc:
        LOGGER.error("QR test failed: %s", exc)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        LOGGER.exception("Unexpected error in qr_test: %s", exc)
        print(f"UNEXPECTED ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        close_logging()


if __name__ == "__main__":
    raise SystemExit(main())
