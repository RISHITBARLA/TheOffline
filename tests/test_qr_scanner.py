"""Unit tests for Stage 4 QR payload parser, multi-variant scanner, burst voting, and PPM helper."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

from core.config_loader import ConfigError, load_settings
from mission.qr_payload_parser import (
    QRPayloadParseError,
    QrRuleConfig,
    extract_two_digit_code,
    load_qr_rule,
)
from vision.qr_scanner import (
    QRBurstVoter,
    QRDecodeResult,
    QRScanner,
    build_image_variants,
    decode_burst,
    estimate_qr_pixels_per_module,
    format_qr_resolution_report,
)


class QrPayloadParserTest(unittest.TestCase):
    """Verify config-driven regex extraction and strict NotImplementedError safety."""

    def test_default_repo_rule_raises_not_implemented(self) -> None:
        rule = load_qr_rule("config/qr_rule.json")
        self.assertEqual(rule.regex, r"^(\d{2})$")
        self.assertEqual(extract_two_digit_code("12", rule).two_digit_code, "12")

        unset_rule = QrRuleConfig(regex=None, capture_group=1, case_sensitive=True, example_payload=None)
        with self.assertRaises(NotImplementedError):
            extract_two_digit_code("BOX-123-45", unset_rule)

    def test_valid_regex_extracts_exact_two_digits_preserving_leading_zero(self) -> None:
        rule = QrRuleConfig(
            regex=r"^UAV:([0-9]{2}):OK$",
            capture_group=1,
            case_sensitive=False,
            example_payload="uav:07:ok",
        )
        parsed = extract_two_digit_code("uav:07:ok", rule)
        self.assertEqual(parsed.raw_payload, "uav:07:ok")
        self.assertEqual(parsed.two_digit_code, "07")

    def test_rejects_non_matching_or_non_two_digit_capture(self) -> None:
        rule_mismatch = QrRuleConfig(regex=r"CODE=(\d{2})", capture_group=1, case_sensitive=True, example_payload=None)
        with self.assertRaises(QRPayloadParseError):
            extract_two_digit_code("WRONG=99", rule_mismatch)

        rule_three_digits = QrRuleConfig(regex=r"CODE=(\d+)", capture_group=1, case_sensitive=True, example_payload=None)
        with self.assertRaises(QRPayloadParseError):
            extract_two_digit_code("CODE=123", rule_three_digits)

    def test_invalid_regex_in_json_raises_config_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "qr_rule.json"
            bad_path.write_text(json.dumps({"regex": "[unclosed", "capture_group": 1}), encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_qr_rule(bad_path)


class QrScannerAndPpmTest(unittest.TestCase):
    """Verify pyzbar-first / OpenCV fallback, variant order, burst voting, and PPM geometry."""

    def setUp(self) -> None:
        self.settings = load_settings("config/settings.json")
        self.vis_cfg = self.settings.vision
        self.cam_cfg = self.settings.camera

    @staticmethod
    def _dummy_variants(_image: object, _cfg: object) -> list[tuple[str, object, float]]:
        return [
            ("gray", "img_gray", 1.0),
            ("clahe", "img_clahe", 1.0),
            ("upscale", "img_upscale", 2.0),
            ("otsu", "img_otsu", 1.0),
        ]

    def test_pyzbar_first_and_stops_on_first_matching_variant(self) -> None:
        calls: list[tuple[str, object]] = []

        def fake_pyzbar(img: object) -> list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]]:
            calls.append(("pyzbar", img))
            if img == "img_clahe":
                return [("TARGET-42", (10, 20, 50, 50), [(10, 20), (60, 20), (60, 70), (10, 70)])]
            return []

        def fake_opencv(img: object) -> list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]]:
            calls.append(("opencv", img))
            return []

        scanner = QRScanner(
            self.vis_cfg,
            variant_builder=self._dummy_variants,
            pyzbar_decoder=fake_pyzbar,
            opencv_decoder=fake_opencv,
        )
        res = scanner.scan_frame("dummy")
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.payload, "TARGET-42")
        self.assertEqual(res.decoder, "pyzbar")
        self.assertEqual(res.variant, "clahe")
        # Should stop at clahe without running upscale or otsu
        self.assertEqual(
            calls,
            [("pyzbar", "img_gray"), ("opencv", "img_gray"), ("pyzbar", "img_clahe")],
        )

    def test_opencv_fallback_and_upscale_coordinate_rescaling(self) -> None:
        def fake_pyzbar(_img: object) -> list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]]:
            return []

        def fake_opencv(img: object) -> list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]]:
            if img == "img_upscale":
                return [("ID-88", (100, 200, 80, 80), [(100, 200), (180, 280)])]
            return []

        scanner = QRScanner(
            self.vis_cfg,
            variant_builder=self._dummy_variants,
            pyzbar_decoder=fake_pyzbar,
            opencv_decoder=fake_opencv,
        )
        res = scanner.scan_frame("dummy")
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.decoder, "opencv")
        self.assertEqual(res.variant, "upscale")
        # Scaled back by 2.0x upscale factor
        self.assertEqual(res.bbox, (50, 100, 40, 40))
        self.assertEqual(res.polygon, [(50, 100), (90, 140)])

    def test_burst_vote_consensus_and_tie_rejection(self) -> None:
        voter = QRBurstVoter(window_size=5, min_votes=2)
        r1 = QRDecodeResult(payload="A-12", decoder="pyzbar", variant="gray", bbox=None)
        r2 = QRDecodeResult(payload="B-99", decoder="pyzbar", variant="gray", bbox=None)

        self.assertFalse(voter.add(r1).consensus_reached)
        self.assertFalse(voter.add(r2).consensus_reached)  # 1 vs 1 tie
        self.assertFalse(voter.add(None).consensus_reached)
        v4 = voter.add(r1)  # 2 vs 1 -> consensus!
        self.assertTrue(v4.consensus_reached)
        self.assertEqual(v4.confirmed_payload, "A-12")
        self.assertEqual(v4.votes, 2)

        # Adding another B-99 makes it a 2 vs 2 tie -> no consensus
        v5 = voter.add(r2)
        self.assertFalse(v5.consensus_reached)
        self.assertIsNone(v5.confirmed_payload)

    def test_decode_burst_batch_helper(self) -> None:
        seq = ["bad", "good1", "good2", "miss", "good3"]

        def fake_variants(frame: object, _cfg: object) -> list[tuple[str, object, float]]:
            return [("gray", frame, 1.0)]

        def fake_pyzbar(img: object) -> list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]]:
            if str(img).startswith("good"):
                return [("PAYLOAD-07", None, [])]
            if img == "bad":
                return [("NOISE-00", None, [])]
            return []

        scanner = QRScanner(
            self.vis_cfg,
            variant_builder=fake_variants,
            pyzbar_decoder=fake_pyzbar,
            opencv_decoder=lambda _: [],
        )
        burst = decode_burst(seq, scanner, min_votes=3)
        self.assertTrue(burst.consensus_reached)
        self.assertEqual(burst.confirmed_payload, "PAYLOAD-07")
        self.assertEqual(burst.votes, 3)
        self.assertEqual(burst.decoded_frames, 4)

    def test_pixels_per_module_geometry_and_report(self) -> None:
        # At 5m altitude, HFOV=55 deg, ground width = 2*5*tan(27.5 deg) ~= 5.2057m
        est = estimate_qr_pixels_per_module(
            altitude_m=5.0,
            qr_size_m=0.27,
            qr_modules=29,
            image_width_px=4056,
            image_height_px=3040,
            hfov_deg=55.0,
            min_pixels_per_module=3.0,
        )
        expected_width = 2.0 * 5.0 * math.tan(math.radians(27.5))
        self.assertAlmostEqual(est.ground_width_m, expected_width, places=6)
        self.assertTrue(est.meets_min_ppm)
        self.assertGreater(est.pixels_per_module, 7.0)

        report = format_qr_resolution_report(5.0, self.cam_cfg, self.vis_cfg)
        self.assertIn("Detection 640x480", report)
        self.assertIn("Full Still 4056x3040", report)
        self.assertIn("px/module", report)

    @unittest.skipIf(cv2 is None or np is None, "OpenCV/NumPy available on Raspberry Pi")
    def test_real_opencv_image_variants_and_still_upscale_guard(self) -> None:
        assert np is not None
        small_bgr = np.zeros((120, 160, 3), dtype=np.uint8)
        variants = build_image_variants(small_bgr, self.vis_cfg)
        names = [name for name, _, _ in variants]
        self.assertEqual(names, ["gray", "clahe", "upscale", "otsu"])
        self.assertEqual(variants[2][1].shape, (240, 320))

        # Large 4K still should skip 2x upscale to avoid memory spikes on Pi 4
        large_gray = np.zeros((3040, 4056), dtype=np.uint8)
        large_variants = build_image_variants(large_gray, self.vis_cfg)
        self.assertEqual([name for name, _, _ in large_variants], ["gray", "clahe", "otsu"])

    def test_scan_roi_crops_and_maps_coordinates_to_full_frame(self) -> None:
        class FakeImage:
            shape = (1000, 1200, 3)

            def __getitem__(self, slices: tuple[slice, slice]) -> "FakeImage":
                self.last_slice = slices
                return self

        fake_img = FakeImage()

        def fake_variants(img: object, _cfg: object) -> list[tuple[str, object, float]]:
            return [("gray", img, 1.0)]

        def fake_pyzbar(_img: object) -> list[tuple[str, tuple[int, int, int, int] | None, list[tuple[int, int]]]]:
            return [("ROI-55", (10, 15, 40, 40), [(10, 15), (50, 55)])]

        scanner = QRScanner(
            self.vis_cfg,
            variant_builder=fake_variants,
            pyzbar_decoder=fake_pyzbar,
            opencv_decoder=lambda _: [],
        )
        res = scanner.scan_roi(fake_img, bbox=(200, 300, 100, 100), padding_px=20)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.payload, "ROI-55")
        # Crop origin is (x0=180, y0=280)
        self.assertEqual(fake_img.last_slice, (slice(280, 420), slice(180, 320)))
        self.assertEqual(res.bbox, (190, 295, 40, 40))
        self.assertEqual(res.polygon, [(190, 295), (230, 335)])


if __name__ == "__main__":
    unittest.main()
