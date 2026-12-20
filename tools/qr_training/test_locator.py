from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from core.config_loader import load_settings
from tools.qr_training.eval_decode import bucket, sustained
from vision.qr_locator import QRLocator, crop_box, locate_decode, rectify
from vision.qr_scanner import QRScanner


def test_disabled_and_edges():
    image = np.zeros((20, 30, 3), np.uint8)
    assert QRLocator(None).detect(image) == []
    assert crop_box(image, (0, 0, 10, 10), 0.2).shape == (12, 12, 3)
    assert crop_box(image, (25, 15, 5, 5), 0.4).shape == (7, 7, 3)
    with pytest.raises(ValueError):
        crop_box(image, (-30, 0, 2, 3))
    with pytest.raises(ValueError):
        QRLocator(None, enabled=True)


def test_perspective():
    image = np.zeros((160, 160, 3), np.uint8)
    cv2.fillConvexPoly(
        image, np.int32([[40, 15], [120, 30], [140, 130], [20, 120]]), (255,) * 3
    )
    square = rectify(image)
    assert square.shape[:2] == (360, 360)
    assert square[40:320, 40:320].mean() > 245
    assert square[0, 0].max() == 0


@pytest.mark.parametrize("winner", [0, 1, 2])
def test_decoder_order(winner):
    calls = []

    def decoder(i):
        def decode(image):
            calls.append(i)
            return [("03", None, [])] if i == winner else []

        return decode

    scanner = QRScanner(
        load_settings("config/settings.json").vision,
        variant_builder=lambda image, cfg: [("raw", image, 1.0)],
        zxing_decoder=decoder(0),
        pyzbar_decoder=decoder(1),
        opencv_decoder=decoder(2),
    )
    locator = Mock()
    locator.detect.return_value = [Mock(bbox=(5, 5, 15, 15))]
    result = locate_decode(np.zeros((32, 32, 3), np.uint8), locator, scanner)
    assert result.payload == "03"
    assert calls == list(range(winner + 1))


def test_sustained():
    rows = [{"altitude": a, "correct": a != 4, "wrong": False, "ms": 1} for a in (2, 3, 4, 5)]
    assert sustained(rows, "altitude") == 3
    assert [bucket(x) for x in (1, 2, 3, 4, 5)] == ["<2", "2-3", "3-4", "3-4", ">4"]


def test_sessions_and_duplicates(monkeypatch):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        check_sessions(Path(directory), monkeypatch)


def check_sessions(tmp_path, monkeypatch):
    import json

    from tools.qr_training import split_data

    monkeypatch.setattr(split_data, "ROOT", tmp_path)
    (tmp_path / "synthetic").mkdir()
    (tmp_path / "synthetic/frames.csv").write_text("file,background\n")
    header = "file,session,truth,altitude,ppm,box,qr\n"
    rows = []
    for i, session in enumerate(("A", "A", "B", "C")):
        path = tmp_path / f"{i}.png"
        assert cv2.imwrite(str(path), np.full((48, 48, 3), i, np.uint8))
        rows.append(f"{path},{session},03,4,3,5 5 20 20,10 10 8 8\n")
    (tmp_path / "flight.csv").write_text(header + "".join(rows))
    split_data.build()
    dest = tmp_path / (tmp_path / "current.txt").read_text()
    real = json.loads((dest / "real.json").read_text())
    assert [r["split"] for r in real] == ["test", "test", "val", "train"]
    assert len(list((dest / "fine/images").rglob("*.png"))) == 2
    assert (dest / "fine.yaml").is_file()
    (tmp_path / "3.png").write_bytes((tmp_path / "0.png").read_bytes())
    with pytest.raises(ValueError, match="Repeated frame"):
        split_data.build()
