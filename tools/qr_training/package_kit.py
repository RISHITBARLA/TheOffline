"""Build a portable training archive from the frozen inspection dataset."""
from pathlib import Path
import hashlib
import json
import zipfile

import cv2

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/"tools/qr_training/data/qr/horizontal"
README = """QR detector training kit
Extract the zip and open a terminal in the extracted folder. Use the project's
GPU Python environment or Python 3.11 with torch, ultralytics==8.4.239,
opencv-python, numpy and pyyaml. Use --device cpu if CUDA is unavailable.

Reproduce the initial training from local YOLO11n weights
python -m tools.qr_training.train_qr_locator --field dataset/qr.yaml --weights yolo11n.pt --sizes 320 --batch 16 --epochs 12

Fine-tune from the included QR model by substituting --weights models/qr_detector/best.pt
and pointing --field at your annotated dataset's qr.yaml with hashes.json alongside.
Use new IMX477 sessions split by physical print and session. Keep the test set separate.
Each run prints the resulting checkpoint path. Export with the printed path
python -m tools.qr_training.export dataset/runs/qr320/weights/best.pt 320
Export requires NCNN, pnnx and ONNX dependencies. See docs/DRONE_QR.md for
the larger project workflow. This archive contains training tools only.

All 858 images are synthetic. YOLO class 0 means QR symbol, regardless of payload.
truth.json keeps text as strings including leading zeros. Blank labels are negatives.
Read actual payloads using a decoder and apply the two-digit rule separately.
Synthetic results do not establish flight performance. Review Ultralytics AGPL-3.0
or enterprise licensing before distributing models or derived software.
"""


def build():
    target = ROOT/"results/qr-training-kit.zip"
    target.parent.mkdir(exist_ok=True)
    truth = json.loads((DATA/"truth.json").read_text())
    hashes = json.loads((DATA/"hashes.json").read_text())
    if len(truth) != len(hashes) or len(set(hashes.values())) != len(truth):
        raise ValueError("Missing or repeated images")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", README)
        cfg = json.loads((DATA/"qr.yaml").read_text())
        cfg.pop("path", None)
        z.writestr("dataset/qr.yaml", json.dumps(cfg, indent=2))
        for name in ("truth.json","hashes.json"):
            z.write(DATA/name, "dataset/"+name)
        for row in truth:
            key = row["split"]+"/"+row["id"]
            img = DATA/"images"/(key+".jpg")
            label = DATA/"labels"/(key+".txt")
            pixels = cv2.imread(str(img),0)
            if pixels is None or hashlib.sha256(pixels.tobytes()).hexdigest()!=hashes[row["id"]]:
                raise ValueError(img)
            if bool(label.read_text().strip()) != bool(row["corners"]):
                raise ValueError(label)
            for path in (img,label):
                z.write(path, "dataset/"+path.relative_to(DATA).as_posix())
        for name in ("train_qr_locator.py","export.py","fetch_datasets.py"):
            z.write(Path(__file__).with_name(name),"tools/qr_training/"+name)
        for name in ("tools/__init__.py","tools/qr_training/__init__.py"):
            z.writestr(name,"")
        for path in [ROOT/"yolo11n.pt",ROOT/"docs/DRONE_QR.md",*(ROOT/"models/qr_detector").glob("*")]:
            if path.is_file():
                z.write(path,path.relative_to(ROOT))
    with zipfile.ZipFile(target) as z:
        if z.testzip():
            raise ValueError("Archive verification failed")
    print(target, target.stat().st_size, len(truth))


if __name__ == "__main__":
    build()
