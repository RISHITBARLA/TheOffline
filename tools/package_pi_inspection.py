"""Create a side-by-side inspection bench release without private Pi configuration."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import qrcode

ROOT = Path(__file__).resolve().parents[1]


def build():
    target = ROOT/"results/pi-inspection-bench.zip"
    target.parent.mkdir(exist_ok=True)
    items = ["main.py","requirements.txt","tools/__init__.py","tools/qr_bench_check.py",
             "tools/pi_qr_check.py","tools/qr_training/capture_imx477.py",
             "tools/qr_training/benchmark_pi.py","tools/calibrate_camera.py","docs/PI_BENCH.md"]
    for folder in ("flight","core","mission","navigation","vision"):
        items.extend(p.relative_to(ROOT).as_posix() for p in (ROOT/folder).rglob("*.py"))
    items.extend("config/"+n for n in ("settings.json","boundary.json","camera_calib.json","qr_rule.json"))
    paths = {name:ROOT/name for name in items}
    for name in ("qr.bin","qr.param","qr.onnx","model_meta.json"):
        paths["models/qr_detector/"+name] = ROOT/"results/qr320-2"/name
    hashes = {}
    with ZipFile(target,"w",ZIP_DEFLATED) as z:
        def add(name,content):
            z.writestr(name,content)
            hashes[name] = hashlib.sha256(content).hexdigest()
        for name,src in paths.items():
            add(name, src.read_bytes())
        for code in ("00","09","42"):
            qr = qrcode.QRCode(box_size=6,border=4)
            qr.add_data(code)
            mark = np.asarray(qr.make_image().convert("L"))
            image = np.full((320,320),125,np.uint8)
            y = (320-len(mark))//2
            image[y:y+len(mark),y:y+len(mark)] = mark
            add("fixtures/"+code+".png",cv2.imencode(".png",image)[1].tobytes())
        add("requirements-qr.txt",b"-r requirements.txt\nncnn\nzxing-cpp\n")
        z.writestr("sha256.json",json.dumps(hashes,indent=2))
    print(target,len(hashes))


if __name__ == "__main__":
    build()
