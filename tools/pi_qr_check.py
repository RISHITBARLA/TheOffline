"""Read-only Pi diagnostics while the GCS and camera are running."""
import importlib.util
import json
import subprocess
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
print("Configured pitch from down", json.loads((root/"config/settings.json").read_text())["vision"]["camera_pitch_deg"])
for name in ("zxingcpp", "ncnn", "cv2"):
    print(name, "installed" if importlib.util.find_spec(name) else "missing")
for name in ("qr.bin","qr.param","model_meta.json","qr.onnx"):
    print(name, (root/"models/qr_detector"/name).is_file())
for _ in range(60):
    status = subprocess.check_output(["vcgencmd","get_throttled"], text=True).strip()
    bits = int(status.split("=")[1],16)
    print(time.strftime("%H:%M:%S"), status, "active UV/throttle", bool(bits & 5),
          "history UV/throttle", bool(bits & 0x50000), flush=True)
    time.sleep(1)
