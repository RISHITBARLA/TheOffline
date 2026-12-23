"""Evaluate localization on public scene images, without extracting or training."""
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from core.config_loader import load_settings
from vision.drone_qr import MODEL
from vision.qr_locator import QRLocator
from .fetch_datasets import ROOT


def overlap(a, b):
    x,y,w,h = a
    i,j,u,v = b
    inter = max(0,min(x+w,i+u)-max(x,i))*max(0,min(y+h,j+v)-max(y,j))
    return inter / max(1,w*h+u*v-inter)


def main():
    cv2.setNumThreads(1)
    locator = QRLocator(load_settings().vision,enabled=True,model=MODEL)
    rng = np.random.default_rng(426)
    report = defaultdict(lambda: dict(images=0,pred=0,truth=0,tp=0))
    with ZipFile(ROOT/"research/boof.zip") as z:
        files = {Path(n).with_suffix("").as_posix():n for n in z.namelist()
                 if Path(n).suffix.lower() in (".jpg",".png",".jpeg")}
        for n in sorted(z.namelist()):
            if not n.startswith("qrcodes/detection/") or not n.endswith(".txt"):
                continue
            rows = [line for line in z.read(n).decode().splitlines() if line and not line.startswith(("#","SETS"))]
            pts = np.float32(" ".join(rows).split()).reshape(-1,4,2)
            boxes = [cv2.boundingRect(q) for q in pts]
            data = z.read(files[n[:-4]])
            image = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            # Oracle ROI diagnostic only. Never give this prior to scene evaluation.
            for x,y,w,h in boxes:
                side = max(w,h)*2.5
                cx,cy = np.array([x+w/2,y+h/2])+rng.uniform(-.10,.10,2)*side
                left,top = max(0,int(cx-side/2)),max(0,int(cy-side/2))
                crop = image[top:int(cy+side/2),left:int(cx+side/2)]
                if not crop.size:
                    continue
                local = locator.detect(crop)
                row = report["oracle_roi"]
                row["images"] += 1
                row["pred"] += len(local)
                row["truth"] += 1
                row["tp"] += int(any(overlap(pred.bbox,(x-left,y-top,w,h))>=.5 for pred in local))
            preds = locator.detect(image)
            matches = 0
            for pred in sorted(preds,key=lambda p:-p.confidence):
                best = max(boxes,key=lambda b:overlap(pred.bbox,b),default=None)
                if best and overlap(pred.bbox,best)>=.5:
                    boxes.remove(best)
                    matches += 1
            for key in ("all",Path(n).parent.name):
                row = report[key]
                row["images"] += 1
                row["pred"] += len(preds)
                row["truth"] += len(pts)
                row["tp"] += matches
    print(locator.backend.name, report["all"])
    (MODEL/"boof.json").write_text(json.dumps(dict(backend=locator.backend.name,counts=report),indent=2))


if __name__ == "__main__":
    main()
