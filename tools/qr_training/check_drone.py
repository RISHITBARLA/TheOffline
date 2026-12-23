"""Compare fixed checkpoints and exported detections on a frozen holdout."""
import json
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

os.environ["YOLO_OFFLINE"] = "true"
from ultralytics import YOLO
from core.config_loader import load_settings
from vision.qr_locator import QRLocator
from .fetch_datasets import ROOT


def iou(a, b):
    x,y,w,h = a
    u,v,r,s = b
    area = max(0,min(x+w,u+r)-max(x,u))*max(0,min(y+h,v+s)-max(y,v))
    return area / max(1,w*h+r*s-area)


def main(run="qr320", out=Path("models/qr_detector")):
    data = ROOT / "horizontal"
    weights = data / "runs" / run / "weights"
    out.mkdir(exist_ok=True)
    for name in ("best.pt","environment.json","results.csv","args.yaml"):
        shutil.copy2(weights/name,out/name)
    for src in (weights/"qr320").glob("qr.*"):
        shutil.copy2(src,out/src.name)
    shutil.copy2(weights/"qr320/model_meta.json",out/"model_meta.json")
    report = {}
    for name, pt, size in (("new",out/"best.pt",320), *[
            (f"pilot{s}",ROOT/f"pilot/runs/pre{s}/weights/best.pt",s) for s in (320,640)]):
        model = YOLO(str(pt))
        metrics = model.val(data=str(data/"qr.yaml"), split="test", imgsz=size, batch=16,
                            device=0, workers=0, plots=False, verbose=False,
                            project=str(data/"evaluation"), name=name)
        report[name] = dict(zip(("precision","recall","map50","map50_95"),metrics.box.mean_results()))
    model = YOLO(str(out/"best.pt"))
    t = time.perf_counter()
    locator = QRLocator(load_settings().vision,enabled=True,model=out)
    assert "ncnn" in locator.backend.name
    load = time.perf_counter()-t
    times, agreement, rows = [], [], []
    paths = sorted((data/"images/test").glob("*.jpg"))
    for start in range(0,len(paths),16):
        batch = paths[start:start+16]
        imgs = [cv2.imread(str(p)) for p in batch]
        preds = model.predict(imgs,device=0,imgsz=320,conf=.25,iou=.45,verbose=False)
        for path,image,pred in zip(batch,imgs,preds):
            t = time.perf_counter()
            boxes = locator.detect(image)
            times.append((time.perf_counter()-t)*1000)
            expected = pred.boxes.xyxy.cpu().numpy()
            score = int(len(expected)==len(boxes))
            for x,y,r,b in expected:
                score = min(score,max((iou(c.bbox,(x,y,r-x,b-y)) for c in boxes),default=0))
            agreement.append(float(score))
            rows.append(dict(id=path.stem,ms=times[-1],boxes=[(c.bbox,float(c.confidence)) for c in boxes]))
    rate = float(np.mean(np.array(agreement)>=.90))
    report["ncnn"] = dict(load_ms=load*1000,mean_ms=np.mean(times),p50_ms=np.median(times),
                          p95_ms=np.percentile(times,95),count=len(paths),agreement_iou90=rate,
                          process_rss=psutil.Process().memory_info().rss,passed=rate>=.97)
    (data/("native.json" if run=="qr320" else f"native-{run}.json")).write_text(json.dumps(rows,default=int))
    (out/"comparison.json").write_text(json.dumps(report,indent=2))
    print(report)
    if rate < .97:
        raise ValueError("NCNN parity gate failed")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", help="Run folder name. Save separately under results/")
    args = parser.parse_args()
    if args.candidate:
        if not args.candidate.replace("-", "").isalnum():
            parser.error("Expected a single run folder name")
        main(args.candidate, Path("results")/args.candidate)
    else:
        main()
