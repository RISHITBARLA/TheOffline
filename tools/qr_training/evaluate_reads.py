"""Offline decoder and five-capture evidence replay. No camera or flight imports."""
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import psutil

from core.config_loader import load_settings
from mission.qr_payload_parser import load_qr_rule
from mission.qr_evidence import Burst
from vision.drone_qr import DroneQR, MODEL
from vision.qr_scanner import QRScanner, trace_decode, compute_blur_score
from .fetch_datasets import ROOT


def main():
    cv2.setNumThreads(1)
    cfg = load_settings().vision
    scanner = QRScanner(cfg)
    worker = DroneQR(cfg, scanner)
    data = ROOT / "horizontal"
    backend = None
    groups = defaultdict(list)
    bursts = {}
    start, cpu = time.perf_counter(), time.process_time()
    for r in json.loads((data/"truth.json").read_text()):
        if r["split"] != "test":
            continue
        img = cv2.imread(str(data/"images/test"/(r["id"]+".jpg")), 0)
        truth = r["payload"]
        item = dict(positive=int(bool(truth)))
        for name, fn in [("zxing", scanner._zxing_decoder), ("opencv", scanner._opencv_decoder),
                         ("zbar", scanner._pyzbar_decoder if scanner._has_zbar else None)]:
            if fn:
                t = time.perf_counter()
                values = {c[0] for c in fn(img)}
                item[name+"_ms"] = (time.perf_counter()-t)*1000
                item[name] = int(bool(truth) and values == {truth})
        stats = {}
        for name in ("baseline","advanced"):
            t = time.perf_counter()
            with trace_decode() as trace:
                res = (worker.scan(img,trace,stats) if name=="advanced"
                       else scanner.scan_roi(img,(0,0,320,320),padding_px=0))
                if trace.stopped():
                    res = None
            item[name+"_ms"] = (time.perf_counter()-t)*1000
            item[name] = int(bool(res and truth==res.payload))
            item[name+"_wrong"] = int(bool(res and truth!=res.payload))
            item[name+"_expired"] = int(trace.expired)
            key = (name,r["group"])
            b = bursts.setdefault(key, Burst(load_qr_rule()))
            ts = int(r["id"][-1])*.2
            if compute_blur_score(img) >= cfg.qr_min_sharpness and b.admit(r["id"],ts,ts):
                b.vote(res)
                b.conflict = getattr(b,"conflict",False) or trace.conflict or bool(b.rejected.vote_counts)
            b.truth = truth
        if stats.get("backend"):
            backend = stats["backend"]
        item["deblur"] = int(stats["stage"]=="deblur" and item["advanced"])
        item["aspect"] = int(bool(res and res.variant.startswith("aspect/")))
        item["raw_fast"] = int(stats["stage"]=="raw" and item["advanced"])
        if stats.get("corners") and truth:
            q = np.array(stats["corners"])
            item["corner_px"] = min(np.linalg.norm(np.roll(q,i,axis=0)-r["corners"],axis=1).mean()
                                    for i in range(4))
        groups["all"].append(item)
        groups[r["condition"]].append(item)
        if truth:
            groups["short_px_"+str(int(r["short_px"]//25)*25)].append(item)
    report = dict(seconds=time.perf_counter()-start,cpu_s=time.process_time()-cpu,
                  rss=psutil.Process().memory_info().rss, backend=backend,error=worker.error)
    memory = psutil.Process().memory_info()
    report["peak_rss"] = getattr(memory, "peak_wset", None)
    report["cpu_percent_one_core"] = report["cpu_s"]*100/report["seconds"]
    report["opencv"] = cv2.__version__
    for key, rows in groups.items():
        result = report[key] = dict(frames=len(rows))
        for col in sorted(set().union(*rows)):
            vals = [row[col] for row in rows if col in row]
            result[col] = (dict(n=len(vals),mean=np.mean(vals),p50=np.median(vals),p95=np.percentile(vals,95))
                           if col.endswith(("_ms","_px")) else sum(vals))
    for name in ("baseline","advanced"):
        correct = false = valid = 0
        for (mode,_), b in bursts.items():
            if mode != name:
                continue
            valid += int(bool(b.truth and b.truth.isdigit()))
            if b.outcome and b.outcome.consensus_reached and not b.conflict:
                correct += int(b.outcome.confirmed_payload==b.truth)
                false += int(b.outcome.confirmed_payload!=b.truth)
        report[name+"_votes"] = dict(valid=valid,correct=correct,false=false)
    root = ROOT/"research"
    public = report["qr_deb"] = {}
    for row in csv.DictReader((root/"deb.csv").open(encoding="utf-8-sig")):
        path = root/Path(row["relative_path"]).name
        if path.is_file():
            image = cv2.imread(str(path),0)
            t = time.perf_counter()
            with trace_decode() as tr:
                res = scanner.scan_frame(image, fast_preview=True)
                public[path.name] = dict(exact=bool(res and res.payload==row["payload"]),
                                         expired=tr.stopped(),ms=(time.perf_counter()-t)*1000)
    (MODEL/"benchmark.json").write_text(json.dumps(report,indent=2))
    print(report["all"],report["advanced_votes"],worker.error)


if __name__ == "__main__":
    main()
