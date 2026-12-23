"""Build independent procedural outdoor scenes for ROI training and burst replay."""
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np

from .drone_data import CONDITIONS, render, scene
from .field_dataset import labels
from .fetch_datasets import ROOT

OUT = ROOT / "outdoor10k"


def generate(job):
    split, idx, length, seed = job
    rng = np.random.default_rng(seed)
    kind = CONDITIONS[idx % len(CONDITIONS)]
    surface = ("grass", "soil", "concrete")[idx % 3]
    payload = None if idx % 10 == 0 else "BAD" if idx % 17 == 0 else f"{rng.integers(100):02}"
    bg, qr, quad, meta = scene(rng, kind, payload)
    base = (100, 78, 164)[idx % 3]
    noise = rng.normal(0, (32, 21, 10)[idx % 3], bg.shape).astype(np.float32)
    bg = np.clip(base + .5*(bg.astype(np.float32)-128) + noise, 0, 255).astype(np.uint8)
    if surface == "grass":
        blades = rng.integers(0,320,(800,1,2),dtype=np.int32)
        ends = blades + rng.integers(-12,13,blades.shape,dtype=np.int32)
        lines = np.concatenate((blades,ends),axis=1)
        cv2.polylines(bg, list(lines[:400]),False,155)
        cv2.polylines(bg, list(lines[400:]),False,50)
    if qr:
        # Keep the complete ink boundary inside the image across all five frames.
        offset = rng.uniform(10-quad.min(0), 310-quad.max(0)).astype(np.float32)
        quad += offset
        shift = np.eye(3)
        shift[:2,2] = offset
        qr = (qr[0], shift @ qr[1])
        if idx % 4:
            lid = np.int32((quad-quad.mean(0))*1.65+quad.mean(0))
            cv2.fillConvexPoly(bg, lid, int(rng.integers(80,210)))

    else:
        for _ in range(3):
            x,y = map(int,rng.integers(10,255,2))
            for inset,tone in [(0,230),(5,20),(11,230),(16,20)]:
                cv2.rectangle(bg,(x+inset,y+inset),(x+46-inset,y+46-inset),tone,-1)
    group = f"{split}_{idx:05d}"
    for frame in range(length):
        image, points = render((bg,qr,quad,meta),rng,kind,frame,follow=True)
        key = f"{group}_{frame}"
        ok, buf = cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,int(rng.integers(65,99))])
        if not ok:
            raise ValueError(key)
        decoded = cv2.imdecode(buf,0)
        digest = hashlib.sha256(decoded.tobytes()).hexdigest()
        text = ""
        if points is not None:
            xywh = np.r_[(points.min(0)+points.max(0))/2,np.ptp(points,axis=0)]/320
            text = "0 "+" ".join(map(str,xywh))
            labels(text)
        row = dict(id=key,group=group,split=split,condition=kind,surface=surface,
                   seed=seed,payload=payload,corners=points.tolist() if qr else [],**meta)
        yield row,digest,buf.tobytes(),text


def batch(job):
    return list(generate(job))


def main():
    cv2.setNumThreads(1)
    jobs = [(s,i,n,20261223+offset+i) for s,count,n,offset in
            (("train",8000,1,0),("val",1000,1,10000),("test",200,5,20000)) for i in range(count)]
    for folder in ("images","labels"):
        for split in ("train","val","test"):
            (OUT/folder/split).mkdir(parents=True, exist_ok=False)
    hashes, rows = {}, []
    target = Path("results/outdoor10k.zip")
    target.parent.mkdir(exist_ok=True)
    with ZipFile(target,"x",ZIP_DEFLATED,compresslevel=1) as z:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for group in pool.map(batch,jobs):
                for row,digest,image,label in group:
                    key = row["id"]
                    for folder,ext,content in (("images",".jpg",image),("labels",".txt",label.encode())):
                        rel = f"{folder}/{row['split']}/{key}{ext}"
                        (OUT/rel).write_bytes(content)
                        z.writestr("outdoor10k/"+rel,content)
                    hashes[key] = digest
                    rows.append(row)
        if len(set(hashes.values())) != 10000:
            raise ValueError("Duplicate pixels or missing frames")
        cfg = dict(train="images/train",val="images/val",test="images/test",names=["qr_code"])
        for name,data in (("hashes.json",hashes),("truth.json",rows),("qr.yaml",cfg)):
            body = json.dumps(data,indent=2)
            z.writestr("outdoor10k/"+name,body)
            (OUT/name).write_text(body)
    with ZipFile(target) as z:
        if z.testzip():
            raise ValueError("Archive CRC failure")
    print(Counter(r["split"] for r in rows),len(hashes))


if __name__ == "__main__":
    main()
