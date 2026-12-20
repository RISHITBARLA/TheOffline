"""Only accept single-class QR exports with explicit permissive project metadata."""

import argparse
import hashlib
import io
import json
import os
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent / "data/qr"
BRNO = "https://www.fit.vutbr.cz/research/groups/graph/pclines/pub_page.php?id=2012-"
PROJECTS = ["xcerno30 combined QR", "Blurred QR Codes", "Blur QR Codes"]


def fetch(project, out):
    workspace, slug, version = project.split("/")
    key = os.environ["ROBOFLOW_API_KEY"]
    base = f"https://api.roboflow.com/{workspace}/{slug}"

    def api(path):
        request = urllib.request.Request(
            base + path, headers={"Authorization": "Bearer " + key}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)

    meta = api("")["project"]
    license_name = meta.get("license", "unknown")
    if license_name not in ("CC BY 4.0", "CC0", "Public Domain"):
        return f"{license_name} skipped (not allowlisted)"
    url = api(f"/{int(version)}/yolov8")["export"]["link"]
    if not url.startswith("https://"):
        raise ValueError("unsafe export URL")
    with urllib.request.urlopen(url, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    names = yaml.safe_load(archive.read("data.yaml"))["names"]
    if isinstance(names, dict):
        names = list(names.values())
    if len(names) != 1 or names[0].lower().replace("-", "").replace(" ", "") not in (
        "qr",
        "qrcode",
    ):
        return f"{license_name} skipped (ambiguous classes)"
    count = 0
    for name in archive.namelist():
        if "/images/" not in name or not name.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue
        label = str(
            Path(name.replace("/images/", "/labels/")).with_suffix(".txt")
        ).replace("\\", "/")
        if label not in archive.namelist():
            continue
        rows = archive.read(label).decode().splitlines()
        if not all(
            len(r.split()) == 5
            and r.split()[0] == "0"
            and all(0 <= float(x) <= 1 for x in r.split()[1:])
            for r in rows
        ):
            continue
        image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), 1)
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        target = out / (digest + ".png")
        if not target.exists():
            if not cv2.imwrite(str(target), image):
                raise OSError(target)
            target.with_suffix(".txt").write_text("\n".join(rows))
            count += 1
    return f"{license_name}, {count} new images, converted to class 0 qr"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project", action="append", default=[], help="verified workspace/slug/version"
    )
    args = parser.parse_args()
    out = ROOT / "public"
    out.mkdir(parents=True, exist_ok=True)
    notes = [
        "# QR data sources",
        "Licence listings https://github.com/BenSouchet/barcode-datasets",
        f"- Szentandrasi {BRNO}SCCG-QRtiles CC BY 4.0 listed, skipped (archive unverified)",
        f"- Dubska 1 and 2 {BRNO}JRTIP-MatrixCode CC BY 4.0 listed, skipped (archive unverified)",
        "- BarBeR https://github.com/Henvezz95/BarBeR skipped (annotation rights unclear)",
    ]
    for name in PROJECTS:
        notes.append(
            f"- {name} https://universe.roboflow.com/search?q={name.replace(' ', '%20')} skipped (exact project and licence unverified)"
        )
    for project in args.project:
        try:
            result = fetch(project, out)
        except (OSError, KeyError, ValueError, TypeError, zipfile.BadZipFile, yaml.YAMLError, cv2.error) as error:
            result = f"skipped ({type(error).__name__}, check project, key and network)"
        notes.append(f"- https://universe.roboflow.com/{project} {result}")
    report = "\n".join(notes) + "\n"
    print(report)
    with (ROOT / "SOURCES.md").open("a", encoding="utf8") as stream:
        stream.write(report)


if __name__ == "__main__":
    main()
