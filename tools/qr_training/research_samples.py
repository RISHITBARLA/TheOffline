"""Download named QR research samples only. Isolate evaluation data from training."""
from pathlib import Path
import csv
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent/"data/qr/research"


def fetch(url, dest):
    if dest.exists():
        return
    r = requests.get(url,timeout=90)
    r.raise_for_status()
    if "html" in r.headers.get("content-type",""):
        raise ValueError("Download returned HTML")
    dest.write_bytes(r.content)


def folder(key):
    page = requests.get("https://drive.google.com/drive/folders/"+key,timeout=20)
    page.raise_for_status()
    return {node.get_text().split(" Shared")[0].strip(): node["data-id"]
            for node in BeautifulSoup(page.text,"html.parser").select("[data-id]") if node.get_text()}


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    fetch("https://boofcv.org/notwiki/regression/fiducial/qrcodes_v3.zip",ROOT/"boof.zip")
    fetch("https://zenodo.org/records/14886397/files/gts_ai_dataset_download_qr_code_detection_yolo.pdf?download=1",
          ROOT/"zenodo")
    uc = "https://drive.google.com/uc?export=download&id="
    fetch(uc+"1cP-p_t0_mNiWv5K6oItZ12JCP-s7AQiV", ROOT/"deb-license.txt")
    fetch(uc+"1bQetgRDRS_0tSTj0sB0u_zzo-cDPsMAh", ROOT/"deb.csv")
    with (ROOT/"deb.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    key = "1ubH1dsfwdPfNMe9fEfHpw6XrpoNp7Kp0"
    cache, counts = {}, {}
    for row in rows:
        if row["included_in_eval"].lower() != "true" or row["session"] != rows[0]["session"]:
            continue
        kind = row["category"]
        if counts.get(kind,0) >= 2:
            continue
        parent = key
        for part in Path(row["relative_path"]).parts[1:]:
            if parent not in cache:
                cache[parent] = folder(parent)
            parent = next((v for k,v in cache[parent].items() if k.startswith(part)),None)
            if not parent:
                break
        if parent:
            path = ROOT/Path(row["relative_path"]).name
            fetch(uc+parent,path)
            counts[kind] = counts.get(kind,0)+1
    print(len(rows),counts)


if __name__ == "__main__":
    main()
