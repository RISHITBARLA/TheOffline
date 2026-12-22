"""Offline replay of starter-kit images, captured traces and raw decoder outputs."""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from core.config_loader import load_settings
from mission.qr_evidence import Burst, TraceWriter, pixel_fingerprint
from mission.qr_trial import MAX_IMAGE_AGE_S
from mission.qr_payload_parser import QRPayloadParseError, extract_two_digit_code, load_qr_rule
from vision.qr_geometry import Stream, short_edge
from vision.qr_scanner import (QRDecodeResult, QRScanner, compute_blur_score, deskew_box_top_qr,
                               pyzbar, trace_decode, zxingcpp)


def kit_images(path, split):
    """Use annotated outer labels as a proxy for localization. Never treat scenes as bursts."""
    with ZipFile(path) as kit:
        def load(name):
            return cv2.imdecode(np.frombuffer(kit.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
        for i in range(100):
            code = f"{i:02}"
            yield dict(frame_id=code, source="cards", expected=code, valid=True), load(f"cards/{code}.png")
        for line in kit.read("manifest.jsonl").splitlines():
            item = json.loads(line)
            name = item["image"]
            subset = name.split("/")[1]
            if split != "all" and subset != split:
                continue
            corners = item["corners_with_border"]
            box = cv2.boundingRect(np.float32(corners)) if corners else None
            yield dict(frame_id=Path(name).stem, source=subset, expected=item["payload"],
                       valid=item["valid"], box=box, label=corners, version=item["version"],
                       blur_sigma=item["blur_sigma"], angle_proxy=item["angle_proxy_deg"]), load(name)


def recorded(directory):
    for path in sorted(directory.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf8"))
        if "files" not in row:
            continue
        name = row["files"].get("original")
        if name and Path(name).name != name:
            raise ValueError("Trace images must be siblings of the record")
        image = cv2.imread(str(path.parent / name), cv2.IMREAD_UNCHANGED) if name else None
        yield dict(row, source="recorded", fingerprint=pixel_fingerprint(image)), image


def roi_views(image, row):
    yield "full", image, None
    if row["source"] == "cards":
        return
    box = row.get("box")
    stream = Stream(image.shape[1::-1], (0, 0, 1, 1))
    crop = None
    for name, pad in (("original", 0), ("expanded", .25)):
        bounds = stream.map_box(stream, box, pad) if box else None
        crop = None
        if bounds:
            x, y, w, h = bounds
            crop = image[y:y+h, x:x+w]
        yield name, crop, bounds
    yield "rectified", deskew_box_top_qr(crop) if crop is not None else None, bounds
    # Independently exercise all the production ROI fallbacks on the original pixels.
    if row.get("crop"):
        x, y, w, h = row["crop"]
        if min(x, y) < 0 or min(w, h) <= 0 or x+w > image.shape[1] or y+h > image.shape[0]:
            raise ValueError("Recorded crop outside frame")
        crop = image[y:y+h, x:x+w]
        bounds = row["crop"]
    yield "mission", crop, bounds
    if row.get("manual_crop"):
        x, y, w, h = row["manual_crop"]
        if min(x, y) < 0 or min(w, h) <= 0 or x+w > image.shape[1] or y+h > image.shape[0]:
            raise ValueError("Verified crop outside frame")
        yield "manual", image[y:y+h, x:x+w], (x, y, w, h)


def evaluate(scanner, rule, record, image, budget_ms, min_sharpness):
    results, debug, images = [], {}, {}
    capture_age = record.get("age_s")
    skip = None
    if image is None:
        skip = "NO_FRAME"
    elif capture_age is not None and not 0 <= capture_age <= MAX_IMAGE_AGE_S:
        skip = "STALE_FRAME"
    elif record.get("source") == "recorded" and capture_age is None:
        skip = "STALE_FRAME"
    if skip:
        names = ["full", "original", "expanded", "rectified", "mission"]
        views = ((name, None, None) for name in names + (["manual"] if record.get("manual_crop") else []))
    else:
        views = roi_views(image, record)
    for view, crop, bounds in views:
        result = code = contains = None
        reason = skip
        if not reason and crop is None:
            reason = ("NO_BOX" if not record.get("box") else
                      "NO_QR_CORNERS" if view == "rectified" and bounds else "ROI_CLIPPED")
        truth = record.get("label") or []
        if bounds and truth:
            x, y, w, h = bounds
            contains = all(x <= u <= x+w and y <= v <= y+h for u, v in truth)
        sharp = None if crop is None else compute_blur_score(crop)
        t0 = time.perf_counter()
        with trace_decode(budget_ms) as detail:
            if not reason:
                if view == "mission":
                    result = scanner.scan_roi(crop, (0, 0, *crop.shape[1::-1]), padding_px=0)
                else:
                    result = scanner.scan_frame(crop)
                if detail.stopped():
                    result = None
                if result:
                    try:
                        code = extract_two_digit_code(result.payload, rule).two_digit_code
                        reason = "SUCCESS"
                    except QRPayloadParseError:
                        reason = "INVALID_PAYLOAD"
                elif detail.conflict:
                    reason = "NO_CONSENSUS"
                elif sharp < min_sharpness:
                    reason = "LOW_SHARPNESS"
                elif contains is False:
                    reason = "ROI_CLIPPED"
                else:
                    reason = "DECODE_FAILED" if detail.quad or detail.expired else "NO_QR_CORNERS"
        ms = (time.perf_counter() - t0)*1000
        corners = result.polygon if result else detail.quad or []
        edge = short_edge(corners)
        version = record.get("version")
        expected = record.get("expected")
        valid = record.get("valid")
        classification = ("unknown" if valid is None else "valid" if valid else
                          "invalid" if expected is not None else "blank")
        debug[view] = dict(attempts=detail.attempts, reason=reason, bounds=bounds, sharpness=sharp,
                           corners=corners, expired=detail.expired, conflict=detail.conflict)
        if view not in ("full", "mission"):
            images[view + "_roi"] = crop
        results.append(dict(source=record["source"], frame_id=record["frame_id"], view=view,
                            kind=classification, expected=expected, code=code,
                            raw=result.payload if result else None, decoder=result.decoder if result else None,
                            reason=reason, sharpness=round(sharp, 2) if sharp is not None else None,
                            below_gate=sharp is not None and sharp < min_sharpness,
                            contains_label=contains, corners_found=bool(edge), short_edge_px=round(edge, 2) if edge else None,
                            ppm=round(edge/(17+4*version), 3) if edge and version and result else None,
                            expired=detail.expired, ms=round(ms, 3), diagnosis=""))
    for r in results:
        if r["code"] is not None:
            continue
        if results[0]["code"] and r["view"] in ("original", "expanded"):
            r["diagnosis"] = "inspect_crop_mapping"
        if r["view"] == "rectified" and results[2]["code"]:
            r["diagnosis"] = "inspect_warp"
    return results, debug, images


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            # Prevent spreadsheet programs from evaluating untrusted QR text.
            writer.writerow({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                             else v for k, v in row.items()})


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["source"], r["view"], r["kind"]].append(r)
    for (source, view, kind), group in groups.items():
        scanned = [r for r in group if r["sharpness"] is not None]
        hits = [r for r in scanned if kind == "valid" and r["code"] == r["expected"]]
        yield dict(source=source, view=view, kind=kind, frames=len(group), scanned=len(scanned),
                   correct=len(hits), misses=len(group)-len(hits) if kind == "valid" else None,
                   raw_exact=sum(r["raw"] is not None and r["raw"] == r["expected"] for r in group),
                   false_accepts=sum(r["code"] is not None and (kind != "valid" or r["code"] != r["expected"])
                                     for r in group) if kind != "unknown" else None,
                   below_gate_hits=sum(r["below_gate"] for r in hits),
                   contained=sum(r["contains_label"] is True for r in group),
                   containment_samples=sum(r["contains_label"] is not None for r in group),
                   with_corners=sum(r["corners_found"] for r in scanned),
                   sharpness_p10_p50_p90=[round(float(x), 2) for x in np.percentile(
                       [r["sharpness"] for r in scanned], [10, 50, 90])] if scanned else None,
                   deadline_misses=sum(r["expired"] for r in group),
                   p95_ms=round(float(np.percentile([r["ms"] for r in scanned], 95)), 3) if scanned else None)


def replay_payloads(records, rule):
    groups = {}
    for r in records:
        key = (r["session_id"], r["burst_id"], r.get("stream"))
        if key not in groups:
            groups[key] = (Burst(rule), r["capture_s"], r.get("expected"))
        burst, start, expected = groups[key]
        if expected != r.get("expected"):
            raise ValueError("Inconsistent burst ground truth")
        raw = r.get("raw")
        if raw is not None and not isinstance(raw, str):
            raise ValueError("Payload must be text or null")
        if r.get("preview"):
            reason = "PREVIEW_ONLY"
        elif not burst.admit(r.get("sensor_timestamp_ns") or r["frame_id"], r["capture_s"], r["now_s"]):
            reason = burst.reason
        else:
            if r.get("reason") == "LOW_SHARPNESS":
                reason = "LOW_SHARPNESS"
            else:
                burst.vote(QRDecodeResult(raw, "replay", "raw", None) if raw is not None else None,
                           fingerprint=r.get("fingerprint"))
                reason = burst.reason
        confirmed = burst.outcome.confirmed_payload if burst.outcome and reason == "SUCCESS" else None
        code = extract_two_digit_code(confirmed, rule).two_digit_code if confirmed else None
        yield dict(session_id=key[0], burst_id=key[1], frame_id=r["frame_id"], expected=expected,
                   raw=raw, reason=reason, code=code, elapsed_s=round(r["now_s"] - start, 5),
                   votes=json.dumps(burst.outcome.vote_counts if burst.outcome else {}))


def burst_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["session_id"], row["burst_id"]].append(row)
    for (session, burst), group in groups.items():
        first = next((r for r in group if r["code"] is not None), None)
        expected = group[0]["expected"]
        actual = first["code"] if first else None
        yield dict(session_id=session, burst_id=burst, expected=expected, code=actual,
                   correct_pair=bool(expected and actual == expected),
                   first_correct_s=first["elapsed_s"] if first and actual == expected else None,
                   false_accept=bool(actual and actual != expected), missed=bool(expected and actual != expected))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--kit", type=Path)
    source.add_argument("--recorded", type=Path)
    source.add_argument("--payloads", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=("train", "val", "test", "all"), default="test")
    ap.add_argument("--budget-ms", type=float, default=350)
    ap.add_argument("--trace-mb", type=int, default=128)
    args = ap.parse_args()
    if not math.isfinite(args.budget_ms) or args.budget_ms <= 0 or args.trace_mb < 0:
        ap.error("Invalid budget")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    settings = load_settings("config/settings.json")
    rule = load_qr_rule(settings.project.qr_rule_config)
    if args.payloads:
        records = map(json.loads, args.payloads.read_text(encoding="utf8").splitlines())
        rows = list(replay_payloads(records, rule))
        bursts = list(burst_summary(rows))
        write_csv(out / "votes.csv", rows)
        write_csv(out / "bursts.csv", bursts)
        print(json.dumps(bursts, indent=2))
        return int(not rows or any(r["false_accept"] or r["missed"] for r in bursts))

    scanner = QRScanner(settings.vision)
    if args.kit:
        from tools.qr_training.field_dataset import validate_kit
        validate_kit(args.kit)
    source = kit_images(args.kit, args.split) if args.kit else recorded(args.recorded)
    writer = TraceWriter(out / "trace", args.trace_mb << 20) if args.trace_mb else None
    rows, failures, gallery, recorded_reads = [], [], [], []
    try:
        for record, image in source:
            results, details, crops = evaluate(scanner, rule, record, image, args.budget_ms,
                                              settings.vision.qr_min_sharpness)
            rows.extend(results)
            if (args.recorded and "burst_id" in record and record.get("capture_s") is not None
                    and record.get("age_s") is not None):
                mission = next(r for r in results if r["view"] == "mission")
                recorded_reads.append(dict(record, session_id=record.get("session_id", "trace"),
                                           raw=mission["raw"] if record.get("reason") != "LOW_SHARPNESS" else None,
                                           now_s=record["capture_s"] + record["age_s"]))
            if writer:
                writer.submit(dict(record, views=details), original=image, **crops)
            misses = [r for r in results if (r["kind"] == "valid" and r["code"] != r["expected"])
                      or (r["kind"] in ("invalid", "blank") and r["code"] is not None)]
            if misses:
                failures.extend(misses)
                label = html.escape(str(record["frame_id"]) + " " + ", ".join(
                    r["view"] + " " + r["reason"] for r in misses))
                src = f"miss-{len(gallery):04}.jpg"
                if image is not None:
                    cv2.imwrite(str(out / src), cv2.resize(image, (320, 240)))
                gallery.append(f'<figure><img loading="lazy" src="{src}" alt=""><figcaption>{label}</figcaption></figure>')
    finally:
        if writer:
            writer.close()
    if recorded_reads:
        votes = list(replay_payloads(recorded_reads, rule))
        write_csv(out / "votes.csv", votes)
        if all("expected" in r for r in recorded_reads):
            write_csv(out / "bursts.csv", list(burst_summary(votes)))
    stats = list(summary(rows))
    write_csv(out / "frames.csv", rows)
    write_csv(out / "summary.csv", stats)
    write_csv(out / "failures.csv", failures)
    (out / "gallery.html").write_text('<!doctype html><meta charset="utf-8"><title>QR failures</title>'
        '<style>figure{display:inline-block;vertical-align:top;width:320px;font:14px system-ui}</style>'
        '<h1>Missed or incorrect reads</h1>' + "".join(gallery), encoding="utf8")
    info = dict(opencv=cv2.__version__, zxing=zxingcpp is not None, zbar=pyzbar is not None,
                gallery=len(gallery), trace=writer.stats() if writer else None)
    (out / "run.json").write_text(json.dumps(info, indent=2))
    print(info)
    print((out / "summary.csv").read_text() if rows else "No samples")
    return int(not rows or bool(writer and writer.errors) or any(s["false_accepts"] or (s["source"] == "cards" and s["misses"]) for s in stats))


if __name__ == "__main__":
    raise SystemExit(main())
