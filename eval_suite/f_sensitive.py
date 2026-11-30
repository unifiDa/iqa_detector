#!/usr/bin/env python3
"""
f_sensitive.py - F. presence of faces and licence plates anywhere in the frame (privacy filter).

For every image of <out>/index.csv (or of --input) it looks for faces and licence plates in the WHOLE
image, not only in the edited region, and writes <out>/f_sensitive.csv, ONE ROW PER IMAGE:

  file, image_path, n_faces, n_plates, face_max_score, plate_max_score, boxes

`boxes` is a JSON list [{"kind": "face"|"plate", "box": [x1, y1, x2, y2], "score": s}, ...].
filter_images.py --drop-faces / --drop-plates uses this table (see run.sh: SENSITIVE=1).

  faces  : a YOLO face detector (default: Hugging Face AdamCodd/YOLOv11n-face-detection, model.pt, trained on
           WIDER FACE: its licence is non-commercial research, check it). --face-model is a local .pt or a
           repo id, as for the plates. --face-detector yunet uses YuNet instead (lighter, less sensitive to
           small / profile faces; the same detector as e_age.py).
  plates : a YOLO licence-plate detector loaded with `ultralytics`. --plate-model is either a local .pt
           file or a Hugging Face repo id (default: morsetechlab/yolov11-license-plate-detection); for a
           repo, --plate-file names the weights file, otherwise the first .pt of the repo is used
           (prefer the largest model, "x"/"l", if there are several). Network needed at the first run.
           LICENSE: Ultralytics and that model are AGPL-3.0; check that this fits your use.

Plates: only licence plates of motor vehicles are detected (the model is trained on them).
Recall matters more than precision here (a miss leaves a person or plate in the dataset, a false alarm
only discards one image): the default thresholds are low (--face-score 0.25, --plate-conf 0.25). Check a
few results in <out>/sensitive_annotated/ before trusting them on a whole dataset.

Resume: images already in the csv are skipped (--overwrite starts again).

  python f_sensitive.py --out res_flux
  python f_sensitive.py --out res_flux --plate-model weights/plates.pt --plate-conf 0.15
  python f_sensitive.py --out res_flux --no-plates              # faces only
  python f_sensitive.py --out res_x --input photos/             # stand-alone, no index.csv
"""
import argparse
import json
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import IMG_EXT, SENSITIVE_CSV, load_index, resolve_device
from e_age import detect_faces, get_yunet

DEFAULT_PLATE_MODEL = "morsetechlab/yolov11-license-plate-detection"
DEFAULT_FACE_MODEL = "AdamCodd/YOLOv11n-face-detection"      # weights file: model.pt
COLUMNS = ["file", "image_path", "n_faces", "n_plates", "face_max_score", "plate_max_score", "boxes"]
ANNOTATED_DIR = "sensitive_annotated"


def resolve_plate_weights(model: str, filename=None) -> str:
    """Local .pt path, or download from the Hugging Face repo `model`; returns the local path."""
    if Path(model).is_file():
        return model
    from huggingface_hub import hf_hub_download, list_repo_files
    if filename is None:
        pts = [f for f in list_repo_files(model) if f.endswith(".pt")]
        if not pts:
            raise SystemExit(f"No .pt file in the Hugging Face repo {model}: give --plate-file or a local --plate-model.")
        for tag in ("x", "l", "m"):                      # largest model first
            hit = [f for f in pts if f"{tag}-" in f.lower() or f"11{tag}" in f.lower() or f"v8{tag}" in f.lower()]
            if hit:
                pts = hit
                break
        filename = pts[0]
        print(f"[plates] using {model}/{filename} (override with --plate-file)")
    return hf_hub_download(model, filename)


def load_yolo_detector(weights: str, conf: float, imgsz: int, device: str):
    """Returns f(bgr) -> [(x1, y1, x2, y2, score)] for all the boxes a YOLO model finds (faces, plates...)."""
    from ultralytics import YOLO
    yolo = YOLO(weights)

    def detect(bgr):
        res = yolo.predict(bgr, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
            out.append((int(x1), int(y1), int(x2), int(y2), float(b.conf[0])))
        return out
    return detect


load_plate_detector = load_yolo_detector


def yunet_detector(path: Path, score: float):
    det = get_yunet(path, score)
    return lambda bgr: detect_faces(det, bgr, 0.0)


def analyse(bgr, face_det, plate_det, margin=0.0):
    """Boxes of faces and plates of one image: [{"kind", "box", "score"}]. The detectors are callables
    bgr -> [(x1, y1, x2, y2, score)]."""
    boxes = []
    if face_det is not None:
        for x1, y1, x2, y2, s in face_det(bgr):
            boxes.append({"kind": "face", "box": [x1, y1, x2, y2], "score": round(s, 3)})
    if plate_det is not None:
        for x1, y1, x2, y2, s in plate_det(bgr):
            boxes.append({"kind": "plate", "box": [x1, y1, x2, y2], "score": round(s, 3)})
    return boxes


def summarize(name, path, boxes):
    f = [b["score"] for b in boxes if b["kind"] == "face"]
    p = [b["score"] for b in boxes if b["kind"] == "plate"]
    return {"file": name, "image_path": str(Path(path).resolve()), "n_faces": len(f), "n_plates": len(p),
            "face_max_score": max(f) if f else float("nan"), "plate_max_score": max(p) if p else float("nan"),
            "boxes": json.dumps(boxes)}


def collect_jobs(args):
    if args.input:
        files = sorted(p for p in args.input.rglob("*") if p.suffix.lower() in IMG_EXT) if args.input.is_dir() \
            else [args.input]
        return [(p.name, p) for p in files]
    return [(r.file, Path(r.image_path)) for r in load_index(args.out).itertuples()]


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help=f"results folder; {SENSITIVE_CSV} is written here")
    ap.add_argument("--input", type=Path, default=None, help="stand-alone: an image or a folder instead of index.csv")
    ap.add_argument("--no-faces", action="store_true", help="do not look for faces")
    ap.add_argument("--no-plates", action="store_true", help="do not look for licence plates")
    ap.add_argument("--face-detector", choices=["yolo", "yunet"], default="yolo")
    ap.add_argument("--face-model", default=DEFAULT_FACE_MODEL, help="YOLO face detector: local .pt or HF repo id")
    ap.add_argument("--face-file", default="model.pt", help="weights file inside the Hugging Face repo")
    ap.add_argument("--face-imgsz", type=int, default=1280, help="YOLO input size (small faces need it large)")
    ap.add_argument("--yunet", type=Path, default=Path("models/yunet.onnx"))
    ap.add_argument("--face-score", type=float, default=0.25, help="minimum face confidence (YOLO or YuNet)")
    ap.add_argument("--plate-model", default=DEFAULT_PLATE_MODEL, help="local .pt file or Hugging Face repo id")
    ap.add_argument("--plate-file", default=None, help="weights file inside the Hugging Face repo")
    ap.add_argument("--plate-conf", type=float, default=0.25, help="minimum plate confidence")
    ap.add_argument("--plate-imgsz", type=int, default=1280, help="YOLO input size (plates can be small)")
    ap.add_argument("--device", default="cuda", help="cpu/cuda (default: cuda if available)")
    ap.add_argument("--no-draw", action="store_true", help=f"do not save annotated images ({ANNOTATED_DIR}/)")
    ap.add_argument("--limit", type=int, default=None, help="at most N new images")
    ap.add_argument("--overwrite", action="store_true", help="recompute everything (default: resume)")
    ap.add_argument("--save-every", type=int, default=50)
    return ap


def main(argv=None, face_det=None, plate_det=None):
    """face_det / plate_det: ready-made detectors (used by the tests); normally they are built from the arguments."""
    args = build_parser().parse_args(argv)
    if args.no_faces and args.no_plates:
        raise SystemExit("--no-faces and --no-plates together leave nothing to do.")
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / SENSITIVE_CSV
    rows, done = [], set()
    if csv_path.exists() and not args.overwrite:
        prev = pd.read_csv(csv_path)
        rows, done = prev.to_dict("records"), set(prev["file"])
        print(f"[resume] {len(done)} images already present in {csv_path}")

    jobs = [j for j in collect_jobs(args) if j[0] not in done]
    if args.limit is not None:
        jobs = jobs[:args.limit]
    print(f"{len(jobs)} new images to analyse")
    if not jobs:
        return

    device = resolve_device(args.device) if not (args.no_plates and args.face_detector == "yunet") else "cpu"
    if face_det is None and not args.no_faces:
        face_det = (yunet_detector(args.yunet, args.face_score) if args.face_detector == "yunet" else
                    load_yolo_detector(resolve_plate_weights(args.face_model, args.face_file),
                                       args.face_score, args.face_imgsz, device))
    if plate_det is None and not args.no_plates:
        plate_det = load_yolo_detector(resolve_plate_weights(args.plate_model, args.plate_file),
                                       args.plate_conf, args.plate_imgsz, device)
    draw = not args.no_draw
    if draw:
        (args.out / ANNOTATED_DIR).mkdir(exist_ok=True)

    def save():
        pd.DataFrame(rows, columns=COLUMNS).to_csv(csv_path, index=False)

    errors = 0
    try:
        for i, (name, path) in enumerate(jobs, 1):
            try:
                bgr = cv2.imread(str(path))
                if bgr is None:
                    print(f"[skip] {name}: unreadable image ({path})")
                    continue
                boxes = analyse(bgr, face_det, plate_det)
                rows.append(summarize(name, path, boxes))
                if draw and boxes:
                    for b in boxes:
                        x1, y1, x2, y2 = b["box"]
                        col = (0, 255, 0) if b["kind"] == "face" else (0, 0, 255)
                        cv2.rectangle(bgr, (x1, y1), (x2, y2), col, 2)
                        cv2.putText(bgr, f"{b['kind']} {b['score']:.2f}", (x1, max(15, y1 - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
                    cv2.imwrite(str(args.out / ANNOTATED_DIR / name), bgr)
            except Exception as e:  # noqa: BLE001
                errors += 1
                print(f"[error] {name}: {type(e).__name__}: {e}")
                if errors == 1:
                    traceback.print_exc()
            if i % 50 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {name}")
            if args.save_every and i % args.save_every == 0:
                save()
    finally:
        save()

    df = pd.DataFrame(rows, columns=COLUMNS)
    if errors:
        print(f"[info] {errors} images skipped because of errors")
    print(f"\nSaved {csv_path}: {len(df)} images | with faces {int((df.n_faces > 0).sum())} | "
          f"with plates {int((df.n_plates > 0).sum())}")


if __name__ == "__main__":
    main()
