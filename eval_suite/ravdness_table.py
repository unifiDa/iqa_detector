#!/usr/bin/env python3
"""ravdess_table.py - one row per RAVDESS frame: metadata + prompt + resolution + quality metrics.

    python ravdess_table.py \
        --records /Scratch/Shullani/btb-Ravdness/Dataset/results.json \
        --inp /Scratch/Shullani/btb-Ravdness/results/results.csv \
        --orig /Scratch/Shullani/btb-Ravdness/results-original/results.csv \
        --out /Scratch/Shullani/btb-Ravdness/ravdess_analysis.csv

--records : the fooocus results.json (JSON lines, or a JSON array) with record_id, prompt, video_path,
            image_path, mask_path, result[].url
--inp/--orig : results.csv of `./run.sh ravdess ...` and `./run.sh ravdess-original ...` (optional: without
            them the table has metadata only)

Output columns
  record_id, actor, gender, emotion, intensity, statement, repetition, vocal_channel, modality, frame_idx,
  prompt, seed, finish_reason, video_path, orig_path, inp_path, mask_path,
  orig_w, orig_h, inp_w, inp_h, same_size,
  orig_<metric>, inp_<metric>: every numeric column of the results.csv of the originals and of the inpainted.
RAVDESS file name: Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor.mp4
"""
import argparse
import json
import os
import re
import sys

import pandas as pd
from PIL import Image

MODALITY = {"01": "full-AV", "02": "video-only", "03": "audio-only"}
VOCAL = {"01": "speech", "02": "song"}
EMOTION = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad", "05": "angry", "06": "fearful",
           "07": "disgust", "08": "surprised"}
INTENSITY = {"01": "normal", "02": "strong"}
STATEMENT = {"01": "Kids are talking by the door", "02": "Dogs are sitting by the door"}
KEY_RE = re.compile(r"(\d{2}(?:-\d{2}){6}_\d+)")


def clean(p):
    """Paths copied from a terminal can carry wrapping spaces: RAVDESS paths have none."""
    return re.sub(r"\s+", "", p) if isinstance(p, str) else p


def load_records(path):
    with open(path) as f:
        text = f.read().strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def size(path):
    try:
        with Image.open(path) as im:
            return im.size
    except (OSError, TypeError):
        return (None, None)


def meta_row(r):
    rid = clean(r["record_id"])
    mask = clean(r.get("mask_path"))
    if mask and os.path.basename(mask).endswith("_mask.png"):  # the frame is X in X_mask.png
        x = os.path.basename(mask)[:-len("_mask.png")]
        if x != rid:
            print(f"warning: record_id {rid} but mask {x}_mask.png, using {x}", file=sys.stderr)
        rid = x
    video = clean(r.get("video_path", ""))
    fields = os.path.splitext(os.path.basename(video or rid.rsplit("_", 1)[0]))[0].split("-")
    if len(fields) != 7:
        fields = rid.rsplit("_", 1)[0].split("-")
    mod, voc, emo, inten, stat, rep, actor = fields  # actor = 7th field of the RAVDESS name (01-24)
    folder = re.search(r"Actor_(\d+)", video or "")
    if folder and int(folder.group(1)) != int(actor):
        print(f"warning: {rid}: actor {actor} in the name but folder Actor_{folder.group(1)}", file=sys.stderr)
    orig = clean(r.get("image_path"))
    res = (r.get("result") or [{}])[0]
    inp = None
    if res.get("url") and mask:  # the url names the file, mask_path gives the folder it was saved in
        inp = os.path.join(os.path.dirname(mask), os.path.basename(clean(res["url"])))
    ow, oh = size(orig)
    iw, ih = size(inp)
    return {
        "record_id": rid,
        "actor": int(actor),
        "gender": "male" if int(actor) % 2 else "female",
        "emotion": EMOTION.get(emo, emo),
        "intensity": INTENSITY.get(inten, inten),
        "statement": STATEMENT.get(stat, stat),
        "repetition": int(rep),
        "vocal_channel": VOCAL.get(voc, voc),
        "modality": MODALITY.get(mod, mod),
        "frame_idx": int(rid.rsplit("_", 1)[1]),
        "prompt": r.get("prompt"),
        "seed": res.get("seed"),
        "finish_reason": res.get("finish_reason"),
        "video_path": video,
        "orig_path": orig,
        "inp_path": inp,
        "mask_path": mask,
        "orig_w": ow, "orig_h": oh, "inp_w": iw, "inp_h": ih,
        "same_size": (ow, oh) == (iw, ih) if ow and iw else None,
    }


def load_metrics(path, prefix):
    """results.csv -> one row per record_id, numeric columns prefixed. The key is found in any text column."""
    df = pd.read_csv(path)
    key = None
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            k = df[col].astype(str).str.extract(KEY_RE, expand=False)
            if k.notna().mean() > 0.9:
                key = k
                break
    if key is None:
        sys.exit(f"{path}: no column contains a RAVDESS id like 01-01-01-01-01-01-01_0")
    df["record_id"] = key
    dup = df["record_id"].duplicated(keep="first")
    if dup.any():
        print(f"warning: {path}: {dup.sum()} extra rows (more faces per frame?), keeping the first per frame",
              file=sys.stderr)
    df = df[~dup]
    num = df.select_dtypes("number").columns
    out = df[["record_id", *num]].rename(columns={c: f"{prefix}{c}" for c in num})
    return out, list(num)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True)
    ap.add_argument("--inp")
    ap.add_argument("--orig")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    table = pd.DataFrame([meta_row(r) for r in load_records(a.records)])
    cols = {}
    for path, prefix in ((a.orig, "orig_"), (a.inp, "inp_")):
        if path:
            m, cols[prefix] = load_metrics(path, prefix)
            table = table.merge(m, on="record_id", how="left")
            missing = table[f"{prefix}{cols[prefix][0]}"].isna().sum() if cols[prefix] else 0
            if missing:
                print(f"warning: {missing} frames have no row in {path}", file=sys.stderr)

    table.sort_values(["actor", "record_id"]).to_csv(a.out, index=False)
    print(f"{len(table)} frames, {table['actor'].nunique()} actors -> {a.out}")
    print(f"resolutions orig: {table.groupby(['orig_w', 'orig_h']).size().to_dict()}")
    print(f"resolutions inp:  {table.groupby(['inp_w', 'inp_h']).size().to_dict()}")


if __name__ == "__main__":
    main()
