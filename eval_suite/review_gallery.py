#!/usr/bin/env python3
"""
review_gallery.py - web page with a wall of thumbnails to review by eye what the filter kept and discarded.

It reads <dest>/kept.csv and <dest>/discarded.csv (written by filter_images.py), builds small thumbnails
and serves a page on http://127.0.0.1:<port>. In the page:

  * tabs Kept / Discarded / All, a filter on the discard reason, a slider for the thumbnail size;
  * a click selects an image (Shift+click selects the range, "whole frame" selects every image of the frame);
    double click opens it large, arrows move, Space toggles, Esc closes;
  * in the Kept tab a selection means "discard this one", in the Discarded tab it means "bring it back";
    the tabs follow the current decision: an image you discard moves to Discarded (and one you bring back to
    Kept) when the tab is redrawn. Red border = discarded by you, green = brought back, orange = discarded
    by the automatic step.

Pages: a big dataset is shown --per-page thumbnails at a time (default 200; the page has a selector, 0 = all).
The buttons |< < > >| (top and bottom of the grid), the page box, or the arrows Left / Right (with the large
view closed) move between pages; in the large view the arrows go on to the next / previous page. The content
of a tab is fixed when you open it (or change the reason filter): discarding an image does not shift the
next pages, so you do not skip any image. Click the tab again to redraw it with the current decisions.
With --lazy-thumbs the thumbnails are built when a page asks for them, not all at start.

Every change is saved at once (no button to press) to <dest>/manual_review.csv, with one row per image:

  file, auto_status (kept|discarded), auto_reason, human_decision (keep|discard), changed (0|1), final_status

and the images you moved from kept to discarded are also written to <dest>/review_rejects.txt (one name per
line), ready for  reject_images.py --out <out> --list <dest>/review_rejects.txt  that updates kept/discarded and
makes the filter remember them. The page reloads a previous manual_review.csv, so you can stop and resume.

  python review_gallery.py --out res_d1
  python review_gallery.py --out res_d1 --port 8765 --host 0.0.0.0      # on a server: ssh -L 8765:localhost:8765 ...
  python review_gallery.py --dest res_d1/filtered --thumb 200
  python review_gallery.py --out res_d1 --per-page 100 --lazy-thumbs

Input from stage F: with --sensitive the gallery reads f_sensitive.csv (written by f_sensitive.py) instead of
kept.csv / discarded.csv. The detected faces (green) and plates (red) are drawn on the thumbnails, "Discarded"
holds the images with what --drop lists (default faces plates) and "Kept" the clean ones, so you can check
the detector before the filter step, and tune --min-face-score / --min-plate-score by looking at the result.
The review is then saved in <out>/sensitive_review/ (or --dest).

  python review_gallery.py --out res_flux --sensitive
  python review_gallery.py --out res_flux --sensitive --min-face-score 0.4 --drop faces

Human review of the inpainted images: with --inpainted RECORDS the gallery reads the fooocus results.json
(one JSON per line, or a JSON array: record_id, prompt, image_path, mask_path, result[].url) instead of the
filter tables. Every inpainted image starts in "Kept" (in "Discarded" only if fooocus did not report SUCCESS
or the file is missing); click the ones to throw away. Each thumbnail shows the original frame on top and the
inpainted one below (--no-orig: the inpainted only); the large view shows them side by side with the prompt.
"whole video" selects every frame of the same video. The inpainted file is <folder of mask_path>/<name of
the url> (X_inpainted-0.png) or, if that is not there, the same name without -0 (X_inpainted.png); the frame
id is X of X_mask.png. The review is saved in <out>/inpaint_review/ (or --dest, default
the folder of RECORDS/inpaint_review/): manual_review.csv also has record_id and prompt, review_rejects.txt
lists the inpainted images you discarded.
Gender change: the label shows the actor and the gender expected from RAVDESS (odd actor = M, even = F); with
"click = flag gender change" (or G in the large view) an image gets the flag gender_changed, independent of
keep/discard. The tab "Gender changed" lists them; manual_review.csv has expected_gender and gender_changed
(0|1), and gender_changed.txt lists the flagged files.
With --gender-colors the border of every thumbnail shows the gender of the actor according to the dataset
(blue = male, purple = female); a discarded image keeps the red border (restored: green, auto-discarded:
orange), the gender change flag is a yellow inner outline.

  python review_gallery.py --inpainted /data/results.jsonl --out /data/results --gender-colors

  python review_gallery.py --inpainted /data/results.jsonl --out /data/results
  python review_gallery.py --inpainted /data/results.jsonl --dest /data/review --no-orig

  shullani@lamarr:~/Documents/Research/IAPP/DETECTOR/iqa_detector/eval_suite$ pixi run python review_gallery.py 
  --inpainted /Scratch/Shullani/btb-Ravdness/Dataset/RAVDNESS-V5/results.jsonl --out /Scratch/Shullani/prova-results/ 
  --gender-colors --per-page 50 --lazy-thumbs

Only for local use: no authentication, do not expose it on an untrusted network.
"""
import argparse
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2
import numpy as np
import pandas as pd

from common import FILTER_DIR, SENSITIVE_CSV

REVIEW_CSV = "manual_review.csv"
REVIEW_REJECTS = "review_rejects.txt"
THUMB_DIR = "review_thumbs"
INPAINT_REVIEW_DIR = "inpaint_review"
GENDER_LIST = "gender_changed.txt"
FRAME_RE = re.compile(r"(frame_\d+)")
# shown in place of a thumbnail whose image cannot be read (missing, empty or damaged file)
BROKEN_SVG = (b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 160"><rect width="160" height="160" '
              b'fill="#3a1d1f"/><text x="80" y="76" fill="#ff8b8b" font-family="sans-serif" font-size="15" '
              b'text-anchor="middle">cannot read</text><text x="80" y="96" fill="#ff8b8b" font-family="sans-serif" '
              b'font-size="15" text-anchor="middle">the image</text></svg>')

try:                                                     # OpenCV's own warning would repeat for every request
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except AttributeError:
    pass


def _imread(p):
    """cv2.imread, None for a missing or empty file (without OpenCV's warning)."""
    try:
        if not p or os.path.getsize(p) == 0:
            return None
    except OSError:
        return None
    return cv2.imread(str(p))


def load_items(dest: Path):
    """[{f, path, s, r, fr}] for every image of kept.csv and discarded.csv."""
    items = []
    for name, status in (("kept.csv", "kept"), ("discarded.csv", "discarded")):
        p = dest / name
        if not p.exists():
            raise SystemExit(f"{p} not found: run filter_images.py first")
        df = pd.read_csv(p)
        for r in df.itertuples():
            m = FRAME_RE.match(Path(r.file).name)
            items.append({"f": Path(r.file).name, "path": str(r.image_path), "s": status,
                          "r": "" if status == "kept" else (str(r.reason) if pd.notna(r.reason) else ""),
                          "fr": m.group(1) if m else Path(r.file).stem})
    return items


def load_items_sensitive(csv: Path, drop, min_face: float, min_plate: float):
    """Items from f_sensitive.csv: 'discarded' = an image with a face / plate (as listed in `drop`) above the score."""
    if not csv.exists():
        raise SystemExit(f"{csv} not found: run f_sensitive.py first")
    items = []
    for r in pd.read_csv(csv).itertuples():
        boxes = [b for b in json.loads(r.boxes if isinstance(r.boxes, str) else "[]")
                 if b["score"] >= (min_face if b["kind"] == "face" else min_plate)]
        nf = sum(b["kind"] == "face" for b in boxes)
        npl = sum(b["kind"] == "plate" for b in boxes)
        why = []
        if nf and "faces" in drop:
            why.append(f"face x{nf}")
        if npl and "plates" in drop:
            why.append(f"plate x{npl}")
        m = FRAME_RE.match(Path(r.file).name)
        items.append({"f": Path(r.file).name, "path": str(r.image_path), "s": "discarded" if why else "kept",
                      "r": " + ".join(why), "fr": m.group(1) if m else Path(r.file).stem, "boxes": boxes})
    return items


def _clean(p):
    """Paths copied from a terminal can carry wrapping spaces: the dataset paths have none."""
    return re.sub(r"\s+", "", p) if isinstance(p, str) else ""


def _inpainted_file(folder: Path, url_name: str, rid: str, used: set) -> Path:
    """The inpainted file on disk. Fooocus names it <id>_inpainted-0.png in the url, but the saved copy can be
    <id>_inpainted.png (without -N): try the url name, then without -N, then <id>_inpainted.png. A file already
    taken by another result of the same record is skipped; with no match the url name is kept (file missing)."""
    ext = Path(url_name).suffix or ".png"
    for cand in (url_name, re.sub(r"-\d+(\.\w+)$", r"\1", url_name), f"{rid}_inpainted{ext}"):
        p = folder / cand
        if p not in used and p.is_file():
            return p
    return folder / url_name


def load_items_inpainted(records: Path, with_orig: bool = True):
    """Items from the fooocus results.json: one per inpainted image (result[]), 'kept' unless fooocus failed."""
    if not records.exists():
        raise SystemExit(f"{records} not found")
    text = records.read_text(encoding="utf-8").strip()
    recs = json.loads(text) if text.startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]
    items, used = [], set()
    for r in recs:
        mask = _clean(r.get("mask_path"))
        rid = Path(mask).name[:-len("_mask.png")] if mask.endswith("_mask.png") else _clean(r.get("record_id"))
        for res in r.get("result") or []:
            url = _clean(res.get("url"))
            if not url:
                continue
            path = _inpainted_file(Path(mask).parent, Path(urlparse(url).path).name, rid, used)
            used.add(path)
            name = path.name
            fail = res.get("finish_reason") not in (None, "SUCCESS")
            why = f"fooocus: {res.get('finish_reason')}" if fail else _missing(path)
            it = {"f": name, "path": str(path), "s": "discarded" if why else "kept", "r": why,
                  "fr": rid.rsplit("_", 1)[0],                 # the video: "whole video" selects all its frames
                  "rid": rid, "p": r.get("prompt") or ""}
            actor = rid.split("_")[0].split("-")[-1]
            if actor.isdigit():                              # RAVDESS: 7th field = actor, odd male, even female
                it["gd"] = "M" if int(actor) % 2 else "F"
                it["eg"] = f"A{actor} {it['gd']}"
            if with_orig and r.get("image_path"):
                it["orig"], it["o"] = _clean(r["image_path"]), 1
            items.append(it)
    if not items:
        raise SystemExit(f"{records}: no inpainted image found (result[].url)")
    return items


def _missing(path: Path) -> str:
    """'' if the file is there and not empty, else the reason."""
    try:
        return "" if path.stat().st_size > 0 else "file empty"
    except OSError:
        return "file missing"


def _fit(img, size):
    h, w = img.shape[:2]
    k = size / max(h, w)
    return cv2.resize(img, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA), k


def _tag(img, text):
    cv2.putText(img, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)


def _write_jpg(out: Path, img):
    """Write through a temporary file, so a page never reads a thumbnail half written (--lazy-thumbs)."""
    tmp = out.with_name(f"{out.stem}.{threading.get_ident()}.tmp.jpg")
    cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    os.replace(tmp, out)


def make_thumb(item, thumb_dir: Path, size: int):
    out = thumb_dir / (Path(item["f"]).stem + ".jpg")
    if out.exists():
        return True
    img = _imread(item["path"])
    if img is None:
        return False
    if item.get("orig"):                                 # inpainted review: original on top, inpainted below
        orig = _imread(item["orig"])
        if orig is not None:
            orig = cv2.resize(orig, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
            top, _ = _fit(orig, size)
            bottom, _ = _fit(img, size)
            _tag(top, "original")
            _tag(bottom, "inpainted")
            sep = np.full((2, top.shape[1], 3), 255, dtype=top.dtype)
            img, _ = _fit(cv2.vconcat([top, sep, bottom]), size)
            _write_jpg(out, img)
            return True
    img, k = _fit(img, size)
    for b in item.get("boxes", []):                      # detections of stage F: face green, plate red
        x1, y1, x2, y2 = (int(v * k) for v in b["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0) if b["kind"] == "face" else (0, 0, 255), 2)
    _write_jpg(out, img)
    return True


class Store:
    """Decisions (file -> 'keep'|'discard') and their persistence."""

    def __init__(self, dest: Path, items):
        self.dest, self.items, self.lock = dest, items, threading.Lock()
        self.auto = {i["f"]: i for i in items}
        self.decisions = {i["f"]: ("keep" if i["s"] == "kept" else "discard") for i in items}
        self.inpainted = any("rid" in i for i in items)      # --inpainted: also the gender_changed flag
        self.flags = {i["f"]: 0 for i in items}
        prev = dest / REVIEW_CSV
        if prev.exists():
            d = pd.read_csv(prev)
            for r in d.itertuples():
                if r.file in self.decisions and r.human_decision in ("keep", "discard"):
                    self.decisions[r.file] = r.human_decision
                if r.file in self.flags and "gender_changed" in d.columns and r.gender_changed == 1:
                    self.flags[r.file] = 1
            print(f"[resume] {int((d.changed == 1).sum())} changes loaded from {prev}")

    def changed(self):
        return [f for f, d in self.decisions.items()
                if d != ("keep" if self.auto[f]["s"] == "kept" else "discard")]

    def set_many(self, changes: dict):
        """{"d": {file: keep|discard}, "g": {file: 0|1}} (a plain {file: decision} is accepted too)."""
        if "d" not in changes and "g" not in changes:
            changes = {"d": changes}
        with self.lock:
            for f, d in changes.get("d", {}).items():
                if f in self.decisions and d in ("keep", "discard"):
                    self.decisions[f] = d
            for f, g in changes.get("g", {}).items():
                if f in self.flags:
                    self.flags[f] = int(bool(g))
            self.save()

    def save(self):
        rows = []
        for i in self.items:
            human = self.decisions[i["f"]]
            changed = int(human != ("keep" if i["s"] == "kept" else "discard"))
            extra = {"record_id": i["rid"], "prompt": i.get("p", ""),
                     "expected_gender": i.get("eg", "")[-1:]} if "rid" in i else {}
            flag = {"gender_changed": self.flags[i["f"]]} if self.inpainted else {}
            rows.append({"file": i["f"], **extra, "auto_status": i["s"], "auto_reason": i["r"],
                         "human_decision": human, "changed": changed,
                         "final_status": "kept" if human == "keep" else "discarded", **flag,
                         "reviewed_at": datetime.now().isoformat(timespec="seconds")
                         if changed or self.flags[i["f"]] else ""})
        pd.DataFrame(rows).to_csv(self.dest / REVIEW_CSV, index=False)
        rej = [r["file"] for r in rows if r["auto_status"] == "kept" and r["human_decision"] == "discard"]
        (self.dest / REVIEW_REJECTS).write_text("".join(f"{f}\n" for f in rej), encoding="utf-8")
        if self.inpainted:
            gen = [r["file"] for r in rows if r["gender_changed"]]
            (self.dest / GENDER_LIST).write_text("".join(f"{f}\n" for f in gen), encoding="utf-8")


PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Review</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#15171a;--fg:#e6e6e6;--mut:#8a9099;--card:#22262b;--bad:#e5484d;--good:#30a46c;--acc:#4c8dff}
@media (prefers-color-scheme:light){:root{--bg:#f4f5f7;--fg:#1d2024;--mut:#667;--card:#fff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--card);padding:8px 12px;display:flex;flex-wrap:wrap;gap:10px;align-items:center;border-bottom:1px solid #0003}
button,select,input[type=number]{background:var(--bg);color:var(--fg);border:1px solid #8884;border-radius:6px;padding:5px 10px;font:inherit;cursor:pointer}
button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
button:disabled{opacity:.4;cursor:default}
.pager{display:inline-flex;gap:4px;align-items:center}.pager input{width:5.5em;padding:5px 6px;cursor:text}
#pbot{display:flex;justify-content:center;padding:6px 10px 18px}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(var(--s,160px),1fr));gap:6px;padding:10px}
.c{position:relative;background:var(--card);border:3px solid transparent;border-radius:6px;overflow:hidden;cursor:pointer;aspect-ratio:1;user-select:none}
.c img{width:100%;height:100%;object-fit:contain;display:block}
.c.auto-d{border-color:#e08a00;background:#e08a0033}.c.auto-d .t{background:#c26a00e6}
.c.flip.k{border-color:var(--bad)}.c.flip.d{border-color:var(--good)}
.c .t{position:absolute;left:0;right:0;bottom:0;font-size:11px;padding:2px 5px;background:#000a;color:#fff;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.c .m{position:absolute;top:4px;right:4px;font-size:11px;padding:1px 6px;border-radius:9px;color:#fff;display:none}
.c.flip.k .m{display:block;background:var(--bad)}.c.flip.d .m{display:block;background:var(--good)}
#lb{position:fixed;inset:0;background:#000d;display:none;align-items:center;justify-content:center;flex-direction:column;z-index:9}
#lbw{display:flex;gap:8px;align-items:center}
#lb img{max-width:95vw;max-height:85vh}#lb.pair img{max-width:47vw}#lb p{color:#fff;margin:8px;max-width:95vw;text-align:center}
.mut{color:var(--mut)}
.c .g{position:absolute;top:4px;left:4px;font-size:11px;padding:1px 6px;border-radius:9px;color:#000;background:#ffd60a;display:none}
.c.gf .g{display:block}.c.gf{outline:3px solid #ffd60a;outline-offset:-7px}
#gmode{display:none}
body.gc .c{border-width:4px}body.gc .c.male{border-color:#3b82f6}body.gc .c.female{border-color:#8e4ec6}
body.gc .c.auto-d{border-color:#e08a00}body.gc .c.flip.k{border-color:var(--bad)}body.gc .c.flip.d{border-color:var(--good)}
#legend{display:none}#legend b{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-1px;margin:0 3px 0 6px}
</style>
<header>
 <span id="tabs"></span>
 <select id="reason"></select>
 <label>size <input id="size" type="range" min="90" max="420" value="160"></label>
 <label><input id="frame" type="checkbox"> <span id="grp">whole frame</span></label>
 <label id="gmode">click = <select id="mode"><option value="d">discard / restore</option>
  <option value="g">flag gender change</option></select></label>
  <span id="legend" class="mut">dataset gender:<b style="background:#3b82f6"></b>M<b style="background:#8e4ec6"></b>F</span>
 <span class="pager"><button data-g="first" title="first page">|&lt;</button><button data-g="prev" title="previous page (Left)">&lt;</button>
  page <input class="pnum" type="number" min="1" value="1"> <span class="ptot"></span>
  <button data-g="next" title="next page (Right)">&gt;</button><button data-g="last" title="last page">&gt;|</button></span>
 <label>per page <select id="per"></select></label>
 <span id="stat" class="mut"></span><span id="saved" class="mut"></span>
</header>
<div id="grid"></div>
<div id="pbot"><span class="pager"><button data-g="first">|&lt;</button><button data-g="prev">&lt;</button>
  page <input class="pnum" type="number" min="1" value="1"> <span class="ptot"></span>
  <button data-g="next">&gt;</button><button data-g="last">&gt;|</button></span></div>
<div id="lb"><div id="lbw"><img id="lbo"><img id="lbi"></div><p id="lbt"></p></div>
<script>
// list = the images of the open tab (fixed when the tab is opened), view = the page of list on screen
let ITEMS=[],DEC={},FLAG=null,tab="kept",last=null,list=[],view=[],open=-1,page=0,per=200;
const $=s=>document.querySelector(s),$$=s=>document.querySelectorAll(s);
const esc=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
const flipped=i=>DEC[i.f]!==(i.s==="kept"?"keep":"discard");
const cls=i=>"c "+(i.s==="discarded"?"auto-d ":"")+(flipped(i)?"flip "+(i.s==="kept"?"k":"d"):"")+(FLAG&&FLAG[i.f]?" gf":"")+(i.gd==="M"?" male":i.gd==="F"?" female":"");
const pages=()=>per?Math.max(1,Math.ceil(list.length/per)):1;
async function init(){
 const r=await (await fetch("/data")).json();ITEMS=r.items;DEC=r.decisions;FLAG=r.flags;
 if(r.group)$("#grp").textContent="whole "+r.group;
 const tabs=[["kept","Kept"],["discarded","Discarded"],["all","All"]];
 if(FLAG){$("#gmode").style.display="inline";tabs.push(["gender","Gender changed"])}
 if(r.gender_colors){document.body.classList.add("gc");$("#legend").style.display="inline"}
 $("#tabs").innerHTML=tabs.map(([k,l])=>`<button data-t="${k}">${l}</button>`).join(" ");
 $("#tabs").onclick=e=>{if(e.target.dataset.t){tab=e.target.dataset.t;render()}};
 $("#reason").onchange=render;
 $("#size").oninput=e=>document.documentElement.style.setProperty("--s",e.target.value+"px");
 per=Math.max(0,+r.per_page||0);
 const opts=[...new Set([50,100,200,500,1000,r.per_page,per])].filter(v=>v>0).sort((a,b)=>a-b).concat([0]);
 $("#per").innerHTML=opts.map(v=>`<option value="${v}">${v||"all"}</option>`).join("");
 $("#per").value=per;
 $("#per").onchange=e=>{const first=page*per;per=+e.target.value;
  page=per?Math.floor(first/per):0;draw()};          // keep the first image on screen in the new page
 $$(".pager").forEach(p=>p.addEventListener("click",e=>{const g=e.target.dataset.g;if(g)go(g)}));
 $$(".pnum").forEach(x=>x.onchange=e=>{page=(+e.target.value||1)-1;draw()});
 render();
}
function render(){   // (re)reads the tab: Kept / Discarded follow the CURRENT decision, in every mode
 $$("#tabs button").forEach(b=>b.classList.toggle("on",b.dataset.t===tab));
 const reasons=[...new Set(ITEMS.filter(i=>i.s==="discarded").map(i=>i.r))].sort();
 const cur=$("#reason").value;
 $("#reason").innerHTML=`<option value="">all reasons</option>`+reasons.map(r=>`<option>${esc(r)}</option>`).join("");
 $("#reason").value=reasons.includes(cur)?cur:"";
 const rs=$("#reason").value;
 const st=i=>DEC[i.f]==="keep"?"kept":"discarded";
 list=ITEMS.filter(i=>(tab==="all"||(tab==="gender"?FLAG[i.f]:st(i)===tab))&&(!rs||i.r===rs));
 page=0;draw();
}
function draw(){     // shows page `page` of list
 page=Math.min(Math.max(page,0),pages()-1);
 view=per?list.slice(page*per,(page+1)*per):list;last=null;
 $("#grid").innerHTML=view.map((i,n)=>`<div class="${cls(i)}" data-n="${n}">
  <img loading="lazy" src="/thumb/${encodeURIComponent(i.f)}"><span class="m">${i.s==="kept"?"discard":"restore"}</span>
  <span class="g">gender changed</span>
  <span class="t" title="${esc(i.f+(i.p?" · "+i.p:""))}">${i.eg?"<b>"+esc(i.eg)+"</b> · ":""}${esc(i.rid||i.f)}${i.r?" · "+esc(i.r):""}</span></div>`).join("");
 const np=pages();
 $$(".pnum").forEach(x=>{x.value=page+1;x.max=np});$$(".ptot").forEach(x=>x.textContent="/ "+np);
 $$('.pager [data-g="first"],.pager [data-g="prev"]').forEach(b=>b.disabled=page===0);
 $$('.pager [data-g="next"],.pager [data-g="last"]').forEach(b=>b.disabled=page>=np-1);
 $("#pbot").style.display=np>1?"flex":"none";
 window.scrollTo(0,0);
 stat();
}
function go(g){page=g==="first"?0:g==="prev"?page-1:g==="next"?page+1:pages()-1;draw()}
function stat(){
 const rej=ITEMS.filter(i=>i.s==="kept"&&flipped(i)).length,res=ITEMS.filter(i=>i.s==="discarded"&&flipped(i)).length;
 const g=FLAG?ITEMS.filter(i=>FLAG[i.f]).length:0,a=list.length?page*per+1:0;
 const shown=per&&list.length>per?`${a}–${a+view.length-1} of ${list.length}`:`${list.length}`;
 $("#stat").textContent=`${shown} shown · to discard: ${rej} · to restore: ${res}`+(FLAG?` · gender changed: ${g}`:"");
}
let timer=null;const pending={d:{},g:{}};
function push(ch,kind="d"){Object.assign(pending[kind],ch);clearTimeout(timer);timer=setTimeout(async()=>{
 const b=JSON.stringify(pending);pending.d={};pending.g={};
 const r=await fetch("/save",{method:"POST",body:b});$("#saved").textContent=r.ok?" · saved":" · SAVE FAILED";},250)}
function toggle(ns,kind){
 kind=kind||(FLAG&&$("#mode").value==="g"?"g":"d");
 const first=view[ns[0]];const ch={};
 let targets=ns.map(n=>view[n]);
 // "whole frame / video": every image of the group in the tab, on this page and on the others
 if($("#frame").checked){const frs=new Set(targets.map(t=>t.fr));targets=list.filter(i=>frs.has(i.fr))}
 if(kind==="g"){const to=FLAG[first.f]?0:1;targets.forEach(t=>{FLAG[t.f]=to;ch[t.f]=to})}
 else{const to=DEC[first.f]==="keep"?"discard":"keep";targets.forEach(t=>{DEC[t.f]=to;ch[t.f]=to})}
 push(ch,kind);
 targets.forEach(t=>{const el=$(`.c[data-n="${view.indexOf(t)}"]`);if(el)el.className=cls(t)});
 stat();
}
$("#grid").addEventListener("click",e=>{const c=e.target.closest(".c");if(!c)return;const n=+c.dataset.n;
 if(e.shiftKey&&last!==null){const [a,b]=[Math.min(last,n),Math.max(last,n)];toggle(Array.from({length:b-a+1},(_,k)=>a+k))}
 else toggle([n]);last=n});
$("#grid").addEventListener("dblclick",e=>{const c=e.target.closest(".c");if(c)show(+c.dataset.n)});
function show(n){
 if(n>=view.length&&page<pages()-1){page++;draw();n=0}               // the large view goes on to the next page
 else if(n<0&&page>0){page--;draw();n=view.length-1}
 if(n<0||n>=view.length)return;open=n;const i=view[n];$("#lb").style.display="flex";
 $("#lb").classList.toggle("pair",!!i.o);$("#lbo").style.display=i.o?"":"none";
 if(i.o)$("#lbo").src="/orig/"+encodeURIComponent(i.f);
 $("#lbi").src="/img/"+encodeURIComponent(i.f);
 $("#lbt").textContent=`[${page*per+n+1}/${list.length}] `+(i.o?"left: original · right: inpainted · ":"")+(i.eg?`actor ${i.eg} · `:"")+(i.p?`"${i.p}" · `:"")+
  `${i.f} · ${i.s}${i.r?" · "+i.r:""} · now: ${DEC[i.f]}`+(FLAG?(FLAG[i.f]?" · GENDER CHANGED":"")+"  (Space: discard/restore, G: gender change)":"  (Space toggles)")}
function close_(){open=-1;$("#lb").style.display="none"}
document.addEventListener("keydown",e=>{
 if(open<0){                                       // large view closed: Left / Right change page
  if(e.target.matches("input,select,textarea"))return;
  if(e.key==="ArrowRight"&&page<pages()-1)go("next");else if(e.key==="ArrowLeft"&&page>0)go("prev");
  return}
 if(e.key==="Escape")close_();
 else if(e.key==="ArrowRight")show(open+1);else if(e.key==="ArrowLeft")show(open-1);
 else if(e.key===" "){e.preventDefault();toggle([open],"d");show(open)}
 else if((e.key==="g"||e.key==="G")&&FLAG){toggle([open],"g");show(open)}});
$("#lb").onclick=e=>{if(e.target.id==="lb"||e.target.id==="lbw")close_()};
init();
</script></html>"""


def make_handler(store: Store, thumb_dir: Path, group: str = "", gender_colors: bool = False,
                 thumb_size: int = 260, per_page: int = 200):
    by_name = store.auto
    bad, bad_lock = set(), threading.Lock()              # images that cannot be read: tried once, reported once

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_file(self, p):
            if p and p.exists():
                ctype = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
                return self.send(200, p.read_bytes(), ctype)
            return self.send(404, b"", "text/plain")

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path == "/":
                return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            if path == "/data":
                items = [{k: i[k] for k in ("f", "s", "r", "fr", "rid", "p", "o", "eg", "gd") if k in i} for i in store.items]
                return self.send(200, json.dumps({"items": items, "decisions": store.decisions,
                                                  "flags": store.flags if store.inpainted else None,
                                                  "group": group, "gender_colors": gender_colors,
                                                  "per_page": per_page}).encode(),
                                 "application/json")
            if path.startswith("/thumb/"):
                name = Path(path[7:]).name
                p = thumb_dir / (Path(name).stem + ".jpg")
                if not p.exists() and name in by_name and name not in bad:   # --lazy-thumbs: built on request
                    if not make_thumb(by_name[name], thumb_dir, thumb_size):
                        with bad_lock:
                            bad.add(name)
                        print(f"[warn] cannot read {by_name[name]['path']} ({len(bad)} so far)")
                if p.exists():
                    return self.send(200, p.read_bytes(), "image/jpeg")
                if name in by_name:
                    return self.send(200, BROKEN_SVG, "image/svg+xml")
                return self.send(404, b"", "text/plain")
            if path.startswith("/img/"):                     # only files of the tables, never arbitrary paths
                it = by_name.get(Path(path[5:]).name)
                return self.send_file(Path(it["path"]) if it else None)
            if path.startswith("/orig/"):
                it = by_name.get(Path(path[6:]).name)
                return self.send_file(Path(it["orig"]) if it and it.get("orig") else None)
            self.send(404, b"", "text/plain")

        def do_POST(self):
            if urlparse(self.path).path != "/save":
                return self.send(404, b"", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                store.set_many(json.loads(self.rfile.read(n) or b"{}"))
                self.send(200, b"ok", "text/plain")
            except Exception as e:  # noqa: BLE001
                print(f"[error] save: {e}")
                self.send(500, str(e).encode(), "text/plain")
    return H


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None, help=f"results folder (tables in <out>/{FILTER_DIR}/)")
    ap.add_argument("--dest", type=Path, default=None, help="folder with kept.csv / discarded.csv")
    ap.add_argument("--sensitive", nargs="?", const="auto", default=None, metavar="CSV",
                    help=f"read the result of stage F ({SENSITIVE_CSV}; no value = <out>/{SENSITIVE_CSV}) instead of kept/discarded")
    ap.add_argument("--drop", nargs="+", choices=["faces", "plates"], default=["faces", "plates"],
                    help="with --sensitive: what puts an image in 'Discarded'")
    ap.add_argument("--min-face-score", type=float, default=0.0, help="with --sensitive: ignore weaker faces")
    ap.add_argument("--min-plate-score", type=float, default=0.0, help="with --sensitive: ignore weaker plates")
    ap.add_argument("--inpainted", type=Path, default=None, metavar="RECORDS",
                    help="human review of the inpainted images listed in the fooocus results.json")
    ap.add_argument("--no-orig", action="store_true", help="with --inpainted: do not show the original frame")
    ap.add_argument("--gender-colors", action="store_true",
                    help="with --inpainted: blue border = male actor, purple = female actor (RAVDESS: odd/even actor)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach it from another machine (no password!)")
    ap.add_argument("--thumb", type=int, default=260, help="thumbnail size in pixels (long side)")
    ap.add_argument("--per-page", type=int, default=200,
                    help="thumbnails per page (0 = all in one page); the page can change it")
    ap.add_argument("--lazy-thumbs", action="store_true",
                    help="build the thumbnails when a page shows them, instead of all at start")
    ap.add_argument("--workers", type=int, default=8)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    group = ""
    if a.inpainted:
        dest = a.dest or ((a.out if a.out else a.inpainted.parent) / INPAINT_REVIEW_DIR)
        dest.mkdir(parents=True, exist_ok=True)
        items = load_items_inpainted(a.inpainted, with_orig=not a.no_orig)
        group = "video"
    elif a.sensitive:
        csv = (a.out / SENSITIVE_CSV) if (a.sensitive == "auto" and a.out) else Path(a.sensitive)
        dest = a.dest or ((a.out / "sensitive_review") if a.out else csv.parent / "sensitive_review")
        dest.mkdir(parents=True, exist_ok=True)
        items = load_items_sensitive(csv, a.drop, a.min_face_score, a.min_plate_score)
    else:
        dest = a.dest or (a.out / FILTER_DIR if a.out else None)
        if dest is None:
            raise SystemExit("give --out or --dest")
        items = load_items(dest)
    thumb_dir = dest / THUMB_DIR
    thumb_dir.mkdir(exist_ok=True)
    n_kept = sum(i["s"] == "kept" for i in items)
    if a.lazy_thumbs:
        print(f"{len(items)} images ({n_kept} kept) - thumbnails built page by page")
    else:
        print(f"{len(items)} images ({n_kept} kept) - building thumbnails...")
        with ThreadPoolExecutor(a.workers) as ex:
            ok = list(ex.map(lambda i: make_thumb(i, thumb_dir, a.thumb), items))
        missing = [i["f"] for i, o in zip(items, ok) if not o]
        if missing:
            print(f"[warn] {len(missing)} images cannot be read and will have no thumbnail, e.g. {missing[:3]}")
    store = Store(dest, items)
    if a.gender_colors and not a.inpainted:
        print("[warn] --gender-colors works with --inpainted only, ignored")
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(store, thumb_dir, group,
                                                             gender_colors=bool(a.gender_colors and a.inpainted),
                                                             thumb_size=a.thumb, per_page=max(0, a.per_page)))
    print(f"Open http://{'localhost' if a.host in ('0.0.0.0', '127.0.0.1') else a.host}:{a.port}   (Ctrl+C to stop)")
    print(f"Decisions are saved to {dest / REVIEW_CSV} and {dest / REVIEW_REJECTS}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        store.save()
        print(f"\nSaved {dest / REVIEW_CSV}: {len(store.changed())} changes")


if __name__ == "__main__":
    main()