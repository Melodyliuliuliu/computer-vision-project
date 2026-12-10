"""
Measure contact-region patching (contact_run.py).

For the record videos and every patched run, per object (probing's labels, make_labels):
  m        mean log(1+speed) over latent frames 1-20 (first-frame-box optical flow)
  onset    first latent frame at which the object has left its first-frame position
           (motion_frac >= 0.10; NaN = never). Less sensitive to a neighbour sliding into
           the box than m, but a fallen neighbour lying in the box still counts: check
           the strips.
  T_video  (m_patched - m_T) / (m_S - m_T)   0 = target's, 1 = source's
Strips: <out>/strips/<stem>.png, video frames 20-52 every 2 frames, cropped to the chain,
for checking by eye whether the downstream object fell and how.

Reading (downstream = Purple; the region never contains its tokens):
  factual -> cf, contact / cause:  Purple falls (T ~ 1, onset ~ factual's)  the model lets
                                   the inserted collision decide Purple's motion
                                   Purple stays (T ~ 0)                     it does not
  cf -> factual, contact / cause:  Purple stays (T ~ 1)                     removing the
                                   collision stops Purple; Purple still falls (T ~ 0):
                                   Purple's motion does not depend on the collision
  control: T ~ 0 in both directions; self-check: pixel MAD ~ 0

Usage:
    python experiments/patching/measure_contact.py --out-dir $OUT
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "probing"))
from common import GF_EXP, load_jobs  # noqa: E402
import make_labels as ml  # noqa: E402
from measure_patch import find_video, pixel_mad, transfer  # noqa: E402
from patcher import parse_range  # noqa: E402

SHOW = ["Domino_Wood1", "Domino_Wood2", "Domino_Purple", "Domino_Purple.001"]


def per_object(job, video, frames):
    rows, _, _ = ml.labels_for(job, video)
    df = pd.DataFrame(rows)
    df = df[df.participant != "bystander"]
    m = df[df.k.isin(frames)].assign(ls=lambda d: np.log1p(d.speed)).groupby("object").ls.mean()
    on = df.groupby("object").onset_k.first()
    return pd.DataFrame({"m": m, "onset": on})


def strip(video, path, frames=range(20, 53, 2), crop=(150, 420, 100, 780), cols=6):
    try:
        from PIL import Image
    except ImportError:
        return
    v = ml.read_video(video)
    y0, y1, x0, x1 = crop
    tiles = [Image.fromarray(v[f][y0:y1, x0:x1]).resize(((x1 - x0) // 2, (y1 - y0) // 2))
             for f in frames if f < len(v)]
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (w * cols, h * rows))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * w, (i // cols) * h))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def measure(out_dir, jobs, frames, eps, strips=True):
    logs = [json.loads(p.read_text()) for p in sorted((out_dir / "logs").glob("*.json"))]
    base = {}
    for lg in logs:
        if lg.get("kind") == "record":
            v = find_video(lg["video"], out_dir)
            base[lg["gen_id"]] = (per_object(jobs[lg["gen_id"]], v, frames), v)
            if strips:
                strip(v, out_dir / "strips" / f"record__{lg['gen_id']}.png")
    rows = []
    for lg in logs:
        if lg.get("kind") != "patch":
            continue
        s, t = lg["source"], lg["target"]
        if s not in base or t not in base:
            print(f"skip {lg['stem']}: record missing")
            continue
        v = find_video(lg["video"], out_dir)
        if not v.exists():
            print(f"skip {lg['stem']}: video missing")
            continue
        got = per_object(jobs[t], v, frames)
        bT, bS = base[t][0], base[s][0]
        direction = "self" if lg["self"] else ("factual -> cf" if "__factual__" in s else "cf -> factual")
        mad = pixel_mad(v, base[t][1]) if lg["self"] else np.nan
        for o in got.index:
            rows.append({"stem": lg["stem"], "direction": direction, "region": lg["region"],
                         "region_frames": "-".join(map(str, lg["region_frames"])), "object": o,
                         "m_T": bT.m.get(o), "m_S": bS.m.get(o), "m_patched": got.m[o],
                         "T_video": transfer(got.m[o], bS.m.get(o, np.nan), bT.m.get(o, np.nan), eps),
                         "onset_T": bT.onset.get(o), "onset_S": bS.onset.get(o), "onset_patched": got.onset[o],
                         "self_pixel_mad": mad})
        if strips:
            strip(v, out_dir / "strips" / f"{lg['stem']}.png")
    return pd.DataFrame(rows)


def report(df):
    pd.set_option("display.width", 220)
    sc = df[df.direction == "self"]
    if len(sc):
        print(f"self-check: pixel MAD {sc.self_pixel_mad.iloc[0]:.3f}/255, "
              f"max |d m| {float((sc.m_patched - sc.m_T).abs().max()):.4f}  (both should be ~0)")
    d = df[(df.direction != "self") & df.object.isin(SHOW)]
    for obj in SHOW:
        x = d[d.object == obj]
        if x.empty:
            continue
        print(f"\n{obj}:")
        print(x[["direction", "region", "region_frames", "m_T", "m_S", "m_patched", "T_video",
                 "onset_T", "onset_S", "onset_patched"]].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--inputs-dir", type=Path, default=GF_EXP / "rerender" / "inputs_P1")
    ap.add_argument("--frames", default="1-20")
    ap.add_argument("--eps", type=float, default=0.03)
    ap.add_argument("--no-strips", action="store_true")
    a = ap.parse_args()
    jobs = {j["gen_id"]: j for j in load_jobs(a.inputs_dir)}
    df = measure(a.out_dir.resolve(), jobs, parse_range(a.frames), a.eps, not a.no_strips)
    if df.empty:
        print("no patch runs measured")
        return
    df.to_csv(a.out_dir / "contact_objects.csv", index=False)
    report(df)
    print(f"\nwrote {a.out_dir / 'contact_objects.csv'} and strips/ (check every Purple result against its strip)")


if __name__ == "__main__":
    main()
