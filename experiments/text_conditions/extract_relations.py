"""
Automatic relation extraction (S_auto) from the first frame only: no oracle input.

1. Objects = blobs that differ from the smooth background (background = heavy blur).
2. The target is the blob nearest the goal-force point in the Goal Force CSV (a model
   input, so using it leaks nothing). Gray blobs are obstacles; the other blobs are candidates.
3. A candidate's path is blocked if an obstacle's disc enters the straight corridor from the
   candidate to the target (corridor half-width = candidate radius + obstacle radius).
4. Scored against the oracle (oracle_relations_for_C.csv semantics): per candidate, path_clear
   and blocked_by. Candidates are matched to oracle objects by nearest centre.

    python experiments/text_conditions/extract_relations.py   # writes auto_relations.csv, prints accuracy
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from make_jobs import SRC, a, colour_name, join  # noqa: F401

HERE = Path(__file__).resolve().parent


def detect(im):
    """Blobs as dicts: centre (x, y), radius, median colour, colour name."""
    bg = ndimage.gaussian_filter(im, sigma=(25, 25, 0))
    diff = np.abs(im - bg).max(2)
    mask = ndimage.binary_opening(diff > 18, iterations=2)
    lab, n = ndimage.label(mask)
    blobs = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if len(xs) < 150:                                  # specks, shadow edges
            continue
        r = np.sqrt(len(xs) / np.pi)
        if r < 15:                       # highlight / shadow-rim fragments; objects have r >= ~20 px
            continue
        cx, cy = xs.mean(), ys.mean()
        core = (xs - cx) ** 2 + (ys - cy) ** 2 <= (0.45 * r) ** 2
        rgb = np.median(im[ys[core], xs[core]], 0)
        blobs.append({"c": np.array([cx, cy]), "r": r, "rgb": rgb, "colour": colour_name(rgb)})
    return blobs


def corridor_blockers(p, q, rp, obstacles):
    """Obstacles whose disc enters the corridor from p to q (half-width rp + r_obs)."""
    d = q - p
    L2 = float(d @ d)
    out = []
    for j, ob in enumerate(obstacles):
        t = np.clip(float((ob["c"] - p) @ d) / L2, 0, 1)
        dist = np.linalg.norm(p + t * d - ob["c"])
        if 0 < t < 1 and dist < rp + ob["r"]:
            out.append(j)
    return out


def main():
    man = pd.read_csv(SRC / "gf_inputs" / "manifest.csv")
    rows, prompts = [], {}
    for _, m in man.iterrows():
        o = json.loads((SRC / m.oracle_json).read_text())
        csv = pd.read_csv(SRC / "gf_inputs" / f"{m['name']}.csv").iloc[0]
        im = np.asarray(Image.open(SRC / "gf_inputs" / "images" / f"{m['name']}.png").convert("RGB")).astype(float)
        blobs = detect(im)
        goal = np.array([csv.target_coordx, csv.height - csv.target_coordy])   # CSV y is from the bottom
        ti = int(np.argmin([np.linalg.norm(b["c"] - goal) for b in blobs]))
        target = blobs[ti]
        obstacles = [b for i, b in enumerate(blobs) if i != ti and b["colour"] == "gray"
                     and b["r"] > 0]
        cands = [b for i, b in enumerate(blobs) if i != ti and b["colour"] != "gray"]
        # match candidates / obstacles to oracle objects by nearest centre (for scoring only)
        ocands = {k: np.array(o["objects"][k]["center_px"]) for k in ("primary", "alternate")}
        oobs = {ob["id"]: np.array(ob["center_px"]) for ob in o.get("obstacles", [])}
        shape = o["objects"]["primary"].get("shape", "ball")
        parts = []
        for b in cands:
            k = min(ocands, key=lambda k: np.linalg.norm(ocands[k] - b["c"]))
            blk = corridor_blockers(b["c"], target["c"], b["r"], obstacles)
            blk_ids = sorted(min(oobs, key=lambda k2: np.linalg.norm(oobs[k2] - obstacles[j]["c"])) for j in blk) if oobs else []
            orel = o["relations"][k]
            rows.append({"name": m["name"], "variant": m.variant, "split": m.split, "candidate": k,
                         "auto_clear": not blk, "oracle_clear": orel["path_clear"],
                         "auto_blocked_by": ";".join(blk_ids), "oracle_blocked_by": ";".join(sorted(orel["blocked_by"])),
                         "match_px": round(float(np.linalg.norm(ocands[k] - b["c"])), 1),
                         "n_blobs": len(blobs), "n_obstacles": len(obstacles)})
            name = f"{b['colour']} {shape}"
            state = "clear" if not blk else "blocked by the " + join([f"{obstacles[j]['colour']} cylinder" for j in blk])
            parts.append((k, f"{name}: {state}"))
        parts.sort(key=lambda kv: ("primary", "alternate").index(kv[0]))     # same order as S_oracle
        prompts[m["name"]] = f"Initial paths to the {target['colour']} ball: " + "; ".join(p for _, p in parts) + "."
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "auto_relations.csv", index=False)
    (HERE / "auto_prompts.json").write_text(json.dumps(prompts, indent=1))
    df["ok"] = (df.auto_clear == df.oracle_clear) & (df.auto_blocked_by == df.oracle_blocked_by)
    print(f"candidates: {len(df)} (expected {2 * len(man)}); max match distance {df.match_px.max()} px")
    print(f"path_clear accuracy: {(df.auto_clear == df.oracle_clear).mean():.3f}; "
          f"exact (clear + blocked_by): {df.ok.mean():.3f}")
    print(df.groupby(["split", "variant"]).ok.mean().round(3).to_string())
    print(df[~df.ok].to_string(index=False) if (~df.ok).any() else "all candidates match the oracle")


if __name__ == "__main__":
    main()
