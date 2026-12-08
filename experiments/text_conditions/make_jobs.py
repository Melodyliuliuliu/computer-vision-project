"""
Build the text-condition job CSVs (Nov 7 plan, RQ2/RQ3) from A's RQ4 paired scenes.

Every job = A's Goal Force CSV with the caption changed: A's base caption is kept and ONE
sentence is appended, so conditions differ only in that sentence.

  T0        base caption only (baseline)
  T1        scene description: which objects are present
  T2        initial relations: where each object is relative to the target (free text)
  T3        action hint (upper bound): names the reference initiator (oracle expected_initiator)
  T4        misleading hint: names the blocked candidate (blocked variants only)
  S_oracle  structured relations from the oracle: per candidate, path to target clear or
            blocked by what. Describes the initial state only; never names who should move.
  S_auto    same format, relations from extract_relations.py (not built here)

Colours are read from the image pixels (the visual_change oracles keep the factual colours).

    python experiments/text_conditions/make_jobs.py      # writes jobs/*.csv, jobs.csv, prompts.csv
"""
from __future__ import annotations

import colorsys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"


def colour_name(rgb):
    h, s, v = colorsys.rgb_to_hsv(*(np.asarray(rgb) / 255.0))
    h *= 360
    if s < 0.15:                       # pale lavender (h ~245) vs bluish-gray obstacles (h ~200)
        return "purple" if 225 <= h < 290 and s >= 0.06 else "gray"
    if h >= 345 or h < 15:
        return "red"
    if h >= 290:
        return "pink"
    if h < 50:
        return "orange"
    if 150 <= h < 210:
        return "cyan"
    if 210 <= h < 290:
        return "purple"
    return "green"


def sample_rgb(im, center, radius):
    x, y = center
    yy, xx = np.mgrid[0:im.shape[0], 0:im.shape[1]]
    mask = (xx - x) ** 2 + (yy - y) ** 2 <= (0.45 * radius) ** 2
    return np.median(im[mask], 0)


def direction(dx, dy):
    """Image coords (y down) -> 'to the upper left of' etc."""
    ang = np.degrees(np.arctan2(-dy, dx)) % 360          # 0 = right, 90 = up
    names = ["to the right of", "to the upper right of", "above", "to the upper left of",
             "to the left of", "to the lower left of", "below", "to the lower right of"]
    return names[int(((ang + 22.5) % 360) // 45)]


def describe(o, im):
    """Names for target, candidates and obstacles of one input."""
    objs = {}
    for k, v in o["objects"].items():
        shape = v.get("shape", "ball")
        objs[k] = {"name": f"{colour_name(sample_rgb(im, v['center_px'], v['radius_px']))} {shape}",
                   "c": v["center_px"], "shape": shape}
    for ob in o.get("obstacles", []):
        objs[ob["id"]] = {"name": f"{colour_name(sample_rgb(im, ob['center_px'], ob['radius_px']))} cylinder",
                          "c": ob["center_px"], "shape": "cylinder"}
    return objs


def a(name):
    return ("an " if name[0] in "aeiou" else "a ") + name


def join(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def structured(objs, relations):
    t = objs["target"]["name"]
    parts = []
    for k in ("primary", "alternate"):
        r = relations[k]
        state = "clear" if r["path_clear"] else "blocked by the " + join([objs[b]["name"] for b in r["blocked_by"]])
        parts.append(f"{objs[k]['name']}: {state}")
    return f"Initial paths to the {t}: " + "; ".join(parts) + "."


def hint(objs, who):
    verb = "slides" if objs[who]["shape"] == "puck" else "rolls"
    return f"The {objs[who]['name']} {verb} and hits the {objs['target']['name']}."


def main():
    man = pd.read_csv(SRC / "gf_inputs" / "manifest.csv")
    jobs_dir = HERE / "jobs"
    jobs_dir.mkdir(exist_ok=True)
    rows = []
    for _, m in man.iterrows():
        o = json.loads((SRC / m.oracle_json).read_text())
        im = np.asarray(Image.open(SRC / "gf_inputs" / "images" / f"{m['name']}.png").convert("RGB")).astype(float)
        objs = describe(o, im)
        t = objs["target"]
        others = [k for k in objs if k != "target"]
        conds = {
            "T0": "",
            "T1": f"The scene contains {a(t['name'])}, " + join([a(objs[k]['name']) for k in others]) + ".",
            "T2": " ".join(f"The {objs[k]['name']} is {direction(objs[k]['c'][0] - t['c'][0], objs[k]['c'][1] - t['c'][1])} "
                           f"the {t['name']}." for k in others),
            "T3": hint(objs, o["expected_initiator"]),
            "S_oracle": structured(objs, o["relations"]),
        }
        blocked = [k for k in ("primary", "alternate") if not o["relations"][k]["path_clear"]]
        if m.variant == "blocked" and blocked:
            conds["T4"] = hint(objs, blocked[0])
        src = pd.read_csv(SRC / "gf_inputs" / f"{m['name']}.csv")
        for c, extra in conds.items():
            d = src.copy()
            d["caption"] = (m.caption + " " + extra).strip()
            stem = f"{m['name']}__{c}"
            d.to_csv(jobs_dir / f"{stem}.csv", index=False)
            rows.append({"job": stem, "name": m["name"], "base_id": m.base_id, "variant": m.variant,
                         "split": m.split, "evaluation_group": m.evaluation_group, "cond": c,
                         "expected_initiator": o["expected_initiator"], "caption": d.caption.iloc[0],
                         **{f"name_{k}": v["name"] for k, v in objs.items()}})
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "jobs.csv", index=False)
    img = jobs_dir / "images"
    if not img.exists():
        img.symlink_to(Path("..") / "src" / "gf_inputs" / "images")
    print(df.groupby("cond").size().to_string())
    print(len(df), "jobs")


if __name__ == "__main__":
    main()
