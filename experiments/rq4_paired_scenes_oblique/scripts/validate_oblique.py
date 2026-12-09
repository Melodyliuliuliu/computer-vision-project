#!/usr/bin/env python3
"""Checks for the oblique RE-RENDER (no Blender needed).

  1. 52 PNGs (832x480) and 52 Goal Force CSVs exist; CSVs point at the target's new pixels.
  2. Scene contents are unchanged vs Member A's oracles: relations, expected_initiator,
     colours, shapes, force magnitude, obstacle count.
  3. Within each family the target pixel, goal-force angle and candidate pixels are identical.
  4. Every projected object centre is inside the frame and lands on the object in the render
     (the pixel differs clearly from the local background).
Also writes data/blender_contact_sheet_oblique.png and data/topdown_vs_oblique_scene_01.png.

    python experiments/rq4_paired_scenes_oblique/scripts/validate_oblique.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PKG = Path(__file__).resolve().parents[1]
SRC = PKG.parent / "rq4_paired_scenes"
FAILS = []


def check(ok, msg):
    if not ok:
        FAILS.append(msg)


def main():
    man = json.loads((PKG / "data" / "manifest_blender.json").read_text())["variants"]
    check(len(man) == 52, f"expected 52 variants, got {len(man)}")
    fam = defaultdict(list)
    for e in man:
        key = f"{e['base_id']}/{e['variant']}"
        new = json.loads((PKG / e["oracle_json"]).read_text())
        old = json.loads((SRC / e["rerender_source_oracle"] if "rerender_source_oracle" in e
                          else SRC / new["rerender"]["source_oracle"]).read_text())
        im = np.asarray(Image.open(PKG / e["input_png"]).convert("RGB")).astype(float)
        check(im.shape == (480, 832, 3), f"{key}: image size {im.shape}")
        # 2. contents unchanged
        for f in ("relations", "expected_initiator", "candidate_color_assignment", "variant", "split"):
            check(new.get(f) == old.get(f), f"{key}: {f} changed")
        check(new["goal_force"]["magnitude"] == old["goal_force"]["magnitude"], f"{key}: magnitude changed")
        check(len(new["obstacles"]) == len(old["obstacles"]), f"{key}: obstacle count changed")
        for k, v in old["objects"].items():
            check(new["objects"][k]["shape"] == v["shape"], f"{key}: {k} shape changed")
        # 1. CSV
        with open(PKG / e["input_csv"], newline="") as f:
            (row,) = list(csv.DictReader(f))
        check([int(row["target_coordx"]), int(row["target_coordy"])] == new["objects"]["target"]["center_px"],
              f"{key}: CSV target != oracle target")
        check(float(row["target_indirect_force_angle"]) == new["goal_force"]["angle_deg"], f"{key}: CSV angle")
        # 4. projection lands on the object
        H, W = im.shape[:2]
        for name, rec in list(new["objects"].items()) + [(o["id"], o) for o in new["obstacles"]]:
            (x, y), r = rec["center_px"], rec["radius_px"]
            check(r < x < W - r and r < y < H - r, f"{key}: {name} outside frame")
            yy, xx = np.mgrid[0:H, 0:W]
            d = np.hypot(xx - x, yy - y)
            inner = np.median(im[d <= 0.4 * r], 0)
            ring = np.median(im[(d > 2.2 * r) & (d < 3.2 * r)], 0)
            check(np.abs(inner - ring).max() > 25, f"{key}: {name} centre looks like background "
                  f"({inner.round()} vs {ring.round()})")
        fam[e["base_id"]].append(new)
    # 3. family invariants
    for b, vs in fam.items():
        for k in ("target", "primary", "alternate"):
            check(len({tuple(v["objects"][k]["center_px"]) for v in vs}) == 1, f"{b}: {k} pixel differs in family")
        check(len({v["goal_force"]["angle_deg"] for v in vs}) == 1, f"{b}: force angle differs in family")

    sheets(man)
    if FAILS:
        print("FAIL\n" + "\n".join(FAILS))
        raise SystemExit(1)
    print(f"PASS: {len(man)} re-rendered inputs; contents unchanged; family invariants; projections on objects")


def label(im, text):
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 * len(text) + 8, 16], fill=(255, 255, 255))
    d.text((4, 2), text, fill=(0, 0, 0))
    return im


def sheets(man):
    s = 0.25
    w, h = int(832 * s), int(480 * s)
    order = ["factual", "blocked", "irrelevant_blocker", "visual_change"]
    bases = list(dict.fromkeys(e["base_id"] for e in man))
    sheet = Image.new("RGB", (4 * w, len(bases) * h), "white")
    for e in man:
        im = Image.open(PKG / e["input_png"]).convert("RGB").resize((w, h))
        sheet.paste(label(im, f"{e['base_id']} {e['variant']}"),
                    (order.index(e["variant"]) * w, bases.index(e["base_id"]) * h))
    sheet.save(PKG / "data" / "blender_contact_sheet_oblique.png")

    s = 0.5
    w, h = int(832 * s), int(480 * s)
    cmp_ = Image.new("RGB", (4 * w, 2 * h), "white")
    for i, v in enumerate(order):
        a = Image.open(SRC / "data" / "scenes" / "scene_01" / v / "input_blender.png").convert("RGB").resize((w, h))
        b = Image.open(PKG / "data" / "scenes" / "scene_01" / v / "input_blender.png").convert("RGB")
        o = json.loads((PKG / "data" / "scenes" / "scene_01" / v / "oracle.json").read_text())
        dr = ImageDraw.Draw(b)
        (x, y), r = o["objects"]["target"]["center_px"], o["objects"]["target"]["radius_px"]
        dr.ellipse([x - r - 4, y - r - 4, x + r + 4, y + r + 4], outline=(0, 0, 0), width=2)
        b = b.resize((w, h))
        cmp_.paste(label(a, f"top-down (original) {v}"), (i * w, 0))
        cmp_.paste(label(b, f"oblique (re-render) {v}"), (i * w, h))
    cmp_.save(PKG / "data" / "topdown_vs_oblique_scene_01.png")


if __name__ == "__main__":
    main()
