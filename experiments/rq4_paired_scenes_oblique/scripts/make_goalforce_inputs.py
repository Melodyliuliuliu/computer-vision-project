#!/usr/bin/env python3
"""Convert the RQ4 Blender handoff into inputs the official Goal Force inference script can load.

Why this is needed:
  * Goal Force's inference dataset looks for images in <csv_dir>/images/ and silently drops
    rows whose image is not there, so the handoff layout (PNG next to CSV) produces no videos.
  * Every handoff image is named input_blender.png. Goal Force names outputs after the image,
    and target coords / goal force are identical within a scene family, so the four variants
    would overwrite each other.
  * The handoff CSVs store target_coordy in the oracle's top-left, y-down convention, but Goal
    Force measures coordy from the bottom, so the goal-force blob would land off the target ball.
    This script writes target_coordy = height - oracle_y (the handoff CSVs are left unchanged).

Output (default: experiments/rq4_paired_scenes/gf_inputs/):
  <base_id>__<variant>.csv          one Goal Force row (goal-force mode, unchanged numbers)
  images/<base_id>__<variant>.png   relative symlink to the handoff input_blender.png
  all_csvs.txt                      52 CSV paths, relative to goal-force/
  pilot_csvs.txt                    scene_01, all four variants
  manifest.csv                      name -> base_id, variant, split, oracle, caption

Caption (same for all four variants of a family; no initiator, path or count):
  --caption p1        (default) Goal Force training-style caption: ball families use the most
                      common balls_6k caption; puck families use a puck version of it
  --caption original  keep the handoff caption ("Colored objects rest on a flat surface.")

Usage (from the repo root or anywhere):
  python experiments/rq4_paired_scenes/scripts/make_goalforce_inputs.py [--caption p1|original]
"""
import argparse
import csv
import json
import os
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]          # experiments/rq4_paired_scenes
P1_CAPTION = {
    "ball": "A ball rolls forward, colliding with another ball.",
    "puck": "A puck slides forward, colliding with a ball.",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caption", choices=["p1", "original"], default="p1")
    ap.add_argument("--out", default=str(PKG / "gf_inputs"))
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    manifest = json.loads((PKG / "data" / "manifest_blender.json").read_text())["variants"]

    rows, family_caption = [], {}
    for v in manifest:
        name = f"{v['base_id']}__{v['variant']}"
        src_csv, src_png = PKG / v["input_csv"], PKG / v["input_png"]
        oracle = json.loads((PKG / v["oracle_json"]).read_text())
        with open(src_csv, newline="") as f:
            reader = csv.DictReader(f)
            header, (row,) = reader.fieldnames, list(reader)

        # sanity: goal-force mode, file present
        assert float(row["projectile_force_magnitude"]) == -1, name
        assert float(row["target_indirect_force_magnitude"]) > 0, name
        assert src_png.exists(), src_png

        shape = oracle["objects"]["primary"]["shape"]
        caption = P1_CAPTION[shape] if args.caption == "p1" else row["caption"]
        # one caption per scene family
        assert family_caption.setdefault(v["base_id"], caption) == caption, name

        # Goal Force measures coordy from the BOTTOM (y_pos = coordy/height, drawn at (1-y_pos)*H).
        # The handoff CSVs copied the oracle's top-left, y-down pixel coords, so convert here.
        tx, ty = oracle["objects"]["target"]["center_px"]
        H = int(row["height"])
        assert (int(row["target_coordx"]), int(row["target_coordy"])) == (tx, ty), name
        row["target_coordx"], row["target_coordy"] = str(tx), str(H - ty)

        row["image"] = f"{name}.png"
        row["caption"] = caption
        with open(out / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            w.writerow(row)

        link = out / "images" / f"{name}.png"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(os.path.relpath(src_png, link.parent))

        rows.append(dict(name=name, base_id=v["base_id"], variant=v["variant"], split=v["split"],
                         evaluation_group=v["evaluation_group"], layout_group=v["layout_group"],
                         shape=shape, expected_initiator=v["expected_initiator"],
                         oracle_json=v["oracle_json"], caption=caption))

    rel = os.path.relpath(out, PKG.parents[1] / "goal-force")   # paths as seen from goal-force/
    (out / "all_csvs.txt").write_text("".join(f"{rel}/{r['name']}.csv\n" for r in rows))
    (out / "pilot_csvs.txt").write_text(
        "".join(f"{rel}/{r['name']}.csv\n" for r in rows if r["base_id"] == "scene_01"))
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} inputs to {out} (caption={args.caption})")


if __name__ == "__main__":
    main()
