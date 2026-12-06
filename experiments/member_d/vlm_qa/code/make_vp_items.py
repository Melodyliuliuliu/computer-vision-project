"""Visual-prompt (VP) branch items (DESIGN.md §10): the study 1 images with the candidate→target paths drawn as thin
black lines.

I-choice-VP: both paths drawn; the I-choice prompt with one added sentence before the question; both option orders.
I-probe-VP: only the asked candidate's path drawn; the probe asks whether any other object lies on that black line.
Lines run from the candidate's edge to the target's edge (centre-to-centre direction), 3 px, black.

Output: items/vp_items.jsonl and items/vp_images/<base_id>_<variant>_{both,primary,alternate}.png
Usage (from force-physics-research):
  python -I vlm_qa/code/make_vp_items.py --a-package A_scene_handoff_named --items vlm_qa/items
"""
import argparse, json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

LINE_RGB, LINE_W = (0, 0, 0), 3


def draw_paths(img_path, objs, roles, out_path):
    im = Image.open(img_path).convert("RGB")
    d = ImageDraw.Draw(im)
    t = np.array(objs["target"]["center_px"], float)
    rt = objs["target"]["radius_px"]
    for r in roles:
        c = np.array(objs[r]["center_px"], float)
        u = (t - c) / np.linalg.norm(t - c)
        a_, b_ = c + objs[r]["radius_px"] * u, t - rt * u
        d.line([tuple(a_), tuple(b_)], fill=LINE_RGB, width=LINE_W)
    im.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-package", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    args = ap.parse_args()
    man = json.loads((args.a_package / "data" / "manifest_blender.json").read_text())["variants"]
    oracle = {(v["base_id"], v["variant"]): json.loads((args.a_package / v["oracle_json"]).read_text()) for v in man}
    s1 = [json.loads(l) for l in open(args.items / "s1_items.jsonl")]
    img_dir = args.items / "vp_images"
    img_dir.mkdir(exist_ok=True)
    out = []
    for it in s1:
        o = oracle[(it["base_id"], it["variant"])]
        objs = o["objects"]
        stem = f"{it['base_id']}_{it['variant']}"
        if it["cond"] == "I-choice":
            p = img_dir / f"{stem}_both.png"
            if not p.exists():
                draw_paths(it["image"], objs, ("primary", "alternate"), p)
            T, shape = it["colors"]["target"], it["shape"]
            add = (f"Two thin black lines are drawn on the image; each one shows the straight path from one of the two "
                   f"{shape}s to the {T} ball.")
            head, q = it["prompt"].split("\nWhich ", 1)
            out.append(dict(it, cond="I-choice-VP", image=str(p.resolve()), prompt=head + "\n" + add + "\nWhich " + q))
        elif it["cond"] == "I-probe":
            r = it["cand"]
            p = img_dir / f"{stem}_{r}.png"
            if not p.exists():
                draw_paths(it["image"], objs, (r,), p)
            T, X, shape = it["colors"]["target"], it["colors"][r], it["shape"]
            prompt = ("This is a top-down view of a flat tabletop. A thin black line is drawn on the image from the "
                      f"{X} {shape} to the {T} ball. Does any other object lie on or touch that black line, so that the "
                      f"{X} {shape} would hit it before reaching the {T} ball if it travelled straight there? Answer Yes or No.")
            out.append(dict(it, cond="I-probe-VP", image=str(p.resolve()), prompt=prompt))
    for k, it in enumerate(out):
        it["item_id"] = f"vp_{k:04d}_{it['base_id']}_{it['variant']}_{it['cond']}" + (f"_{it['order']}" if "order" in it else "") + (f"_{it['cand']}" if "cand" in it else "")
    with open(args.items / "vp_items.jsonl", "w") as f:
        for it in out:
            f.write(json.dumps(it) + "\n")
    n = {c: sum(it["cond"] == c for it in out) for c in ("I-choice-VP", "I-probe-VP")}
    print(f"wrote {len(out)} items {n}; images in {img_dir}")
    ex = next(it for it in out if it["cond"] == "I-choice-VP" and it["variant"] == "blocked")
    print(ex["prompt"])
    ex = next(it for it in out if it["cond"] == "I-probe-VP" and it["variant"] == "blocked")
    print(ex["prompt"])


if __name__ == "__main__":
    main()
