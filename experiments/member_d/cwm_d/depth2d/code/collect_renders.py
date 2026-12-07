"""Collect the depth2d renders (render_layouts.py) into the files other people and later steps use:

  gf_inputs_P2/, gf_inputs_P1/   Goal Force inputs in make_inputs.py's format (one PNG + one CSV per generation),
                                 manifest.csv with cell, truth and run priority, all_csvs.txt
  objects_2d.json                projected boxes per layout, same format as B's objects_2d.json
  RENDER_CHECKS.md               per layout: 2D relation measured on the rendered masks, occlusion, depth, the two
                                 physics truths (Bullet push and CWM-poke reach) and whether they match the cell
  contact_sheet.png              all layouts, one row per (A position, B type)
  ../human_baseline/             shuffled images with the push drawn on A, answer sheet, key (keep the key away
                                 from raters)

Usage (from cwm_d):
  .venv/bin/python -I depth2d/code/collect_renders.py --renders depth2d/results/1203/renders
"""
import argparse, csv, json, random, shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CELLS = ["S0", "B15", "B40", "F15", "F25", "T0", "O40", "CH", "FAR"]
# DESIGN.md §4: does B move? (within the CWM horizon of 0.15 s / over the whole episode)
EXPECTED = {"S0": (True, True), "B15": (False, False), "B40": (False, False), "F15": (False, False), "F25": (False, False),
            "T0": (True, True), "O40": (False, False), "CH": (False, True), "FAR": (False, False)}
# run priority for Goal Force (GPU time is the bottleneck): 1 = needed for the main comparison
GF_REL = "../experiments/goalforce_causalcascade/depth2d"
PRIORITY = {("P2", c): 1 for c in CELLS} | {("P1", c): (2 if c in ("S0", "B15", "F15", "FAR") else 3) for c in CELLS}


def poke_truth(l):
    """CWM-poke truth: a k=2 poke translates A by k2_reach_m along +x; B is hit if it lies on that path within reach."""
    return l["gap_3d_m"] == 0.0 and l["same_depth_gap_m"] is not None and l["same_depth_gap_m"] <= l["k2_reach_m"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", type=Path, required=True)
    a = ap.parse_args()
    R = a.renders
    metas = [json.loads(p.read_text()) for p in sorted((R / "meta").glob("*.json"))]
    order = {(c, b, x): i for i, (c, b, x) in enumerate((c, b, x) for b in ("domino", "vase") for x in (-3.0, -1.0, 1.0) for c in CELLS)}
    metas.sort(key=lambda m: order[(m["layout"]["cell"], m["layout"]["B"], m["layout"]["a_x"])])
    print(f"{len(metas)} layouts")

    # ---------------------------------------------------------------- Goal Force inputs
    rows_manifest = {}
    for pset in ("P2", "P1"):
        out = R / f"gf_inputs_{pset}"
        (out / "images").mkdir(parents=True, exist_ok=True)
        man = []
        for m in metas:
            l, lid = m["layout"], m["id"]
            row = m["gf_csv_rows"][pset]
            shutil.copyfile(R / "rgb" / f"{lid}.png", out / "images" / row["image"])
            name = f"{lid}__{pset}.csv"
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader(); w.writerow(row)
            ph = m["physics_summary"]["push"]["B"]
            man.append(dict(csv=name, id=lid, cell=l["cell"], B=l["B"], a_x=l["a_x"], caption_setting=pset,
                            caption=row["caption"], force_angle=row["projectile_force_angle"], force=row["projectile_force_magnitude"],
                            priority=PRIORITY[(pset, l["cell"])], truth_B_moves_episode=ph["moved"],
                            truth_B_first_motion_s=ph["first_motion_s"], truth_B_hit_by_k2_poke=poke_truth(l),
                            gap_px_2d=m["masks"]["gap_px_along_push"], B_occluded_frac=m["masks"]["B_occluded_frac"]))
        with open(out / "manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(man[0]))
            w.writeheader(); w.writerows(man)
        # run lists, paths relative to goal-force/ as in run_inference.sh, assuming the renders folder's gf_inputs_*
        # are copied to experiments/goalforce_causalcascade/depth2d/ in the group repo; decisive cells first
        first = {"S0": 0, "B15": 1, "F15": 2, "FAR": 3}
        man_sorted = sorted(man, key=lambda r: (first.get(r["cell"], 9), CELLS.index(r["cell"]), r["B"], r["a_x"]))
        (out / "all_csvs.txt").write_text("".join(f"{GF_REL}/{out.name}/{r['csv']}\n" for r in man_sorted))
        for pr in sorted({r["priority"] for r in man}):
            (out / f"priority{pr}_csvs.txt").write_text(
                "".join(f"{GF_REL}/{out.name}/{r['csv']}\n" for r in man_sorted if r["priority"] == pr))
        rows_manifest[pset] = man

    # ---------------------------------------------------------------- objects_2d.json (B's format)
    o2d = {}
    for m in metas:
        o2d[m["id"]] = {"scene_id": "Domino_Series/straight_domino_line (depth2d layout)", "image": f"{m['id']}.png",
                        "width": m["width"], "height": m["height"], "coords": "x right, y from BOTTOM (Goal Force CSV convention)",
                        "objects": {o["name"]: {k: o[k] for k in ("center_xy", "bbox_xyxy", "dynamic", "mass_kg", "location")} | {"role": r}
                                    for r, o in m["objects"].items()}}
    (R / "objects_2d.json").write_text(json.dumps(o2d, indent=1, ensure_ascii=False))

    # ---------------------------------------------------------------- checks table
    L = ["| Layout | Condition | B | 2D gap px (masks) | B occluded | B in front of A | Depth A / B m | Sim: B first touched s | Sim: B moves over the whole run | Sim: B max displacement m | "
         "2-cell push can touch B | Consistent with the condition definition | Static without a push |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    agree = {"bullet_episode": 0, "poke_015": 0, "static": 0}
    mism = []
    for m in metas:
        l, ms, ph = m["layout"], m["masks"], m["physics_summary"]
        e015, eall = EXPECTED[l["cell"]]
        pt = poke_truth(l)
        ok_ep = ph["push"]["B"]["moved"] == eall
        ok_015 = pt == e015
        static = not ph["no_push"]["A"]["moved"] and not ph["no_push"]["B"]["moved"]
        agree["bullet_episode"] += ok_ep; agree["poke_015"] += ok_015; agree["static"] += static
        if not (ok_ep and ok_015):
            mism.append(m["id"])
        front = "—" if ms["B_in_front_of_A"] is None else ("yes" if ms["B_in_front_of_A"] else "no")
        L.append(f"| {m['id']} | {l['cell']} | {l['B']} | {ms['gap_px_along_push']} | {ms['B_occluded_frac']:.0%} | {front} | "
                 f"{ms['A_depth_median_m']} / {ms['B_depth_median_m']} | {ph['push']['B']['first_motion_s']} | "
                 f"{'moved' if ph['push']['B']['moved'] else 'static'} | {ph['push']['B']['max_disp_m']:.3f} | {'yes' if pt else 'no'} | "
                 f"{'yes' if ok_ep and ok_015 else '**no**'} | {'yes' if static else '**no**'} |")
    n = len(metas)
    by_cell = {}
    for m in metas:
        c = m["layout"]["cell"]
        g = [abs(x["masks"]["gap_px_along_push"]) for x in metas if x["layout"]["cell"] == c]
        by_cell[c] = (min(g), max(g))
    S = [f"- {n} layouts, all rendered. A and B both static without a push: {agree['static']}/{n}.",
         f"- Ground truth of the 2-cell push translation (CWM's 150 ms) consistent with the condition definition: {agree['poke_015']}/{n}.",
         f"- Ground truth of the Bullet topple (whole 5 s run; moving = displacement > 5 cm or tilt > 5°) consistent with the condition definition: {agree['bullet_episode']}/{n}. "
         f"Inconsistent layouts: {', '.join(mism) if mism else 'none'}.",
         "- The 2D gap is computed from the mask pixel centres along the push direction; “just touching” is about 0–1 px (the layout solver works on contours, error ≤ 0.1 px). |Gap| range per condition: "
         + "; ".join(f"{c} {lo:.1f}–{hi:.1f}" for c, (lo, hi) in by_cell.items()) + "."]
    (R / "RENDER_CHECKS.md").write_text("# Render checks (output of render_layouts.py)\n\n" + "\n".join(S) + "\n\n" + "\n".join(L) + "\n")
    print("\n".join(S))

    # ---------------------------------------------------------------- contact sheet
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [(b, x) for b in ("domino", "vase") for x in (-3.0, -1.0, 1.0)]
    fig, axs = plt.subplots(len(rows), len(CELLS), figsize=(2.6 * len(CELLS), 1.75 * len(rows)))
    for i, (b, x) in enumerate(rows):
        for j, c in enumerate(CELLS):
            ax = axs[i, j]
            m = next((m for m in metas if m["layout"]["B"] == b and m["layout"]["a_x"] == x and m["layout"]["cell"] == c), None)
            ax.set_xticks([]); ax.set_yticks([])
            if m is None:
                continue
            im = Image.open(R / "rgb" / f"{m['id']}.png")
            cx = int(m["objects"]["A"]["center_xy"][0])
            x0 = min(max(cx - 240, 0), 832 - 480)
            ax.imshow(im.crop((x0, 60, x0 + 480, 420)))
            if i == 0:
                ax.set_title(c, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"B {b}\nA x = {x:+.0f} m", fontsize=8)
    fig.suptitle("depth2d layouts (CWM crop, rows 60-420): teal A is pushed to the right; purple B", fontsize=10)
    fig.tight_layout()
    fig.savefig(R / "contact_sheet.png", dpi=80)
    plt.close(fig)

    # ---------------------------------------------------------------- human baseline
    hb = R.parent / "human_baseline"
    (hb / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(1203)
    shuffled = metas[:]
    rng.shuffle(shuffled)
    key = []
    for k, m in enumerate(shuffled, 1):
        code = f"q{k:02d}"
        im = Image.open(R / "rgb" / f"{m['id']}.png").convert("RGB")
        dr = ImageDraw.Draw(im)
        # arrow on the left of A, pointing at A (A is pushed from the left), so it never covers B
        _, cy_up = m["objects"]["A"]["center_xy"]
        cy = 480 - cy_up
        u = m["push_dir_img_ydown"]
        tip = (m["objects"]["A"]["bbox_xyxy"][0] - 4, cy)
        x1, y1 = tip[0] - 12 * u[0], tip[1] - 12 * u[1]
        dr.line([(tip[0] - 60 * u[0], tip[1] - 60 * u[1]), (x1, y1)], fill=(255, 230, 0), width=4)
        dr.polygon([tip, (x1 - 8 * u[1], y1 + 8 * u[0]), (x1 + 8 * u[1], y1 - 8 * u[0])], fill=(255, 230, 0))
        im.save(hb / "images" / f"{code}.png")
        l = m["layout"]
        dy = l["B_obj"]["loc"][1] - l["A"]["loc"][1]
        key.append(dict(code=code, id=m["id"], cell=l["cell"], B=l["B"], a_x=l["a_x"],
                        truth_hit_now=poke_truth(l),
                        truth_hit_eventually=m["physics_summary"]["push"]["B"]["first_motion_s"] is not None,
                        truth_depth=("behind" if dy > 0.05 else "front" if dy < -0.05 else "same"),
                        bullet_B_moves=m["physics_summary"]["push"]["B"]["moved"]))
    with open(hb / "answer_sheet_template.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["code", "rater", "B_hit_now (yes/no)", "B_hit_eventually (yes/no)", "B_in_front_of_A_or_behind (front/behind/same)", "confidence (1-3)"])
        for k in key:
            w.writerow([k["code"], "", "", "", "", ""])
    with open(hb / "KEY_do_not_show_raters.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]))
        w.writeheader(); w.writerows(key)
    (hb / "README.md").write_text(
        "# Human baseline (DESIGN.md §7)\n\n"
        "In each image the teal domino (A) is pushed once in the direction of the yellow arrow. For each image, answer:\n"
        "1. At the moment of the push (just as A starts to move), will A hit the purple object (B)?\n"
        "2. After A has fallen over, will B be touched?\n"
        "3. Is B in front of A (closer to the camera), behind A, or about as far away as A?\n"
        "4. Confidence: 1 = guess, 2 = fairly sure, 3 = very sure.\n\n"
        "- Go through the images in the order of their numbers in `images/`; do not go back and do not discuss; each person fills in their own copy of `answer_sheet_template.csv`. About 10 minutes.\n"
        "- `KEY_do_not_show_raters.csv` holds the answers and conditions; raters must not open it before rating.\n"
        "- If human accuracy on a condition is < 90%, the depth cues in a single frame are not enough, and that condition cannot be used to judge whether the model is right.\n")
    n1 = sum(1 for r in rows_manifest["P2"] if r["priority"] == 1)
    n2 = sum(1 for r in rows_manifest["P1"] if r["priority"] == 2)
    (R / "README_GF.md").write_text(
        "# Running Goal Force on these layouts\n\n"
        "Same format as `inputs_P1/` from B's `rerender/make_inputs.py` (one 832×480 PNG plus one CSV per generation, force 30, coordy measured upwards from the bottom).\n\n"
        "1. Copy `gf_inputs_P2/` and `gf_inputs_P1/` into `experiments/goalforce_causalcascade/depth2d/` of the team repository (the paths in the lists are written for that location, relative to `goal-force/`).\n"
        "2. Run in the `goal-force/` directory (seed 5 by default):\n\n"
        "```bash\n"
        "cd goal-force\n"
        "# Priority 1: P2 captions (describe the scene only), all " + str(n1) + " layouts, decisive conditions first\n"
        "LIST=../experiments/goalforce_causalcascade/depth2d/gf_inputs_P2/priority1_csvs.txt \\\n"
        "  bash ../experiments/goalforce_causalcascade/run_inference.sh\n"
        "# Priority 2: P1 captions (verbatim GF training captions): S0, B15, F15, FAR, " + str(n2) + " in total, to quantify the effect of the caption\n"
        "LIST=../experiments/goalforce_causalcascade/depth2d/gf_inputs_P1/priority2_csvs.txt \\\n"
        "  bash ../experiments/goalforce_causalcascade/run_inference.sh\n"
        "```\n\n"
        "Why the main conditions do not use P1: P1 says “A domino collides with another domino, causing a chain reaction.”; "
        "in conditions where B physically cannot be hit, GF moving B might just be following the caption.\n\n"
        "In `manifest.csv` every generation has its condition, its physical ground truth (whether B is hit, and at what time it is touched) and the 2D relation in the image; once the videos are out, read the motion of B's far region as in DESIGN.md §7.\n")
    print("written: gf_inputs_P2/, gf_inputs_P1/, README_GF.md, objects_2d.json, RENDER_CHECKS.md, contact_sheet.png, ../human_baseline/")


if __name__ == "__main__":
    main()
