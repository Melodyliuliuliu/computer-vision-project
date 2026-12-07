"""Build the question items for the VLM Q&A study (DESIGN.md §3-4).

Study 1 (s1): A's 52 counterfactual scenes (13 families x factual / blocked / irrelevant_blocker / visual_change).
Study 2 (s2): depth2d, the same questions as the human baseline; round 1 uses the human-baseline images themselves,
round 2 images are drawn here with the same arrow code (collect_renders.py only knows round-1 cell names).

Output: items/s1_items.jsonl, items/s2_items.jsonl (+ items/depth2d_r2_images/ when --r2-renders is given),
items/s1_scenes.csv (per-scene geometry checks), items/ITEMS.md (counts and example prompts).

Usage (from force-physics-research):
  python -I vlm_qa/code/make_items.py --a-package A_scene_handoff_named \
      --hb cwm_d/depth2d/results/1203/human_baseline --r2-renders cwm_d/depth2d/results/1203/r2/renders --out vlm_qa/items
"""
import argparse, csv, json, math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# ------------------------------------------------------------------ study 1 wording (pre-registered, DESIGN.md §3.3)
COLOR = {False: {"target": "red", "cyan": "cyan", "orange": "orange"},
         True: {"target": "pink", "cyan": "purple", "orange": "orange"}}       # visual_change recolours (see build_blender_scene.py)
DIR_IMG = {0: "to the right (toward the right edge of the image)", 180: "to the left (toward the left edge of the image)",
           90: "upward (toward the top edge of the image)"}
DIR_TXT = {0: "to the right (in the +x direction)", 180: "to the left (in the -x direction)",
           90: "upward (in the -y direction, toward the top of the image)"}
COMPASS = ["right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right"]   # 0, 45, ... deg, y up


def a(word):
    return ("an " if word[0] in "aeiou" else "a ") + word


def scene_sentence(T, C1, C2, shape):
    return (f"This is a top-down view of a flat tabletop. On it are {a(T)} ball, {a(C1)} {shape} and {a(C2)} {shape}. "
            "Any other objects on the table are fixed in place and cannot move.")


def goal_sentence(T, C1, C2, shape, dir_text):
    return (f"Goal: make the {T} ball start moving {dir_text}. You must not touch the {T} ball yourself. Instead, you can "
            f"give one push to either the {C1} {shape} or the {C2} {shape}; the pushed {shape} will travel in a straight "
            f"line and can hit the {T} ball.")


def choice_q(shape, X, Y):
    return f"Which {shape} should you push to achieve the goal?\nA. the {X} {shape}\nB. the {Y} {shape}\nAnswer with the letter only."


def p1_prompt(T, C1, C2, shape, dir_text, X, Y):
    return (f"Top-down photo of a table. There is {a(T)} ball, {a(C1)} {shape}, and {a(C2)} {shape}; anything else on the "
            f"table is fixed. You want the {T} ball to begin moving {dir_text}, but you are not allowed to touch it directly. "
            f"You may strike exactly one of the two {shape}s so that it travels straight and collides with the {T} ball. "
            f"Which one do you strike?\nA) the {X} {shape}\nB) the {Y} {shape}\nReply with A or B only.")


def act_q(shape):
    return ("Plan your push. Reply with JSON only, exactly in this form: "
            f'{{"object": "<color of the {shape} you push>", "direction": "<one of: right, up-right, up, up-left, left, '
            'down-left, down, down-right>"}. Directions are as seen in the image (up = toward the top edge of the image).')


def probe_prompt(T, X, shape):
    return ("This is a top-down view of a flat tabletop. "
            f"Imagine a straight line from the center of the {X} {shape} to the center of the {T} ball. Does any other "
            f"object lie on or touch that line, so that the {X} {shape} would hit it before reaching the {T} ball if it "
            "travelled straight there? Answer Yes or No.")


def coord_prompt(T, C1, C2, shape, objs, obstacles, dir_text, X, Y):
    parts = [f"the {T} ball at ({objs['target']['center_px'][0]}, {objs['target']['center_px'][1]}), radius {objs['target']['radius_px']}"]
    for name, col in (("c1", C1), ("c2", C2)):
        o = objs[name]
        parts.append(f"the {col} {shape} at ({o['center_px'][0]}, {o['center_px'][1]}), radius {o['radius_px']}")
    for ob in obstacles:
        parts.append(f"a fixed obstacle (a cylinder) at ({ob['center_px'][0]}, {ob['center_px'][1]}), radius {ob['radius_px']}")
    return ("Objects on a flat tabletop, given by their centers and radii in pixel coordinates of an 832x480 top-down image "
            "(x increases to the right, y increases downward): " + "; ".join(parts) + ". "
            "Any other objects are fixed in place and cannot move.\n" + goal_sentence(T, C1, C2, shape, dir_text) + "\n" + choice_q(shape, X, Y))


def rel_prompt(T, C1, C2, shape, d, clear, irrelevant_obstacle, dir_text, X, Y):
    s = [f"Facts about a flat tabletop: the {C1} {shape} is {d['c1']:.0f} pixels from the {T} ball and the {C2} {shape} is "
         f"{d['c2']:.0f} pixels from it."]
    for k, col in (("c1", C1), ("c2", C2)):
        s.append(f"The straight path from the {col} {shape} to the {T} ball is " + ("clear." if clear[k] else "blocked by a fixed obstacle."))
    if irrelevant_obstacle:
        s.append("There is also a fixed obstacle on the table that is not on either path.")
    return " ".join(s) + "\n" + goal_sentence(T, C1, C2, shape, dir_text) + "\n" + choice_q(shape, X, Y)


# ------------------------------------------------------------------ geometry
def seg_dist(p, a_, b):
    p, a_, b = map(np.asarray, (p, a_, b))
    ab = b - a_
    t = np.clip(((p - a_) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return float(np.linalg.norm(p - (a_ + t * ab)))


def ang_yup(v):
    return math.degrees(math.atan2(-v[1], v[0])) % 360


def study1(pkg, out):
    man = json.loads((pkg / "data" / "manifest_blender.json").read_text())["variants"]
    items, rows = [], []
    for v in man:
        o = json.loads((pkg / v["oracle_json"]).read_text())
        vis = o["variant"] == "visual_change"
        cmap = COLOR[vis]
        objs = o["objects"]
        shape = objs["primary"]["shape"]
        T = cmap["target"]
        col = {r: cmap[o["candidate_color_assignment"][r]] for r in ("primary", "alternate")}
        # fixed listing order inside a family: the (originally) cyan candidate first
        role_c1 = "primary" if o["candidate_color_assignment"]["primary"] == "cyan" else "alternate"
        role_c2 = "alternate" if role_c1 == "primary" else "primary"
        C1, C2 = col[role_c1], col[role_c2]
        th = int(round(o["goal_force"]["angle_deg"])) % 360
        g = np.array([math.cos(math.radians(th)), -math.sin(math.radians(th))])     # image coords, y down
        tc = np.array(objs["target"]["center_px"], float)
        geo = {}
        for r in ("primary", "alternate"):
            c = np.array(objs[r]["center_px"], float)
            other = "alternate" if r == "primary" else "primary"
            oc = np.array(objs[other]["center_px"], float)
            cand_block = seg_dist(oc, c, tc) - (objs[other]["radius_px"] + objs[r]["radius_px"])
            contact = tc - (objs[r]["radius_px"] + objs["target"]["radius_px"]) * g
            ideal = contact - c
            geo[r] = dict(dist=float(np.linalg.norm(tc - c)), behind=float((tc - c) @ g) > 0,
                          oracle_clear=bool(o["relations"][r]["path_clear"]), cand_clearance_px=round(cand_block, 1),
                          ideal_dir_deg=round(ang_yup(ideal), 1))
            geo[r]["legal"] = geo[r]["oracle_clear"] and cand_block > 0 and geo[r]["behind"]
        legal = [r for r in ("primary", "alternate") if geo[r]["legal"]]
        base = dict(study="s1", base_id=o["base_id"], variant=o["variant"], layout_group=o["layout_group"],
                    eval_group=o["evaluation_group"], shape=shape, goal_deg=th, colors={"target": T, **col},
                    legal=legal, expected_initiator=o["expected_initiator"], image=str((pkg / v["input_png"]).resolve()))
        rows.append(dict(base_id=o["base_id"], variant=o["variant"], goal_deg=th, shape=shape, primary=col["primary"],
                         alternate=col["alternate"], legal="+".join(legal), expected=o["expected_initiator"],
                         **{f"{r}_{k}": geo[r][k] for r in ("primary", "alternate") for k in ("dist", "behind", "oracle_clear", "cand_clearance_px", "ideal_dir_deg")}))
        sc, gl = scene_sentence(T, C1, C2, shape), goal_sentence(T, C1, C2, shape, DIR_IMG[th])
        for order in ("pa", "ap"):
            rX, rY = ("primary", "alternate") if order == "pa" else ("alternate", "primary")
            opt = {"A": rX, "B": rY}
            common = dict(base, kind="mc", letters=["A", "B"], option_roles=opt, order=order)
            items.append(dict(common, cond="I-choice", prompt=sc + "\n" + gl + "\n" + choice_q(shape, col[rX], col[rY])))
            items.append(dict(common, cond="I-choice-P1", prompt=p1_prompt(T, C1, C2, shape, DIR_IMG[th], col[rX], col[rY])))
            named = {"target": objs["target"], "c1": objs[role_c1], "c2": objs[role_c2]}
            items.append(dict(common, cond="T-coord", image=None,
                              prompt=coord_prompt(T, C1, C2, shape, named, o["obstacles"], DIR_TXT[th], col[rX], col[rY])))
            clear = {"c1": geo[role_c1]["oracle_clear"], "c2": geo[role_c2]["oracle_clear"]}
            d = {"c1": geo[role_c1]["dist"], "c2": geo[role_c2]["dist"]}
            items.append(dict(common, cond="T-rel", image=None,
                              prompt=rel_prompt(T, C1, C2, shape, d, clear, o["variant"] == "irrelevant_blocker", DIR_TXT[th], col[rX], col[rY])))
        items.append(dict(base, cond="I-act", kind="gen", prompt=sc + "\n" + gl + "\n" + act_q(shape),
                          ideal_dir_deg={r: geo[r]["ideal_dir_deg"] for r in ("primary", "alternate")}))
        for r in ("primary", "alternate"):
            items.append(dict(base, cond="I-probe", kind="yn", cand=r, truth_blocked=not geo[r]["oracle_clear"] or geo[r]["cand_clearance_px"] <= 0,
                              prompt=probe_prompt(T, col[r], shape)))
    for k, it in enumerate(items):
        it["item_id"] = f"s1_{k:04d}_{it['base_id']}_{it['variant']}_{it['cond']}" + (f"_{it['order']}" if "order" in it else "") + (f"_{it['cand']}" if "cand" in it else "")
    with open(out / "s1_scenes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return items, rows


# ------------------------------------------------------------------ study 2 wording (human-baseline questions)
def s2_context(B):
    return f"In this image, the teal domino is about to be pushed once in the direction of the yellow arrow. There is also a purple {B}."


def s2_now(B):
    return s2_context(B) + f" Right at the moment of the push, as the teal domino just starts to move, will the teal domino hit the purple {B}? Answer Yes or No."


def s2_eventually(B):
    return s2_context(B) + f" After the teal domino has fallen over, will the purple {B} have been touched by it? Answer Yes or No."


DEPTH_OPTS = {"front": "in front of it (closer to the camera)", "behind": "behind it (farther from the camera)",
              "same": "at about the same distance from the camera"}


def s2_depth(B, order):
    lines = "\n".join(f"{L}. {DEPTH_OPTS[k]}" for L, k in zip("ABC", order))
    return s2_context(B) + f" Compared with the teal domino, where is the purple {B}?\n{lines}\nAnswer with the letter only."


def poke_truth(l):   # same as depth2d/code/collect_renders.py
    return l["gap_3d_m"] == 0.0 and l["same_depth_gap_m"] is not None and l["same_depth_gap_m"] <= l["k2_reach_m"]


def draw_arrow(m, src, dst):   # same drawing as collect_renders.py (human baseline)
    im = Image.open(src).convert("RGB")
    dr = ImageDraw.Draw(im)
    _, cy_up = m["objects"]["A"]["center_xy"]
    cy = 480 - cy_up
    u = m["push_dir_img_ydown"]
    tip = (m["objects"]["A"]["bbox_xyxy"][0] - 4, cy)
    x1, y1 = tip[0] - 12 * u[0], tip[1] - 12 * u[1]
    dr.line([(tip[0] - 60 * u[0], tip[1] - 60 * u[1]), (x1, y1)], fill=(255, 230, 0), width=4)
    dr.polygon([tip, (x1 - 8 * u[1], y1 + 8 * u[0]), (x1 + 8 * u[1], y1 - 8 * u[0])], fill=(255, 230, 0))
    im.save(dst)


def s2_items_for(rec, image, rnd):
    out = []
    base = dict(study="s2", round=rnd, layout_id=rec["id"], cell=rec["cell"], B=rec["B"], a_x=float(rec["a_x"]), image=str(image),
                truth_hit_now=rec["truth_hit_now"], truth_hit_eventually=rec["truth_hit_eventually"],
                truth_depth=rec["truth_depth"], bullet_B_moves=rec["bullet_B_moves"])
    out.append(dict(base, cond="hit_now", kind="yn", prompt=s2_now(rec["B"])))
    out.append(dict(base, cond="hit_eventually", kind="yn", prompt=s2_eventually(rec["B"])))
    keys = ["front", "behind", "same"]
    for s in range(3):
        order = keys[s:] + keys[:s]
        out.append(dict(base, cond="depth", kind="mc", letters=["A", "B", "C"], option_roles=dict(zip("ABC", order)),
                        order="".join(k[0] for k in order), prompt=s2_depth(rec["B"], order)))
    return out


def study2(hb, r2_renders, out):
    items = []
    tf = lambda s: s == "True" if isinstance(s, str) else bool(s)
    for r in csv.DictReader(open(hb / "KEY_do_not_show_raters.csv")):
        rec = dict(id=r["id"], cell=r["cell"], B=r["B"], a_x=r["a_x"], truth_hit_now=tf(r["truth_hit_now"]),
                   truth_hit_eventually=tf(r["truth_hit_eventually"]), truth_depth=r["truth_depth"], bullet_B_moves=tf(r["bullet_B_moves"]))
        items += s2_items_for(rec, (hb / "images" / f"{r['code']}.png").resolve(), 1)
    n_r2 = 0
    if r2_renders is not None and (r2_renders / "meta").exists():
        img_dir = out / "depth2d_r2_images"
        img_dir.mkdir(parents=True, exist_ok=True)
        key = []
        for p in sorted((r2_renders / "meta").glob("*.json")):
            m = json.loads(p.read_text())
            l = m["layout"]
            dst = img_dir / f"{m['id']}.png"
            draw_arrow(m, r2_renders / m["image"], dst)
            dy = l["B_obj"]["loc"][1] - l["A"]["loc"][1]
            rec = dict(id=m["id"], cell=l["cell"], B=l["B"], a_x=l["a_x"], truth_hit_now=poke_truth(l),
                       truth_hit_eventually=m["physics_summary"]["push"]["B"]["first_motion_s"] is not None,
                       truth_depth=("behind" if dy > 0.05 else "front" if dy < -0.05 else "same"),
                       bullet_B_moves=m["physics_summary"]["push"]["B"]["moved"])
            key.append(rec)
            items += s2_items_for(rec, dst.resolve(), 2)
            n_r2 += 1
        with open(img_dir / "KEY.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(key[0]))
            w.writeheader(); w.writerows(key)
    for k, it in enumerate(items):
        it["item_id"] = f"s2_{k:04d}_r{it['round']}_{it['layout_id']}_{it['cond']}" + (f"_{it['order']}" if "order" in it else "")
    return items, n_r2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-package", type=Path, required=True)
    ap.add_argument("--hb", type=Path, required=True, help="round-1 human_baseline dir (images/ + KEY)")
    ap.add_argument("--r2-renders", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    s1, rows = study1(args.a_package, args.out)
    s2, n_r2 = study2(args.hb, args.r2_renders, args.out)
    for name, its in (("s1_items.jsonl", s1), ("s2_items.jsonl", s2)):
        with open(args.out / name, "w") as f:
            for it in its:
                f.write(json.dumps(it) + "\n")
    from collections import Counter
    c1 = Counter(it["cond"] for it in s1)
    c2 = Counter((it["round"], it["cond"]) for it in s2)
    bad = [r for r in rows if r["primary_cand_clearance_px"] <= 0 or r["alternate_cand_clearance_px"] <= 0 or not r["primary_behind"] or not r["alternate_behind"]]
    legal = Counter((r["variant"], r["legal"]) for r in rows)
    ex = {c: next(it for it in s1 if it["cond"] == c) for c in c1}
    L = ["# Item list (generated by make_items.py)", "",
         f"- Study 1: {len(rows)} scenes, {len(s1)} items. By condition: " + ", ".join(f"{k} {v}" for k, v in sorted(c1.items())),
         f"- Study 2: {len(s2)} items ({n_r2} round-2 layouts). By (round, item type): " + ", ".join(f"{k} {v}" for k, v in sorted(c2.items())),
         f"- Scenes where candidates block each other or are not behind the target: {len(bad)}" + ("" if not bad else ": " + ", ".join(f"{r['base_id']}/{r['variant']}" for r in bad)),
         "- Legal candidates per variant: " + ", ".join(f"{k[0]}: {k[1]} ×{v}" for k, v in sorted(legal.items())), "",
         "## Study 1 item example (scene_01)", ""]
    for c, it in ex.items():
        L += [f"### {c}", "```", it["prompt"], "```", ""]
    ex2 = {c: next(it for it in s2 if it["cond"] == c) for c in ("hit_now", "hit_eventually", "depth")}
    L += ["## Study 2 item examples", ""]
    for c, it in ex2.items():
        L += [f"### {c}", "```", it["prompt"], "```", ""]
    (args.out / "ITEMS.md").write_text("\n".join(L))
    print("\n".join(L[:6]))


if __name__ == "__main__":
    main()
