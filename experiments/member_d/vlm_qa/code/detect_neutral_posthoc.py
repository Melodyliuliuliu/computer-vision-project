"""POST-HOC diagnostic for DESIGN §14, written 2026-12-05 10:23 AFTER RESULTS_DETECT_NEUTRAL.md (10:21:31) had been read.
Not part of the pre-registration; it does not change the §14 verdicts.

§14 executed 13/13 under the pre-registered §14 label rule, but only 4/13 when its outputs are scored with §13's
exact-word rule: with the neutral prompt the 4B names colours in its own words. This script measures that dependency:
  1. what each true object was called (the box nearest to it, <= 20 px), §13 vs §14;
  2. are the 4B's own colour words faithful to the rendered colours? (mean RGB / lightness / saturation of each
     true ball, by the word it got);
  3. tier sensitivity: §14 blocked execution when the synonym table is cut to tier 0 or to tiers 0-1.

Usage (from force-physics-research):
  python -I vlm_qa/code/detect_neutral_posthoc.py
"""
import collections, colorsys, csv, json, math, re, statistics, sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detect_neutral as dn  # noqa: E402
from detect_plan import load_scene, plan, score  # noqa: E402

A = Path("A_scene_handoff_named")
ITEMS = Path("vlm_qa/items")
OUT = Path("vlm_qa/results/1205/detect_neutral")
TYPE_WORDS = {"ball", "balls", "sphere", "spheres", "cylinder", "cylinders", "puck", "pucks", "disc", "disk", "object", "objects",
              "block", "circle", "coin"}
KIND = {"target": "red ball", "primary": "original ball", "alternate": "alternate ball"}


def colour_part(label):
    ws = [w for w in re.findall(r"[a-z]+", label) if w not in TYPE_WORDS]
    return " ".join(ws) or "(no colour word)"


def disc_rgb(img, c, r):
    px = [img.getpixel((x, y)) for x in range(int(c[0] - r), int(c[0] + r) + 1) for y in range(int(c[1] - r), int(c[1] + r) + 1)
          if math.dist((x, y), c) <= r and 0 <= x < img.width and 0 <= y < img.height]
    return [statistics.mean(p[i] for p in px) for i in range(3)]


def main():
    man = {(v["base_id"], v["variant"]): v for v in json.loads((A / "data/manifest_blender.json").read_text())["variants"]}
    items = {"s13": [json.loads(l) for l in open(ITEMS / "detect_items.jsonl")],
             "s14": [json.loads(l) for l in open(ITEMS / "detect_neutral_items.jsonl")]}
    raws = {"s13": Path("vlm_qa/results/1204/qwen3.5-4b") / dn.RAW13, "s14": Path("vlm_qa/results/1205/qwen3.5-4b") / dn.RAW14}
    names = collections.defaultdict(collections.Counter)    # (src, variant, kind) -> colour words
    balls = []                                                # §14: per true ball, its word and rendered colour
    tiers = {cap: 0 for cap in (0, 1, 2)}
    for src in ("s13", "s14"):
        raw = {json.loads(l)["item_id"]: json.loads(l) for l in open(raws[src])}
        for it in items[src]:
            orc, goal = load_scene(A, man, it)
            dets = dn.parse_dets14(raw[it["item_id"]]["text"])
            tags = dn.tag_boxes(dets, it["colors"])
            truth = [(k, o["center_px"], o["radius_px"]) for k, o in orc["objects"].items()]
            truth += [(o["id"], o["center_px"], o["radius_px"]) for o in orc["obstacles"]]
            img = Image.open(it["image"]).convert("RGB") if src == "s14" else None
            assigned = collections.defaultdict(list)   # true object -> [(distance, label)] of the boxes nearest to it
            for (lab, box), t in zip(dets, tags):
                if t[0] == "ignore":
                    continue
                c = dn.centre_radius(box)[0]
                k, tc, _ = min(truth, key=lambda x: math.dist(c, x[1]))
                if math.dist(c, tc) <= dn.MAXD:
                    assigned[k].append((math.dist(c, tc), lab))
            for k, c, r in truth:
                word = colour_part(min(assigned[k])[1]) if assigned[k] else "(not boxed)"
                kind = "obstacle" if k.startswith("obstacle") else KIND[k]
                names[(src, it["variant"], kind if kind == "obstacle" else f"{kind} ({it['colors'][k]})")][word] += 1
                if img is not None and not k.startswith("obstacle"):
                    rgb = disc_rgb(img, c, 0.5 * r)
                    h, l, s = colorsys.rgb_to_hls(*(v / 255 for v in rgb))
                    balls.append(dict(base_id=it["base_id"], variant=it["variant"], colour=it["colors"][k], word=word,
                                      r=round(rgb[0]), g=round(rgb[1]), b=round(rgb[2]), hue_deg=round(h * 360), lightness=round(l, 2),
                                      saturation=round(s, 2)))
            if src == "s14" and it["variant"] == "blocked":
                full = dn.CLASS_WORDS
                for cap in tiers:
                    dn.CLASS_WORDS = {c: tuple(w if i <= cap else set() for i, w in enumerate(ws)) for c, ws in full.items()}
                    objs, obst = dn.geometry14(dets, dn.tag_boxes(dets, it["colors"]))
                    role, ang, _ = plan(objs, obst, goal, "scan")
                    tiers[cap] += score(orc, goal, role, ang)["success_T30"]
                dn.CLASS_WORDS = full
    with open(OUT / "posthoc_neutral_balls.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(balls[0]))
        w.writeheader()
        w.writerows(balls)
    md = ["# §14 post-hoc diagnosis (not pre-registered)", "",
          "- Written 2026-12-05 10:23, after reading `RESULTS_DETECT_NEUTRAL.md` (generated 10:21:31). Does not change the pre-registered §14 verdict.",
          "- Generated by `code/detect_neutral_posthoc.py`; colour word and rendered colour of every §14 ball: `posthoc_neutral_balls.csv`.", "",
          "## 1. What each real object is called (colour word of the nearest box within ≤ 20 px)", "",
          "| Variant | Object (colour in the task) | §13 listed objects | §14 neutral |", "|---|---|---|---|"]
    kinds = sorted({k[2] for k in names}, key=lambda s: ("red ball" not in s, "original ball" not in s, "alternate ball" not in s, s))
    for var in ("blocked", "irrelevant_blocker"):
        for kind in kinds:
            cells = [", ".join(f"{w} ×{n}" for w, n in names[(src, var, kind)].most_common()) or "—" for src in ("s13", "s14")]
            if any(c != "—" for c in cells):
                md.append(f"| {var} | {kind} | {cells[0]} | {cells[1]} |")
    md += ["", "## 2. Are the §14 colour words faithful to the rendered colours? (every real ball, mean of the pixels within half the radius)", "",
           "| Colour in the task | 4B's word | Count | Mean RGB | Hue ° | Lightness | Saturation |", "|---|---|---|---|---|---|---|"]
    for colour in ("red", "cyan", "orange"):
        for word in sorted({b["word"] for b in balls if b["colour"] == colour}):
            B = [b for b in balls if b["colour"] == colour and b["word"] == word]
            m = lambda k: statistics.mean(b[k] for b in B)  # noqa: E731
            md.append(f"| {colour} | {word} | {len(B)} | ({m('r'):.0f}, {m('g'):.0f}, {m('b'):.0f}) | {m('hue_deg'):.0f} | {m('lightness'):.2f} | {m('saturation'):.2f} |")
    md += ["", "## 3. Sensitivity to the synonym-table tiers (§14 blocked, scan planner, T = 30°)", "",
           f"- Tier 0 only (the original words red / cyan / orange, other rules unchanged): {tiers[0]}/13.",
           f"- Tiers 0–1 only: {tiers[1]}/13.",
           f"- Tiers 0–2 (the pre-registered main rule): {tiers[2]}/13.",
           "- For comparison: scoring the §14 output with the original §13 rule (substring match, no grey-family rule) gives 4/13 (RESULTS_DETECT_NEUTRAL.md §4)."]
    (OUT / "POSTHOC_NEUTRAL.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
