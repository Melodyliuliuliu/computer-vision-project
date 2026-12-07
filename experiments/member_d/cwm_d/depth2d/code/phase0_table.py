"""Phase 0 for the depth2d experiment: in the natural CausalCascade scenes, which unprompted objects does CWM move,
and is that better predicted by 2D adjacency to the pushed object or by 3D distance?

For every unprompted object in the 4 factual scenes (original f200 frames and B's re-render):
  - 2D gap to the trigger: axis-aligned box gap in the 224 crop (negative = boxes overlap)
  - 3D distance to the trigger: distance between object locations (m), from objects_2d.json (re-render geometry)
  - CWM moved (flow on the object's exclusive region; mean >= 1 px, >= 20% moving, cos >= 0.7 with that condition's
    poke) under the forward poke (k=2) and the reversed poke. The reversed poke is the cleaner test of "dragged along":
    under the forward poke, A moves over B's region and the flow there can be A's own motion.

Usage (from cwm_d):
  python -I depth2d/code/phase0_table.py --out depth2d/results/1203
"""
import argparse, csv, json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FACT = ["l_turn_domino_obstacle_course", "straight_domino_line", "ball_drop_stack_collapse", "simple_platform_collapse"]


def box_gap(a, b):
    dx = max(a[0], b[0]) - min(a[2], b[2])
    dy = max(a[1], b[1]) - min(a[3], b[3])
    if dx < 0 and dy < 0:
        return max(dx, dy)                      # overlap: negative, the smaller penetration
    return math.hypot(max(dx, 0), max(dy, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    o2d = json.loads((ROOT / "depth2d" / "data" / "objects_2d_rerender.json").read_text())
    L = ["| First frame | Scene | Object | Role | 2D box gap px(224) | 3D distance m | Forward 2-cell push | Reverse 2-cell push |", "|---|---|---|---|---|---|---|---|"]
    stats = {}
    for tag, run, suf in (("original", "all35", ""), ("re-rendered", "all35_rerender", "__rr")):
        rows = {}
        for r in csv.DictReader(open(ROOT / "results" / "1203" / run / "all35_rows.csv")):
            rows[(r["scene"], r["condition"], r["object"])] = r
        for base in FACT:
            gen = f"{base}__factual{suf}"
            s = json.loads((ROOT / "results" / "1203" / run / "scenes" / f"{gen}.json").read_text())
            tr = next(o for o in s["objects"] if o["is_trigger"] in (True, "True"))
            loc = o2d[f"{base}__factual"]["objects"]
            for o in s["objects"]:
                if o is tr or o["frac_in_crop"] < 0.5:
                    continue
                g = box_gap(tr["box224"], o["box224"])
                d3 = math.dist(loc[tr["object"]]["location"], loc[o["object"]]["location"]) if o["object"] in loc else float("nan")
                fwd = rows.get((gen, "poke_k2", o["key"]), {}).get("moved") == "True"
                rev = rows.get((gen, "poke_k2_reversed", o["key"]), {}).get("moved") == "True"
                L.append(f"| {tag} | {base.split('_')[0]} | {o['object']} | {o['participant']} | {g:.0f} | {d3:.1f} | {'moved' if fwd else '·'} | {'moved' if rev else '·'} |")
                k2 = "2D touching or overlapping (≤ 2 px)" if g <= 2 else "2D apart (> 2 px)"
                k3 = "3D < 1.5 m" if d3 < 1.5 else "3D ≥ 1.5 m"
                st = stats.setdefault((tag, k2, k3), [0, 0, 0])
                st[0] += 1; st[1] += fwd; st[2] += rev
    S = ["| First frame | 2D relation | 3D distance | Objects | Moved under forward push | Moved under reverse push |", "|---|---|---|---|---|---|"]
    for (tag, k2, k3), (n, f, r) in sorted(stats.items()):
        S.append(f"| {tag} | {k2} | {k3} | {n} | {f} | {r} |")
    txt = ("# Phase 0: which unpushed objects CWM moves in the natural scenes\n\n"
           "4 factual scenes (each as the original f200 frame and as B's re-render), unpushed objects whose boxes lie inside the 224 crop. 3D distances use the re-render geometry (in the original the starting domino is tilted, "
           "and the second row of l_turn is 10 cm farther than in the re-render, so the distances are approximate).\n\n## Summary\n\n" + "\n".join(S) + "\n\n## Per object\n\n" + "\n".join(L) + "\n")
    (a.out / "phase0_table.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
