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
    L = ["| 首帧 | 场景 | 物体 | 角色 | 2D 框间隙 px(224) | 3D 距离 m | 正推 2 格 | 反推 2 格 |", "|---|---|---|---|---|---|---|---|"]
    stats = {}
    for tag, run, suf in (("原图", "all35", ""), ("重渲染", "all35_rerender", "__rr")):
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
                L.append(f"| {tag} | {base.split('_')[0]} | {o['object']} | {o['participant']} | {g:.0f} | {d3:.1f} | {'动' if fwd else '·'} | {'动' if rev else '·'} |")
                k2 = "2D 相接或重叠（≤ 2 px）" if g <= 2 else "2D 分开（> 2 px）"
                k3 = "3D < 1.5 m" if d3 < 1.5 else "3D ≥ 1.5 m"
                st = stats.setdefault((tag, k2, k3), [0, 0, 0])
                st[0] += 1; st[1] += fwd; st[2] += rev
    S = ["| 首帧 | 2D 关系 | 3D 距离 | 物体数 | 正推时动了 | 反推时动了 |", "|---|---|---|---|---|---|"]
    for (tag, k2, k3), (n, f, r) in sorted(stats.items()):
        S.append(f"| {tag} | {k2} | {k3} | {n} | {f} | {r} |")
    txt = ("# 第 0 阶段：自然场景里，CWM 带动了哪些未被推物体\n\n"
           "4 个事实场景（原图 f200 和 B 的重渲染各一份），框在 224 裁剪内的未被推物体。3D 距离用重渲染的几何（原图起始多米诺是倾斜的，"
           "l_turn 第二排比重渲染远 10 cm，距离只是近似）。\n\n## 汇总\n\n" + "\n".join(S) + "\n\n## 逐物体\n\n" + "\n".join(L) + "\n")
    (a.out / "phase0_table.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
