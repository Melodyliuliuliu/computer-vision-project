"""Robustness checks for cross_model.py output (reads objects.csv + all35 scene JSONs + C labels).

1. Duplicate inputs: which of the 35 generations share a byte-identical first frame, and whether
   Goal Force's per-object motion curves are also identical inside each duplicate group.
2. Where the CWM-vs-GF agreement comes from: per-family 2x2 counts (CWM poke_k2 vs GF at trigger onset).
3. Which unprompted objects CWM moves by flow in the factual scenes (2D adjacency vs physical role).

Usage (from cwm_d):
  .venv/bin/python -I code/cross_model_checks.py --out results/1203/cross_model
"""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def kappa(x, y):
    n = len(x)
    if n == 0:
        return float("nan")
    po = sum(p == q for p, q in zip(x, y)) / n
    px, py = sum(x) / n, sum(y) / n
    pe = px * py + (1 - px) * (1 - py)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwm", type=Path, default=ROOT / "results" / "1203" / "all35")
    ap.add_argument("--labels", type=Path, default=ROOT / "data" / "causalcascade_inputs_main" / "object_frames_c.csv")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    R = list(csv.DictReader(open(a.out / "objects.csv")))
    T = lambda v: v == "True"
    L = []

    # 1. duplicate inputs ---------------------------------------------------------------------------
    md5 = {}
    for jf in sorted((a.cwm / "scenes").glob("*.json")):
        s = json.loads(jf.read_text())
        md5[s["scene"]] = s["file_md5"]
    groups = defaultdict(list)
    for g, m in md5.items():
        groups[m].append(g)
    curves = defaultdict(lambda: defaultdict(dict))
    for r in csv.DictReader(open(a.labels)):
        curves[r["gen_id"]][r["object"]][int(r["k"])] = float(r["motion_frac"])
    fac = sorted(g for g in md5 if g.endswith("__factual"))
    L.append(f"## 1. 重复输入：35 个生成里有 {len(groups)} 张互不相同的首帧；14 个事实场景里有 "
             f"{len({md5[g] for g in fac})} 张互不相同")
    for m, gs in sorted(groups.items(), key=lambda t: -len(t[1])):
        if len(gs) < 2:
            continue
        objs = set.intersection(*(set(curves[g]) for g in gs))
        diffs = [max(abs(curves[g][o][k] - curves[gs[0]][o][k]) for o in objs for k in range(21)) for g in gs[1:]]
        L.append(f"- {m[:8]}：{len(gs)} 个生成 {gs}；Goal Force 运动曲线与第一个的最大差 = "
                 + ", ".join(f"{d:.3f}" for d in diffs))
    L.append("")

    # 2. agreement by family ------------------------------------------------------------------------
    nt = [r for r in R if T(r["in_crop"]) and r["role"] != "trigger"]
    L.append("## 2. 一致性来自哪里：按场景族的 2×2（Goal Force = 被推物体开始动时已动；全部 35 个输入）")
    L.append("")
    L.append("| CWM 尺子 | 场景族 | 物体数 | 都动 | 只有 CWM | 只有 GF | 都不动 | Cohen κ |")
    L.append("|---|---|---|---|---|---|---|---|")
    for ck, cname in (("cwm_poke_k2", "像素规则"), ("cwm_flow_poke_k2", "光流")):
        for fam in ["l_turn", "straight", "ball_drop", "platform"]:
            rs = [r for r in nt if r["family"] == fam]
            x = [T(r[ck]) for r in rs]
            y = [T(r["gf_by_trig_onset"]) for r in rs]
            L.append(f"| {cname} | {fam} | {len(rs)} | {sum(p and q for p, q in zip(x, y))} | {sum(p and not q for p, q in zip(x, y))} | "
                     f"{sum(q and not p for p, q in zip(x, y))} | {sum(not p and not q for p, q in zip(x, y))} | {kappa(x, y):.2f} |")
    L.append("")

    # 3. which objects CWM moves by flow (factual) -------------------------------------------------
    L.append("## 3. CWM 按光流推动的未被推物体（14 个事实场景，poke_k2）")
    L.append("")
    L.append("| 生成 | 物体 | 事件图角色 | 框碰被推物体的框 | 距推点 px(224) | 反向推也动 | Goal Force 开始帧 / 被推物体开始帧 |")
    L.append("|---|---|---|---|---|---|---|")
    for r in nt:
        if T(r["is_cf"]) or not T(r["cwm_flow_poke_k2"]):
            continue
        L.append(f"| {r['gen']} | {r['object']} | {r['role']}（{r['participant']}） | {r['touches_trigger_box']} | {r['dist224']} | "
                 f"{r['cwm_flow_poke_k2_reversed']} | {r['gf_onset_k'] or '—'} / {r['gf_trig_onset_k'] or '—'} |")
    L.append("")
    L.append("## 4. Goal Force 在被推物体开始动时就已经动的 later / bystander 物体（14 个事实场景）")
    L.append("")
    L.append("| 生成 | 物体 | 角色 | 框碰被推物体的框 | Goal Force 开始帧 / 被推物体开始帧 |")
    L.append("|---|---|---|---|---|")
    for r in nt:
        if T(r["is_cf"]) or r["role"] not in ("later", "bystander") or not T(r["gf_by_trig_onset"]):
            continue
        L.append(f"| {r['gen']} | {r['object']} | {r['role']} | {r['touches_trigger_box']} | {r['gf_onset_k']} / {r['gf_trig_onset_k']} |")
    (a.out / "CHECKS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
