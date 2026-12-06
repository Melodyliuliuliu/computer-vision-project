#!/usr/bin/env python
"""
Post hoc check (2026-12-06), written while turning cross_model/FINDINGS.md into the paper section.

Question: how much do Goal Force's outputs differ between inputs that describe the SAME physical scenario?
Several factual generations share one first frame (identical md5) and one force; they differ only in how the
(unchanged) factual mass is encoded in the control CSV (no mass token, or a mass token on one object).
Physically their outcomes must be identical, so their differences are a nuisance reference for the edit pairs.

The statistics are exactly those used for the edit pairs in code/cross_model.py:
  - curve difference = mean over all common objects of mean_k |motion_frac_a(k) - motion_frac_b(k)| (21 latent frames)
  - "final outcome changed" = some common, in-crop, non-trigger object differs in gf_will_move
(cross_model_checks.py reported the MAXIMUM |difference| for these groups, which is not comparable with the
edit pairs' MEAN; this script fixes that.)

Also measures how different the mass-edit first frames are (factual vs cf PNG), because FINDINGS §7 claimed
they were byte-identical.

Run from cwm_d/:  .venv/bin/python -I code/cross_model_nuisance.py --out results/1206/cross_model_nuisance
"""
import argparse
import csv
import itertools
import json
import statistics as stt
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FAMILY = {"l_turn_domino_obstacle_course": "l_turn", "straight_domino_line": "straight",
          "ball_drop_stack_collapse": "ball_drop", "simple_platform_collapse": "platform"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwm", type=Path, default=ROOT / "results" / "1203" / "all35")
    ap.add_argument("--objects", type=Path, default=ROOT / "results" / "1203" / "cross_model" / "objects.csv")
    ap.add_argument("--labels", type=Path, default=ROOT / "data" / "causalcascade_inputs_main" / "object_frames_c.csv")
    ap.add_argument("--images", type=Path, default=ROOT / "data" / "causalcascade_inputs_main" / "images")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    md5 = {}
    for jf in sorted((a.cwm / "scenes").glob("*.json")):
        s = json.loads(jf.read_text())
        md5[s["scene"]] = s["file_md5"]
    curves = defaultdict(lambda: defaultdict(dict))
    for r in csv.DictReader(open(a.labels)):
        curves[r["gen_id"]][r["object"]][int(r["k"])] = float(r["motion_frac"])
    obj = defaultdict(dict)
    for r in csv.DictReader(open(a.objects)):
        obj[r["gen"]][r["object"]] = r

    def curve_diff(g, h):
        allc = [o for o in obj[g] if o in obj[h]]
        return float(np.mean([np.mean([abs(curves[g][o][k] - curves[h][o][k]) for k in range(21)]) for o in allc]))

    def outcome_changed(g, h):
        common = [o for o in obj[g] if o in obj[h] and obj[g][o]["role"] != "trigger"
                  and obj[g][o]["in_crop"] == "True" and obj[h][o]["in_crop"] == "True"]
        return sum(obj[g][o]["gf_will_move"] != obj[h][o]["gf_will_move"] for o in common), len(common)

    rows = []
    # 1. nuisance pairs: factual generations with the same first frame (same physical scenario)
    groups = defaultdict(list)
    for g, m in md5.items():
        if g.endswith("__factual"):
            groups[m].append(g)
    for m, gs in groups.items():
        for g, h in itertools.combinations(sorted(gs), 2):
            n_ch, n = outcome_changed(g, h)
            rows.append(dict(kind="same_scenario", family=FAMILY[g.split("__")[0]], a=g, b=h,
                             curve_diff=round(curve_diff(g, h), 4), outcome_changed=n_ch, n_objects=n))
    # 2. edit pairs, recomputed with the same functions (should match cross_model SUMMARY §4)
    for g in sorted(md5):
        if not g.endswith("__cf"):
            continue
        f = g[:-4] + "__factual" if (g[:-4] + "__factual") in md5 else g.split("__")[0] + "__factual"
        n_ch, n = outcome_changed(g, f)
        rows.append(dict(kind="edit_" + g.split("__")[1], family=FAMILY[g.split("__")[0]], a=f, b=g,
                         curve_diff=round(curve_diff(g, f), 4), outcome_changed=n_ch, n_objects=n))

    with open(a.out / "pairs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # 3. mass-edit first frames: factual vs cf
    img_rows = []
    for cf in sorted(a.images.glob("*__mass__*__cf.png")):
        fac = cf.with_name(cf.name.replace("__cf.png", "__factual.png"))
        x = np.asarray(Image.open(fac).convert("RGB")).astype(int)
        y = np.asarray(Image.open(cf).convert("RGB")).astype(int)
        d = np.abs(x - y).max(axis=2)
        img_rows.append((cf.name[:-7], md5.get(fac.stem) == md5.get(cf.stem), d.mean(), np.percentile(d, 99), (d > 30).mean()))

    L = ["# Goal Force：描述同一物理情形的输入之间差多少（事后检查，2026-12-06）", "",
         "- 背景：FINDINGS 第 7 条用“同一张首帧换一种控制信号，曲线最大差达 0.79”说明没有噪声底线。"
         "但那里报的是最大差，编辑对报的是平均差，两者不能直接比较。这里用与编辑对完全相同的统计量重算。",
         "- “同一物理情形”：首帧 md5 相同、力相同的事实场景生成，只差控制 CSV 里是否、在哪个物体上写了（不变的）事实质量。"
         "物理上它们的结果必须相同。",
         "- 统计量同 `code/cross_model.py`：曲线差 = 所有共同物体上 21 帧 |motion_frac 差| 的平均；"
         "“整段结果变了” = 共同的、在裁剪范围内的未被推物体里，至少一个的 gf_will_move 不同。",
         "- 事后分析，不是预注册。", "",
         "## 1. 曲线差和整段结果", "",
         "| 配对 | 对数 | 曲线差：中位数 | 曲线差：范围 | 整段结果变了 |", "|---|---|---|---|---|"]
    kinds = ["same_scenario", "edit_delete", "edit_move", "edit_scale", "edit_mass"]
    label = {"same_scenario": "同一物理情形（只差质量编码）", "edit_delete": "编辑：delete", "edit_move": "编辑：move",
             "edit_scale": "编辑：scale", "edit_mass": "编辑：mass"}
    for k in kinds:
        v = [r for r in rows if r["kind"] == k]
        if not v:
            continue
        cd = [r["curve_diff"] for r in v]
        L.append(f"| {label[k]} | {len(v)} | {stt.median(cd):.3f} | {min(cd):.3f}–{max(cd):.3f} | "
                 f"{sum(r['outcome_changed'] > 0 for r in v)}/{len(v)} |")
    L += ["", "按场景族（同一物理情形）：", "",
          "| 场景族 | 对数 | 曲线差：中位数 | 曲线差：范围 | 整段结果变了 |", "|---|---|---|---|---|"]
    for fam in ["l_turn", "straight", "ball_drop", "platform"]:
        v = [r for r in rows if r["kind"] == "same_scenario" and r["family"] == fam]
        if not v:
            continue
        cd = [r["curve_diff"] for r in v]
        L.append(f"| {fam} | {len(v)} | {stt.median(cd):.3f} | {min(cd):.3f}–{max(cd):.3f} | "
                 f"{sum(r['outcome_changed'] > 0 for r in v)}/{len(v)} |")
    L += ["", "## 2. 质量编辑的首帧（事实 vs 反事实 PNG）", "",
          "| 编辑 | md5 相同 | 平均 |差|（0–255） | p99 | 差 > 30 的像素占比 |", "|---|---|---|---|---|"]
    for name, same, mean, p99, frac in img_rows:
        L.append(f"| {name} | {same} | {mean:.2f} | {p99:.0f} | {frac:.2%} |")
    L += ["", "逐对明细：`pairs.csv`。"]
    (a.out / "NUISANCE.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
