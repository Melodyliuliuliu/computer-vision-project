"""Post-hoc geometry on A's scenes (no model outputs involved): how precise must a push direction be?

For every variant (13 families x 4 variants) and both candidates (primary, alternate), sweep straight pushes of the
candidate at 0.05-degree steps under the straight-line disc model of make_fp_handoff.py with margin 0 (physical
touching; no friction, spin or table edge). A push "succeeds at tolerance T" if the candidate touches the target
before anything else and the target leaves within T degrees of the goal direction.

Per (variant, candidate) it reports:
  - the total width of the success set and of the "touches the target first" set;
  - the largest contiguous success interval; its half-width is the largest aiming error a planner can afford when it
    aims at the interval centre;
  - whether an N-direction compass (directions k*360/N, 0 = right, 90 = up) has any direction in the success set,
    for N = 8 (our I-act format), 16, 32, 72 and 360.

Usage (from force-physics-research):
  python -I vlm_qa/code/action_precision.py --a-package A_scene_handoff_named \
      --items vlm_qa/items --out vlm_qa/results/1204/action_precision
"""
import argparse, csv, json, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_fp_handoff import ang_diff, straight_push  # noqa: E402

STEP = 0.05
NSTEP = int(round(360 / STEP))
TOLS = (10, 20, 30, 45)
COMPASSES = (8, 16, 32, 72, 360)
VARIANTS = ("factual", "blocked", "irrelevant_blocker", "visual_change")


def runs(mask):
    """Lengths (in steps) of the contiguous True runs of a circular boolean list."""
    n = len(mask)
    if all(mask):
        return [n]
    start = mask.index(False)
    out, cur = [], 0
    for k in range(1, n + 1):
        if mask[(start + k) % n]:
            cur += 1
        elif cur:
            out.append(cur)
            cur = 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-package", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--force", action="store_true", help="write into an existing --out (deterministic; same numbers)")
    args = ap.parse_args()
    legal = {}
    for line in open(args.items / "s1_items.jsonl"):
        it = json.loads(line)
        legal[(it["base_id"], it["variant"])] = set(it["legal"])
    man = json.loads((args.a_package / "data/manifest_blender.json").read_text())["variants"]
    args.out.mkdir(parents=True, exist_ok=args.force)
    rows = []
    for v in sorted(man, key=lambda v: (v["base_id"], VARIANTS.index(v["variant"]))):
        orc = json.loads((args.a_package / v["oracle_json"]).read_text())
        goal = float(next(csv.DictReader(open(args.a_package / v["input_csv"])))["target_indirect_force_angle"])
        objs, obst = orc["objects"], orc["obstacles"]
        for role in ("primary", "alternate"):
            first, err = [], []
            for k in range(NSTEP):
                fc, td = straight_push(objs, obst, role, k * STEP)
                first.append(fc)
                err.append(None if td is None else ang_diff(td, goal))
            hit = [f == "target" for f in first]
            row = dict(base_id=v["base_id"], variant=v["variant"], split=v["split"], candidate=role,
                       legal=role in legal[(v["base_id"], v["variant"])], goal_deg=goal,
                       hit_first_width_deg=round(sum(hit) * STEP, 2),
                       best_target_dir_error_deg="" if not any(hit) else round(min(e for e in err if e is not None), 2))
            for N in COMPASSES:  # directions that touch the target first, whatever the target's direction
                row[f"compass{N}_hitfirst"] = sum(straight_push(objs, obst, role, j * 360 / N)[0] == "target" for j in range(N))
            for T in TOLS:
                ok = [e is not None and e <= T for e in err]
                r = runs(ok)
                row[f"success_width_T{T}"] = round(sum(ok) * STEP, 2)
                row[f"largest_interval_T{T}"] = round(max(r) * STEP, 2) if r else 0.0
                for N in COMPASSES:
                    good = 0
                    for j in range(N):
                        fc, td = straight_push(objs, obst, role, j * 360 / N)
                        good += fc == "target" and ang_diff(td, goal) <= T
                    row[f"compass{N}_T{T}"] = good
            rows.append(row)
    with open(args.out / "precision_rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    L = [r for r in rows if r["legal"]]
    md = ["# A 的场景里，推的方向要多准？（事后几何分析，不涉及任何模型输出）", "",
          f"- 生成：`code/action_precision.py`；逐行数据：`precision_rows.csv`（{len(rows)} 行 = 52 个变体 × 2 个候选）。",
          "- 模型：直线圆盘，余量 0（真正接触才算），不计摩擦、旋转、桌边；与 `make_fp_handoff.py` 同一个函数。",
          f"- 扫描步长 {STEP}°。成功 = 候选球最先碰到红球，且红球出射方向与目标方向相差 ≤ T。",
          "- 最大成功区间的半宽 = 瞄准区间中心时允许的最大方向误差。", ""]
    md += ["## 1. 合法候选的成功区间（度）", "",
           "| 变体 | 合法候选数 | 最先碰到红球：区间总宽 中位数 | T = 20°：最大区间 中位数（最小–最大） | T = 30°：最大区间 中位数（最小–最大） | T = 45°：最大区间 中位数（最小–最大） |",
           "|---|---|---|---|---|---|"]
    for var in VARIANTS:
        S = [r for r in L if r["variant"] == var]
        cell = lambda key: (f"{statistics.median(r[key] for r in S):.1f}（{min(r[key] for r in S):.1f}–"
                            f"{max(r[key] for r in S):.1f}）")
        md.append(f"| {var} | {len(S)} | {statistics.median(r['hit_first_width_deg'] for r in S):.1f} | "
                  f"{cell('largest_interval_T20')} | {cell('largest_interval_T30')} | {cell('largest_interval_T45')} |")
    md += ["", "## 2. N 个方向一档的输出里，有没有一个方向能成功（合法候选中所占比例）", "",
           "| T | " + " | ".join(f"{N} 方向（每档 {360 / N:g}°）" for N in COMPASSES) + " |",
           "|---|" + "---|" * len(COMPASSES)]
    for T in TOLS:
        md.append(f"| {T}° | " + " | ".join(
            f"{sum(r[f'compass{N}_T{T}'] > 0 for r in L)}/{len(L)}" for N in COMPASSES) + " |")
    md.append("| 不限方向，只要最先碰到红球 | " + " | ".join(
        f"{sum(r[f'compass{N}_hitfirst'] > 0 for r in L)}/{len(L)}" for N in COMPASSES) + " |")
    B = [r for r in L if r["variant"] == "blocked"]
    md += ["", "只看 blocked 的替代候选（唯一合法答案；VLM 规划器真正要解的题）：", "",
           "| T | " + " | ".join(f"{N} 方向" for N in COMPASSES) + " |", "|---|" + "---|" * len(COMPASSES)]
    for T in TOLS:
        md.append(f"| {T}° | " + " | ".join(f"{sum(r[f'compass{N}_T{T}'] > 0 for r in B)}/{len(B)}" for N in COMPASSES) + " |")
    md.append("| 不限方向，只要最先碰到红球 | " + " | ".join(
        f"{sum(r[f'compass{N}_hitfirst'] > 0 for r in B)}/{len(B)}" for N in COMPASSES) + " |")
    F = {c: [r for r in rows if r["variant"] == "factual" and r["candidate"] == c] for c in ("primary", "alternate")}
    md += ["", "factual 里原球与替代球的对比（两者都合法；同一族配对）：", "",
           "| 候选 | T = 30°：最大区间 中位数（最小–最大） | 8 方向里能成功（T = 30°） | 8 方向里能最先碰到红球 |", "|---|---|---|---|"]
    for c, S in F.items():
        w30 = [r["largest_interval_T30"] for r in S]
        md.append(f"| {c} | {statistics.median(w30):.1f}（{min(w30):.1f}–{max(w30):.1f}） | "
                  f"{sum(r['compass8_T30'] > 0 for r in S)}/{len(S)} | {sum(r['compass8_hitfirst'] > 0 for r in S)}/{len(S)} |")
    narrower = sum(a["largest_interval_T30"] < p["largest_interval_T30"] for a, p in zip(F["alternate"], F["primary"]))
    md.append(f"\n替代球窗口比原球窄的族：{narrower}/{len(F['primary'])}。")
    md += ["", "## 3. blocked 替代候选，逐族", "",
           "| 场景族 | 目标方向 | 最小可达偏差 | 最先碰到红球：总宽 | T = 20°：最大区间 | T = 30°：最大区间 | 8 方向里能成功的（T = 30°） |",
           "|---|---|---|---|---|---|---|"]
    for r in B:
        md.append(f"| {r['base_id']} | {r['goal_deg']:g}° | {r['best_target_dir_error_deg']}° | {r['hit_first_width_deg']}° | "
                  f"{r['largest_interval_T20']}° | {r['largest_interval_T30']}° | {r['compass8_T30']} |")
    P = [r for r in rows if r["variant"] == "blocked" and r["candidate"] == "primary"]
    md += ["", "## 4. 设计检查：blocked 的原候选是不是真的没有直线解", "",
           "| T | 原候选仍有成功推法的族 |", "|---|---|"]
    for T in TOLS:
        bad = [r["base_id"] for r in P if r[f"success_width_T{T}"] > 0]
        md.append(f"| {T}° | {len(bad)}/{len(P)}" + (f"：{', '.join(bad)}" if bad else "") + " |")
    md.append(f"| 最先碰到红球（不论方向） | {sum(r['hit_first_width_deg'] > 0 for r in P)}/{len(P)} |")
    (args.out / "SUMMARY.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
