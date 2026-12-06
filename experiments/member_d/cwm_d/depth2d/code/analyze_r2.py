"""Pre-registered analysis of depth2d round 2 (DESIGN.md §15, written before the run).

Readouts per layout (definitions as in cwm_followup.py, so round 1 and round 2 are comparable):
  B_follows  binary readout of B's far region (flow rule, MIN_PX), from the CWM scene JSON
  coupling   mean(flow . d over B far) / mean(flow . d over A visible), prompted patches excluded
  B_absdiff  pixel change of B's far region; compared with the no-poke prediction (ghosting check)
Tests (6 units = 3 A positions x 2 B types; pairs = same unit): exact McNemar for binary readouts, exact Wilcoxon
signed-rank for coupling.

Usage (from cwm_d):
  .venv/bin/python -I depth2d/code/analyze_r2.py --cwm depth2d/results/1203/r2/cwm --renders depth2d/results/1203/r2/renders
Writes RESULTS_R2.md, r2_rows.json and coupling_r2.png into --out (default --cwm).
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.ndimage import binary_dilation, distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cwm_depth2d import m224, swept, PX832_PER_PATCH, DILATE_832, MIN_PX, P  # noqa: E402
from cwm_followup import prompted_mask  # noqa: E402

CELLS = ["d0_3", "B15_3", "B40_3", "F15_3", "F25_3", "d0_55", "B15_55", "B40_55", "F15_55", "F25_55",
         "B15_9", "B15_17", "B15_34", "O40p"]
DEPTH3 = ["d0_3", "B15_3", "B40_3", "F15_3", "F25_3"]
DEPTH55 = ["d0_55", "B15_55", "B40_55", "F15_55", "F25_55"]
SWEEP = [("B15_3", 3), ("B15_9", 9), ("B15_17", 17), ("B15_34", 34), ("B15_55", 55)]
CONDS = ("anchors_only", "poke_k1", "poke_k2", "poke_k2_reversed", "background_k2")
COLORS = {"domino": "#0072B2", "vase": "#D55E00"}            # Okabe-Ito, same as round-1 figures


def poke_truth(l):   # as collect_renders.py: a k=2 poke reaches B within the CWM horizon
    return l["gap_3d_m"] == 0.0 and l["same_depth_gap_m"] is not None and l["same_depth_gap_m"] <= l["k2_reach_m"]


def mcnemar(b, c):
    return 1.0 if b + c == 0 else min(1.0, 2 * stats.binom.cdf(min(b, c), b + c, 0.5))


def wilcox_exact(x, y):
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[np.abs(d) > 1e-12]
    if len(d) == 0:
        return 1.0
    return float(stats.wilcoxon(d, zero_method="wilcox", method="exact").pvalue)


def rows_from(cwm, renders):
    rows = []
    for p in sorted((cwm / "scenes").glob("*.json")):
        r = json.loads(p.read_text())
        lid, x0 = r["id"], r["crop_x0"]
        meta = json.loads((renders / "meta" / f"{lid}.json").read_text())
        mk = np.load(renders / "masks" / f"{lid}.npz")
        fl = np.load(cwm / "flows" / f"{lid}.npz")
        A_am, A_vis, B_vis = mk["A_amodal"], mk["A_visible"], mk["B_visible"]
        A224 = m224(A_vis, x0, 0.5)
        l = meta["layout"]
        ps = meta["physics_summary"]
        row = dict(id=lid, cell=r["cell"], B=r["B"], a_x=r["a_x"], unit=(r["a_x"], r["B"]),
                   contour_layout=l.get("contour_dist_px"), contour_mask=float(distance_transform_edt(~A_vis)[B_vis].min()),
                   B_occluded=meta["masks"]["B_occluded_frac"], truth_150ms=poke_truth(l), bullet_B_moves=ps["push"]["B"]["moved"],
                   static_ok=not (ps["no_push"]["A"]["moved"] or ps["no_push"]["B"]["moved"]))

        def far_mask(eff):
            disp = (eff[1] * PX832_PER_PATCH, eff[0] * PX832_PER_PATCH)
            cover = binary_dilation(swept(A_am, disp), structure=np.ones((3, 3), bool), iterations=DILATE_832)
            return m224(B_vis & ~cover, x0, 0.75)

        for cond in CONDS:
            c = r["conditions"].get(cond)
            if c is None:
                continue
            moves, eff, d = c["moves"], c["effective_move_patches"], c["direction"]
            pr = prompted_mask(moves)
            far = far_mask((0, 0) if cond in ("background_k2", "anchors_only") else eff) & ~pr
            f = fl[cond].astype(np.float32)
            proj = f[0] * d[0] + f[1] * d[1]
            a_reg = A224 & ~pr
            a_mean = float(proj[a_reg].mean()) if a_reg.any() else float("nan")
            b_mean = float(proj[far].mean()) if far.sum() >= MIN_PX else None
            bf = c["regions"]["B_far"]
            st = bf["stats"]
            row[cond] = dict(B_follows=(bf["follows"] if bf.get("n_px", 0) >= MIN_PX else None),
                             A_follows=c["regions"]["A_vis"]["follows"],
                             coupling=None if (b_mean is None or cond in ("anchors_only", "background_k2")) else b_mean / a_mean,
                             B_proj_px=b_mean, B_absdiff=None if st is None else st["mean_abs_diff"],
                             bg_absdiff=None if c["regions"]["bg"]["stats"] is None else c["regions"]["bg"]["stats"]["mean_abs_diff"])
        rows.append(row)
    return rows


def cell_vals(rows, cell, cond, key):
    return {r["unit"]: r[cond][key] for r in rows if r["cell"] == cell and cond in r and r[cond][key] is not None}


def rate(rows, cell, cond):
    v = list(cell_vals(rows, cell, cond, "B_follows").values())
    return sum(v), len(v)


def paired_binary(rows, c1, c2, cond):
    a, b = cell_vals(rows, c1, cond, "B_follows"), cell_vals(rows, c2, cond, "B_follows")
    u = sorted(set(a) & set(b))
    n10 = sum(a[k] and not b[k] for k in u)
    n01 = sum(b[k] and not a[k] for k in u)
    return n10, n01, len(u), mcnemar(n10, n01)


def paired_coupling(rows, c1, c2, cond):
    a, b = cell_vals(rows, c1, cond, "coupling"), cell_vals(rows, c2, cond, "coupling")
    u = sorted(set(a) & set(b))
    x, y = [a[k] for k in u], [b[k] for k in u]
    return dict(n=len(u), med1=float(np.median(x)) if x else float("nan"), med2=float(np.median(y)) if y else float("nan"),
                n_lower=sum(xi < yi for xi, yi in zip(x, y)), p=wilcox_exact(x, y) if len(u) >= 2 else float("nan"))


def med_range(v):
    v = [x for x in v if x is not None]
    return "—" if not v else f"{np.median(v):.2f}（{min(v):.2f}…{max(v):.2f}）"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwm", type=Path, required=True)
    ap.add_argument("--renders", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="default: --cwm")
    a = ap.parse_args()
    out = a.out or a.cwm
    out.mkdir(parents=True, exist_ok=True)
    rows = rows_from(a.cwm, a.renders)
    present = [c for c in CELLS if any(r["cell"] == c for r in rows)]
    L = ["# depth2d 第 2 轮：CWM 预先写定的分析（DESIGN.md §15）", "",
         f"布局 {len(rows)} 个；每格 6 个单元（3 个 A 位置 × 2 种 B）。配对检验按单元配对；“—”表示 B 远端区域不足 {MIN_PX} 个像素、不可测。", ""]

    # ---------------------------------------------------------------- validity first
    fa_anch = sum(bool(r["anchors_only"]["B_follows"]) for r in rows if "anchors_only" in r)
    fa_bg = sum(bool(r["background_k2"]["B_follows"]) for r in rows if "background_k2" in r)
    a_fwd = np.mean([r["poke_k2"]["A_follows"] for r in rows])
    a_rev = np.mean([r["poke_k2_reversed"]["A_follows"] for r in rows])
    static = sum(r["static_ok"] for r in rows)
    ok = fa_anch == 0 and fa_bg == 0 and min(a_fwd, a_rev) >= 0.95 and static == len(rows)
    L += ["## 1. 有效性检查", "",
          f"- 只放锚点时 B 误报：{fa_anch}/{len(rows)}；推背景时 B 误报：{fa_bg}/{len(rows)}（判据：都为 0）。",
          f"- A 跟着动：正推 2 格 {100 * a_fwd:.0f}%，反推 2 格 {100 * a_rev:.0f}%（判据 ≥ 95%）。",
          f"- 不推时 A、B 静止：{static}/{len(rows)}（判据：全部）。",
          f"- 结论：{'全部通过' if ok else '有未通过项，下面的结论要降级'}。", ""]

    # ---------------------------------------------------------------- per-cell table
    L += ["## 2. 各格结果", "",
          "| 条件 | 轮廓距离 px（掩码） | 真值：150 ms 内碰到 | 真值：Bullet 整段 B 动 | 反推 2 格 B 跟随 | 反推耦合度 | 正推 2 格 B 跟随 | 正推 1 格 B 跟随 | 正推 1 格耦合度 | 反推像素变化 ÷ 不推 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c in present:
        R = [r for r in rows if r["cell"] == c]
        kd, nd = rate(rows, c, "poke_k2_reversed")
        kp, np_ = rate(rows, c, "poke_k2")
        k1, n1 = rate(rows, c, "poke_k1")
        ratios = [r["poke_k2_reversed"]["B_absdiff"] / r["anchors_only"]["B_absdiff"] for r in R
                  if r["poke_k2_reversed"]["B_absdiff"] and r["anchors_only"]["B_absdiff"]]
        L.append(f"| {c} | {med_range([r['contour_mask'] for r in R])} | {sum(r['truth_150ms'] for r in R)}/{len(R)} | "
                 f"{sum(r['bullet_B_moves'] for r in R)}/{len(R)} | {kd}/{nd} | {med_range([r['poke_k2_reversed']['coupling'] for r in R])} | "
                 f"{kp}/{np_} | {k1}/{n1} | {med_range([r['poke_k1']['coupling'] for r in R])} | {med_range(ratios)} |")
    bg = [r["poke_k2_reversed"]["bg_absdiff"] for r in rows if r["poke_k2_reversed"]["bg_absdiff"] is not None]
    L += ["", f"背景区域的像素变化（反推 2 格）中位数 {np.median(bg):.4f}，可作为“没有变化”的参照。", ""]

    # ---------------------------------------------------------------- H1: depth at 3 px
    L += ["## 3. 预先写定的比较", "", "### 3.1 轮廓距离相同（3 px）时深度有没有作用（反推 2 格）", ""]
    for c2 in ("B40_3", "d0_3"):
        if c2 not in present or "F25_3" not in present:
            continue
        n10, n01, n, p = paired_binary(rows, "F25_3", c2, "poke_k2_reversed")
        pc = paired_coupling(rows, "F25_3", c2, "poke_k2_reversed")
        L.append(f"- F25_3 对 {c2}：二值跟随 McNemar（只有 F25_3 跟随 : 只有 {c2} 跟随）= {n10}:{n01}，{n} 对，p = {p:.3f}；"
                 f"耦合度中位数 {pc['med1']:.2f} 对 {pc['med2']:.2f}，F25_3 更低的对数 {pc['n_lower']}/{pc['n']}，精确 Wilcoxon p = {pc['p']:.3f}。")
    if "F25_3" in present and "B40_3" in present:
        pc = paired_coupling(rows, "F25_3", "B40_3", "poke_k2_reversed")
        m = pc["med1"]
        if m >= 0.8 and pc["p"] >= 0.05:
            v = "第 1 轮 F25 的减弱是 2D 距离造成的（F25_3 中位数 ≥ 0.8，且与 B40_3 差异不显著）"
        elif m < 0.5 and pc["n_lower"] == pc["n"] == 6:
            v = "深度确实起作用（F25_3 中位数 < 0.5，且 6 对都低于 B40_3）"
        else:
            v = "部分作用（两个判据都没满足）"
        L += ["", f"**判定**：{v}。", ""]
        for c in DEPTH3:
            if c in present:
                kd, nd = rate(rows, c, "poke_k2_reversed")
                L.append(f"  - {c}：拖动 {kd}/{nd}，耦合度 {med_range([r['poke_k2_reversed']['coupling'] for r in rows if r['cell'] == c])}")
        L.append("")

    # ---------------------------------------------------------------- H2: push at a distance (55 px, k1 forward)
    L += ["### 3.2 隔空推（55 px，正推 1 格）", ""]
    rates55 = {c: rate(rows, c, "poke_k1") for c in DEPTH55 if c in present}
    for c, (k, n) in rates55.items():
        L.append(f"  - {c}：B 跟着动 {k}/{n}，耦合度 {med_range([r['poke_k1']['coupling'] for r in rows if r['cell'] == c])}")
    for c2 in ("B40_55", "F15_55"):
        if c2 in present and "d0_55" in present:
            n10, n01, n, p = paired_binary(rows, "d0_55", c2, "poke_k1")
            L.append(f"- d0_55 对 {c2}：McNemar {n10}:{n01}，{n} 对，p = {p:.3f}。")
    if len(rates55) == 5:
        fr = {c: k / n if n else float("nan") for c, (k, n) in rates55.items()}
        ks = [k for k, n in rates55.values()]
        if fr["d0_55"] >= 4 / 6 and all(fr[c] <= 1 / 6 for c in DEPTH55[1:]):
            v = "按 3D：只有同深度的 d0_55 被隔空推动"
        elif max(ks) - min(ks) <= 1:
            v = "按 2D：五种深度的比例相同（相差不超过 1 个布局）"
        else:
            v = "介于两者之间（描述）"
        L += ["", f"**判定**：{v}。（“相同”和“只有 d0_55 动”的量化是本脚本给的：相差 ≤ 1 个布局；d0_55 ≥ 4/6 且其余 ≤ 1/6。）", ""]

    # ---------------------------------------------------------------- H3: grouping radius (B15 sweep)
    L += ["### 3.3 分组半径（B15，反推 2 格耦合度随轮廓距离变化，描述性）", ""]
    pts = []
    for c, dpx in SWEEP:
        v = [r["poke_k2_reversed"]["coupling"] for r in rows if r["cell"] == c and r["poke_k2_reversed"]["coupling"] is not None]
        if v:
            kd, nd = rate(rows, c, "poke_k2_reversed")
            pts.append((dpx, float(np.median(v))))
            L.append(f"  - {dpx} px（{c}）：耦合度 {med_range(v)}，拖动 {kd}/{nd}")
    cross = None
    for (d1, m1), (d2, m2) in zip(pts, pts[1:]):
        if m1 >= 0.5 > m2:
            cross = d1 + (m1 - 0.5) / (m1 - m2) * (d2 - d1)
            break
    L += ["", f"中位数降到 0.5 以下的轮廓距离（线性插值）：{'没有降到 0.5 以下' if cross is None else f'{cross:.1f} px（832 尺度；CWM 一个补丁 = {PX832_PER_PATCH:.1f} px）'}。", ""]

    # ---------------------------------------------------------------- H4: O40p
    if "O40p" in present:
        kd, nd = rate(rows, "O40p", "poke_k2_reversed")
        kp, np_ = rate(rows, "O40p", "poke_k2")
        L += ["### 3.4 O40p（后 4 m，被 A 遮住 30%，在推的那一侧；描述性）", "",
              f"- 反推 2 格拖动 {kd}/{nd}，耦合度 {med_range([r['poke_k2_reversed']['coupling'] for r in rows if r['cell'] == 'O40p'])}；"
              f"正推 2 格 {kp}/{np_}。对照 B40_3：拖动 {rate(rows, 'B40_3', 'poke_k2_reversed')[0]}/{rate(rows, 'B40_3', 'poke_k2_reversed')[1]}。", ""]

    out_rows = [{k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()} for r in rows]
    (out / "r2_rows.json").write_text(json.dumps(out_rows, indent=1))
    (out / "RESULTS_R2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # ---------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[2.4, 1]))
    for i, c in enumerate(present):
        for j, b in enumerate(("domino", "vase")):
            v = [r["poke_k2_reversed"]["coupling"] for r in rows if r["cell"] == c and r["B"] == b and r["poke_k2_reversed"]["coupling"] is not None]
            ax1.plot([i + (j - 0.5) * 0.22] * len(v), v, "o", ms=5, color=COLORS[b], alpha=0.85, label=b if i == 0 else None)
        v = [r["poke_k2_reversed"]["coupling"] for r in rows if r["cell"] == c and r["poke_k2_reversed"]["coupling"] is not None]
        if v:
            ax1.hlines(np.median(v), i - 0.34, i + 0.34, color="0.15", lw=1.6, label="median" if i == 0 else None)
    ax1.axhline(0, color="0.6", lw=0.8)
    ax1.set_xticks(range(len(present)), present, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("drag coupling (B far / A)")
    ax1.set_title("CWM reversed k2 poke: how far B is dragged with A", fontsize=10, loc="left")
    ax1.grid(axis="y", color="0.9", lw=0.6); ax1.set_axisbelow(True)
    ax1.legend(fontsize=8, frameon=False, loc="upper right")
    for b in ("domino", "vase"):
        xs, ys = [], []
        for c, dpx in SWEEP:
            for r in rows:
                if r["cell"] == c and r["B"] == b and r["poke_k2_reversed"]["coupling"] is not None:
                    xs.append(r["contour_mask"]); ys.append(r["poke_k2_reversed"]["coupling"])
        ax2.plot(xs, ys, "o", ms=5, color=COLORS[b], alpha=0.85)
    if pts:
        ax2.plot([p[0] for p in pts], [p[1] for p in pts], "-", color="0.15", lw=1.4, label="median by target distance")
    ax2.axhline(0.5, color="0.6", lw=0.8, ls="--")
    ax2.set_xlabel("contour distance A–B (px at 832)")
    ax2.set_title("B 1.5 m behind A: distance sweep", fontsize=10, loc="left")
    ax2.grid(color="0.9", lw=0.6); ax2.set_axisbelow(True)
    ax2.legend(fontsize=8, frameon=False)
    for ax in (ax1, ax2):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "coupling_r2.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
