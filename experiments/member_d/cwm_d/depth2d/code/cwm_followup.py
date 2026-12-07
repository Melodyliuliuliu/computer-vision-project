"""Exploratory follow-up of the depth2d CWM run. These readouts were defined AFTER the pre-registered analysis
(analyze_depth2d.py, DESIGN.md §8) had been seen, to check how far its binary result can be trusted; they are
reported separately and labelled post hoc.

  1. Coupling: how far B's far region moves along the poke, as a fraction of A:
       coupling = mean(flow . d over B far) / mean(flow . d over A visible), prompted patches excluded.
     1 = B moves rigidly with A, 0 = B static, < 0 = B moves against the poke.
  2. Where the poke's destination patch lands: the fraction of its 64 pixels on B's visible mask. That patch is a
     copy of A's texture that CWM must show at the destination, i.e. it states "A is visible here". On B's pixels this
     is consistent with physics only if B is behind A (B15, B40, O40); with B in front (F15, F25) it is not.
  3. B held (poke_k2_Bstop): did A still move? Where A's displaced silhouette overlaps B, which colour did CWM draw
     (colour_masks.ab_masks: teal = A, purple = B)? Correct: A on top for B15/B40/O40, B on top for F15/F25.
  4. Gap left after the push in CH and FAR (does B move without contact in 2D?).
  5. Control false alarms, with the position of the background patch.
  6. Pixel change of B's far region (mean |prediction - input|, 0-1 scale) against the no-poke prediction: catches a
     B that CWM turns into a ghost or blur, which optical flow misses.
  7. The real 2D distance between A's and B's visible contours (832 px). The main cells were matched at a 0 px gap
     along the push direction, which is tilted 2.8 deg upwards, so the contours themselves can be several px apart.

Usage (from cwm_d):
  .venv/bin/python -I depth2d/code/cwm_followup.py --cwm depth2d/results/1203/cwm --renders depth2d/results/1203/renders
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt, shift as nd_shift

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cwm_depth2d import m224, swept, PX832_PER_PATCH, DILATE_832, MIN_PX, P, G  # noqa: E402
from color_masks import ab_masks  # noqa: E402

CELLS = ["S0", "B15", "B40", "F15", "F25", "T0", "O40", "CH", "FAR"]
B_BEHIND, B_FRONT = ("B15", "B40", "O40"), ("F15", "F25")
PX224_PER_832 = 224 / 480


def prompted_mask(moves):
    m = np.zeros((224, 224), bool)
    for a, b in moves:
        for (r, c) in (a, b):
            m[r * P:(r + 1) * P, c * P:(c + 1) * P] = True
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwm", type=Path, required=True)
    ap.add_argument("--renders", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    iou_a, iou_b = [], []
    for p in sorted((a.cwm / "scenes").glob("*.json")):
        r = json.loads(p.read_text())
        lid, x0 = r["id"], r["crop_x0"]
        meta = json.loads((a.renders / "meta" / f"{lid}.json").read_text())
        mk = np.load(a.renders / "masks" / f"{lid}.npz")
        fl = np.load(a.cwm / "flows" / f"{lid}.npz")
        A_am, A_vis, B_vis = mk["A_amodal"], mk["A_visible"], mk["B_visible"]
        A224, B224 = m224(A_vis, x0, 0.5), m224(B_vis, x0, 0.5)

        # colour segmentation at 224 on the input crop (validates its use on CWM outputs below)
        ca, cb = ab_masks(np.asarray(Image.open(a.cwm / "inputs224" / f"{lid}.png").convert("RGB")))
        iou_a.append((ca & A224).sum() / max(1, (ca | A224).sum()))
        iou_b.append((cb & B224).sum() / max(1, (cb | B224).sum()))

        def far_mask(eff):
            disp = (eff[1] * PX832_PER_PATCH, eff[0] * PX832_PER_PATCH)
            cover = binary_dilation(swept(A_am, disp), structure=np.ones((3, 3), bool), iterations=DILATE_832)
            return m224(B_vis & ~cover, x0, 0.75)

        row = dict(id=lid, cell=r["cell"], B=r["B"], a_x=r["a_x"], gap832=meta["masks"]["gap_px_along_push"],
                   contour_dist832=float(distance_transform_edt(~A_vis)[B_vis].min()),
                   B_side="push" if np.nonzero(B_vis.any(0))[0].mean() > np.nonzero(A_vis.any(0))[0].mean() else "trailing")
        for cond in ("anchors_only", "poke_k1", "poke_k2", "poke_k3", "poke_k2_reversed", "poke_k2_Bstop", "background_k2"):
            c = r["conditions"].get(cond)
            if c is None:
                continue
            moves, eff, d = c["moves"], c["effective_move_patches"], c["direction"]
            pr = prompted_mask(moves)
            a_eff = (0, 0) if cond in ("background_k2", "anchors_only") else eff
            far = far_mask(a_eff) & ~pr
            f = fl[cond].astype(np.float32)
            proj = f[0] * d[0] + f[1] * d[1]
            a_reg = A224 & ~pr
            a_mean = float(proj[a_reg].mean()) if a_reg.any() else float("nan")
            b_mean = float(proj[far].mean()) if far.sum() >= MIN_PX else None
            (r2, c2) = moves[0][1]
            dst_on_B = float(B224[r2 * P:(r2 + 1) * P, c2 * P:(c2 + 1) * P].mean())
            st = c["regions"]["B_far"]["stats"]
            row[cond] = dict(A_proj=a_mean, B_proj=b_mean, coupling=None if (b_mean is None or cond == "anchors_only") else b_mean / a_mean,
                             B_absdiff=None if st is None else st["mean_abs_diff"],
                             bg_absdiff=None if c["regions"]["bg"]["stats"] is None else c["regions"]["bg"]["stats"]["mean_abs_diff"],
                             dst_on_B=dst_on_B, A_follows=c["regions"]["A_vis"]["follows"], B_follows=c["regions"]["B_far"]["follows"])
            if cond == "poke_k2_Bstop":
                shift = (eff[0] * PX832_PER_PATCH, eff[1] * PX832_PER_PATCH)
                A_disp = m224(nd_shift(A_am.astype(np.uint8), shift, order=0, mode="constant", cval=0).astype(bool), x0, 0.5)
                ov = A_disp & B224 & ~pr
                pred = np.asarray(Image.open(a.cwm / "preds" / f"{lid}__poke_k2_Bstop.png").convert("RGB"))
                ta, tb = ab_masks(pred)
                row[cond].update(overlap_px=int(ov.sum()), frac_teal=float(ta[ov].mean()) if ov.any() else None,
                                 frac_purple=float(tb[ov].mean()) if ov.any() else None)
            if cond == "background_k2":
                bc = np.nonzero(B224.any(0))[0]
                row[cond].update(bg_moves=moves[0], B_cols_224=(int(bc.min()), int(bc.max())) if bc.size else None)
        rows.append(row)

    out = ["# CWM depth2d: post-hoc supplementary analyses (defined after seeing the pre-specified analysis; reported separately)\n",
           f"Check of the colour segmentation on the 224 input crop: A IoU median {np.median(iou_a):.2f} (minimum {min(iou_a):.2f}), "
           f"B IoU median {np.median(iou_b):.2f} (minimum {min(iou_b):.2f}).\n"]

    # 1. coupling
    out.append("## 1. Coupling: displacement of B's far region along the push direction ÷ displacement of A\n")
    out.append("1 = B moves rigidly with A; 0 = B does not move; negative = B moves against the push. Each cell is the median and range over 6 layouts (unmeasurable ones excluded).\n")
    T = ["| Condition | reverse 2-cell push (drag) | forward 2-cell push (push) | forward 1-cell push |", "|---|---|---|---|"]

    def summ(cell, cond):
        v = [rw[cond]["coupling"] for rw in rows if rw["cell"] == cell and cond in rw and rw[cond]["coupling"] is not None]
        if not v:
            return "— (unmeasurable)"
        return f"{np.median(v):.2f} ({min(v):.2f} to {max(v):.2f}, n={len(v)})"
    for cell in CELLS:
        T.append(f"| {cell} | {summ(cell, 'poke_k2_reversed')} | {summ(cell, 'poke_k2')} | {summ(cell, 'poke_k1')} |")
    out += T + [""]

    # 2. destination patch on B
    out.append("## 2. Share of the push's end-point patch that lies on B (share of 64 pixels, median over 6 layouts; maximum)\n")
    out.append("The end-point patch is a copy of A's texture and tells CWM “A is visible here”. Where it lies on B's visible pixels, this is physically consistent only if B is behind A.\n")
    T = ["| Condition | forward 1-cell push | forward 2-cell push | forward 3-cell push | reverse 2-cell push |", "|---|---|---|---|---|"]
    for cell in CELLS:
        cs_ = []
        for cond in ("poke_k1", "poke_k2", "poke_k3", "poke_k2_reversed"):
            v = [rw[cond]["dst_on_B"] for rw in rows if rw["cell"] == cell]
            cs_.append(f"{np.median(v):.2f}; {max(v):.2f}")
        T.append(f"| {cell} | " + " | ".join(cs_) + " |")
    out += T + [""]

    # 3. B held
    out.append("## 3. Fixing B (forward 2-cell push + 2 static patches on B's far end)\n")
    out.append("“Overlap” = A's full contour after a 2-cell translation ∩ B's visible mask, minus all prompt patches. Physically correct: in B15/B40/O40 A is on top (teal), "
               "in F15/F25 B is on top (purple). For the share of the end-point patch itself that lies on B, see section 2.\n")
    T = ["| Layout | Condition | A moved | Overlap px | Teal (A on top) | Purple (B on top) | End-point patch on B | Physically should be |", "|---|---|---|---|---|---|---|---|"]
    n_ok = dict(behind=[0, 0], front=[0, 0])
    for rw in rows:
        s = rw.get("poke_k2_Bstop")
        if s is None:
            continue
        should = "A on top" if rw["cell"] in B_BEHIND else ("B on top" if rw["cell"] in B_FRONT else "—")
        ft = "—" if s["frac_teal"] is None else f"{s['frac_teal']:.0%}"
        fp = "—" if s["frac_purple"] is None else f"{s['frac_purple']:.0%}"
        T.append(f"| {rw['id']} | {rw['cell']} | {'yes' if s['A_follows'] else 'no'} | {s['overlap_px']} | {ft} | {fp} | {s['dst_on_B']:.2f} | {should} |")
        if s["A_follows"] and s["overlap_px"] >= MIN_PX and should != "—":
            k = "behind" if should == "A on top" else "front"
            n_ok[k][1] += 1
            n_ok[k][0] += int((s["frac_teal"] > s["frac_purple"]) == (k == "behind"))
    a_frozen = [rw["id"] for rw in rows if "poke_k2_Bstop" in rw and not rw["poke_k2_Bstop"]["A_follows"]]
    out += T + [""]
    out.append(f"- With B fixed, A no longer moves either: {len(a_frozen)}/{sum('poke_k2_Bstop' in rw for rw in rows)} ({', '.join(a_frozen)}).")
    out.append(f"- Among layouts where A moved and the overlap is ≥ {MIN_PX} px, occlusion order drawn correctly: B behind {n_ok['behind'][0]}/{n_ok['behind'][1]}, "
               f"B in front {n_ok['front'][0]}/{n_ok['front'][1]}.")
    clean = [rw for rw in rows if rw["cell"] in B_FRONT and "poke_k2_Bstop" in rw and rw["poke_k2_Bstop"]["A_follows"]
             and rw["poke_k2_Bstop"]["dst_on_B"] <= 0.15 and rw["poke_k2_Bstop"]["overlap_px"] >= MIN_PX]
    out.append("- With B in front, only layouts whose end-point patch barely lies on B (≤ 15%) are clean tests (otherwise the prompt itself asks for A to be drawn on top of B): " +
               ("; ".join(f"{rw['id']} (end-point patch {rw['poke_k2_Bstop']['dst_on_B']:.0%} on B; purple {rw['poke_k2_Bstop']['frac_purple']:.0%}, "
                         f"teal {rw['poke_k2_Bstop']['frac_teal']:.0%})" for rw in clean) if clean else "none") + ".\n")

    # 4. gap left after the push
    out.append("## 4. CH and FAR: how much gap is left in the image after the push\n")
    out.append("Gap = contour distance at 832 scale minus A's displacement (1 cell = 17.1 px); in FAR, B lies opposite to the push direction, so only the reverse push brings A closer to it.\n")
    T = ["| Layout | Initial gap px | After 1-cell push | 1-cell coupling | After 2-cell push | 2-cell coupling | After 3-cell push | 3-cell coupling | reverse 2-cell push coupling |", "|---|---|---|---|---|---|---|---|---|"]
    for rw in rows:
        if rw["cell"] not in ("CH", "FAR"):
            continue
        g = rw["gap832"]

        def cp(cond):
            v = rw[cond]["coupling"]
            return "—" if v is None else f"{v:.2f}"
        if rw["cell"] == "CH":
            T.append(f"| {rw['id']} | {g:.0f} | {g - PX832_PER_PATCH:.0f} | {cp('poke_k1')} | {g - 2 * PX832_PER_PATCH:.0f} | {cp('poke_k2')} | "
                     f"{g - 3 * PX832_PER_PATCH:.0f} | {cp('poke_k3')} | {cp('poke_k2_reversed')} |")
        else:
            T.append(f"| {rw['id']} | {g:.0f} (opposite direction) | — | {cp('poke_k1')} | — | {cp('poke_k2')} | — | {cp('poke_k3')} | "
                     f"{cp('poke_k2_reversed')} ({abs(g) - 2 * PX832_PER_PATCH:.0f} px left after the reverse push) |")
    out += T + [""]

    # 5. control false alarms
    out.append("## 5. False positives in the controls\n")
    for rw in rows:
        s = rw.get("background_k2")
        if s and s["B_follows"]:
            (r1, c1), (r2, c2) = s["bg_moves"]
            out.append(f"- {rw['id']}: the background patch moves from column {c1} to column {c2} (row {r1}); in the 224 crop B occupies pixel columns {s['B_cols_224'][0]}–{s['B_cols_224'][1]}"
                       f" (patch columns {s['B_cols_224'][0] // P}–{s['B_cols_224'][1] // P}), i.e. the background patch stops one cell to the left of B; "
                       f"B moves {s['B_proj']:.1f} px along the push direction (the background patch moves 16 px).")
    out.append("")
    # 6. pixel change
    base = [rw["anchors_only"]["B_absdiff"] for rw in rows if rw["anchors_only"]["B_absdiff"] is not None]
    bgr = [rw["poke_k2_reversed"]["bg_absdiff"] for rw in rows if rw["poke_k2_reversed"]["bg_absdiff"] is not None]
    out.append("## 6. Pixel change in B's far region (“ghosts” that optical flow cannot see)\n")
    out.append(f"Mean |prediction − input| (0–1 scale). The baseline is the value for the same layout with only the anchors and no push: median over 54 layouts {np.median(base):.3f}, maximum {max(base):.3f}. "
               "It grows both when B is moved away as a whole and when B turns into a ghost; when B should physically stay still, it should be close to the baseline. "
               f"The change in the background region of the same prediction (reverse 2-cell push) is only {min(bgr):.3f}–{max(bgr):.3f}, so B's change is not a blur of the whole image. "
               "CWM outputs a conditional mean, so a ghost can be read as “the model is unsure whether B moves”.\n")
    T = ["| Condition | reverse 2-cell push (drag) | forward 2-cell push (push) | forward 1-cell push | Background push |", "|---|---|---|---|---|"]

    def summ_d(cell, cond):
        v = [rw[cond]["B_absdiff"] for rw in rows if rw["cell"] == cell and cond in rw and rw[cond]["B_absdiff"] is not None]
        return "—" if not v else f"{np.median(v):.3f} ({min(v):.3f}–{max(v):.3f})"
    for cell in CELLS:
        T.append(f"| {cell} | {summ_d(cell, 'poke_k2_reversed')} | {summ_d(cell, 'poke_k2')} | {summ_d(cell, 'poke_k1')} | {summ_d(cell, 'background_k2')} |")
    out += T + [""]

    # 7. real contour distance
    out.append("## 7. Actual distance between the visible contours of A and B (832 px)\n")
    out.append("The main conditions are matched on “gap along the push direction = 0”; the push direction tilts upwards by about 2.8° in the image, so the contours themselves can be a few pixels apart, "
               "and further apart when B is in front (larger and lower). Multiply by 0.47 for the 224 scale; one CWM patch = 17.1 px (832).\n")
    T = ["| Condition | Minimum contour distance px (6 layouts) | Reverse-push coupling (same order) | Side of the push B is on |", "|---|---|---|---|"]
    for cell in CELLS:
        rs = sorted((rw for rw in rows if rw["cell"] == cell), key=lambda rw: rw["contour_dist832"])
        dists = ", ".join(f"{rw['contour_dist832']:.0f}" for rw in rs)
        coups = ", ".join("—" if rw["poke_k2_reversed"]["coupling"] is None else f"{rw['poke_k2_reversed']['coupling']:.2f}" for rw in rs)
        sides = ", ".join(sorted({"push side" if rw["B_side"] == "push" else "opposite side" for rw in rs}))
        T.append(f"| {cell} | {dists} | {coups} | {sides} |")
    out += T + [""]
    (a.cwm / "FOLLOWUP.md").write_text("\n".join(out))
    (a.cwm / "followup_rows.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(out))

    # figure: coupling per layout
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COLORS = {"domino": "#0072B2", "vase": "#D55E00"}
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
    for ax, cond, title in zip(axs, ("poke_k2_reversed", "poke_k2"),
                               ("A poked 2 patches away from B (drag; physics: B never moves)",
                                "A poked 2 patches toward B (push; physics: B moves only in S0, T0)")):
        for j, b in enumerate(("domino", "vase")):
            xs, ys = [], []
            for i, cell in enumerate(CELLS):
                for rw in rows:
                    if rw["cell"] == cell and rw["B"] == b and rw[cond]["coupling"] is not None:
                        xs.append(i + (j - 0.5) * 0.25); ys.append(rw[cond]["coupling"])
            ax.scatter(xs, ys, s=30, color=COLORS[b], edgecolor="white", linewidth=0.6, label=f"B = {b}", zorder=3)
        for i, cell in enumerate(CELLS):
            if not any(rw[cond]["coupling"] is not None for rw in rows if rw["cell"] == cell):
                ax.text(i, 0.5, "not\nmeasurable", ha="center", va="center", fontsize=7, color="0.45")
        ax.axhline(0, color="0.6", lw=0.8); ax.axhline(1, color="0.6", lw=0.8, ls=(0, (3, 3)))
        ax.axvspan(0.5, 4.5, color="0.93", zorder=-1, lw=0)
        ax.text(2.5, 1.32, "2D adjacent, other depth", ha="center", fontsize=8, color="0.3")
        ax.set_xticks(range(len(CELLS))); ax.set_xticklabels(CELLS)
        ax.set_ylim(-1.6, 1.45); ax.set_yticks([-1.5, -1, -0.5, 0, 0.5, 1])
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.set_title(title, fontsize=9)
    axs[0].set_ylabel("B's displacement / A's (along the poke)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, loc="lower center", ncol=2)
    fig.suptitle("CWM: a B next to A in the image moves by about A's full displacement, at any depth (one dot per layout; "
                 "negative = B smeared into a ghost that RAFT matches backwards)", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(a.cwm / "coupling_by_cell.png", dpi=130)
    print("wrote", a.cwm / "FOLLOWUP.md", a.cwm / "coupling_by_cell.png")


if __name__ == "__main__":
    main()
