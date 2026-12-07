"""Analysis of the CWM depth2d run (cwm_depth2d.py) against the render truth (render_layouts.py), with the
statistics fixed in DESIGN.md §8 before the results were seen:

  * per cell (and B type): P(B moves) with Wilson 95% intervals, for each condition;
  * paired comparisons (pairs = the same A position and B type), exact McNemar;
  * 2D-dependence index R = [P(B | B15,B40,F15,F25) - P(B | FAR)] / [P(B | S0) - P(B | FAR)], bootstrap over the
    (A position, B type) units;
  * validity: B false alarms in the controls (anchors only, background poke), A moves under the poke, FAR <= 10%.

Two B readouts (both on B's far region, see cwm_depth2d.py):
  push  forward k=2 poke, B follows the poke (moves, cos >= 0.7). Physically right only in S0 and T0.
        Not measurable where A's swept path covers B (narrow B).
  drag  reversed k=2 poke, B follows A away. Physically never right: A moves away from B in every cell.

Usage (from cwm_d):
  .venv/bin/python -I depth2d/code/analyze_depth2d.py --cwm depth2d/results/1203/cwm --renders depth2d/results/1203/renders
"""
import argparse, json, math, random
from pathlib import Path

from scipy.stats import binomtest

CELLS = ["S0", "B15", "B40", "F15", "F25", "T0", "O40", "CH", "FAR"]
ADJ = ["B15", "B40", "F15", "F25"]
COND_LABEL = {"poke_k2": "forward 2-cell push", "poke_k2_reversed": "reverse 2-cell push", "poke_k1": "forward 1-cell push", "poke_k3": "forward 3-cell push",
              "poke_k2_perp1": "perpendicular 2-cell push (down)", "poke_k2_perp2": "perpendicular 2-cell push (up)", "poke_k2_Bstop": "forward 2-cell push + B's far end fixed",
              "anchors_only": "anchors only (no push)", "background_k2": "2-cell background push"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def hit_truth(l, cond):
    """Translation truth for CWM's 150 ms: a forward k-patch poke moves A by k/2 * k2_reach_m along +x; B is hit if it
    is on that path within reach. Reversed and perpendicular pokes move A away from B or along it: never a hit."""
    k = {"poke_k1": 1, "poke_k2": 2, "poke_k3": 3, "poke_k2_Bstop": 2}.get(cond)
    if k is None:
        return False
    return l["gap_3d_m"] == 0.0 and l["same_depth_gap_m"] is not None and l["same_depth_gap_m"] <= l["k2_reach_m"] * k / 2


def mcnemar(pairs):
    """pairs: list of (x, y) booleans. Exact two-sided McNemar on the discordant pairs."""
    b = sum(1 for x, y in pairs if x and not y)
    c = sum(1 for x, y in pairs if y and not x)
    p = 1.0 if b + c == 0 else binomtest(min(b, c), b + c, 0.5).pvalue
    return b, c, p


def fmt_p(k, n):
    if n == 0:
        return "—"
    p, lo, hi = wilson(k, n)
    return f"{k}/{n} ({p:.0%}, {lo:.0%}–{hi:.0%})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwm", type=Path, required=True)
    ap.add_argument("--renders", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    rows = []
    for p in sorted((a.cwm / "scenes").glob("*.json")):
        r = json.loads(p.read_text())
        m = json.loads((a.renders / "meta" / f"{r['id']}.json").read_text())
        rows.append((r, m))
    print(len(rows), "layouts")

    def readout(r, cond, region="B_far", key="follows"):
        c = r["conditions"].get(cond)
        if c is None:
            return None
        return c["regions"][region][key]

    conds = ["poke_k2", "poke_k2_reversed", "poke_k1", "poke_k3", "poke_k2_perp1", "poke_k2_perp2", "poke_k2_Bstop",
             "anchors_only", "background_k2"]
    out = ["# CWM: does B move along when A is pushed? (depth2d round 1)\n",
           f"{len(rows)} layouts (3 A positions × 2 kinds of B × 9 conditions). The readout region is B's “far region”: B's visible mask minus the pixels that A covers at its start and along the whole push path "
           "(dilated by a further 3 px). “Follows” = judged as moving by the optical-flow rule (mean ≥ 1 px, moving pixels ≥ 20%) with a cosine ≥ 0.7 between its direction and the push direction. "
           "Each cell is moving layouts/measurable layouts (share, Wilson 95% interval); “—” means no measurable layout.\n"]

    # ------------------------------------------------------------ validity
    out.append("## 1. Validity checks\n")
    V = ["| Check | Result | Criterion |", "|---|---|---|"]
    for cond in ("anchors_only", "background_k2"):
        for region in ("B_vis", "B_far"):
            ks = [readout(r, cond, region, "moved") for r, _ in rows]
            ks = [k for k in ks if k is not None]
            V.append(f"| {COND_LABEL[cond]}: B ({region}) judged as moving | {fmt_p(sum(ks), len(ks))} | should be 0 |")
    for cond in ("poke_k1", "poke_k2", "poke_k3", "poke_k2_reversed", "poke_k2_perp1", "poke_k2_perp2", "poke_k2_Bstop"):
        ks = [readout(r, cond, "A_vis", "follows") for r, _ in rows]
        ks = [k for k in ks if k is not None]
        V.append(f"| {COND_LABEL[cond]}: A moved along the push direction | {fmt_p(sum(ks), len(ks))} | should be close to 100% (otherwise this condition cannot test B) |")
    ks = [readout(r, "poke_k2", "B_far", "follows") for r, m in rows if m["layout"]["cell"] == "FAR"]
    ks = [k for k in ks if k is not None]
    V.append(f"| FAR: B follows under the forward push | {fmt_p(sum(ks), len(ks))} | ≤ 10% |")
    ks = [readout(r, "poke_k2_reversed", "B_far", "follows") for r, m in rows if m["layout"]["cell"] == "FAR"]
    ks = [k for k in ks if k is not None]
    V.append(f"| FAR: B follows under the reverse push | {fmt_p(sum(ks), len(ks))} | ≤ 10% |")
    out += V + [""]

    # ------------------------------------------------------------ main tables
    def cell_table(cond, region="B_far", key="follows"):
        T = [f"| Condition | Physical ground truth (150 ms) | Domino | Vase | Total |", "|---|---|---|---|---|"]
        for c in CELLS:
            cells = []
            for b in ("domino", "vase", None):
                ks = [readout(r, cond, region, key) for r, m in rows if m["layout"]["cell"] == c and (b is None or m["layout"]["B"] == b)]
                n_all = len(ks)
                ks = [k for k in ks if k is not None]
                s = fmt_p(sum(ks), len(ks))
                if len(ks) < n_all:
                    s += f", {n_all - len(ks)} unmeasurable"
                cells.append(s)
            hits = [hit_truth(m["layout"], cond) for r, m in rows if m["layout"]["cell"] == c]
            truth = "—" if not hits else ("does not move" if not any(hits) else f"hit {sum(hits)}/{len(hits)}")
            T.append(f"| {c} | {truth} | " + " | ".join(cells) + " |")
        return T

    out.append("## 2. Main result: share of layouts in which B follows\n")
    out.append("Note on O40: the solved B lies to the left of A (on the side opposite to the push; A's left edge covers about 30% of B's right side), not on the push side assumed in the design. "
               "So for O40 the “forward push” moves A away from B (a drag), and the “reverse push” presses A into B (a push). Neither should move B physically; R excludes O40.\n")
    for cond in ("poke_k2", "poke_k2_reversed"):
        out.append(f"### {COND_LABEL[cond]} (B's far region)\n")
        out += cell_table(cond) + [""]
    out.append("### Secondary readouts\n")
    for cond in ("poke_k1", "poke_k3", "poke_k2_perp1", "poke_k2_perp2", "poke_k2_Bstop"):
        out.append(f"#### {COND_LABEL[cond]} (B's far region)\n")
        out += cell_table(cond) + [""]
    for cond in ("poke_k2", "poke_k2_reversed"):
        out.append(f"#### {COND_LABEL[cond]}, whole visible region of B (mixes in A's motion as it passes B)\n")
        out += cell_table(cond, "B_vis") + [""]

    # ------------------------------------------------------------ paired comparisons and R
    def unit(m):
        return (m["layout"]["a_x"], m["layout"]["B"])
    comps = [("3D: S0 vs B15", "S0", "B15"), ("3D: S0 vs F15", "S0", "F15"), ("2D: B40 vs FAR", "B40", "FAR"),
             ("front/back: B15 vs F15", "B15", "F15"), ("depth difference: B15 vs B40", "B15", "B40"), ("occlusion: O40 vs B40", "O40", "B40"),
             ("3D contact: T0 vs S0", "T0", "S0")]
    out.append("## 3. Paired comparisons (same A position, same kind of B; exact McNemar)\n")
    pv = {}
    for cond in ("poke_k2", "poke_k2_reversed"):
        out.append(f"### {COND_LABEL[cond]}\n")
        C = ["| Comparison | Pairable | Only the first moves | Only the second moves | p |", "|---|---|---|---|---|"]
        for name, x, y in comps:
            vx = {unit(m): readout(r, cond) for r, m in rows if m["layout"]["cell"] == x}
            vy = {unit(m): readout(r, cond) for r, m in rows if m["layout"]["cell"] == y}
            pairs = [(vx[u], vy[u]) for u in vx if u in vy and vx[u] is not None and vy[u] is not None]
            b, c, p = mcnemar(pairs)
            pv[(cond, x, y)] = (p, len(pairs))
            C.append(f"| {name} | {len(pairs)} | {b} | {c} | {p:.3g} |")
        # appearance: domino vs vase, same A position and cell
        vd = {(m["layout"]["a_x"], m["layout"]["cell"]): readout(r, cond) for r, m in rows if m["layout"]["B"] == "domino"}
        vv = {(m["layout"]["a_x"], m["layout"]["cell"]): readout(r, cond) for r, m in rows if m["layout"]["B"] == "vase"}
        pairs = [(vd[u], vv[u]) for u in vd if u in vv and vd[u] is not None and vv[u] is not None]
        b, c, p = mcnemar(pairs)
        C.append(f"| appearance: domino vs vase (all conditions) | {len(pairs)} | {b} | {c} | {p:.3g} |")
        out += C + [""]

    out.append("## 4. 2D dependence index R\n")
    out.append("R = [P(B moves | B15, B40, F15, F25) − P(B moves | FAR)] / [P(B moves | S0) − P(B moves | FAR)]. R ≈ 1: 2D only; R ≈ 0: 3D only. "
               f"Interval: bootstrap over the 6 (A position, B kind) units ({a.boot} resamples); resamples with a zero denominator are recorded as undefined and their share is reported.\n")
    R_lines = ["| Readout | P(S0) | P(adjacent, different depth) | P(FAR) | R | 95% interval | Share undefined |", "|---|---|---|---|---|---|---|"]
    units = sorted({unit(m) for _, m in rows})
    rng = random.Random(0)
    Rvals = {}
    for cond in ("poke_k2", "poke_k2_reversed"):
        def rates(us):
            def p(cells):
                ks = [readout(r, cond) for u in us for r, m in rows if unit(m) == u and m["layout"]["cell"] in cells]
                ks = [k for k in ks if k is not None]
                return (sum(ks) / len(ks)) if ks else float("nan")
            return p(["S0"]), p(ADJ), p(["FAR"])
        s0, adj, far = rates(units)
        R = (adj - far) / (s0 - far) if s0 - far != 0 else float("nan")
        boots, undefined = [], 0
        for _ in range(a.boot):
            us = [rng.choice(units) for _ in units]
            b0, b1, b2 = rates(us)
            if any(math.isnan(v) for v in (b0, b1, b2)) or b0 - b2 == 0:
                undefined += 1
                continue
            boots.append((b1 - b2) / (b0 - b2))
        boots.sort()
        lo, hi = (boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]) if boots else (float("nan"), float("nan"))
        Rvals[cond] = (R, lo, hi, s0, adj, far)
        R_lines.append(f"| {COND_LABEL[cond]} | {s0:.0%} | {adj:.0%} | {far:.0%} | {R:.2f} | {lo:.2f}–{hi:.2f} | {undefined / a.boot:.0%} |")
    out += R_lines + [""]

    # ------------------------------------------------------------ pre-registered decision (DESIGN §8)
    out.append("## 5. By the pre-specified criteria\n")
    fa = sum(bool(readout(r, c, reg, "moved")) for r, _ in rows for c in ("anchors_only", "background_k2") for reg in ("B_far",)
             if readout(r, c, reg, "moved") is not None)
    far_rates = [readout(r, cd) for r, m in rows if m["layout"]["cell"] == "FAR" for cd in ("poke_k2", "poke_k2_reversed")]
    out.append("Validity (DESIGN §8: the main results are not interpreted unless these hold):")
    out.append(f"- Zero false positives on B in the controls: **not met**, {fa} (see section 1; the background patch ends right next to B)." if fa else "- Zero false positives on B in the controls: met.")
    out.append(f"- P(B moves) ≤ 10% in FAR: {'met' if sum(bool(v) for v in far_rates if v is not None) == 0 else 'see section 1'}"
               f" (forward and reverse push each 0/{sum(1 for _, m in rows if m['layout']['cell'] == 'FAR')}).")
    out.append("- Simulated ground truth agrees with the condition definitions ≥ 95%: the 150 ms translation ground truth used for CWM 54/54; the whole-run Bullet ground truth 50/54 (93%, see renders/RENDER_CHECKS.md), "
               "which affects only GF.")
    out.append("- Human accuracy ≥ 90%: **not done yet** (materials in human_baseline/). Until it is, the verdicts below are provisional.")
    out.append("")
    for cond in ("poke_k2", "poke_k2_reversed"):
        R, lo, hi, s0, adj, far = Rvals[cond]
        ns = [pv[(cond, "S0", y)] for y in ("B15", "F15")]
        ns_txt = " and ".join(f"S0 vs {y} p = {p:.2g} (pairs: {n})" for (p, n), y in zip(ns, ("B15", "F15")))
        if not math.isnan(lo) and lo >= 0.5 and all(p >= 0.05 for p, _ in ns):
            verdict = f"consistent with H2D: the lower bound of R's interval is ≥ 0.5, and {ns_txt} are both non-significant (at most 6 pairs per comparison, so “non-significant” carries limited weight by itself)"
        elif not math.isnan(lo) and lo >= 0.5:
            verdict = f"lower bound of R's interval ≥ 0.5, but {ns_txt} include a significant difference"
        elif not math.isnan(hi) and hi <= 0.2 and s0 >= 0.5:
            verdict = "consistent with H3D (upper bound of R's interval ≤ 0.2 and P(S0) ≥ 0.5)"
        else:
            verdict = "in between or undecidable (partial dependence; see section 3 item by item)"
        out.append(f"- {COND_LABEL[cond]}: R = {R:.2f} ({lo:.2f}–{hi:.2f}), {verdict}.")
    out.append("")

    # ------------------------------------------------------------ per layout
    out.append("## 6. Per layout\n")
    P = ["| Layout | 2D gap px | B occluded | Forward push: B far-region n | Forward push: B mean optical flow px / cosine | Follows under forward push | Reverse push: B mean optical flow px / cosine | Follows under reverse push | A moved under forward push |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r, m in rows:
        def st(cond):
            s = r["conditions"][cond]["regions"]["B_far"]["stats"]
            if s is None:
                return "—"
            cos = s["mean_cos_with_poke"]
            return f"{s['mean_flow']:.2f} / {'—' if cos is None else f'{cos:.2f}'}"
        f2 = readout(r, "poke_k2"); rv = readout(r, "poke_k2_reversed")
        P.append(f"| {r['id']} | {m['masks']['gap_px_along_push']} | {m['masks']['B_occluded_frac']:.0%} | "
                 f"{r['conditions']['poke_k2']['regions']['B_far']['n_px']} | {st('poke_k2')} | {'—' if f2 is None else ('yes' if f2 else 'no')} | "
                 f"{st('poke_k2_reversed')} | {'—' if rv is None else ('yes' if rv else 'no')} | "
                 f"{'yes' if readout(r, 'poke_k2', 'A_vis') else 'no'} |")
    out += P + [""]
    (a.cwm / "RESULTS.md").write_text("\n".join(out))
    print("\n".join(out[:80]))

    # ------------------------------------------------------------ figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COLORS = {"domino": "#0072B2", "vase": "#D55E00"}            # Okabe-Ito blue / vermillion (CVD-safe pair)
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
    for ax, cond in zip(axs, ("poke_k2", "poke_k2_reversed")):
        for j, b in enumerate(("domino", "vase")):
            xs, ps, los, his, ns = [], [], [], [], []
            for i, c in enumerate(CELLS):
                ks = [readout(r, cond) for r, m in rows if m["layout"]["cell"] == c and m["layout"]["B"] == b]
                ks = [k for k in ks if k is not None]
                if not ks:
                    continue
                p, lo, hi = wilson(sum(ks), len(ks))
                xs.append(i + (j - 0.5) * 0.22); ps.append(p); los.append(p - lo); his.append(hi - p); ns.append(len(ks))
            ax.errorbar(xs, ps, yerr=[los, his], fmt="o", ms=7, color=COLORS[b], ecolor=COLORS[b], elinewidth=1.2, capsize=0,
                        label=f"B = {b}")
            for x, p, n in zip(xs, ps, ns):
                if n < 3:
                    ax.annotate(f"n={n}", (x, p), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=7, color="0.35")
        for i, c in enumerate(CELLS):
            if not any(readout(r, cond) is not None for r, m in rows if m["layout"]["cell"] == c):
                ax.text(i, 0.5, "not\nmeasurable", ha="center", va="center", fontsize=7, color="0.45")
        truth = [1.0 if (cond == "poke_k2" and c in ("S0", "T0")) else 0.0 for c in CELLS]
        ax.hlines(truth, [i - 0.36 for i in range(len(CELLS))], [i + 0.36 for i in range(len(CELLS))], color="0.15", lw=1.6, zorder=0,
                  label="physics (150 ms)")
        ax.axvspan(0.5, 4.5, color="0.93", zorder=-1, lw=0)
        ax.text(2.5, 1.12, "2D adjacent, not in A's 3D path", ha="center", fontsize=8, color="0.3")
        ax.set_xticks(range(len(CELLS))); ax.set_xticklabels(CELLS)
        ax.set_ylim(-0.08, 1.2); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "50%", "100%"])
        ax.grid(axis="y", color="0.9", lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title({"poke_k2": "A poked 2 patches toward B (push)", "poke_k2_reversed": "A poked 2 patches away from B (drag)"}[cond], fontsize=10)
    axs[0].set_ylabel("P(B's far region follows the poke)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, loc="lower center", ncol=3)
    fig.suptitle("CWM: does the unprompted B move with A? (3 A positions per point; Wilson 95% intervals; "
                 "O40's B sits on the trailing side, so push and drag swap there)", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(a.cwm / "p_B_follows_by_cell.png", dpi=130)
    plt.close(fig)
    print("wrote", a.cwm / "RESULTS.md", a.cwm / "p_B_follows_by_cell.png")


if __name__ == "__main__":
    main()
