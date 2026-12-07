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
    L.append(f"## 1. Duplicate inputs: the 35 generations have {len(groups)} distinct first frames; the 14 factual scenes have "
             f"{len({md5[g] for g in fac})} distinct ones")
    for m, gs in sorted(groups.items(), key=lambda t: -len(t[1])):
        if len(gs) < 2:
            continue
        objs = set.intersection(*(set(curves[g]) for g in gs))
        diffs = [max(abs(curves[g][o][k] - curves[gs[0]][o][k]) for o in objs for k in range(21)) for g in gs[1:]]
        L.append(f"- {m[:8]}: {len(gs)} generations {gs}; max difference of the Goal Force motion curve from the first one = "
                 + ", ".join(f"{d:.3f}" for d in diffs))
    L.append("")

    # 2. agreement by family ------------------------------------------------------------------------
    nt = [r for r in R if T(r["in_crop"]) and r["role"] != "trigger"]
    L.append("## 2. Where the agreement comes from: 2×2 per scene family (Goal Force = already moving when the pushed object starts to move; all 35 inputs)")
    L.append("")
    L.append("| CWM ruler | Scene family | Objects | Both move | Only CWM | Only GF | Neither moves | Cohen κ |")
    L.append("|---|---|---|---|---|---|---|---|")
    for ck, cname in (("cwm_poke_k2", "pixel rule"), ("cwm_flow_poke_k2", "optical flow")):
        for fam in ["l_turn", "straight", "ball_drop", "platform"]:
            rs = [r for r in nt if r["family"] == fam]
            x = [T(r[ck]) for r in rs]
            y = [T(r["gf_by_trig_onset"]) for r in rs]
            L.append(f"| {cname} | {fam} | {len(rs)} | {sum(p and q for p, q in zip(x, y))} | {sum(p and not q for p, q in zip(x, y))} | "
                     f"{sum(q and not p for p, q in zip(x, y))} | {sum(not p and not q for p, q in zip(x, y))} | {kappa(x, y):.2f} |")
    L.append("")

    # 3. which objects CWM moves by flow (factual) -------------------------------------------------
    L.append("## 3. Unpushed objects that CWM moves according to optical flow (14 factual scenes, poke_k2)")
    L.append("")
    L.append("| Generation | Object | Event-graph role | Box touches the pushed object's box | Distance to push point px(224) | Also moves under reverse push | Goal Force start frame / pushed object start frame |")
    L.append("|---|---|---|---|---|---|---|")
    for r in nt:
        if T(r["is_cf"]) or not T(r["cwm_flow_poke_k2"]):
            continue
        L.append(f"| {r['gen']} | {r['object']} | {r['role']} ({r['participant']}) | {r['touches_trigger_box']} | {r['dist224']} | "
                 f"{r['cwm_flow_poke_k2_reversed']} | {r['gf_onset_k'] or '—'} / {r['gf_trig_onset_k'] or '—'} |")
    L.append("")
    L.append("## 4. later / bystander objects that Goal Force already moves when the pushed object starts to move (14 factual scenes)")
    L.append("")
    L.append("| Generation | Object | Role | Box touches the pushed object's box | Goal Force start frame / pushed object start frame |")
    L.append("|---|---|---|---|---|")
    for r in nt:
        if T(r["is_cf"]) or r["role"] not in ("later", "bystander") or not T(r["gf_by_trig_onset"]):
            continue
        L.append(f"| {r['gen']} | {r['object']} | {r['role']} | {r['touches_trigger_box']} | {r['gf_onset_k']} / {r['gf_trig_onset_k']} |")
    (a.out / "CHECKS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
