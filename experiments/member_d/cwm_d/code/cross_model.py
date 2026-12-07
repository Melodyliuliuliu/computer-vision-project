#!/usr/bin/env python
"""
Cross-model comparison: CWM (results/1203/all35) vs Goal Force (C's object_frames.csv, part-c-probing@ce6f4c0),
with the CausalCascade event graphs as the physics reference. Same 35 first frames, same trigger, same push direction.
Goal Force side: 35 generations from experiments/goalforce_causalcascade/inputs (direct force 30 on the event-graph
trigger, pointing at the next participant; seed 5; official Level-1 caption), labelled from the generated videos.

Measurement ("same instrument"): the rule C's make_labels.py / B's object_timing.py apply to Goal Force,
applied here to CWM's predicted frame vs its input frame (CWM 224 crop ~ 0.47x of 832x480; Goal Force analysed at 0.5x):
    gray = BT.601 luma / 255 ;  d = |gray_t - gray_0| ;  changed = clip(d - median(d), 0) > 0.08
    motion_frac(box) = mean(changed in the full object box) ;  moved = motion_frac >= 0.10
CWM also gets a stricter reading ("own region"): the object's box minus every other object's box minus the prompted
patches, same pixel rule, only when >= 20 px remain. Goal Force has no such reading (needs the videos).

Timing: CWM predicts one frame 150 ms ahead. Goal Force latent frame k covers pixel frames 4k-3..4k; early motion
is read at the trigger's own onset frame ("already displaced when the trigger starts") and at k = 1.
Roles from the event graph: trigger (stage 1), next (stage 2), later (stage >= 3), bystander (not in the graph).

Run from cwm_d/:  .venv/bin/python -I code/cross_model.py --out results/1203/cross_model
"""
import argparse
import csv
import json
import math
import statistics as stt
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DIFF_THR, MOVE_THR, MIN_OWN_PX = 0.08, 0.10, 20
FLOW_PX, FLOW_FRAC = 1.0, 0.2   # same flow thresholds as analyze_all35.py, but without its direction (cos) condition
P, IMG = 8, 224
CONDS = ["anchors_only", "background_k2", "poke_k1", "poke_k2", "poke_k3", "poke_k2_reversed",
         "poke_k2_perp1", "poke_k2_perp2"]
FAMILY = {"l_turn_domino_obstacle_course": "l_turn", "straight_domino_line": "straight",
          "ball_drop_stack_collapse": "ball_drop", "simple_platform_collapse": "platform"}
ROLES = ["next", "later", "bystander"]


def gray(path):
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.float32)
    g = np.rint(0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2])   # cv2 BGR2GRAY weights
    return np.clip(g, 0, 255) / 255.0


def changed_map(g0, g1):
    d = np.abs(g1 - g0)
    return np.clip(d - np.median(d), 0, None) > DIFF_THR


def box_mask(box224):
    m = np.zeros((IMG, IMG), bool)
    x0, y0, x1, y1 = box224
    X0, X1 = max(0, int(x0)), min(IMG, int(math.ceil(x1)))
    Y0, Y1 = max(0, int(y0)), min(IMG, int(math.ceil(y1)))
    if X1 > X0 and Y1 > Y0:
        m[Y0:Y1, X0:X1] = True
    return m


def prompted_mask(moves):
    m = np.zeros((IMG, IMG), bool)
    for a, b in moves:
        for r, c in (a, b):
            m[r * P:(r + 1) * P, c * P:(c + 1) * P] = True
    return m


def stages(gt_dir):
    out = {}
    for f in gt_dir.glob("event_graph__*.json"):
        g = json.loads(f.read_text())
        st = {}
        for e in g["events"]:
            for p in e["participants"]:
                st[p] = min(st.get(p, 99), e["temporal_stage"])
        out[f.stem.split("__", 1)[1]] = st
    return out


def role_of(participant, is_trigger, st):
    if is_trigger:
        return "trigger"
    if participant == "bystander" or participant not in st:
        return "bystander"
    return "next" if st[participant] == 2 else "later"


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = float(np.mean(a == b))
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def frac_str(n, d):
    return f"{n}/{d}" + (f" ({100 * n / d:.0f}%)" if d else "")


def build_rows(args):
    ST = stages(args.gt)
    gf = defaultdict(dict)                      # gf[gen][obj][k] = row
    for r in csv.DictReader(open(args.labels)):
        gf[r["gen_id"]].setdefault(r["object"], {})[int(r["k"])] = r
    flow = {}                                   # flow[(gen, cond, obj)] = all35 row (RAFT flow on the object's exclusive region)
    for r in csv.DictReader(open(args.cwm / "all35_rows.csv")):
        if r["object"] != "<background>":
            flow[(r["scene"], r["condition"], r["object"])] = r
    rows = []
    for jf in sorted((args.cwm / "scenes").glob("*.json")):
        s = json.loads(jf.read_text())
        gen = s["scene"]
        base = gen.split("__")[0]
        st = ST[base]
        g0 = gray(args.cwm / "inputs224" / f"{gen}.png")
        ch = {c: changed_map(g0, gray(args.cwm / "preds" / f"{gen}__{c}.png"))
              for c in CONDS if (args.cwm / "preds" / f"{gen}__{c}.png").exists()}
        pm = {c: prompted_mask(s["conditions"][c]["moves"]) for c in ch}
        own = {o["key"]: box_mask(o["box224"]) for o in s["objects"]}
        force = next(csv.DictReader(open(args.csv_dir / f"{gen}.csv")))
        th = math.radians(float(force["projectile_force_angle"]))
        trig = next(o["key"] for o in s["objects"] if o["is_trigger"] in (True, "True"))
        trig_on = gf[gen][trig][0]["onset_k"]
        trig_on = int(float(trig_on)) if trig_on not in ("", "nan") else None
        poke_k2_patch = prompted_mask(s["conditions"]["poke_k2"]["moves"][:1])
        for o in s["objects"]:
            key = o["key"]
            g = gf[gen].get(key)
            if g is None:
                continue
            is_tr = o["is_trigger"] in (True, "True")
            others = np.zeros((IMG, IMG), bool)
            for k2, m2 in own.items():
                if k2 != key:
                    others |= m2
            row = dict(gen=gen, family=FAMILY[base], base=base, edit=gen.split("__")[1], is_cf=gen.endswith("__cf"),
                       object=key, participant=o["participant"], role=role_of(o["participant"], is_tr, st),
                       in_crop=o["frac_in_crop"] >= 0.5, dist224=round(o["dist_to_poke_px224"], 1),
                       touches_trigger_box=bool(not is_tr and (own[key] & own[trig]).any()),
                       touches_poke_patch=bool(not is_tr and (own[key] & poke_k2_patch).any()))
            row["clean"] = row["in_crop"] and not row["touches_trigger_box"] and not row["touches_poke_patch"]
            for c, m in ch.items():
                full = own[key]
                f = float(m[full].mean()) if (row["in_crop"] and full.any()) else None
                row[f"cwm_{c}"] = None if f is None else f >= MOVE_THR
                row[f"cwm_{c}_frac"] = None if f is None else round(f, 4)
                reg = full & ~others & ~pm[c]
                fo = float(m[reg].mean()) if (row["in_crop"] and reg.sum() >= MIN_OWN_PX) else None
                row[f"cwm_own_{c}"] = None if fo is None else fo >= MOVE_THR
                fr = flow.get((gen, c, key))
                row[f"cwm_flow_{c}"] = None if (fr is None or fr["mean_flow"] in ("", "None")) else (
                    float(fr["mean_flow"]) >= FLOW_PX and float(fr["frac_moving"]) >= FLOW_FRAC)
            on = g[0]["onset_k"]
            row["gf_onset_k"] = int(float(on)) if on not in ("", "nan") else None
            row["gf_trig_onset_k"] = trig_on
            row["gf_will_move"] = g[0]["will_move"] == "1"
            row["gf_k1"] = g[1]["moved"] == "1"
            row["gf_by_trig_onset"] = (row["gf_onset_k"] is not None and trig_on is not None and row["gf_onset_k"] <= trig_on)
            row["gf_curve"] = [float(g[k]["motion_frac"]) for k in range(21)]
            if is_tr and row["gf_onset_k"] is not None:
                kv = next((kk for kk in range(row["gf_onset_k"], 21) if g[kk]["dir_valid"] == "1"), None)
                row["gf_dir_cos_vs_force"] = None if kv is None else round(
                    float(g[kv]["dir_cos"]) * math.cos(th) + float(g[kv]["dir_sin"]) * math.sin(th), 3)
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwm", type=Path, default=ROOT / "results" / "1203" / "all35")
    ap.add_argument("--labels", type=Path, default=ROOT / "data" / "causalcascade_inputs_main" / "object_frames_c.csv")
    ap.add_argument("--gt", type=Path, default=ROOT / "data" / "causalcascade_gt")
    ap.add_argument("--csv-dir", type=Path, default=ROOT / "data" / "causalcascade_inputs_main" / "csv")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = build_rows(args)

    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols and k != "gf_curve"]
    with open(args.out / "objects.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    L = ["# CWM vs Goal Force: same first frame, same pushed object, same push direction (35 CausalCascade inputs)", "",
         "- CWM: `results/1203/all35` (single step, predicts the frame 150 ms later). Goal Force: C's `object_frames.csv` (part-c-probing@ce6f4c0, "
         "35 generated videos, force 30, seed 5, official Level-1 prompt). Physical reference: the CausalCascade event graph.",
         "- The decision rule is exactly the same for both models (C and B's rule): an object counts as “moved” when pixels whose grey-level difference, after subtracting the whole-image median, is > 0.08 cover ≥ 10% of its box.",
         "- Roles: trigger = the pushed object (stage 1); next = the group that follows immediately in the chain (stage 2); later = later stages; bystander = static objects not in the event graph.",
         "- CWM also gets a ruler that responds only to motion (“optical flow”): RAFT optical flow averaged over the object's exclusive region (its box minus the parts overlapping other boxes) is ≥ 1 px and moving pixels make up ≥ 20%, "
         "regardless of direction (thresholds as in analyze_all35, minus its “direction agrees with the push” condition). The pixel rule also counts CWM's blurring and fading as “moved”; optical flow does not.",
         "- Only objects with ≥ 50% of the box inside CWM's 224 crop are counted. “Clean” subset = the box touches neither the pushed object's box nor CWM's push cell.", ""]

    inn = [r for r in rows if r["in_crop"]]
    nt = [r for r in inn if r["role"] != "trigger"]
    tr = [r for r in rows if r["role"] == "trigger"]
    L.append(f"Objects: {len(rows)} in total, {len(inn)} inside the crop (pushed {sum(r['role'] == 'trigger' for r in inn)}, "
             f"unpushed {len(nt)}: next {sum(r['role'] == 'next' for r in nt)} / later {sum(r['role'] == 'later' for r in nt)} / "
             f"bystander {sum(r['role'] == 'bystander' for r in nt)}; clean among the unpushed: {sum(r['clean'] for r in nt)}).")
    L.append("")

    # 0. CWM control under the shared rule -------------------------------------------------------------
    L += ["## 0. The rule on CWM controls (false-positive floor)", "",
          "| CWM condition | Pushed object: pixel rule | Unpushed objects: pixel rule | Clean subset of them: pixel rule | Unpushed objects: optical flow |", "|---|---|---|---|---|"]
    for c in CONDS:
        a = [r for r in inn if r["role"] == "trigger" and r[f"cwm_{c}"] is not None]
        b = [r for r in nt if r[f"cwm_{c}"] is not None]
        bc = [r for r in b if r["clean"]]
        bf = [r for r in nt if r.get(f"cwm_flow_{c}") is not None]
        L.append(f"| {c} | {frac_str(sum(r[f'cwm_{c}'] for r in a), len(a))} | {frac_str(sum(r[f'cwm_{c}'] for r in b), len(b))} | "
                 f"{frac_str(sum(r[f'cwm_{c}'] for r in bc), len(bc))} | {frac_str(sum(r[f'cwm_flow_{c}'] for r in bf), len(bf))} |")
    L.append("")

    # 1. trigger --------------------------------------------------------------------------------------
    ons = Counter(r["gf_onset_k"] for r in tr)
    cs = [r["gf_dir_cos_vs_force"] for r in tr if r.get("gf_dir_cos_vs_force") is not None]
    L += ["## 1. The pushed object", "",
          f"- CWM: displacement prompts are hard constraints; by optical flow all 35/35 translate as a whole along the prompted direction (at k=1, 2, p95 optical flow / displacement ≈ 1.0, see the all35 SUMMARY). "
          f"By the pixel rule above, under poke_k2, {sum(r['cwm_poke_k2'] for r in inn if r['role'] == 'trigger')}/35 are judged as moved (when a large object is translated by only 2 cells, the changed pixels may cover less than 10% of the box).",
          f"- Goal Force: the pushed object moved in {sum(r['gf_will_move'] for r in tr)}/35 videos; frame k at which it starts to move: "
          + ", ".join(f"k={k}: {n}" for k, n in sorted(ons.items(), key=lambda t: (t[0] is None, t[0] or 0))).replace("k=None", "did not move")
          + f". Cosine between the motion direction and the push direction: median {stt.median(cs):.2f}, minimum {min(cs):.2f} ({sum(c >= 0.9 for c in cs)}/{len(cs)} ≥ 0.9).", ""]

    # 2. by role, factual only (physics reference) ------------------------------------------------------
    fac = [r for r in nt if not r["is_cf"]]
    L += ["## 2. Unpushed objects by physical role (only the 14 factual scenes; ground truth from the event graph)", "",
          "| Role | Physical reference: early (about 0.15 s) | Physical reference: whole clip | CWM 2-cell push (same rule) | CWM 2-cell push (own region) | CWM 2-cell push (optical flow) | Goal Force: already moving when the pushed object starts to move | Goal Force: frame 1 (k=1) | Goal Force: whole video |",
          "|---|---|---|---|---|---|---|---|---|"]
    ref_early = {"next": "only those touching the pushed object (the platform's two pillars)", "later": "should not move", "bystander": "should not move"}
    ref_all = {"next": "moves (in the ball-drop scene only the top few blocks move)", "later": "moves", "bystander": "does not move"}
    for role in ROLES:
        rs = [r for r in fac if r["role"] == role]
        own = [r for r in rs if r["cwm_own_poke_k2"] is not None]
        L.append(f"| {role} | {ref_early[role]} | {ref_all[role]} | {frac_str(sum(r['cwm_poke_k2'] for r in rs), len(rs))} | "
                 f"{frac_str(sum(r['cwm_own_poke_k2'] for r in own), len(own))} | "
                 f"{frac_str(sum(bool(r['cwm_flow_poke_k2']) for r in rs), len(rs))} | "
                 f"{frac_str(sum(r['gf_by_trig_onset'] for r in rs), len(rs))} | {frac_str(sum(r['gf_k1'] for r in rs), len(rs))} | "
                 f"{frac_str(sum(r['gf_will_move'] for r in rs), len(rs))} |")
    L.append("")
    L += ["By scene family (factual scenes, unpushed objects; format: CWM pixel rule / CWM optical flow / Goal Force when the pushed object starts to move / Goal Force whole video):", "",
          "| Scene family | next | later | bystander |", "|---|---|---|---|"]
    for fam in ["l_turn", "straight", "ball_drop", "platform"]:
        cells = []
        for role in ROLES:
            rs = [r for r in fac if r["family"] == fam and r["role"] == role]
            cells.append("—" if not rs else f"{sum(r['cwm_poke_k2'] for r in rs)} / {sum(bool(r['cwm_flow_poke_k2']) for r in rs)} / "
                         f"{sum(r['gf_by_trig_onset'] for r in rs)} / {sum(r['gf_will_move'] for r in rs)} (of {len(rs)})")
        L.append(f"| {fam} | " + " | ".join(cells) + " |")
    L.append("")

    # 3. agreement, all 35 -----------------------------------------------------------------------------
    L += ["## 3. Do the two models agree object by object? (all 35 inputs, unpushed objects)", "",
          "| Comparison | Object set | Both move | Only CWM moves | Only Goal Force moves | Neither moves | Cohen κ |", "|---|---|---|---|---|---|---|"]
    for cname, ck in (("CWM 2-cell push (pixel rule)", "cwm_poke_k2"), ("CWM 2-cell push (optical flow)", "cwm_flow_poke_k2")):
      for name, sel in (("all", nt), ("clean subset", [r for r in nt if r["clean"]])):
        for gname, gk in (("when the pushed object starts to move", "gf_by_trig_onset"), ("k=1", "gf_k1"), ("whole video", "gf_will_move")):
            if ck == "cwm_flow_poke_k2" and gk == "gf_k1":
                continue
            a = [bool(r[ck]) for r in sel]
            b = [bool(r[gk]) for r in sel]
            both = sum(x and y for x, y in zip(a, b))
            oa = sum(x and not y for x, y in zip(a, b))
            ob = sum(y and not x for x, y in zip(a, b))
            nn = sum(not x and not y for x, y in zip(a, b))
            L.append(f"| {cname} vs Goal Force {gname} | {name} ({len(sel)}) | {both} | {oa} | {ob} | {nn} | {kappa(a, b):.2f} |")
    L.append("")

    # 4. counterfactual sensitivity ----------------------------------------------------------------------
    byg = defaultdict(dict)
    for r in rows:
        byg[r["gen"]][r["object"]] = r
    names = set(byg)
    L += ["## 4. Before vs after the edit: does the model's response change? (21 factual / cf pairs)", "",
          "“Changed” = among the unpushed objects present on both sides, at least one has a different “moved” status. For Goal Force we also report the mean difference between the per-object motion curves of the two videos (motion_frac, averaged over 21 frames).", "",
          "| Edit type | Pairs | CWM 2-cell push (pixel rule): changed | CWM 2-cell push (optical flow): changed | Goal Force when the pushed object starts to move: changed | Goal Force whole video: changed | Goal Force mean motion-curve difference |",
          "|---|---|---|---|---|---|---|"]
    per_type = defaultdict(list)
    for g in sorted(names):
        if not g.endswith("__cf"):
            continue
        fac_g = g[:-4] + "__factual" if (g[:-4] + "__factual") in names else g.split("__")[0] + "__factual"
        if fac_g not in names:
            continue
        common = [o for o in byg[g] if o in byg[fac_g] and byg[g][o]["role"] != "trigger" and byg[g][o]["in_crop"] and byg[fac_g][o]["in_crop"]]
        ch_c = sum(byg[g][o]["cwm_poke_k2"] != byg[fac_g][o]["cwm_poke_k2"] for o in common)
        ch_f = sum(bool(byg[g][o]["cwm_flow_poke_k2"]) != bool(byg[fac_g][o]["cwm_flow_poke_k2"]) for o in common)
        ch_e = sum(byg[g][o]["gf_by_trig_onset"] != byg[fac_g][o]["gf_by_trig_onset"] for o in common)
        ch_w = sum(byg[g][o]["gf_will_move"] != byg[fac_g][o]["gf_will_move"] for o in common)
        allc = [o for o in byg[g] if o in byg[fac_g]]
        dcurve = float(np.mean([np.mean(np.abs(np.array(byg[g][o]["gf_curve"]) - np.array(byg[fac_g][o]["gf_curve"]))) for o in allc]))
        per_type[g.split("__")[1]].append((g, ch_c, ch_e, ch_w, dcurve, len(common), ch_f))
    for et in ["delete", "move", "scale", "mass"]:
        v = per_type.get(et, [])
        if not v:
            continue
        L.append(f"| {et} | {len(v)} | {sum(x[1] > 0 for x in v)}/{len(v)} | {sum(x[6] > 0 for x in v)}/{len(v)} | {sum(x[2] > 0 for x in v)}/{len(v)} | {sum(x[3] > 0 for x in v)}/{len(v)} | "
                 f"{stt.median([x[4] for x in v]):.3f} (median) |")
    L.append("")
    L.append("Per-pair details (number of objects that changed, by CWM pixel rule / CWM optical flow / GF when the pushed object starts to move / GF whole video; mean motion-curve difference):")
    L.append("")
    for et in ["delete", "move", "scale", "mass"]:
        for g, a, b, c, dc, n, f in per_type.get(et, []):
            L.append(f"- {g}: {a} / {f} / {b} / {c} (of {n} objects); curve difference {dc:.3f}")
    L.append("")
    (args.out / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
