#!/usr/bin/env python
"""
Summarise results/<date>/all35 (written by code/cwm_all35.py) into SUMMARY.md + a flat CSV.

Definitions (224-px crop space; displacement k patches = 8k px):
  region stats per object use the *exclusive* box (own box minus all other boxes) when it has
  >= 20 unprompted pixels, else the full box ("src" column says which).
  moved(object, condition) := mean_flow >= 1.0 px  and  frac_moving >= 0.2  and  cos >= 0.7
      (cos = mean cosine between flow and the condition's effective patch move, over moving pixels)
  trigger completion := moved(trigger)
  ghosting := trigger not moved, but mean |pred - input| over the trigger box >= 0.05
Non-trigger objects are classified from the four k=2 pokes (forward, reversed, perp1, perp2):
  push-like   : moved under forward only
  grouped     : moved under >= 3 of the 4 directions (moves with the trigger whatever the direction)
  partial     : any other non-empty pattern
Run from cwm_d/:  .venv/bin/python -I code/analyze_all35.py results/1203/all35
"""
import csv
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

MOVE_FLOW, MOVE_FRAC, MOVE_COS, GHOST_DIFF = 1.0, 0.2, 0.7, 0.05
POKES = ["poke_k1", "poke_k2", "poke_k3", "poke_k2_reversed", "poke_k2_perp1", "poke_k2_perp2"]
DIRS = ["poke_k2", "poke_k2_reversed", "poke_k2_perp1", "poke_k2_perp2"]


def pick(o):
    if o is None:
        return None, None
    if o.get("excl"):
        return o["excl"], "excl"
    return o.get("box"), "box"


def moved(s):
    return bool(s and s["mean_flow"] >= MOVE_FLOW and s["frac_moving"] >= MOVE_FRAC
                and s["mean_cos_with_poke"] is not None and s["mean_cos_with_poke"] >= MOVE_COS)


def fmt(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def main(out):
    out = Path(out)
    scenes = [json.loads(p.read_text()) for p in sorted((out / "scenes").glob("*.json"))]
    meta = json.loads((out / "run_meta.json").read_text()) if (out / "run_meta.json").exists() else {}
    L = [f"# CWM displacement prompts: all {len(scenes)} CausalCascade scenes ({out.name})", ""]
    if meta:
        L += [f"- Model cwm_dynamics @ {meta['cwm_commit'][:7]}, `vitb_8x8patch_3frames` (epoch {meta['checkpoint_epoch']}), device {meta['device']}, torch {meta['torch']}",
              f"- Run: {meta.get('started')} → {meta.get('finished')}, total time {meta.get('wall_seconds', 0) / 60:.1f} minutes"]
    L += ["- Displacement of k cells = 8k px (at 224 resolution); “moved” = mean optical flow ≥ 1 px, moving pixels ≥ 20%, cosine with the displacement direction ≥ 0.7",
          "- Region: the object box minus the parts overlapping other objects' boxes (exclusive region, ≥20 px), otherwise the whole box; the prompted patch is excluded from the statistics", ""]

    # flat rows ------------------------------------------------------------------------------
    rows = []
    for s in scenes:
        objs = {o["key"]: o for o in s["objects"]}
        for cname, c in s["conditions"].items():
            for key, o in c["objects"].items():
                stt, src = pick(o)
                ob = objs[key]
                rows.append(dict(scene=s["scene"], base=s["scene"].split("__")[0], condition=cname, object=key,
                                 participant=ob["participant"], is_trigger=ob["is_trigger"],
                                 dist224=round(ob["dist_to_poke_px224"], 1), excl_px=ob.get("excl_px"), src=src,
                                 mean_flow=stt and stt["mean_flow"], p95_flow=stt and stt["p95_flow"],
                                 frac_moving=stt and stt["frac_moving"], cos=stt and stt["mean_cos_with_poke"],
                                 mean_abs_diff=(o.get("box") or {}).get("mean_abs_diff"), moved=moved(stt)))
            bg = c["background"]
            rows.append(dict(scene=s["scene"], base=s["scene"].split("__")[0], condition=cname, object="<background>",
                             participant="", is_trigger=False, dist224=None, excl_px=None, src="bg",
                             mean_flow=bg["mean_flow"], p95_flow=bg["p95_flow"], frac_moving=bg["frac_moving"],
                             cos=bg["mean_cos_with_poke"], mean_abs_diff=bg["mean_abs_diff"], moved=None))
    with open(out / "all35_rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    R = defaultdict(dict)  # R[(scene, condition)][object] = row
    for r in rows:
        R[(r["scene"], r["condition"])][r["object"]] = r

    # 1. controls ----------------------------------------------------------------------------
    L += ["## 1. Controls (noise floor)", "", "| Condition | Background mean flow: median / max | Max object mean flow | Objects judged “moved” |", "|---|---|---|---|"]
    for cname in ("anchors_only", "background_k2"):
        bgs = [R[(s["scene"], cname)]["<background>"]["mean_flow"] for s in scenes if (s["scene"], cname) in R]
        ob = [r for (sc, cn), d in R.items() if cn == cname for k, r in d.items() if k != "<background>"]
        if bgs:
            L.append(f"| {cname} | {st.median(bgs):.3f} / {max(bgs):.3f} | {max((r['mean_flow'] or 0) for r in ob):.2f} | {sum(r['moved'] for r in ob)} / {len(ob)} |")
    L.append("")

    # 2. trigger completion ------------------------------------------------------------------
    L += ["## 2. Motion completion of the pushed object", "",
          "| Condition | Moved | Smear (did not move but pixels changed) | Median mean flow (px) | p95 flow / displacement (median) | Median direction cosine |", "|---|---|---|---|---|---|"]
    fails = defaultdict(list)
    for cname in POKES:
        tr = []
        for s in scenes:
            d = R.get((s["scene"], cname), {})
            t = next((r for r in d.values() if r["is_trigger"]), None)
            if t is None:
                continue
            eff = s["conditions"][cname]["effective_move_patches"]
            disp = 8 * (eff[0] ** 2 + eff[1] ** 2) ** 0.5
            ghost = (not t["moved"]) and (t["mean_abs_diff"] or 0) >= GHOST_DIFF
            tr.append((t, disp, ghost))
            if not t["moved"]:
                fails[cname].append((s["scene"], "smear" if ghost else "static", t["mean_flow"], t["mean_abs_diff"]))
        if not tr:
            continue
        mv = sum(t["moved"] for t, _, _ in tr)
        gh = sum(g for _, _, g in tr)
        ratio = [t["p95_flow"] / disp for t, disp, _ in tr if disp > 0 and t["p95_flow"] is not None]
        coss = [t["cos"] for t, _, _ in tr if t["cos"] is not None]
        L.append(f"| {cname} | {mv}/{len(tr)} | {gh} | {st.median([t['mean_flow'] for t, _, _ in tr]):.2f} | {fmt(st.median(ratio) if ratio else None)} | {fmt(st.median(coss) if coss else None)} |")
    L.append("")
    for cname in ("poke_k1", "poke_k2", "poke_k3"):
        if fails[cname]:
            L.append(f"- Scenes where the pushed object did not move under {cname}: " + "; ".join(f"{sc} ({kind}, flow {fmt(fl)}, pixel diff {fmt(df, 3)})" for sc, kind, fl, df in fails[cname]))
    L.append("")

    # 3. non-trigger objects: direction pattern ----------------------------------------------
    L += ["## 3. Unprompted objects: in which push direction do they move?", ""]
    pat_rows, counts = [], Counter()
    for s in scenes:
        for o in s["objects"]:
            if o["is_trigger"] or o["frac_in_crop"] < 0.5:
                continue
            ms = [R.get((s["scene"], c), {}).get(o["key"], {}).get("moved", False) for c in DIRS]
            if not any(ms):
                counts["none"] += 1
                continue
            kind = "push-like" if ms[0] and not any(ms[1:]) else ("grouped" if sum(ms) >= 3 else "partial")
            counts[kind] += 1
            fl = [R[(s["scene"], c)][o["key"]]["mean_flow"] for c in DIRS]
            pat_rows.append((s["scene"], o["key"], o["participant"], round(o["dist_to_poke_px224"]), kind, ms, fl, o.get("excl_px")))
    tot = sum(counts.values())
    L.append(f"Unprompted objects inside the crop: {tot}. Never move: {counts['none']}; move only under the forward push (push-like): {counts['push-like']}; "
             f"move in at least 3 directions (grouped): {counts['grouped']}; other combinations (partial): {counts['partial']}.")
    L += ["", "| Scene | Object | Role | Distance to the force point (px) | Type | Forward / reverse / perp. 1 / perp. 2: mean flow | Exclusive region px |", "|---|---|---|---|---|---|---|"]
    for sc, k, part, dist, kind, ms, fl, ex in sorted(pat_rows, key=lambda r: (r[4], r[0])):
        L.append(f"| {sc} | {k} | {part} | {dist} | {kind} | " + " / ".join(("**%.1f**" if m else "%.1f") % f for m, f in zip(ms, fl)) + f" | {ex} |")
    L.append("")

    # 4. factual / counterfactual pairs -------------------------------------------------------
    L += ["## 4. Before and after the edits (factual vs cf)", ""]
    by_md5 = defaultdict(list)
    for s in scenes:
        by_md5[s["file_md5"]].append(s["scene"])
    dup = [v for v in by_md5.values() if len(v) > 1]
    L.append(f"- Number of groups whose input images are byte-identical: {len(dup)}" + (". The groups: " + "; ".join(" = ".join(v) for v in dup) if dup else ""))
    for grp in dup:
        a = np.asarray(Image.open(out / "preds" / f"{grp[0]}__poke_k2.png")).astype(int)
        for other in grp[1:]:
            b = np.asarray(Image.open(out / "preds" / f"{other}__poke_k2.png")).astype(int)
            L.append(f"  - {grp[0]} vs {other}: poke_k2 prediction max pixel difference = {np.abs(a - b).max()}")
    names = {s["scene"] for s in scenes}
    L += ["", "| cf scene | Paired factual | Same input? | Unprompted objects that move under the forward push (factual → cf) |", "|---|---|---|---|"]
    for s in scenes:
        sc = s["scene"]
        if not sc.endswith("__cf"):
            continue
        fac = sc[:-4] + "__factual"
        if fac not in names:
            fac = sc.split("__")[0] + "__factual"
        if fac not in names:
            continue
        fs = next(x for x in scenes if x["scene"] == fac)
        same = fs["file_md5"] == s["file_md5"]

        def mv_list(scene):
            d = R.get((scene, "poke_k2"), {})
            return sorted(k for k, r in d.items() if k != "<background>" and not r["is_trigger"] and r["moved"])
        L.append(f"| {sc} | {fac} | {'yes' if same else 'no'} | {', '.join(mv_list(fac)) or 'none'} → {', '.join(mv_list(sc)) or 'none'} |")
    L.append("")

    # 5. timing ------------------------------------------------------------------------------
    secs = [s["seconds"] for s in scenes if "seconds" in s]
    if secs:
        L += ["## 5. Run time", "", f"- Per scene (8 conditions + plotting): median {st.median(secs):.1f} s, max {max(secs):.1f} s; total {sum(secs) / 60:.1f} minutes", ""]
    (out / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
