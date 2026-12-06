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
    L = [f"# CWM 位移提示：全部 {len(scenes)} 个 CausalCascade 场景（{out.name}）", ""]
    if meta:
        L += [f"- 模型 cwm_dynamics @ {meta['cwm_commit'][:7]}，`vitb_8x8patch_3frames`（epoch {meta['checkpoint_epoch']}），设备 {meta['device']}，torch {meta['torch']}",
              f"- 运行：{meta.get('started')} → {meta.get('finished')}，总耗时 {meta.get('wall_seconds', 0) / 60:.1f} 分钟"]
    L += ["- 位移 k 格 = 8k px（224 分辨率）；“动了”= 平均光流 ≥ 1 px、运动像素 ≥ 20%、与位移方向余弦 ≥ 0.7",
          "- 区域：物体框去掉与其他物体框重叠的部分（独占区域，≥20 px），否则用整框；被提示的 patch 不计入统计", ""]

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
    L += ["## 1. 对照（噪声底线）", "", "| 条件 | 背景平均光流：中位数 / 最大 | 物体平均光流最大值 | 被判为“动了”的物体数 |", "|---|---|---|---|"]
    for cname in ("anchors_only", "background_k2"):
        bgs = [R[(s["scene"], cname)]["<background>"]["mean_flow"] for s in scenes if (s["scene"], cname) in R]
        ob = [r for (sc, cn), d in R.items() if cn == cname for k, r in d.items() if k != "<background>"]
        if bgs:
            L.append(f"| {cname} | {st.median(bgs):.3f} / {max(bgs):.3f} | {max((r['mean_flow'] or 0) for r in ob):.2f} | {sum(r['moved'] for r in ob)} / {len(ob)} |")
    L.append("")

    # 2. trigger completion ------------------------------------------------------------------
    L += ["## 2. 被推物体的运动补全", "",
          "| 条件 | 动了 | 拖影（没动但像素变了） | 平均光流中位数 (px) | p95 光流 / 位移（中位数） | 方向余弦中位数 |", "|---|---|---|---|---|---|"]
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
                fails[cname].append((s["scene"], "拖影" if ghost else "不动", t["mean_flow"], t["mean_abs_diff"]))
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
            L.append(f"- {cname} 没动的场景：" + "；".join(f"{sc}（{kind}，光流 {fmt(fl)}，像素差 {fmt(df, 3)}）" for sc, kind, fl, df in fails[cname]))
    L.append("")

    # 3. non-trigger objects: direction pattern ----------------------------------------------
    L += ["## 3. 未被提示物体：往哪个方向推时它会动", ""]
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
    L.append(f"裁剪范围内的未被提示物体共 {tot} 个：从不动 {counts['none']}，只在正向推时动（push-like）{counts['push-like']}，"
             f"至少 3 个方向都动（grouped）{counts['grouped']}，其他组合（partial）{counts['partial']}。")
    L += ["", "| 场景 | 物体 | 角色 | 距施力点 (px) | 类型 | 正 / 反 / 垂1 / 垂2：平均光流 | 独占区域 px |", "|---|---|---|---|---|---|---|"]
    for sc, k, part, dist, kind, ms, fl, ex in sorted(pat_rows, key=lambda r: (r[4], r[0])):
        L.append(f"| {sc} | {k} | {part} | {dist} | {kind} | " + " / ".join(("**%.1f**" if m else "%.1f") % f for m, f in zip(ms, fl)) + f" | {ex} |")
    L.append("")

    # 4. factual / counterfactual pairs -------------------------------------------------------
    L += ["## 4. 编辑前后（factual 对 cf）", ""]
    by_md5 = defaultdict(list)
    for s in scenes:
        by_md5[s["file_md5"]].append(s["scene"])
    dup = [v for v in by_md5.values() if len(v) > 1]
    L.append(f"- 输入图逐字节相同的组：{len(dup)} 组" + ("：" + "；".join(" = ".join(v) for v in dup) if dup else ""))
    for grp in dup:
        a = np.asarray(Image.open(out / "preds" / f"{grp[0]}__poke_k2.png")).astype(int)
        for other in grp[1:]:
            b = np.asarray(Image.open(out / "preds" / f"{other}__poke_k2.png")).astype(int)
            L.append(f"  - {grp[0]} vs {other}：poke_k2 预测最大像素差 = {np.abs(a - b).max()}")
    names = {s["scene"] for s in scenes}
    L += ["", "| cf 场景 | 对照的 factual | 输入相同？ | 正向推时会动的未被提示物体（factual → cf） |", "|---|---|---|---|"]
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
        L.append(f"| {sc} | {fac} | {'是' if same else '否'} | {', '.join(mv_list(fac)) or '无'} → {', '.join(mv_list(sc)) or '无'} |")
    L.append("")

    # 5. timing ------------------------------------------------------------------------------
    secs = [s["seconds"] for s in scenes if "seconds" in s]
    if secs:
        L += ["## 5. 耗时", "", f"- 每个场景（8 种条件 + 画图）中位数 {st.median(secs):.1f} s，最大 {max(secs):.1f} s；合计 {sum(secs) / 60:.1f} 分钟", ""]
    (out / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
