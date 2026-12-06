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
    return f"{n}/{d}" + (f"（{100 * n / d:.0f}%）" if d else "")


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

    L = ["# CWM vs Goal Force：同一首帧、同一被推物体、同一施力方向（35 个 CausalCascade 输入）", "",
         "- CWM：`results/1203/all35`（单步，预测 150 ms 后的一帧）。Goal Force：C `object_frames.csv`（part-c-probing@ce6f4c0，"
         "35 个生成视频，力 30、种子 5、官方 Level-1 提示词）。物理参考：CausalCascade 事件图。",
         "- 判定规则对两个模型完全相同（C/B 的规则）：灰度差去掉全图中位数后 > 0.08 的像素占物体框 ≥ 10% 记为“动了”。",
         "- 角色：trigger = 被推物体（第 1 阶段）；next = 连锁中紧接着的一组（第 2 阶段）；later = 更后面的阶段；bystander = 不在事件图里的静止物体。",
         "- CWM 另有一把只认运动的尺子（“光流”）：RAFT 光流在物体独占区域（框扣掉与其他框重叠的部分）上平均 ≥ 1 px、且运动像素占 ≥ 20%，"
         "不看方向（阈值同 analyze_all35，去掉了其中“方向与推力一致”的条件）。像素规则会把 CWM 的模糊、褪色也算成“动了”，光流不会。",
         "- 只统计框 ≥ 50% 在 CWM 224 裁剪范围内的物体。“干净”子集 = 框不碰被推物体的框、也不碰 CWM 的推动格。", ""]

    inn = [r for r in rows if r["in_crop"]]
    nt = [r for r in inn if r["role"] != "trigger"]
    tr = [r for r in rows if r["role"] == "trigger"]
    L.append(f"物体总数 {len(rows)}，在裁剪范围内 {len(inn)}（被推 {sum(r['role'] == 'trigger' for r in inn)}，"
             f"未被推 {len(nt)}：next {sum(r['role'] == 'next' for r in nt)} / later {sum(r['role'] == 'later' for r in nt)} / "
             f"bystander {sum(r['role'] == 'bystander' for r in nt)}；其中干净 {sum(r['clean'] for r in nt)}）。")
    L.append("")

    # 0. CWM control under the shared rule -------------------------------------------------------------
    L += ["## 0. 规则在 CWM 上的对照（误报底线）", "",
          "| CWM 条件 | 被推物体：像素规则 | 未被推物体：像素规则 | 其中干净子集：像素规则 | 未被推物体：光流 |", "|---|---|---|---|---|"]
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
    L += ["## 1. 被推物体", "",
          f"- CWM：位移提示是硬约束，按光流 35/35 都沿提示方向整体平移（k=1、2 时 p95 光流 / 位移 ≈ 1.0，见 all35 SUMMARY）。"
          f"按上面的像素规则，poke_k2 下 {sum(r['cwm_poke_k2'] for r in inn if r['role'] == 'trigger')}/35 被判为动了（大物体只平移 2 格时，变化像素可能不到框的 10%）。",
          f"- Goal Force：{sum(r['gf_will_move'] for r in tr)}/35 个视频里被推物体动了；开始动的帧 k："
          + "，".join(f"k={k}: {n}" for k, n in sorted(ons.items(), key=lambda t: (t[0] is None, t[0] or 0))).replace("k=None", "没动")
          + f"。运动方向与施力方向的余弦：中位数 {stt.median(cs):.2f}，最小 {min(cs):.2f}（{sum(c >= 0.9 for c in cs)}/{len(cs)} ≥ 0.9）。", ""]

    # 2. by role, factual only (physics reference) ------------------------------------------------------
    fac = [r for r in nt if not r["is_cf"]]
    L += ["## 2. 未被推物体：按物理角色（只用 14 个事实场景，真值来自事件图）", "",
          "| 角色 | 物理参考：早期（约 0.15 s） | 物理参考：整段 | CWM 推 2 格（同一规则） | CWM 推 2 格（自身区域） | CWM 推 2 格（光流） | Goal Force：被推物体开始动时已动 | Goal Force：第 1 帧（k=1） | Goal Force：整段视频 |",
          "|---|---|---|---|---|---|---|---|---|"]
    ref_early = {"next": "仅限与被推物体接触的（平台的两根支柱）", "later": "不应动", "bystander": "不应动"}
    ref_all = {"next": "会动（落球场景的积木只有上层几块动）", "later": "会动", "bystander": "不动"}
    for role in ROLES:
        rs = [r for r in fac if r["role"] == role]
        own = [r for r in rs if r["cwm_own_poke_k2"] is not None]
        L.append(f"| {role} | {ref_early[role]} | {ref_all[role]} | {frac_str(sum(r['cwm_poke_k2'] for r in rs), len(rs))} | "
                 f"{frac_str(sum(r['cwm_own_poke_k2'] for r in own), len(own))} | "
                 f"{frac_str(sum(bool(r['cwm_flow_poke_k2']) for r in rs), len(rs))} | "
                 f"{frac_str(sum(r['gf_by_trig_onset'] for r in rs), len(rs))} | {frac_str(sum(r['gf_k1'] for r in rs), len(rs))} | "
                 f"{frac_str(sum(r['gf_will_move'] for r in rs), len(rs))} |")
    L.append("")
    L += ["按场景族（事实场景，未被推物体；格式：CWM 像素规则 / CWM 光流 / Goal Force 被推物体开始动时 / Goal Force 整段）：", "",
          "| 场景族 | next | later | bystander |", "|---|---|---|---|"]
    for fam in ["l_turn", "straight", "ball_drop", "platform"]:
        cells = []
        for role in ROLES:
            rs = [r for r in fac if r["family"] == fam and r["role"] == role]
            cells.append("—" if not rs else f"{sum(r['cwm_poke_k2'] for r in rs)} / {sum(bool(r['cwm_flow_poke_k2']) for r in rs)} / "
                         f"{sum(r['gf_by_trig_onset'] for r in rs)} / {sum(r['gf_will_move'] for r in rs)}（共 {len(rs)}）")
        L.append(f"| {fam} | " + " | ".join(cells) + " |")
    L.append("")

    # 3. agreement, all 35 -----------------------------------------------------------------------------
    L += ["## 3. 两个模型逐物体是否一致（全部 35 个输入，未被推物体）", "",
          "| 比较 | 物体集合 | 都动 | 只有 CWM 动 | 只有 Goal Force 动 | 都不动 | Cohen κ |", "|---|---|---|---|---|---|---|"]
    for cname, ck in (("CWM 推 2 格（像素规则）", "cwm_poke_k2"), ("CWM 推 2 格（光流）", "cwm_flow_poke_k2")):
      for name, sel in (("全部", nt), ("干净子集", [r for r in nt if r["clean"]])):
        for gname, gk in (("被推物体开始动时", "gf_by_trig_onset"), ("k=1", "gf_k1"), ("整段视频", "gf_will_move")):
            if ck == "cwm_flow_poke_k2" and gk == "gf_k1":
                continue
            a = [bool(r[ck]) for r in sel]
            b = [bool(r[gk]) for r in sel]
            both = sum(x and y for x, y in zip(a, b))
            oa = sum(x and not y for x, y in zip(a, b))
            ob = sum(y and not x for x, y in zip(a, b))
            nn = sum(not x and not y for x, y in zip(a, b))
            L.append(f"| {cname} vs Goal Force {gname} | {name}（{len(sel)}） | {both} | {oa} | {ob} | {nn} | {kappa(a, b):.2f} |")
    L.append("")

    # 4. counterfactual sensitivity ----------------------------------------------------------------------
    byg = defaultdict(dict)
    for r in rows:
        byg[r["gen"]][r["object"]] = r
    names = set(byg)
    L += ["## 4. 编辑前后：模型的反应变没变（21 对 factual / cf）", "",
          "“变了”= 两边都有的未被推物体里，至少一个的“动了”状态不同。Goal Force 另报两段视频逐物体运动曲线的平均差（motion_frac，21 帧平均）。", "",
          "| 编辑类型 | 对数 | CWM 推 2 格（像素规则）：变了 | CWM 推 2 格（光流）：变了 | Goal Force 被推物体开始动时：变了 | Goal Force 整段：变了 | Goal Force 运动曲线平均差 |",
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
                 f"{stt.median([x[4] for x in v]):.3f}（中位数） |")
    L.append("")
    L.append("逐对明细（变了的物体个数，按 CWM 像素规则 / CWM 光流 / GF 开始动时 / GF 整段；运动曲线平均差）：")
    L.append("")
    for et in ["delete", "move", "scale", "mass"]:
        for g, a, b, c, dc, n, f in per_type.get(et, []):
            L.append(f"- {g}：{a} / {f} / {b} / {c}（共 {n} 个物体）；曲线差 {dc:.3f}")
    L.append("")
    (args.out / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
