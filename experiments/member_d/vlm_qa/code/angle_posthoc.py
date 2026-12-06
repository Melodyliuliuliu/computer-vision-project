"""POST-HOC analysis of the numeric-angle run (DESIGN.md §12). Written on 2026-12-05 05:33, AFTER RESULTS_ANGLE.md
(the pre-registered analysis) had been read. Nothing here is part of the pre-registration: every number is exploratory.

Questions it answers (all on Qwen3.5-4B with thinking, budget 4096):
  1. Object choice: is the §12 choice (7/13 alternate in blocked) different from §11 (12/13) on the same frames?
     Paired by family, exact McNemar. Also the forced-stop counts of both runs.
  2. Failure decomposition of the 13 blocked items: wrong object / right object but missed the red ball / hit it but
     the red ball left > 30 deg off / success; next to the geometry reference "alternate aimed at the red ball's centre".
  3. Coordinates written in the reasoning next to an object name ("Cyan (370, 160)"): error per axis if read as pixels
     vs as a 0-1000 normalized frame. A refinement of the pre-registered nearest-object check (which used every pair).
  4. Excerpts (descriptive only) for reading the blocked traces: last obstacle-related sentences and the end of the
     reasoning before the forced stop.

Usage (from force-physics-research):
  python -I vlm_qa/code/angle_posthoc.py --a-package A_scene_handoff_named --items vlm_qa/items \
      --results vlm_qa/results/1204/qwen3.5-4b --out vlm_qa/results/1204/angle
"""
import argparse, csv, json, math, re, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_angle import centre_angle, fmt_md, mcnemar, reasoning  # noqa: E402
from make_fp_handoff import ang_diff, straight_push  # noqa: E402

W, H = 832, 480
OBST_WORDS = r"grey|gray|cylinder|block|box|obstacle|pillar|wall|post|column"
NAMED_PAIR = re.compile(r"\b(?P<name>red|cyan|orange|" + OBST_WORDS + r")\b[^()\n]{0,30}?\(\s*(?P<x>\d{1,4}(?:\.\d+)?)\s*,\s*(?P<y>\d{1,4}(?:\.\d+)?)\s*\)", re.I)
OBST_SENT = re.compile(r"[^.\n]*\b(?:" + OBST_WORDS + r"|blocked|in the way|obstruct\w*|clear path|path is clear|clear of)\b[^.\n]*", re.I)


def role_of(r, colors, need_think=True):
    parsed = r.get("parsed")
    if need_think and "</think>" not in r.get("text", ""):
        return None
    obj = (parsed or {}).get("object", "")
    hit = [k for k in ("primary", "alternate") if colors[k] in obj]
    return hit[0] if len(hit) == 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-package", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ang_items = [json.loads(l) for l in open(args.items / "angle_items.jsonl")]
    r12 = {json.loads(l)["item_id"]: json.loads(l) for l in open(args.results / "raw_s1_angle_think4096.jsonl")}
    r11 = {json.loads(l)["item_id"]: json.loads(l) for l in open(args.results / "raw_s1_think4096.jsonl")}
    rows12 = {r["item_id"]: r for r in csv.DictReader(open(args.out / "angle_rows.csv")) if r["run"] == "thinking"}
    man = {(v["base_id"], v["variant"]): v for v in json.loads((args.a_package / "data/manifest_blender.json").read_text())["variants"]}

    md = ["# §12 事后分析（不在预注册之内）", "",
          "- 写于 2026-12-05 05:33，**在读过预注册分析 `RESULTS_ANGLE.md` 之后**。这里的数字全部是探索性的，不改变 §12 的预注册判定。",
          "- 生成：`code/angle_posthoc.py`；逐题数据：`posthoc_rows.csv`；摘录：`posthoc_excerpts.md`。", ""]
    out_rows, excerpts = [], ["# §12 blocked 推理摘录（事后，只做描述）", "",
                              "每题：与障碍物有关的最后 3 句；推理被强制截断前的最后约 700 字符；最终答案。原文，未改动。", ""]

    # ---------- 1. choice: §11 vs §12 ----------
    md += ["## 1. 物体选择：§12 与 §11 同一批首帧配对", "",
           "| 族 | 变体 | §11 选择 | §11 强制收尾 | §12 选择 | §12 强制收尾 | §12 推理 token |", "|---|---|---|---|---|---|---|"]
    pairs = {"blocked": [], "irrelevant_blocker": []}
    for it in ang_items:
        a, b = r11.get(it["source_item_id"]), r12.get(it["item_id"])
        if a is None or b is None:
            continue
        ra, rb = role_of(a, it["colors"]), role_of(b, it["colors"])
        pairs[it["variant"]].append((ra, rb, bool(a.get("forced")), bool(b.get("forced"))))
        md.append(f"| {it['base_id']} | {it['variant']} | {ra or '解析失败'} | {'是' if a.get('forced') else '否'} | "
                  f"{rb or '解析失败'} | {'是' if b.get('forced') else '否'} | {b.get('n_think')} |")
    md.append("")
    for var, P in pairs.items():
        alt11 = sum(p[0] == "alternate" for p in P)
        alt12 = sum(p[1] == "alternate" for p in P)
        only11 = sum(p[0] == "alternate" and p[1] != "alternate" for p in P)
        only12 = sum(p[1] == "alternate" and p[0] != "alternate" for p in P)
        f11, f12 = sum(p[2] for p in P), sum(p[3] for p in P)
        md.append(f"- {var}：选替代 §11 {alt11}/{len(P)}，§12 {alt12}/{len(P)}；只有 §11 选替代 {only11} 族，只有 §12 选替代 {only12} 族，"
                  f"exact McNemar p = {mcnemar(only11, only12):.3f}。强制收尾 §11 {f11}/{len(P)}，§12 {f12}/{len(P)}。")
    B11 = pairs["blocked"]
    for label, sel in (("强制收尾", True), ("自然写完", False)):
        sub = [p for p in B11 if p[2] == sel]
        md.append(f"- §11 blocked 中{label}的 {len(sub)} 题：选替代 {sum(p[0] == 'alternate' for p in sub)}/{len(sub)}。")
    md.append("")

    # ---------- 2. failure decomposition (blocked) ----------
    md += ["## 2. blocked 13 题的失败拆分（§12 开 thinking）", "",
           "参照：替代球正对红球中心推（只用 A 的 oracle，不涉及模型输出），T = 30° 是否成功。", "",
           "| 族 | 模型选的球 | 模型角度误差（相对正对中心） | 碰到红球所需半宽 | 模型结果 | 替代球正对中心推 | 归类 |", "|---|---|---|---|---|---|---|"]
    cats = {}
    for it in ang_items:
        if it["variant"] != "blocked":
            continue
        row = rows12[it["item_id"]]
        v = man[(it["base_id"], it["variant"])]
        orc = json.loads((args.a_package / v["oracle_json"]).read_text())
        goal = float(next(csv.DictReader(open(args.a_package / v["input_csv"])))["target_indirect_force_angle"])
        objs, obst = orc["objects"], orc["obstacles"]
        ca = centre_angle(objs["alternate"]["center_px"], objs["target"]["center_px"])
        fc, td = straight_push(objs, obst, "alternate", ca)
        ref_ok = fc == "target" and td is not None and ang_diff(td, goal) <= 30
        if row["chosen_role"] == "primary":
            cat = "选了被挡的原球"
        elif row["chosen_role"] != "alternate":
            cat = "解析失败"
        elif row["hit_first"] != "True":
            cat = "选对，没先碰到红球（瞄不准）"
        elif row["success_T30"] != "True":
            cat = "选对、碰到红球，但红球方向偏 > 30°"
        else:
            cat = "成功"
        cats[cat] = cats.get(cat, 0) + 1
        res = row["first_contact"] + ("" if not row["target_dir_error_deg"] else f"，红球偏 {float(row['target_dir_error_deg']):.1f}°")
        md.append(f"| {it['base_id']} | {row['chosen_role']} | {row['angle_err_centre_deg']} | {row['hit_halfwidth_deg']} | {res} | "
                  f"{'成功' if ref_ok else '失败'} | {cat} |")
        out_rows.append(dict(item_id=it["item_id"], base_id=it["base_id"], chosen_role=row["chosen_role"], category=cat,
                             centre_aim_alternate_success_T30=ref_ok))
    md += [""] + [f"- {k}：{v}/13" for k, v in cats.items()] + [""]

    # ---------- 3. named coordinates ----------
    md += ["## 3. 推理里点名物体的坐标：按像素读，还是按 0–1000 读", "",
           "只取紧跟在物体名后面的数对（例如 `Cyan (370, 160)`），每题每个物体取**最后一次**提到的坐标（即模型最终用来算的那个）。"
           "灰色障碍物取最近的一个。误差 = 与 oracle 中心的距离（像素），x、y 分开算。", "",
           "| 变体 | 物体-题数 | x 误差中位数：按像素 / 按 0–1000 | y 误差中位数：按像素 / 按 0–1000 | x 更像 0–1000 | y 更像 0–1000 |",
           "|---|---|---|---|---|---|"]
    coord_rows = []
    for it in ang_items:
        r = r12[it["item_id"]]
        v = man[(it["base_id"], it["variant"])]
        orc = json.loads((args.a_package / v["oracle_json"]).read_text())
        names = {"red": "target", it["colors"]["primary"]: "primary", it["colors"]["alternate"]: "alternate"}
        last = {}
        for m in NAMED_PAIR.finditer(reasoning(r["text"])):
            nm = m.group("name").lower()
            x, y = float(m.group("x")), float(m.group("y"))
            if nm in names:
                key, truth = names[nm], orc["objects"][names[nm]]["center_px"]
            elif orc["obstacles"]:
                o = min(orc["obstacles"], key=lambda o: min(math.dist((x, y), o["center_px"]), math.dist((x * W / 1000, y * H / 1000), o["center_px"])))
                key, truth = "obstacle:" + o["id"], o["center_px"]
            else:
                continue
            last[key] = (x, y, truth)
        for key, (x, y, (X, Y)) in last.items():
            coord_rows.append(dict(item_id=it["item_id"], variant=it["variant"], object=key, x=x, y=y, X=X, Y=Y,
                                   ex_px=abs(x - X), ex_k=abs(x * W / 1000 - X), ey_px=abs(y - Y), ey_k=abs(y * H / 1000 - Y)))
    for var in ("blocked", "irrelevant_blocker", None):
        C = [c for c in coord_rows if var is None or c["variant"] == var]
        if not C:
            continue
        med = lambda k: statistics.median(c[k] for c in C)  # noqa: E731
        md.append(f"| {var or '合计'} | {len(C)} | {med('ex_px'):.0f} / {med('ex_k'):.0f} | {med('ey_px'):.0f} / {med('ey_k'):.0f} | "
                  f"{sum(c['ex_k'] < c['ex_px'] for c in C)}/{len(C)} | {sum(c['ey_k'] < c['ey_px'] for c in C)}/{len(C)} |")
    if coord_rows:
        best = [min(c["ex_px"], c["ex_k"]) for c in coord_rows]
        besty = [min(c["ey_px"], c["ey_k"]) for c in coord_rows]
        md += ["", f"- 即使每个坐标都按对它最有利的读法算，误差中位数仍是 x {statistics.median(best):.0f} px、y {statistics.median(besty):.0f} px。"
               "作为比较：替代球要碰到红球，横向容许偏差约等于两球半径之和（约 44–46 px），而 blocked 的替代球离红球 396–630 px。", ""]
    with open(args.out / "posthoc_coords.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(coord_rows[0]) if coord_rows else ["item_id"])
        w.writeheader()
        w.writerows(coord_rows)

    # ---------- 4. excerpts ----------
    for it in ang_items:
        if it["variant"] != "blocked":
            continue
        r, row = r12[it["item_id"]], rows12[it["item_id"]]
        th = reasoning(r["text"])
        obs = [s.strip() for s in OBST_SENT.findall(th)]
        tail = th.rstrip()
        cut = tail.rfind("Considering the limited time")
        tail = (tail[:cut] if cut > 0 else tail).rstrip()[-700:]
        ans = r["text"].split("</think>", 1)[1].strip() if "</think>" in r["text"] else "(no </think>)"
        excerpts += [f"## {it['base_id']}（选 {row['chosen_role']}，角度 {row['angle_deg']}，正对中心 {row['centre_angle_deg']}，"
                     f"结果 {row['first_contact']}；与障碍物有关的句子共 {len(obs)} 句）", "",
                     "与障碍物有关的最后 3 句：", ""] + [f"- `{fmt_md(s)[:220]}`" for s in obs[-3:]] + \
                    ["", "截断前最后约 700 字符：", "", "```", tail, "```", "", f"最终答案：`{fmt_md(ans)[:200]}`", ""]

    with open(args.out / "posthoc_rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    (args.out / "POSTHOC.md").write_text("\n".join(md) + "\n")
    (args.out / "posthoc_excerpts.md").write_text("\n".join(excerpts) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
