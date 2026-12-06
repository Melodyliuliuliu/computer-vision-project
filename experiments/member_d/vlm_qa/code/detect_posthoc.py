"""POST-HOC diagnostic for DESIGN §13, written 2026-12-05 05:53 AFTER RESULTS_DETECT.md (05:51) had been read. Not part of the
pre-registration; it does not change the §13 verdict.

The §13 boxes were accurate (median ~1 px) but their labels were often wrong (the grey obstacle called "red ball",
"orange puck", ...). This script separates the two:
  1. Label audit: match every box to the nearest oracle object (centre distance) and check whether its label names that
     object's colour (an obstacle counts as correctly labelled when its label names none of red / cyan / orange).
  2. "Correct identities" plan: give every box the identity of its nearest oracle object (each oracle object at most
     once; boxes farther than 20 px from every unused object are dropped), keep the 4B's box centre and size, and run
     the same scan planner as §13. This uses the oracle for IDENTITY ONLY, so it is an upper bound for "the 4B's boxes
     with correct labels", not a planner anyone could run.

Usage (from force-physics-research):
  python -I vlm_qa/code/detect_posthoc.py
"""
import csv, json, math, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_plan import H, RAW, W, load_scene, parse_dets, plan, score  # noqa: E402

A = Path("A_scene_handoff_named")
ITEMS = Path("vlm_qa/items/detect_items.jsonl")
RES = Path("vlm_qa/results/1204/qwen3.5-4b")
OUT = Path("vlm_qa/results/1204/detect")
MAXD = 20.0


def main():
    man = {(v["base_id"], v["variant"]): v for v in json.loads((A / "data/manifest_blender.json").read_text())["variants"]}
    items = [json.loads(l) for l in open(ITEMS)]
    raw = {json.loads(l)["item_id"]: json.loads(l) for l in open(RES / RAW)}
    rows = []
    for it in items:
        orc, goal = load_scene(A, man, it)
        truth = [(k, o["center_px"], o["radius_px"], it["colors"][k]) for k, o in orc["objects"].items()]
        truth += [(o["id"], o["center_px"], o["radius_px"], None) for o in orc["obstacles"]]
        boxes = []
        for label, (x1, y1, x2, y2) in parse_dets(raw[it["item_id"]]["text"]):
            c = [(x1 + x2) / 2 * W / 1000, (y1 + y2) / 2 * H / 1000]
            r = (abs(x2 - x1) * W / 1000 + abs(y2 - y1) * H / 1000) / 4
            boxes.append((label, c, r))
        # 1. label audit (each box against its nearest oracle object)
        audit = []
        for label, c, r in boxes:
            k, tc, tr, col = min(truth, key=lambda t: math.dist(c, t[1]))
            named = [x for x in ("red", "cyan", "orange") if x in label]
            ok = (named == [col]) if col else not named
            audit.append(dict(label=label, nearest=k, dist=math.dist(c, tc), label_ok=ok))
        obst_ids = [o["id"] for o in orc["obstacles"]]
        obst_found = all(any(a["nearest"] == oid and a["dist"] <= MAXD for a in audit) for oid in obst_ids)
        obst_labelled = all(any(a["nearest"] == oid and a["dist"] <= MAXD and a["label_ok"] for a in audit) for oid in obst_ids)
        # 2. plan with oracle identities on the 4B's boxes
        pairs = sorted(((math.dist(c, t[1]), bi, ti) for bi, (_, c, _) in enumerate(boxes) for ti, t in enumerate(truth)))
        used_b, used_t, objs, obst = set(), set(), {}, []
        for d, bi, ti in pairs:
            if d > MAXD or bi in used_b or ti in used_t:
                continue
            used_b.add(bi)
            used_t.add(ti)
            k = truth[ti][0]
            geo = dict(center_px=boxes[bi][1], radius_px=boxes[bi][2])
            if k in ("target", "primary", "alternate"):
                objs[k] = geo
            else:
                obst.append(dict(id=k, **geo))
        role, ang, how = plan(objs, obst, goal, "scan")
        sc = score(orc, goal, role, ang)
        rows.append(dict(item_id=it["item_id"], base_id=it["base_id"], variant=it["variant"], n_boxes=len(boxes),
                         boxes_matched=len(used_b), max_match_dist=round(max((a["dist"] for a in audit), default=float("nan")), 1),
                         labels_ok=sum(a["label_ok"] for a in audit), obstacle_found=obst_found, obstacle_labelled=obst_labelled,
                         all_labels_same=len(boxes) > 1 and len({a["label"] for a in audit}) == 1,
                         labels=" ; ".join(f"{a['label']}->{a['nearest']}({a['dist']:.1f}px)" for a in audit),
                         oracle_id_role=role or "", oracle_id_angle="" if ang is None else round(ang, 2),
                         oracle_id_success_T30=sc["success_T30"]))
    with open(OUT / "posthoc_detect_rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["# §13 事后诊断（不在预注册之内）", "",
          "- 写于 2026-12-05 05:53，在读过 `RESULTS_DETECT.md` 之后。不改变 §13 的预注册判定。",
          "- 生成：`code/detect_posthoc.py`；逐题：`posthoc_detect_rows.csv`。", "",
          "## 1. 标签审计：每个框对应最近的真实物体，标签是否叫对了它的颜色", "",
          "| 变体 | 框都在某个真实物体 20 px 内 | 框出了障碍物 | 障碍物标签正确（没叫成红/青/橙） | 所有框标签都一样 | 标签正确的框 |", "|---|---|---|---|---|---|"]
    for var in ("blocked", "irrelevant_blocker"):
        R = [r for r in rows if r["variant"] == var]
        md.append(f"| {var} | {sum(r['max_match_dist'] <= MAXD for r in R)}/{len(R)} | {sum(r['obstacle_found'] for r in R)}/{len(R)} | "
                  f"{sum(r['obstacle_labelled'] for r in R)}/{len(R)} | {sum(r['all_labels_same'] for r in R)}/{len(R)} | "
                  f"{sum(r['labels_ok'] for r in R)}/{sum(r['n_boxes'] for r in R)} |")
    allc = [float(x.split("(")[1].split("px")[0]) for r in rows for x in r["labels"].split(" ; ") if "(" in x]
    md += ["", f"- 所有框到最近真实物体的距离：中位数 {statistics.median(allc):.1f} px，最大 {max(allc):.1f} px（共 {len(allc)} 个框）。", "",
           "## 2. 如果身份都对：4B 的框 + oracle 身份 + 同一个扫描规划器", "",
           "这里用 oracle 只是为了给框贴对身份；位置和大小仍是 4B 的框。这是\"4B 的框 + 正确标签\"的上限，不是可以实际运行的规划器。", ""]
    for var in ("blocked", "irrelevant_blocker"):
        R = [r for r in rows if r["variant"] == var]
        md.append(f"- {var}：T = 30° 成功 {sum(r['oracle_id_success_T30'] for r in R)}/{len(R)}；"
                  f"其中框出了障碍物的 {sum(r['obstacle_found'] for r in R)} 题成功 {sum(r['oracle_id_success_T30'] for r in R if r['obstacle_found'])}。")
    md += ["", "## 3. blocked 逐题标签", "", "| 族 | 框数 | 标签 → 最近的真实物体（距离） | 身份对时的结果 |", "|---|---|---|---|"]
    for r in rows:
        if r["variant"] == "blocked":
            md.append(f"| {r['base_id']} | {r['n_boxes']} | {r['labels']} | {r['oracle_id_role']}, {r['oracle_id_angle']}：{'成功' if r['oracle_id_success_T30'] else '失败'} |")
    (OUT / "POSTHOC_DETECT.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
