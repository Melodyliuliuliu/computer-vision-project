"""DESIGN §14: §13 rerun with a neutral detection prompt (the object list removed).

Question: in §13 the 4B's boxes were accurate (median 1.1 px from the true centres) but the obstacle often carried a ball's
label ("red ball", "orange puck") or the prompt's own words ("other objects"), and execution was 4/13. The §13 prompt
listed the objects: "Detect every object on the table: the red ball, the cyan ball, the orange ball, and any other
objects." Does removing that list, and nothing else, fix the obstacle labels and with them execution?

Minimal pair: the §14 prompt is the §13 prompt with ": the red {noun}, the cyan {noun}, the orange {noun}, and any other
objects" removed (neutral_prompt() asserts this). Model, decoding, prefill and images are those of §13.

The model now names the colours itself, so the label -> ball rule needs synonyms. The §14 rule (fixed before the run and
applied unchanged to §13's outputs for the paired comparison):
  - label text = the "color" / "colour" value (if any) followed by the "label" value; lower case; whole words;
  - labels naming shadow / table / tabletop / surface / background / floor / ground are ignored;
  - a label with a grey-family word (GREY) is an obstacle, whatever else it says ("blue-gray cylinder");
  - otherwise the colour words (CLASS_WORDS) give the label's colours; no colour word -> obstacle; several colours ->
    the first of target, primary, alternate whose colour it names (as §13);
  - several boxes for one ball: the most specific colour word wins (tier 0 the colour itself, 1 close synonyms, 2 broad
    words), then the first box (as §13); the other boxes for that ball are dropped (as §13).
Planners, the 0-1000 reading and scoring are exactly §13's (detect_plan.plan / score). The pixel reading is not repeated.

Subcommands (run from force-physics-research):
  items     write vlm_qa/items/detect_neutral_items.jsonl (the 26 §13 images, neutral prompt, cond I-detect-neutral)
  baseline  §13's outputs under the §14 rule (written into DESIGN §14 before the run; uses no §14 output)
  analyze   the metrics of DESIGN §14 -> RESULTS_DETECT_NEUTRAL.md, detect_neutral_rows.csv, detect_neutral_audit.csv
"""
import argparse, collections, csv, json, math, re, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_angle import mcnemar, wilson  # noqa: E402
from detect_plan import (BOX_KEYS, H, OBJ, PREFILL, PROMPT as PROMPT13, TOLS, W, geometry as geometry13,  # noqa: E402
                         load_scene, oracle_rows, parse_dets as parse_dets13, plan, score)
from make_fp_handoff import ang_diff  # noqa: E402

RAW13, RAW14 = "raw_s1_detect.jsonl", "raw_s1_detect_neutral.jsonl"
LIST = ": the red {noun}, the cyan {noun}, the orange {noun}, and any other objects"
MAXD = 20.0
ROLES = ("target", "primary", "alternate")
IGNORE = {"shadow", "shadows", "table", "tabletop", "surface", "background", "floor", "ground"}
GREY = {"gray", "grey", "grayish", "greyish", "silver", "slate", "charcoal", "black", "white", "steel", "metal", "metallic"}
CLASS_WORDS = {   # colour -> (tier 0, tier 1, tier 2)
    "red": ({"red"}, {"reddish", "crimson", "scarlet"}, {"maroon", "ruby", "cherry", "brick", "coral", "salmon", "rose", "rosy",
                                                         "pink", "pinkish"}),
    "cyan": ({"cyan"}, {"teal", "turquoise", "aqua", "aquamarine"}, {"blue", "bluish", "green", "greenish", "mint", "seafoam"}),
    "orange": ({"orange"}, {"orangish", "orangey", "peach", "apricot", "amber"},
               {"tan", "beige", "khaki", "sand", "sandy", "caramel", "bronze", "copper", "yellow", "yellowish", "gold", "golden",
                "brown", "brownish"}),
}
SRC = {"s14": "§14 中性", "s13": "§13 列举"}


def neutral_prompt(noun):
    p13 = PROMPT13.format(noun=noun)
    p = p13.replace(LIST.format(noun=noun), "")
    assert p != p13 and not set(re.findall(r"[a-z]+", p.lower())) & {"red", "cyan", "orange", noun}, p
    return p


def parse_dets14(text):
    dets = []
    for m in OBJ.finditer(PREFILL + text):
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        b = next((d[k] for k in BOX_KEYS if k in d), None)
        if isinstance(b, list) and len(b) == 4 and all(isinstance(x, (int, float)) for x in b):
            label = " ".join(str(d[k]) for k in ("color", "colour", "label") if k in d)
            dets.append((label.lower(), [float(x) for x in b]))
    return dets


def tag_boxes(dets, colors):
    """§14 rule, per box: (tag, tier, n_colours); tag is 'ignore', 'obstacle' or a role."""
    out = []
    for label, _ in dets:
        ws = set(re.findall(r"[a-z]+", label))
        if ws & IGNORE:
            out.append(("ignore", None, 0))
            continue
        if ws & GREY:
            out.append(("obstacle", None, 0))
            continue
        hits = {c: min(t for t, words in enumerate(tiers) if ws & words) for c, tiers in CLASS_WORDS.items()
                if any(ws & words for words in tiers)}
        role = next((k for k in ROLES if colors[k] in hits), None)
        out.append(("obstacle", None, len(hits)) if role is None else (role, hits[colors[role]], len(hits)))
    return out


def centre_radius(box):
    x1, y1, x2, y2 = box
    return [(x1 + x2) / 2 * W / 1000, (y1 + y2) / 2 * H / 1000], (abs(x2 - x1) * W / 1000 + abs(y2 - y1) * H / 1000) / 4


def geometry14(dets, tags):
    obst, best = [], {}
    for i, ((_, box), (tag, tier, _)) in enumerate(zip(dets, tags)):
        if tag == "ignore":
            continue
        c, r = centre_radius(box)
        geo = dict(center_px=c, radius_px=r)
        if tag == "obstacle":
            obst.append(dict(id=f"det_{len(obst) + 1}", **geo))
        elif tag not in best or tier < best[tag][0]:
            best[tag] = (tier, geo)
    return {k: g for k, (_, g) in best.items()}, obst


def audit(dets, tags, orc, colors):
    """Each non-ignored box against its nearest true object (0-1000 reading); a label is right when it names that object's
    colour under the §14 rule (an obstacle: no ball colour)."""
    truth = [(k, o["center_px"], colors[k]) for k, o in orc["objects"].items()] + [(o["id"], o["center_px"], None) for o in orc["obstacles"]]
    rows = []
    for (label, box), (tag, _, _) in zip(dets, tags):
        if tag == "ignore":
            continue
        c, _ = centre_radius(box)
        k, tc, col = min(truth, key=lambda t: math.dist(c, t[1]))
        rows.append(dict(label=label, nearest=k, dist=math.dist(c, tc), ok=(colors[tag] if tag in ROLES else None) == col))
    near = lambda key, need_ok: any(a["nearest"] == key and a["dist"] <= MAXD and (a["ok"] or not need_ok) for a in rows)  # noqa: E731
    obst_ids = [o["id"] for o in orc["obstacles"]]
    return rows, dict(obstacle_found=all(near(o, False) for o in obst_ids), obstacle_labelled=all(near(o, True) for o in obst_ids),
                      balls_labelled=all(near(k, True) for k in ROLES),
                      all_labels_same=len(rows) > 1 and len({a["label"] for a in rows}) == 1)


def oracle_identity_success(dets, tags, orc, goal):
    """As detect_posthoc.py (§13, post hoc), now pre-registered: the 4B's boxes with the identity of the nearest true object
    (one-to-one, <= 20 px), same scan planner. Uses the oracle for identity only: an upper bound, not a runnable planner."""
    truth = [(k, o["center_px"]) for k, o in orc["objects"].items()] + [(o["id"], o["center_px"]) for o in orc["obstacles"]]
    boxes = [centre_radius(box) for (_, box), (tag, _, _) in zip(dets, tags) if tag != "ignore"]
    pairs = sorted((math.dist(c, t[1]), bi, ti) for bi, (c, _) in enumerate(boxes) for ti, t in enumerate(truth))
    used_b, used_t, objs, obst = set(), set(), {}, []
    for d, bi, ti in pairs:
        if d > MAXD or bi in used_b or ti in used_t:
            continue
        used_b.add(bi)
        used_t.add(ti)
        geo = dict(center_px=boxes[bi][0], radius_px=boxes[bi][1])
        if truth[ti][0] in ROLES:
            objs[truth[ti][0]] = geo
        else:
            obst.append(dict(id=truth[ti][0], **geo))
    role, ang, _ = plan(objs, obst, goal, "scan")
    return score(orc, goal, role, ang)["success_T30"]


def collect(raw_path, items, man, a_pkg, orows, src):
    raw = {}
    for line in open(raw_path):
        r = json.loads(line)
        raw[r["item_id"]] = r
    rows, audits, keys = [], [], collections.Counter()
    for it in items:
        r = raw.get(it["item_id"])
        if r is None:
            continue
        orc, goal = load_scene(a_pkg, man, it)
        text = r.get("text", "")
        for m in OBJ.finditer(PREFILL + text):
            try:
                keys.update(json.loads(m.group(0)).keys())
            except json.JSONDecodeError:
                pass
        dets = parse_dets14(text)
        tags = tag_boxes(dets, it["colors"])
        arows, a = audit(dets, tags, orc, it["colors"])
        audits.append(dict(source=src, base_id=it["base_id"], variant=it["variant"], n_boxes=len(dets),
                           n_ignored=sum(t[0] == "ignore" for t in tags), n_multi_colour=sum(t[2] > 1 for t in tags),
                           n_dropped=sum(t[0] in ROLES for t in tags) - len({t[0] for t in tags if t[0] in ROLES}), **a,
                           oracle_id_success_T30=oracle_identity_success(dets, tags, orc, goal),
                           labels=" ; ".join(f"{x['label']}->{x['nearest']}({x['dist']:.1f}px){'' if x['ok'] else '✗'}" for x in arows)))
        geos = {"r14": geometry14(dets, tags), "r13": geometry13(parse_dets13(text), it["colors"], "k")}
        for rule, (objs, obst) in geos.items():
            loc = {k: math.dist(objs[k]["center_px"], orc["objects"][k]["center_px"]) for k in ROLES if k in objs}
            for o in orc["obstacles"]:
                if obst:
                    loc[o["id"]] = min(math.dist(d["center_px"], o["center_px"]) for d in obst)
            for mode in ("scan", "centre"):
                role, ang, how = plan(objs, obst, goal, mode)
                orow = orows[(it["base_id"], it["variant"], mode)]
                rows.append(dict(source=src, rule=rule, planner=mode, base_id=it["base_id"], variant=it["variant"], n_boxes=len(dets),
                                 found_target="target" in objs, found_primary="primary" in objs, found_alternate="alternate" in objs,
                                 n_obst_det=len(obst), n_obst_true=len(orc["obstacles"]),
                                 loc_err_target=round(loc.get("target", float("nan")), 1),
                                 loc_err_primary=round(loc.get("primary", float("nan")), 1),
                                 loc_err_alternate=round(loc.get("alternate", float("nan")), 1),
                                 loc_err_obstacle=round(min((v for k, v in loc.items() if k.startswith("obstacle")), default=float("nan")), 1),
                                 role=role or "", angle="" if ang is None else round(ang, 2), how=how,
                                 oracle_role=orow["role"], oracle_angle=orow["angle"],
                                 angle_err_vs_oracle="" if ang is None or role != orow["role"] else round(ang_diff(ang, orow["angle"]), 2),
                                 **score(orc, goal, role, ang)))
    return rows, audits, keys


def load_all(args):
    man = {(v["base_id"], v["variant"]): v for v in json.loads((args.a_package / "data/manifest_blender.json").read_text())["variants"]}
    items13 = [json.loads(l) for l in open(args.items / "detect_items.jsonl")]
    orows = {(r["base_id"], r["variant"], r["planner"]): r for r in oracle_rows(args.a_package, man, items13)}
    return man, items13, orows


def summary(rows, audits, src, rule="r14"):
    out = {}
    for var in ("blocked", "irrelevant_blocker"):
        R = [r for r in rows if r["source"] == src and r["rule"] == rule and r["planner"] == "scan" and r["variant"] == var]
        C = [r for r in rows if r["source"] == src and r["rule"] == rule and r["planner"] == "centre" and r["variant"] == var]
        A = [a for a in audits if a["source"] == src and a["variant"] == var]
        out[var] = dict(n=len(R), scan=sum(r["success_T30"] for r in R), centre=sum(r["success_T30"] for r in C),
                        alternate=sum(r["role"] == "alternate" for r in R),
                        obstacle_found=sum(a["obstacle_found"] for a in A), obstacle_labelled=sum(a["obstacle_labelled"] for a in A),
                        balls_labelled=sum(a["balls_labelled"] for a in A), all_same=sum(a["all_labels_same"] for a in A),
                        oracle_id=sum(a["oracle_id_success_T30"] for a in A))
    return out


def cmd_items(args):
    out = []
    for line in open(args.items / "detect_items.jsonl"):
        it = json.loads(line)
        d = {k: it[k] for k in ("base_id", "variant", "colors", "image", "shape", "legal", "eval_group", "layout_group", "goal_deg",
                                "study", "source_item_id")}
        d.update(item_id=f"s1_detectN_{it['base_id']}_{it['variant']}", detect13_item_id=it["item_id"], cond="I-detect-neutral",
                 kind="gen", prompt=neutral_prompt(it["shape"]))
        out.append(d)
    p = args.items / "detect_neutral_items.jsonl"
    p.write_text("".join(json.dumps(d) + "\n" for d in out))
    print(f"wrote {p} ({len(out)} items; {len({d['prompt'] for d in out})} distinct prompt); prompt:\n{out[0]['prompt']}")


def cmd_baseline(args):
    man, items13, orows = load_all(args)
    rows, audits, keys = collect(args.results13 / RAW13, items13, man, args.a_package, orows, "s13")
    print("JSON keys in §13 outputs:", dict(keys))
    for rule in ("r14", "r13"):
        print(rule, json.dumps(summary(rows, audits, "s13", rule), ensure_ascii=False))
    for a in audits:
        if a["variant"] == "blocked":
            print(a["base_id"], a["obstacle_found"], a["obstacle_labelled"], a["oracle_id_success_T30"], a["labels"])


def cmd_analyze(args):
    man, items13, orows = load_all(args)
    items14 = [json.loads(l) for l in open(args.items / "detect_neutral_items.jsonl")]
    rows13, aud13, _ = collect(args.results13 / RAW13, items13, man, args.a_package, orows, "s13")
    rows14, aud14, keys14 = collect(args.results14 / RAW14, items14, man, args.a_package, orows, "s14")
    rows, audits = rows14 + rows13, aud14 + aud13
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("detect_neutral_rows.csv", rows), ("detect_neutral_audit.csv", audits)):
        with open(args.out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    S14, S13 = summary(rows, audits, "s14"), summary(rows, audits, "s13")

    def sel(src, rule, mode, var):
        return [r for r in rows if r["source"] == src and r["rule"] == rule and r["planner"] == mode and r["variant"] == var]

    def by_base(X, key):
        return {x["base_id"]: x[key] for x in X}

    vocab = collections.Counter(w for a in aud14 for lab in [x.split("->")[0] for x in a["labels"].split(" ; ") if x]
                                for w in re.findall(r"[a-z]+", lab))
    labels14 = collections.Counter(x.split("->")[0] for a in aud14 for x in a["labels"].split(" ; ") if x)
    md = ["# 中性检测提示词（DESIGN §14）：结果", "",
          "- 生成：`code/detect_neutral.py analyze`；逐题：`detect_neutral_rows.csv`（规划）、`detect_neutral_audit.csv`（标签）。判据写定于运行之前（DESIGN §14）。",
          "- 与 §13 唯一的差别：提示词删掉了 \": the red {noun}, the cyan {noun}, the orange {noun}, and any other objects\"。",
          "- 标签规则（§14 规则：同义词、灰色系算障碍物、忽略桌面和阴影）写定于运行之前，同样套用到 §13 的输出上做配对比较。", "",
          "## 1. 标签", "",
          f"- §14 输出里出现的 JSON 键：{dict(keys14)}。",
          f"- §14 的标签（次数）：{', '.join(f'{k} ×{v}' for k, v in labels14.most_common())}。",
          f"- §14 标签里的词（次数）：{', '.join(f'{k} ×{v}' for k, v in vocab.most_common())}。", "",
          "| 来源 | 变体 | 框出了障碍物 | 障碍物标签正确 | 三颗球标签都对 | 所有框同一标签 | 被忽略的框 | 多颜色标签 | 被丢掉的重复框 | 定位误差中位数 px：红 / 原 / 替 / 障 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for src, A_all in (("s14", aud14), ("s13", aud13)):
        for var in ("blocked", "irrelevant_blocker"):
            A = [a for a in A_all if a["variant"] == var]
            X = sel(src, "r14", "scan", var)
            med = lambda k: statistics.median([x[k] for x in X if not math.isnan(x[k])] or [float("nan")])  # noqa: E731
            md.append(f"| {SRC[src]} | {var} | {sum(a['obstacle_found'] for a in A)}/{len(A)} | {sum(a['obstacle_labelled'] for a in A)}/{len(A)} | "
                      f"{sum(a['balls_labelled'] for a in A)}/{len(A)} | {sum(a['all_labels_same'] for a in A)}/{len(A)} | "
                      f"{sum(a['n_ignored'] for a in A)} | {sum(a['n_multi_colour'] for a in A)} | {sum(a['n_dropped'] for a in A)} | "
                      f"{med('loc_err_target'):.1f} / {med('loc_err_primary'):.1f} / {med('loc_err_alternate'):.1f} / {med('loc_err_obstacle'):.1f} |")
    B = sel("s14", "r14", "scan", "blocked")
    ok = sum(x["success_T30"] for x in B)
    lo, hi = wilson(ok, len(B))
    verdict = ("中性提示词下，4B 检测 + 代码几何能执行" if ok >= 10 else "中性提示词下仍然执行不了" if ok <= 4 else "部分") if len(B) == 13 else "未跑完，不判定"
    notes = []
    if sum(not (x["found_target"] and (x["found_primary"] or x["found_alternate"])) for x in B) > 3:
        notes.append("格式或检测问题：超过 3 道 blocked 题没能得到可用的检测")
    md += ["", "## 2. 主指标：blocked，扫描规划器，§14 规则，T = 30°", "",
           f"- **{ok}/{len(B)}**（Wilson 95% {lo:.2f}–{hi:.2f}）；oracle 几何上限 13/13；§13 在同一规则下 {S13['blocked']['scan']}/13。",
           f"- **预注册判定：{verdict}**" + (f"（加注：{'；'.join(notes)}）" if notes else ""),
           "- 判据：≥ 10/13 能执行；≤ 4/13 仍然执行不了；5–9/13 部分。", ""]
    a14 = {a["base_id"]: a["obstacle_labelled"] for a in aud14 if a["variant"] == "blocked"}
    a13 = {a["base_id"]: a["obstacle_labelled"] for a in aud13 if a["variant"] == "blocked"}
    b_, c_ = sum(a14[k] and not a13[k] for k in a14), sum(a13[k] and not a14[k] for k in a14)
    p = mcnemar(b_, c_)
    mech = ("障碍物标签错误至少部分由列举物体的提示词诱导" if b_ > c_ and p < 0.05 else
            "中性提示词反而让障碍物标签更差" if c_ > b_ and p < 0.05 else "没有证据表明障碍物标签错误由提示词诱导")
    md += ["## 3. 机制检查：blocked 的障碍物标签，§14 对 §13 按族配对", "",
           f"- 障碍物标签正确：§14 {sum(a14.values())}/13，§13 {sum(a13.values())}/13；只有 §14 对 {b_} 族，只有 §13 对 {c_} 族，exact McNemar p = {p:.3f}。",
           f"- **预注册判定：{mech}**（判据：p < 0.05 且方向一致才下结论）。", ""]
    s14, s13 = by_base(B, "success_T30"), by_base(sel("s13", "r14", "scan", "blocked"), "success_T30")
    sb, sc = sum(s14[k] and not s13[k] for k in s14), sum(s13[k] and not s14[k] for k in s14)
    md += ["## 4. 次要指标", "",
           f"- 执行成功按族配对（blocked，扫描，T = 30°，同一 §14 规则）：只有 §14 成功 {sb} 族，只有 §13 成功 {sc} 族，exact McNemar p = {mcnemar(sb, sc):.3f}。",
           f"- 身份换成 oracle 的上限（4B 自己的框，扫描规划器，T = 30°）：§14 blocked {S14['blocked']['oracle_id']}/13，irrelevant {S14['irrelevant_blocker']['oracle_id']}/13；"
           f"§13 blocked {S13['blocked']['oracle_id']}/13，irrelevant {S13['irrelevant_blocker']['oracle_id']}/13。", "",
           "| 来源 | 规则 | 规划器 | 变体 | 选替代 | 先碰到红球 | T = 20° | T = 30° | T = 45° | 用了 fallback | 缺球（无方案） | oracle 上限（T = 30°） |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ceil = {(m, v): sum(r["success_T30"] for (b, vv, mm), r in orows.items() if mm == m and vv == v) for m in ("scan", "centre")
            for v in ("blocked", "irrelevant_blocker")}
    for src in ("s14", "s13"):
        for rule in ("r14", "r13"):
            for mode in ("scan", "centre"):
                for var in ("blocked", "irrelevant_blocker"):
                    X = sel(src, rule, mode, var)
                    md.append(f"| {SRC[src]} | {rule} | {mode} | {var} | {sum(x['role'] == 'alternate' for x in X)}/{len(X)} | "
                              f"{sum(x['hit_first'] for x in X)}/{len(X)} | " + " | ".join(f"{sum(x[f'success_T{T}'] for x in X)}/{len(X)}" for T in TOLS)
                              + f" | {sum(x['how'] == 'fallback' for x in X)} | {sum(x['how'] == 'missing' for x in X)} | {ceil[(mode, var)]}/13 |")
    md += ["", "## 5. blocked 逐题（§14，§14 规则，扫描规划器）", "",
           "| 族 | 框数 | 标签 → 最近的真实物体（距离；✗ = 标签不对） | 规划：球, 角度 | oracle 规划 | 结果 | §13 结果 |", "|---|---|---|---|---|---|---|"]
    A14 = {a["base_id"]: a for a in aud14 if a["variant"] == "blocked"}
    for x in B:
        res = x["first_contact"] + (f"，红球偏 {x['target_dir_error_deg']}°" if x["target_dir_error_deg"] != "" else "")
        md.append(f"| {x['base_id']} | {x['n_boxes']} | {A14[x['base_id']]['labels']} | {x['role'] or '—'}, {x['angle']}（{x['how']}） | "
                  f"{x['oracle_role']}, {x['oracle_angle']} | {res}{'，成功' if x['success_T30'] else ''} | {'成功' if s13[x['base_id']] else '失败'} |")
    (args.out / "RESULTS_DETECT_NEUTRAL.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["items", "baseline", "analyze"])
    ap.add_argument("--a-package", type=Path, default=Path("A_scene_handoff_named"))
    ap.add_argument("--items", type=Path, default=Path("vlm_qa/items"))
    ap.add_argument("--results13", type=Path, default=Path("vlm_qa/results/1204/qwen3.5-4b"))
    ap.add_argument("--results14", type=Path, default=Path("vlm_qa/results/1205/qwen3.5-4b"))
    ap.add_argument("--out", type=Path, default=Path("vlm_qa/results/1205/detect_neutral"))
    args = ap.parse_args()
    {"items": cmd_items, "baseline": cmd_baseline, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
