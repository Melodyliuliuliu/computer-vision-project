"""DESIGN §15: detection prompts that give the colour words but list no objects (three arms).

Background. §13 listed the objects in the detection prompt ("Detect every object on the table: the red ball, the cyan
ball, the orange ball, and any other objects.") and the obstacle was often labelled as one of the listed objects
(obstacle labelled correctly 4/13, execution 4/13). §14 removed the list: every obstacle was "gray" and execution was
13/13, but only with a broad synonym table, because the 4B used its own colour words (red ball "pink", cyan "blue",
orange "yellow" / "brown"). With the task's exact colour words only (tier 0), §14 was 4/13.

§15 inserts one sentence into the §14 prompt, right after "Detect every object on the table." (vocab_prompt() asserts
that nothing else changes and that no object noun appears):
  c4  closed, with gray:     "For the color, use exactly one of these words: red, cyan, orange, gray."
  o4  open, with gray:       "For the color, use one of these words: red, cyan, orange, gray. If an object has a
                              different color, name that color."
  o3  open, without gray:    "For the color, use one of these words: red, cyan, orange. If an object has a different
                              color, name that color."
Primary (practical): c4, blocked, scan planner, rule r15. Can a closed colour vocabulary replace the synonym table?
Mechanism: blocked obstacle labels under r15, o3 against §13 and against §14. Was the §13 failure caused by listing the
objects, or does naming the task's colours already cause it?

Rules (fixed before the run): r15 = the §14 rule with the colour table cut to tier 0 (only the words red / cyan / orange
map a label to a ball; no synonym table); r14 = the §14 rule unchanged (tiers 0-2), secondary. Grey-family words make a
label an obstacle and table / shadow labels are ignored under both, as in §14. Planners, the 0-1000 reading and scoring
are §13's (detect_plan.plan / score).

Subcommands (run from force-physics-research):
  items     write vlm_qa/items/detect_vocab_items.jsonl (the 26 §13 images x 3 arms = 78 items, interleaved by image)
  baseline  §13's and §14's outputs under r15 / r14 (written into DESIGN §15 before the run; uses no §15 output)
  analyze   the metrics of DESIGN §15 -> RESULTS_DETECT_VOCAB.md, detect_vocab_rows.csv, detect_vocab_audit.csv,
            detect_vocab_names.csv
"""
import argparse, collections, csv, json, math, re, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_angle import mcnemar, wilson  # noqa: E402
from detect_neutral import (CLASS_WORDS, GREY, IGNORE, MAXD, RAW13, RAW14, ROLES, audit, centre_radius,  # noqa: E402
                            geometry14, neutral_prompt, oracle_identity_success, parse_dets14, tag_boxes)
from detect_plan import OBJ, PREFILL, TOLS, load_scene, oracle_rows, plan, score  # noqa: E402
from make_fp_handoff import ang_diff  # noqa: E402

RAW15 = "raw_s1_detect_vocab.jsonl"
ANCHOR = "Detect every object on the table."
VOCAB = {
    "c4": "For the color, use exactly one of these words: red, cyan, orange, gray.",
    "o4": "For the color, use one of these words: red, cyan, orange, gray. If an object has a different color, name that color.",
    "o3": "For the color, use one of these words: red, cyan, orange. If an object has a different color, name that color.",
}
ARMS = ("c4", "o4", "o3")
RULES = {"r15": 0, "r14": 2}          # rule -> highest synonym tier used
SRC = {"c4": "§15 c4 封闭 4 词", "o4": "§15 o4 开放 4 词", "o3": "§15 o3 开放 3 词（无 gray）", "s14": "§14 中性", "s13": "§13 列举物体"}
ORDER = ("s13", "o3", "o4", "c4", "s14")
TASK_WORDS = {"red", "cyan", "orange", "gray", "grey"}
TYPE_WORDS = {"ball", "balls", "sphere", "spheres", "cylinder", "cylinders", "puck", "pucks", "disc", "disk", "object", "objects",
              "block", "circle", "coin", "obstacle", "obstacles", "post", "pillar", "cube", "box", "can", "cup"}


def vocab_prompt(noun, arm):
    p14 = neutral_prompt(noun)
    assert p14.count(ANCHOR) == 1, p14
    p = p14.replace(ANCHOR, f"{ANCHOR} {VOCAB[arm]}")
    assert p.replace(f" {VOCAB[arm]}", "") == p14 and noun not in re.findall(r"[a-z]+", p.lower()), p
    return p


def tag_boxes15(dets, colors, max_tier):
    """The §14 rule with the colour table cut to tiers <= max_tier (max_tier 2 is the §14 rule itself)."""
    out = []
    for label, _ in dets:
        ws = set(re.findall(r"[a-z]+", label))
        if ws & IGNORE:
            out.append(("ignore", None, 0))
            continue
        if ws & GREY:
            out.append(("obstacle", None, 0))
            continue
        hits = {c: min(t for t, words in enumerate(tiers[:max_tier + 1]) if ws & words) for c, tiers in CLASS_WORDS.items()
                if any(ws & words for words in tiers[:max_tier + 1])}
        role = next((k for k in ROLES if colors[k] in hits), None)
        out.append(("obstacle", None, len(hits)) if role is None else (role, hits[colors[role]], len(hits)))
    return out


def colour_part(label):
    ws = [w for w in re.findall(r"[a-z]+", label) if w not in TYPE_WORDS]
    return " ".join(ws) or "(无颜色词)"


def names(dets, orc, colors, src, it):
    """What each true object was called: each non-ignored box goes to its nearest true object (<= 20 px); each object
    takes its closest box (as detect_neutral_posthoc.py, now pre-registered)."""
    truth = [(k, o["center_px"]) for k, o in orc["objects"].items()] + [(o["id"], o["center_px"]) for o in orc["obstacles"]]
    tags = tag_boxes15(dets, colors, 0)
    assigned = collections.defaultdict(list)
    for (label, box), t in zip(dets, tags):
        if t[0] == "ignore":
            continue
        c, _ = centre_radius(box)
        k, tc = min(truth, key=lambda x: math.dist(c, x[1]))
        if math.dist(c, tc) <= MAXD:
            assigned[k].append((math.dist(c, tc), label))
    return [dict(source=src, base_id=it["base_id"], variant=it["variant"], object=k,
                 kind="obstacle" if k not in ROLES else k, task_colour=colors.get(k, "gray"),
                 word=colour_part(min(assigned[k])[1]) if assigned[k] else "(没框出)") for k, _ in truth]


def collect(raw_path, items, man, a_pkg, orows, src_of):
    raw = {}
    for line in open(raw_path):
        r = json.loads(line)
        raw[r["item_id"]] = r
    rows, audits, name_rows, keys = [], [], [], collections.Counter()
    for it in items:
        r = raw.get(it["item_id"])
        if r is None:
            continue
        src = src_of(it)
        orc, goal = load_scene(a_pkg, man, it)
        text = r.get("text", "")
        for m in OBJ.finditer(PREFILL + text):
            try:
                keys[(src, tuple(sorted(json.loads(m.group(0)).keys())))] += 1
            except json.JSONDecodeError:
                pass
        dets = parse_dets14(text)
        name_rows += names(dets, orc, it["colors"], src, it)
        for rule, tier in RULES.items():
            tags = tag_boxes15(dets, it["colors"], tier)
            arows, a = audit(dets, tags, orc, it["colors"])
            used = [lab for (lab, _), t in zip(dets, tags) if t[0] != "ignore"]
            audits.append(dict(source=src, rule=rule, base_id=it["base_id"], variant=it["variant"], n_boxes=len(dets),
                               n_ignored=sum(t[0] == "ignore" for t in tags), n_multi_colour=sum(t[2] > 1 for t in tags),
                               n_dropped=sum(t[0] in ROLES for t in tags) - len({t[0] for t in tags if t[0] in ROLES}),
                               n_off_vocab=sum(not (set(re.findall(r"[a-z]+", lab)) & TASK_WORDS) for lab in used), **a,
                               oracle_id_success_T30=oracle_identity_success(dets, tags, orc, goal),
                               labels=" ; ".join(f"{x['label']}->{x['nearest']}({x['dist']:.1f}px){'' if x['ok'] else '✗'}" for x in arows)))
            objs, obst = geometry14(dets, tags)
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
    return rows, audits, name_rows, keys


def load_all(args):
    man = {(v["base_id"], v["variant"]): v for v in json.loads((args.a_package / "data/manifest_blender.json").read_text())["variants"]}
    items13 = [json.loads(l) for l in open(args.items / "detect_items.jsonl")]
    items14 = [json.loads(l) for l in open(args.items / "detect_neutral_items.jsonl")]
    orows = {(r["base_id"], r["variant"], r["planner"]): r for r in oracle_rows(args.a_package, man, items13)}
    return man, items13, items14, orows


def collect_old(args, man, items13, items14, orows):
    r13, a13, n13, _ = collect(args.results13 / RAW13, items13, man, args.a_package, orows, lambda it: "s13")
    r14, a14, n14, _ = collect(args.results14 / RAW14, items14, man, args.a_package, orows, lambda it: "s14")
    return r13 + r14, a13 + a14, n13 + n14


def summary(rows, audits, src, rule):
    out = {}
    for var in ("blocked", "irrelevant_blocker"):
        R = [r for r in rows if r["source"] == src and r["rule"] == rule and r["planner"] == "scan" and r["variant"] == var]
        C = [r for r in rows if r["source"] == src and r["rule"] == rule and r["planner"] == "centre" and r["variant"] == var]
        A = [a for a in audits if a["source"] == src and a["rule"] == rule and a["variant"] == var]
        out[var] = dict(n=len(R), scan=sum(r["success_T30"] for r in R), centre=sum(r["success_T30"] for r in C),
                        obstacle_found=sum(a["obstacle_found"] for a in A), obstacle_labelled=sum(a["obstacle_labelled"] for a in A),
                        balls_labelled=sum(a["balls_labelled"] for a in A), all_same=sum(a["all_labels_same"] for a in A),
                        oracle_id=sum(a["oracle_id_success_T30"] for a in A))
    return out


def cmd_items(args):
    out = []
    for line in open(args.items / "detect_items.jsonl"):
        it = json.loads(line)
        for arm in ARMS:
            d = {k: it[k] for k in ("base_id", "variant", "colors", "image", "shape", "legal", "eval_group", "layout_group", "goal_deg",
                                    "study", "source_item_id")}
            d.update(item_id=f"s1_detectV_{arm}_{it['base_id']}_{it['variant']}", detect13_item_id=it["item_id"], arm=arm,
                     cond=f"I-detect-vocab-{arm}", kind="gen", prompt=vocab_prompt(it["shape"], arm))
            out.append(d)
    p = args.items / "detect_vocab_items.jsonl"
    p.write_text("".join(json.dumps(d) + "\n" for d in out))
    print(f"wrote {p} ({len(out)} items)")
    for arm in ARMS:
        ps = {d["prompt"] for d in out if d["arm"] == arm}
        print(f"\n[{arm}] {len(ps)} distinct prompt(s):\n{ps.pop()}")


def fmt_p(p):
    """Display only (added 12:09 after the first analyze run at 12:08:52 printed 12-vs-0 as "p = 0.000"; no number changed)."""
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def cmd_baseline(args):
    man, items13, items14, orows = load_all(args)
    # sanity: with all tiers, tag_boxes15 is the §14 rule itself
    for name, items, path in (("s13", items13, args.results13 / RAW13), ("s14", items14, args.results14 / RAW14)):
        raw = {json.loads(l)["item_id"]: json.loads(l) for l in open(path)}
        for it in items:
            dets = parse_dets14(raw[it["item_id"]]["text"])
            assert tag_boxes15(dets, it["colors"], 2) == tag_boxes(dets, it["colors"]), (name, it["item_id"])
    print("tag_boxes15(max_tier=2) == detect_neutral.tag_boxes on all §13 and §14 outputs")
    rows, audits, _ = collect_old(args, man, items13, items14, orows)
    print("| 来源 | 规则 | 变体 | 扫描成功 | 正对中心成功 | 框出障碍物 | 障碍物标签正确 | 三颗球标签都对 | 所有框同一标签 | 身份换成 oracle 的上限 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for src in ("s13", "s14"):
        for rule in RULES:
            S = summary(rows, audits, src, rule)
            for var in ("blocked", "irrelevant_blocker"):
                s = S[var]
                print(f"| {SRC[src]} | {rule} | {var} | {s['scan']}/{s['n']} | {s['centre']}/{s['n']} | {s['obstacle_found']}/{s['n']} | "
                      f"{s['obstacle_labelled']}/{s['n']} | {s['balls_labelled']}/{s['n']} | {s['all_same']}/{s['n']} | {s['oracle_id']}/{s['n']} |")


def paired(audits, src_a, src_b, key, rule="r15", var="blocked"):
    A = {a["base_id"]: a[key] for a in audits if a["source"] == src_a and a["rule"] == rule and a["variant"] == var}
    B = {a["base_id"]: a[key] for a in audits if a["source"] == src_b and a["rule"] == rule and a["variant"] == var}
    assert set(A) == set(B) and len(A) == 13, (src_a, src_b, len(A), len(B))
    b, c = sum(A[k] and not B[k] for k in A), sum(B[k] and not A[k] for k in A)
    return sum(A.values()), sum(B.values()), b, c, mcnemar(b, c)


def cmd_analyze(args):
    man, items13, items14, orows = load_all(args)
    items15 = [json.loads(l) for l in open(args.items / "detect_vocab_items.jsonl")]
    rows15, aud15, names15, keys15 = collect(args.results15 / RAW15, items15, man, args.a_package, orows, lambda it: it["arm"])
    rows_old, aud_old, names_old = collect_old(args, man, items13, items14, orows)
    rows, audits, name_rows = rows15 + rows_old, aud15 + aud_old, names15 + names_old
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("detect_vocab_rows.csv", rows), ("detect_vocab_audit.csv", audits), ("detect_vocab_names.csv", name_rows)):
        with open(args.out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    def sel(src, rule, mode, var):
        return [r for r in rows if r["source"] == src and r["rule"] == rule and r["planner"] == mode and r["variant"] == var]

    n_done = collections.Counter(a["source"] for a in aud15 if a["rule"] == "r15")
    md = ["# 颜色词提示词（DESIGN §15）：结果", "",
          "- 生成：`code/detect_vocab.py analyze`；逐题：`detect_vocab_rows.csv`（规划）、`detect_vocab_audit.csv`（标签）、"
          "`detect_vocab_names.csv`（每个真实物体被叫成什么）。判据写定于运行之前（DESIGN §15）。",
          f"- 完成题数：{dict(n_done)}（每组应为 26）。",
          "- 三组提示词都只在 §14 的提示词里 \"Detect every object on the table.\" 之后插入一句，都不列举物体：",
          *[f"  - {arm}：\"{VOCAB[arm]}\"" for arm in ARMS],
          "- 规则：r15 = §14 规则只留第 0 档（只有 red / cyan / orange 原词能把标签归到球，不用同义词表）；r14 = §14 规则原样（含同义词表），作次要指标。", ""]

    # 1. primary
    B = sel("c4", "r15", "scan", "blocked")
    ok = sum(x["success_T30"] for x in B)
    lo, hi = wilson(ok, len(B)) if B else (float("nan"), float("nan"))
    verdict = (("给出封闭的颜色词表后，不用同义词表也能执行" if ok >= 10 else "封闭的颜色词表不能替代同义词表" if ok <= 4 else "部分")
               if len(B) == 13 else "未跑完，不判定")
    unusable = sum(not (x["found_target"] and (x["found_primary"] or x["found_alternate"])) for x in B)
    S = {src: {rule: summary(rows, audits, src, rule) for rule in RULES} for src in ORDER}
    md += ["## 1. 主指标：c4（封闭 4 词），blocked，扫描规划器，r15 规则（不用同义词表），T = 30°", "",
           f"- **{ok}/{len(B)}**（Wilson 95% {lo:.2f}–{hi:.2f}）；oracle 几何上限 13/13。",
           f"- 对照：§14 中性在 r15 下 {S['s14']['r15']['blocked']['scan']}/13、在 r14（含同义词表）下 {S['s14']['r14']['blocked']['scan']}/13；"
           f"§13 列举物体 {S['s13']['r15']['blocked']['scan']}/13。",
           f"- **预注册判定：{verdict}**" + ("（加注：格式或检测问题，超过 3 道 blocked 题没有可用检测）" if unusable > 3 else ""),
           "- 判据：≥ 10/13 能执行；≤ 4/13 不能替代；5–9/13 部分。", ""]

    # 2. mechanism
    n13, no3, b1, c1, p1 = paired(audits, "o3", "s13", "obstacle_labelled")
    _, n14, b2, c2, p2 = paired(audits, "o3", "s14", "obstacle_labelled")
    better13 = b1 > c1 and p1 < 0.05
    worse14 = c2 > b2 and p2 < 0.05
    if better13 and not worse14:
        mech = "§13 的障碍物认错主要来自列举物体，不是颜色词本身"
    elif worse14 and not better13:
        mech = "只给出任务的颜色词（不给 gray）就足以让障碍物被认错"
        if c1 > b1 and p1 < 0.05:
            mech += "，而且比列举物体还差"
    elif better13 and worse14:
        mech = "列举物体和颜色词都有作用"
    else:
        mech = "分不开（差异不显著；n = 13 只能检测大效应）"
    ob = {src: S[src]["r15"]["blocked"]["obstacle_labelled"] for src in ORDER}
    md += ["## 2. 机制检查：blocked 的障碍物标签（r15 审计：没被叫成 red / cyan / orange），按族配对", "",
           "- 障碍物标签正确：" + "，".join(f"{SRC[s]} {ob[s]}/13" for s in ORDER) + "。",
           f"- o3 对 §13：只有 o3 对 {b1} 族，只有 §13 对 {c1} 族，exact McNemar p {fmt_p(p1)}。",
           f"- o3 对 §14：只有 §14 对 {c2} 族，只有 o3 对 {b2} 族，exact McNemar p {fmt_p(p2)}。",
           f"- **预注册判定：{mech}**",
           "- 判据：o3 显著好于 §13 且与 §14 无显著差异 → 来自列举物体；o3 显著差于 §14 且与 §13 无显著差异 → 颜色词就足以诱导；"
           "两者都显著 → 都有作用；都不显著 → 分不开。显著指 exact McNemar p < 0.05 且方向一致。", ""]

    # 3. secondary
    _, _, bg, cg, pg = paired(audits, "o4", "o3", "obstacle_labelled")
    md += ["## 3. 次要指标", "",
           f"1. 给不给 gray（o4 对 o3，blocked 障碍物标签正确）：o4 {ob['o4']}/13，o3 {ob['o3']}/13；只有 o4 对 {bg} 族，只有 o3 对 {cg} 族，p {fmt_p(pg)}。"]
    bl = []
    for arm in ARMS:
        na, n14b, b_, c_, p_ = paired(audits, arm, "s14", "balls_labelled")
        bl.append(f"{arm} {na}/13（只有 {arm} 对 {b_} 族，只有 §14 对 {c_} 族，p {fmt_p(p_)}）")
    md.append(f"2. 三颗球都被叫成任务里的原词（r15 审计，blocked）：§14 {S['s14']['r15']['blocked']['balls_labelled']}/13；" + "；".join(bl) + "。")
    off = []
    for arm in ARMS:
        A = [a for a in audits if a["source"] == arm and a["rule"] == "r15"]
        off.append(f"{arm} {sum(a['n_off_vocab'] for a in A)}/{sum(a['n_boxes'] - a['n_ignored'] for a in A)}")
    md.append("3. 不含 red / cyan / orange / gray 任何一个词的标签（不算被忽略的框；全部 26 题）：" + "，".join(off) + "。")
    sx = []
    for arm in ARMS:
        a_ = {x["base_id"]: x["success_T30"] for x in sel(arm, "r15", "scan", "blocked")}
        s_ = {x["base_id"]: x["success_T30"] for x in sel("s14", "r14", "scan", "blocked")}
        b_, c_ = sum(a_[k] and not s_[k] for k in a_), sum(s_[k] and not a_[k] for k in a_)
        sx.append(f"{arm}（r15）{sum(a_.values())}/13 对 §14（r14）{sum(s_.values())}/13：只有 {arm} 成功 {b_} 族，只有 §14 成功 {c_} 族，p {fmt_p(mcnemar(b_, c_))}")
    md.append("4. 不用同义词表的 §15 对用同义词表的 §14（blocked 执行，扫描，按族配对）：" + "；".join(sx) + "。")
    md.append("5. 身份换成 oracle 的上限（4B 自己的框，扫描规划器，T = 30°，blocked / irrelevant）：" + "，".join(
        f"{SRC[s]} {S[s]['r15']['blocked']['oracle_id']}/13 / {S[s]['r15']['irrelevant_blocker']['oracle_id']}/13" for s in ORDER) + "。")
    md += ["", "### 3.1 标签审计（r15）", "",
           "| 来源 | 变体 | 框出了障碍物 | 障碍物标签正确 | 三颗球标签都对 | 所有框同一标签 | 被忽略的框 | 多颜色标签 | 被丢掉的重复框 | 定位误差中位数 px：红 / 原 / 替 / 障 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for src in ORDER:
        for var in ("blocked", "irrelevant_blocker"):
            A = [a for a in audits if a["source"] == src and a["rule"] == "r15" and a["variant"] == var]
            X = sel(src, "r15", "scan", var)
            med = lambda k: statistics.median([x[k] for x in X if not math.isnan(x[k])] or [float("nan")])  # noqa: E731
            md.append(f"| {SRC[src]} | {var} | {sum(a['obstacle_found'] for a in A)}/{len(A)} | {sum(a['obstacle_labelled'] for a in A)}/{len(A)} | "
                      f"{sum(a['balls_labelled'] for a in A)}/{len(A)} | {sum(a['all_labels_same'] for a in A)}/{len(A)} | "
                      f"{sum(a['n_ignored'] for a in A)} | {sum(a['n_multi_colour'] for a in A)} | {sum(a['n_dropped'] for a in A)} | "
                      f"{med('loc_err_target'):.1f} / {med('loc_err_primary'):.1f} / {med('loc_err_alternate'):.1f} / {med('loc_err_obstacle'):.1f} |")
    md += ["", "### 3.2 执行（T = 20° / 30° / 45°；oracle 上限是同一规划器用真实位置的结果）", "",
           "| 来源 | 规则 | 规划器 | 变体 | 选替代 | 先碰到红球 | T = 20° | T = 30° | T = 45° | 用了 fallback | 缺球（无方案） | oracle 上限（T = 30°） |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ceil = {(m, v): sum(r["success_T30"] for (b, vv, mm), r in orows.items() if mm == m and vv == v) for m in ("scan", "centre")
            for v in ("blocked", "irrelevant_blocker")}
    for src in ORDER:
        for rule in RULES:
            for mode in ("scan", "centre"):
                for var in ("blocked", "irrelevant_blocker"):
                    X = sel(src, rule, mode, var)
                    md.append(f"| {SRC[src]} | {rule} | {mode} | {var} | {sum(x['role'] == 'alternate' for x in X)}/{len(X)} | "
                              f"{sum(x['hit_first'] for x in X)}/{len(X)} | " + " | ".join(f"{sum(x[f'success_T{T}'] for x in X)}/{len(X)}" for T in TOLS)
                              + f" | {sum(x['how'] == 'fallback' for x in X)} | {sum(x['how'] == 'missing' for x in X)} | {ceil[(mode, var)]}/13 |")
    md += ["", "### 3.3 每个真实物体被叫成什么（离它最近、≤ 20 px 的框的颜色词）", "",
           "| 变体 | 物体（任务里的颜色） | " + " | ".join(SRC[s] for s in ORDER) + " |", "|---|---|" + "---|" * len(ORDER)]
    tally = collections.defaultdict(collections.Counter)
    for n in name_rows:
        kind = "障碍物（gray）" if n["kind"] == "obstacle" else {"target": "红球", "primary": "原球", "alternate": "替代球"}[n["kind"]] + f"（{n['task_colour']}）"
        tally[(n["variant"], kind, n["source"])][n["word"]] += 1
    kinds = sorted({k[1] for k in tally}, key=lambda s: ("红球" not in s, "原球" not in s, "替代球" not in s, s))
    for var in ("blocked", "irrelevant_blocker"):
        for kind in kinds:
            cells = [", ".join(f"{w} ×{c}" for w, c in tally[(var, kind, s)].most_common()) or "—" for s in ORDER]
            if any(c != "—" for c in cells):
                md.append(f"| {var} | {kind} | " + " | ".join(cells) + " |")
    md += ["", f"- JSON 键（次数）：{', '.join(f'{s} {list(k)} ×{v}' for (s, k), v in keys15.most_common())}。", "",
           "## 4. blocked 逐题（r15，扫描规划器，T = 30°；✓ 成功，✗ 失败）", "",
           "| 族 | c4 标签 → 最近的真实物体（✗ = 标签不对） | o3 的障碍物被叫成 | c4 | o4 | o3 | §14 r15 / r14 | §13 |", "|---|---|---|---|---|---|---|---|"]
    res = {(s, rule): {x["base_id"]: x["success_T30"] for x in sel(s, rule, "scan", "blocked")} for s in ORDER for rule in RULES}
    A4 = {a["base_id"]: a for a in audits if a["source"] == "c4" and a["rule"] == "r15" and a["variant"] == "blocked"}
    o3obs = collections.defaultdict(list)
    for n in name_rows:
        if n["source"] == "o3" and n["variant"] == "blocked" and n["kind"] == "obstacle":
            o3obs[n["base_id"]].append(n["word"])
    mark = lambda v: "✓" if v else "✗"  # noqa: E731
    for base in sorted(A4):
        md.append(f"| {base} | {A4[base]['labels']} | {', '.join(o3obs[base])} | " + " | ".join(mark(res[(a, 'r15')][base]) for a in ARMS)
                  + f" | {mark(res[('s14', 'r15')][base])} / {mark(res[('s14', 'r14')][base])} | {mark(res[('s13', 'r15')][base])} |")
    (args.out / "RESULTS_DETECT_VOCAB.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["items", "baseline", "analyze"])
    ap.add_argument("--a-package", type=Path, default=Path("A_scene_handoff_named"))
    ap.add_argument("--items", type=Path, default=Path("vlm_qa/items"))
    ap.add_argument("--results13", type=Path, default=Path("vlm_qa/results/1204/qwen3.5-4b"))
    ap.add_argument("--results14", type=Path, default=Path("vlm_qa/results/1205/qwen3.5-4b"))
    ap.add_argument("--results15", type=Path, default=Path("vlm_qa/results/1205/qwen3.5-4b"))
    ap.add_argument("--out", type=Path, default=Path("vlm_qa/results/1205/detect_vocab"))
    args = ap.parse_args()
    {"items": cmd_items, "baseline": cmd_baseline, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
