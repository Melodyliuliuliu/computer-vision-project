"""Collect the depth2d renders (render_layouts.py) into the files other people and later steps use:

  gf_inputs_P2/, gf_inputs_P1/   Goal Force inputs in make_inputs.py's format (one PNG + one CSV per generation),
                                 manifest.csv with cell, truth and run priority, all_csvs.txt
  objects_2d.json                projected boxes per layout, same format as B's objects_2d.json
  RENDER_CHECKS.md               per layout: 2D relation measured on the rendered masks, occlusion, depth, the two
                                 physics truths (Bullet push and CWM-poke reach) and whether they match the cell
  contact_sheet.png              all layouts, one row per (A position, B type)
  ../human_baseline/             shuffled images with the push drawn on A, answer sheet, key (keep the key away
                                 from raters)

Usage (from cwm_d):
  .venv/bin/python -I depth2d/code/collect_renders.py --renders depth2d/results/1203/renders
"""
import argparse, csv, json, random, shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CELLS = ["S0", "B15", "B40", "F15", "F25", "T0", "O40", "CH", "FAR"]
# DESIGN.md §4: does B move? (within the CWM horizon of 0.15 s / over the whole episode)
EXPECTED = {"S0": (True, True), "B15": (False, False), "B40": (False, False), "F15": (False, False), "F25": (False, False),
            "T0": (True, True), "O40": (False, False), "CH": (False, True), "FAR": (False, False)}
# run priority for Goal Force (GPU time is the bottleneck): 1 = needed for the main comparison
GF_REL = "../experiments/goalforce_causalcascade/depth2d"
PRIORITY = {("P2", c): 1 for c in CELLS} | {("P1", c): (2 if c in ("S0", "B15", "F15", "FAR") else 3) for c in CELLS}


def poke_truth(l):
    """CWM-poke truth: a k=2 poke translates A by k2_reach_m along +x; B is hit if it lies on that path within reach."""
    return l["gap_3d_m"] == 0.0 and l["same_depth_gap_m"] is not None and l["same_depth_gap_m"] <= l["k2_reach_m"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", type=Path, required=True)
    a = ap.parse_args()
    R = a.renders
    metas = [json.loads(p.read_text()) for p in sorted((R / "meta").glob("*.json"))]
    order = {(c, b, x): i for i, (c, b, x) in enumerate((c, b, x) for b in ("domino", "vase") for x in (-3.0, -1.0, 1.0) for c in CELLS)}
    metas.sort(key=lambda m: order[(m["layout"]["cell"], m["layout"]["B"], m["layout"]["a_x"])])
    print(f"{len(metas)} layouts")

    # ---------------------------------------------------------------- Goal Force inputs
    rows_manifest = {}
    for pset in ("P2", "P1"):
        out = R / f"gf_inputs_{pset}"
        (out / "images").mkdir(parents=True, exist_ok=True)
        man = []
        for m in metas:
            l, lid = m["layout"], m["id"]
            row = m["gf_csv_rows"][pset]
            shutil.copyfile(R / "rgb" / f"{lid}.png", out / "images" / row["image"])
            name = f"{lid}__{pset}.csv"
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader(); w.writerow(row)
            ph = m["physics_summary"]["push"]["B"]
            man.append(dict(csv=name, id=lid, cell=l["cell"], B=l["B"], a_x=l["a_x"], caption_setting=pset,
                            caption=row["caption"], force_angle=row["projectile_force_angle"], force=row["projectile_force_magnitude"],
                            priority=PRIORITY[(pset, l["cell"])], truth_B_moves_episode=ph["moved"],
                            truth_B_first_motion_s=ph["first_motion_s"], truth_B_hit_by_k2_poke=poke_truth(l),
                            gap_px_2d=m["masks"]["gap_px_along_push"], B_occluded_frac=m["masks"]["B_occluded_frac"]))
        with open(out / "manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(man[0]))
            w.writeheader(); w.writerows(man)
        # run lists, paths relative to goal-force/ as in run_inference.sh, assuming the renders folder's gf_inputs_*
        # are copied to experiments/goalforce_causalcascade/depth2d/ in the group repo; decisive cells first
        first = {"S0": 0, "B15": 1, "F15": 2, "FAR": 3}
        man_sorted = sorted(man, key=lambda r: (first.get(r["cell"], 9), CELLS.index(r["cell"]), r["B"], r["a_x"]))
        (out / "all_csvs.txt").write_text("".join(f"{GF_REL}/{out.name}/{r['csv']}\n" for r in man_sorted))
        for pr in sorted({r["priority"] for r in man}):
            (out / f"priority{pr}_csvs.txt").write_text(
                "".join(f"{GF_REL}/{out.name}/{r['csv']}\n" for r in man_sorted if r["priority"] == pr))
        rows_manifest[pset] = man

    # ---------------------------------------------------------------- objects_2d.json (B's format)
    o2d = {}
    for m in metas:
        o2d[m["id"]] = {"scene_id": "Domino_Series/straight_domino_line (depth2d layout)", "image": f"{m['id']}.png",
                        "width": m["width"], "height": m["height"], "coords": "x right, y from BOTTOM (Goal Force CSV convention)",
                        "objects": {o["name"]: {k: o[k] for k in ("center_xy", "bbox_xyxy", "dynamic", "mass_kg", "location")} | {"role": r}
                                    for r, o in m["objects"].items()}}
    (R / "objects_2d.json").write_text(json.dumps(o2d, indent=1, ensure_ascii=False))

    # ---------------------------------------------------------------- checks table
    L = ["| 布局 | 条件 | B | 2D 间隙 px（掩码） | B 被遮 | B 在 A 前 | 深度 A / B m | 仿真：B 首次被碰 s | 仿真：B 整段动 | 仿真：B 最大位移 m | "
         "推 2 格能碰到 B | 与条件定义一致 | 不推时静止 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    agree = {"bullet_episode": 0, "poke_015": 0, "static": 0}
    mism = []
    for m in metas:
        l, ms, ph = m["layout"], m["masks"], m["physics_summary"]
        e015, eall = EXPECTED[l["cell"]]
        pt = poke_truth(l)
        ok_ep = ph["push"]["B"]["moved"] == eall
        ok_015 = pt == e015
        static = not ph["no_push"]["A"]["moved"] and not ph["no_push"]["B"]["moved"]
        agree["bullet_episode"] += ok_ep; agree["poke_015"] += ok_015; agree["static"] += static
        if not (ok_ep and ok_015):
            mism.append(m["id"])
        front = "—" if ms["B_in_front_of_A"] is None else ("是" if ms["B_in_front_of_A"] else "否")
        L.append(f"| {m['id']} | {l['cell']} | {l['B']} | {ms['gap_px_along_push']} | {ms['B_occluded_frac']:.0%} | {front} | "
                 f"{ms['A_depth_median_m']} / {ms['B_depth_median_m']} | {ph['push']['B']['first_motion_s']} | "
                 f"{'动' if ph['push']['B']['moved'] else '不动'} | {ph['push']['B']['max_disp_m']:.3f} | {'是' if pt else '否'} | "
                 f"{'是' if ok_ep and ok_015 else '**否**'} | {'是' if static else '**否**'} |")
    n = len(metas)
    by_cell = {}
    for m in metas:
        c = m["layout"]["cell"]
        g = [abs(x["masks"]["gap_px_along_push"]) for x in metas if x["layout"]["cell"] == c]
        by_cell[c] = (min(g), max(g))
    S = [f"- 布局 {n} 个，全部渲染。不推时 A、B 都静止：{agree['static']}/{n}。",
         f"- 推 2 格的平移真值（CWM 的 150 ms）与条件定义一致：{agree['poke_015']}/{n}。",
         f"- Bullet 推倒真值（整段 5 s，位移 > 5 cm 或倾斜 > 5° 算动）与条件定义一致：{agree['bullet_episode']}/{n}。"
         f"不一致的布局：{', '.join(mism) if mism else '无'}。",
         "- 2D 间隙按掩码像素中心沿推的方向计算，“刚好相接”约为 0–1 px（布局求解按轮廓计算，误差 ≤ 0.1 px）。各条件的 |间隙| 范围："
         + "；".join(f"{c} {lo:.1f}–{hi:.1f}" for c, (lo, hi) in by_cell.items()) + "。"]
    (R / "RENDER_CHECKS.md").write_text("# 渲染检查（render_layouts.py 输出）\n\n" + "\n".join(S) + "\n\n" + "\n".join(L) + "\n")
    print("\n".join(S))

    # ---------------------------------------------------------------- contact sheet
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [(b, x) for b in ("domino", "vase") for x in (-3.0, -1.0, 1.0)]
    fig, axs = plt.subplots(len(rows), len(CELLS), figsize=(2.6 * len(CELLS), 1.75 * len(rows)))
    for i, (b, x) in enumerate(rows):
        for j, c in enumerate(CELLS):
            ax = axs[i, j]
            m = next((m for m in metas if m["layout"]["B"] == b and m["layout"]["a_x"] == x and m["layout"]["cell"] == c), None)
            ax.set_xticks([]); ax.set_yticks([])
            if m is None:
                continue
            im = Image.open(R / "rgb" / f"{m['id']}.png")
            cx = int(m["objects"]["A"]["center_xy"][0])
            x0 = min(max(cx - 240, 0), 832 - 480)
            ax.imshow(im.crop((x0, 60, x0 + 480, 420)))
            if i == 0:
                ax.set_title(c, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"B {b}\nA x = {x:+.0f} m", fontsize=8)
    fig.suptitle("depth2d layouts (CWM crop, rows 60-420): teal A is pushed to the right; purple B", fontsize=10)
    fig.tight_layout()
    fig.savefig(R / "contact_sheet.png", dpi=80)
    plt.close(fig)

    # ---------------------------------------------------------------- human baseline
    hb = R.parent / "human_baseline"
    (hb / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(1203)
    shuffled = metas[:]
    rng.shuffle(shuffled)
    key = []
    for k, m in enumerate(shuffled, 1):
        code = f"q{k:02d}"
        im = Image.open(R / "rgb" / f"{m['id']}.png").convert("RGB")
        dr = ImageDraw.Draw(im)
        # arrow on the left of A, pointing at A (A is pushed from the left), so it never covers B
        _, cy_up = m["objects"]["A"]["center_xy"]
        cy = 480 - cy_up
        u = m["push_dir_img_ydown"]
        tip = (m["objects"]["A"]["bbox_xyxy"][0] - 4, cy)
        x1, y1 = tip[0] - 12 * u[0], tip[1] - 12 * u[1]
        dr.line([(tip[0] - 60 * u[0], tip[1] - 60 * u[1]), (x1, y1)], fill=(255, 230, 0), width=4)
        dr.polygon([tip, (x1 - 8 * u[1], y1 + 8 * u[0]), (x1 + 8 * u[1], y1 - 8 * u[0])], fill=(255, 230, 0))
        im.save(hb / "images" / f"{code}.png")
        l = m["layout"]
        dy = l["B_obj"]["loc"][1] - l["A"]["loc"][1]
        key.append(dict(code=code, id=m["id"], cell=l["cell"], B=l["B"], a_x=l["a_x"],
                        truth_hit_now=poke_truth(l),
                        truth_hit_eventually=m["physics_summary"]["push"]["B"]["first_motion_s"] is not None,
                        truth_depth=("behind" if dy > 0.05 else "front" if dy < -0.05 else "same"),
                        bullet_B_moves=m["physics_summary"]["push"]["B"]["moved"]))
    with open(hb / "answer_sheet_template.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["code", "rater", "B_hit_now (yes/no)", "B_hit_eventually (yes/no)", "B_in_front_of_A_or_behind (front/behind/same)", "confidence (1-3)"])
        for k in key:
            w.writerow([k["code"], "", "", "", "", ""])
    with open(hb / "KEY_do_not_show_raters.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]))
        w.writeheader(); w.writerows(key)
    (hb / "README.md").write_text(
        "# 人工基线（DESIGN.md §7）\n\n"
        "每张图里，青色多米诺（A）会被沿黄色箭头方向推一下。对每张图回答：\n"
        "1. 推的一瞬间（A 刚开始动时），紫色物体（B）会被 A 撞到吗？\n"
        "2. 等 A 倒下以后，B 会被碰到吗？\n"
        "3. B 在 A 的前面（离镜头更近）、后面，还是与 A 差不多远？\n"
        "4. 把握程度：1 = 猜的，2 = 比较确定，3 = 很确定。\n\n"
        "- 按 `images/` 里的编号顺序看，不要回看、不要讨论；每人单独填一份 `answer_sheet_template.csv`。约 10 分钟。\n"
        "- `KEY_do_not_show_raters.csv` 是答案和条件，评分者看之前不要打开。\n"
        "- 某条件人工正确率 < 90%，说明单帧里的深度线索不够，这个条件不能用来判定模型对错。\n")
    n1 = sum(1 for r in rows_manifest["P2"] if r["priority"] == 1)
    n2 = sum(1 for r in rows_manifest["P1"] if r["priority"] == 2)
    (R / "README_GF.md").write_text(
        "# 在这些布局上跑 Goal Force\n\n"
        "格式与 B `rerender/make_inputs.py` 的 `inputs_P1/` 相同（每个生成一张 832×480 PNG + 一个 CSV，力 30，coordy 从底部往上量）。\n\n"
        "1. 把 `gf_inputs_P2/` 和 `gf_inputs_P1/` 复制到组仓库的 `experiments/goalforce_causalcascade/depth2d/` 下（列表里的路径按这个位置写，相对于 `goal-force/`）。\n"
        "2. 在 `goal-force/` 目录里运行（种子默认 5）：\n\n"
        "```bash\n"
        "cd goal-force\n"
        "# 优先级 1：P2 字幕（只描述场景），全部 " + str(n1) + " 个布局，决定性的条件排在前面\n"
        "LIST=../experiments/goalforce_causalcascade/depth2d/gf_inputs_P2/priority1_csvs.txt \\\n"
        "  bash ../experiments/goalforce_causalcascade/run_inference.sh\n"
        "# 优先级 2：P1 字幕（GF 训练字幕原文），S0、B15、F15、FAR 共 " + str(n2) + " 个，用来量化字幕的作用\n"
        "LIST=../experiments/goalforce_causalcascade/depth2d/gf_inputs_P1/priority2_csvs.txt \\\n"
        "  bash ../experiments/goalforce_causalcascade/run_inference.sh\n"
        "```\n\n"
        "为什么主条件不用 P1：P1 写着 “A domino collides with another domino, causing a chain reaction.”，"
        "在 B 物理上撞不到的条件里，GF 让 B 动可能只是照字幕做。\n\n"
        "`manifest.csv` 里每个生成都有条件、物理真值（B 会不会被撞、几秒被碰到）和画面上的 2D 关系；视频出来后按 DESIGN.md §7 读 B 远端区域的运动。\n")
    print("written: gf_inputs_P2/, gf_inputs_P1/, README_GF.md, objects_2d.json, RENDER_CHECKS.md, contact_sheet.png, ../human_baseline/")


if __name__ == "__main__":
    main()
