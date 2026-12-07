#!/usr/bin/env python
"""
Presentation GIFs for the CWM part (2026-12-06). Examples are fixed in advance by
results/1206/presentation/SELECTION.md; nothing here looks at the predictions to choose them.

Each panel flips between the input frame (t = 0) and CWM's prediction (t = +150 ms). No interpolation:
blending two frames would create motion that the model never predicted. The arrow is the actual prompted
patch move (source patch centre -> destination patch centre, 224 px scale). Read-outs are copied from the
existing result files (r2_rows.json, phase0_table.md); nothing is recomputed.

Run from cwm_d/:  .venv/bin/python -I code/make_presentation_gifs.py --out results/1206/presentation
"""
import argparse
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
R2 = ROOT / "depth2d" / "results" / "1203" / "r2" / "cwm"
RR = ROOT / "results" / "1203" / "all35_rerender"
PHASE0 = ROOT / "depth2d" / "results" / "1203" / "phase0_table.md"
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
S = 2                       # display scale: 224 -> 448
PATCH = 8
PUSH = "#D55E00"            # vermillion: the push and the pushed object
WATCH = "#F0E442"           # yellow: objects that should stay still
INK, MUTED, BG = "#1F1F1F", "#555555", "#FFFFFF"
HEAD, FOOT, TITLE = 52, 34, 104
GHOST = 1.5                 # same convention as Fig. A (fig_cwm_drag.py): coupling > 1.5 = smeared, not rigid drag
DEPTH_LABEL = {"d0": "same depth", "B15": "1.5 m behind A", "B40": "4 m behind A",
               "F15": "1.5 m in front of A", "F25": "2.5 m in front of A"}


def font(size):
    return ImageFont.truetype(FONT, size)


def patch_centre(rc):
    r, c = rc
    return ((c * PATCH + PATCH / 2) * S, (r * PATCH + PATCH / 2) * S)


def poke_move(cond):
    for src, dst in cond["moves"]:
        if src != dst:
            return src, dst
    raise ValueError("no poke in this condition")


def arrow(d, p0, p1, color, width=5):
    d.line([p0, p1], fill=color, width=width)
    vx, vy = p1[0] - p0[0], p1[1] - p0[1]
    n = max((vx * vx + vy * vy) ** 0.5, 1e-6)
    ux, uy = vx / n, vy / n
    h = 13
    left = (p1[0] - h * ux + h * 0.6 * uy, p1[1] - h * uy - h * 0.6 * ux)
    right = (p1[0] - h * ux - h * 0.6 * uy, p1[1] - h * uy + h * 0.6 * ux)
    d.polygon([p1, left, right], fill=color)


def dashed_rect(d, box, color, width=3, dash=9):
    x0, y0, x1, y1 = [v * S for v in box]
    for (a, b) in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
        L = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
        n = max(int(L // dash), 1)
        for i in range(0, n, 2):
            t0, t1 = i / n, min((i + 1) / n, 1)
            d.line([(a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0),
                    (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)], fill=color, width=width)


def panel(img, head, foot, move, boxes_push=(), boxes_watch=()):
    w = 224 * S
    out = Image.new("RGB", (w, HEAD + w + FOOT), BG)
    out.paste(img.convert("RGB").resize((w, w), Image.LANCZOS), (0, HEAD))
    d = ImageDraw.Draw(out)
    for i, line in enumerate(head.split("\n")):
        d.text((8, 4 + 25 * i), line, fill=INK if i == 0 else MUTED, font=font(21 if i == 0 else 18))
    d.text((8, HEAD + w + 6), foot, fill=MUTED, font=font(19))
    sub = ImageDraw.Draw(out)
    for b in boxes_watch:
        dashed_rect(sub, (b[0], b[1] + HEAD / S, b[2], b[3] + HEAD / S), WATCH)
    for b in boxes_push:
        x0, y0, x1, y1 = b
        sub.rectangle([x0 * S, y0 * S + HEAD, x1 * S, y1 * S + HEAD], outline=PUSH, width=3)
    p0, p1 = patch_centre(move[0]), patch_centre(move[1])
    arrow(sub, (p0[0], p0[1] + HEAD), (p1[0], p1[1] + HEAD), PUSH)
    return out


def grid(panels, cols, title, subtitle):
    pw, ph = panels[0].size
    rows = (len(panels) + cols - 1) // cols
    g = Image.new("RGB", (cols * pw + (cols - 1) * 10, TITLE + rows * ph + (rows - 1) * 10), BG)
    d = ImageDraw.Draw(g)
    d.text((10, 8), title, fill=INK, font=font(27))
    for i, line in enumerate(subtitle.split("\n")):
        d.text((10, 46 + 26 * i), line, fill=MUTED, font=font(20))
    for i, p in enumerate(panels):
        r, c = divmod(i, cols)
        g.paste(p, (c * (pw + 10), TITLE + r * (ph + 10)))
    return g


def save(frames, out, name):
    frames[0].save(out / f"{name}_t0.png")
    frames[1].save(out / f"{name}_t150ms.png")
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=255) for f in frames]
    pal[0].save(out / f"{name}.gif", save_all=True, append_images=pal[1:], duration=[1100, 1100], loop=0)


def depth2d_gif(ids, labels, name, title, out):
    allrows = json.load(open(R2 / "r2_rows.json"))
    rows = {r["id"]: r for r in allrows}
    frames = [[], []]
    log = []
    for lid, lab in zip(ids, labels):
        sc = json.load(open(R2 / "scenes" / f"{lid}.json"))
        mv = poke_move(sc["conditions"]["poke_k2_reversed"])
        ro = rows[lid]["poke_k2_reversed"]
        cpl = ro.get("coupling")
        if not ro["B_follows"]:
            foot = "B stays"
        elif cpl is not None and cpl > GHOST:
            foot = "B smeared, not rigidly dragged"
        else:
            foot = "B dragged along with A"
        foot += f"  (coupling {cpl:.2f})" if cpl is not None else ""
        cell = [r for r in allrows if r["cell"] == rows[lid]["cell"]]
        nf = sum(bool(r["poke_k2_reversed"]["B_follows"]) for r in cell)
        head = f"{lab}\ngap {rows[lid]['contour_mask']:.0f} px; all 6 layouts here: B follows in {nf}/{len(cell)}"
        for k, img in enumerate([Image.open(R2 / "inputs224" / f"{lid}.png"),
                                 Image.open(R2 / "preds" / f"{lid}__poke_k2_reversed.png")]):
            frames[k].append(panel(img, head, foot, mv))
        log.append(f"| {name} | {lid} | {lab} | {rows[lid]['contour_mask']:.0f} | {ro['B_follows']} | "
                   f"{'' if cpl is None else f'{cpl:.2f}'} |")
    sub = ["t = 0: input frame. Arrow: A (cyan) is pushed away from B (purple).\n"
           "Physically, B should not move in any panel. One example per condition, chosen by a fixed rule.",
           "t = +150 ms: CWM prediction.\n"
           "coupling = B's motion / A's motion (1 = moves with A; > 1.5 = smeared, optical flow overestimates)."]
    save([grid(frames[k], 3, title, sub[k]) for k in range(2)], out, name)
    return log


def phase0_rows():
    rows = {}
    for line in PHASE0.read_text().splitlines():
        m = re.match(r"\| re-rendered \| (\w+) \| (\w+) \| [^|]+\| (-?\d+) \| ([\d.]+) \| (\S+) \| (\S+) \|", line)
        if m:
            sc, obj, gap, dist, fwd, rev = m.groups()
            rows[(sc, obj)] = dict(gap=int(gap), dist=float(dist), fwd=fwd == "moved", rev=rev == "moved")
    return rows


def rerender_gif(out):
    p0 = phase0_rows()
    # platform excluded: its Tower_Base is 3.2 m from the pushed block by origin distance but supports it
    # (see SELECTION.md, correction at 01:35)
    scenes = [("l_turn_domino_obstacle_course", "l", "L-turn dominoes"),
              ("straight_domino_line", "straight", "Straight dominoes")]
    frames = [[], []]
    log = []
    for scene, key, nice in scenes:
        sc = json.load(open(RR / "scenes" / f"{scene}__factual__rr.json"))
        objs = {o["object"]: o for o in sc["objects"]}
        trig = [o["box224"] for o in sc["objects"] if o["is_trigger"]]
        watch = [(n, r) for (s, n), r in p0.items() if s == key and r["gap"] <= 2 and r["dist"] >= 1.5]
        boxes = [objs[n]["box224"] for n, _ in watch]
        dists = sorted(r["dist"] for _, r in watch)
        dtxt = f"{dists[0]:.1f}" if len(dists) == 1 else f"{dists[0]:.1f}-{dists[-1]:.1f}"
        for cond, ctxt, fld in [("poke_k2", "push forward", "fwd"), ("poke_k2_reversed", "push reversed", "rev")]:
            mv = poke_move(sc["conditions"][cond])
            moved = sum(r[fld] for _, r in watch)
            head = f"{nice}: {ctxt}\nyellow: adjacent in image, {dtxt} m away in 3D"
            foot = f"yellow objects that move: {moved}/{len(watch)}"
            for k, img in enumerate([Image.open(RR / "inputs224" / f"{scene}__factual__rr.png"),
                                     Image.open(RR / "preds" / f"{scene}__factual__rr__{cond}.png")]):
                frames[k].append(panel(img, head, foot, mv, boxes_push=trig, boxes_watch=boxes))
            log.append(f"| cwm_causalcascade | {scene} | {ctxt} | {', '.join(n for n, _ in watch)} | {moved}/{len(watch)} |")
    title = "CWM on CausalCascade: image neighbours are dragged along"
    sub = ["t = 0: re-rendered first frame. Red box and arrow:\nthe pushed object and the prompted push (16 px).",
           "t = +150 ms: CWM prediction. A push away from an\nobject should never move it (right column)."]
    save([grid(frames[k], 2, title, sub[k]) for k in range(2)], out, "cwm_causalcascade")
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    log = ["| GIF | Layout / scene | Label | Contour distance px or push direction | Readout | Coupling |", "|---|---|---|---|---|---|"]
    cells = ["d0_3", "B15_3", "B40_3", "F15_3", "F25_3", "B15_55"]
    labels = [f"B {DEPTH_LABEL[c.split('_')[0]]}" for c in cells]
    labels[-1] = "B 1.5 m behind A, far apart"
    log += depth2d_gif([f"a-1_domino_{c}" for c in cells], labels, "cwm_depth",
                       "CWM: when A and B touch in the image, B is dragged along at every depth", a.out)
    sweep = ["B15_3", "B15_9", "B15_17", "B15_34", "B15_55"]
    log += depth2d_gif([f"a-1_domino_{c}" for c in sweep], ["B 1.5 m behind A"] * len(sweep), "cwm_radius",
                       "CWM's grouping radius: B 1.5 m behind A, at growing image distance", a.out)
    log += ["", "| GIF | Scene | Push direction | Boxed object | Moved |", "|---|---|---|---|---|"]
    log += rerender_gif(a.out)
    (a.out / "readouts.md").write_text("# Readouts for each cell of the GIFs (taken directly from the result files)\n\n" + "\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
