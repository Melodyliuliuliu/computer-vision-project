"""Side-by-side figure: CausalCascade's original first frame (left, stretched to 832x480 as
Goal Force sees it) vs the rebuilt frame (right), one row per rendered variant.
Writes compare/<tag>.jpg and compare/overview_factual.jpg. Needs pillow + pandas."""
import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
CC = HERE.parents[2] / "CausalCascade"
W, H = 832, 480


def original_frame(tag, scene_id):
    if tag.endswith("__factual"):
        return CC / "assets/base/initial_frames" / f"{scene_id}.png"
    _, etype, eid, _ = tag.split("__")
    pairs = pd.read_parquet(CC / "tables/rq2_pairs.parquet",
                            columns=["variant_id", "counterfactual_initial_frame_path"])
    hit = pairs[pairs.variant_id.str.endswith(f"{scene_id}/{eid}")]
    return CC / hit.iloc[0].counterfactual_initial_frame_path


def main():
    geo = json.loads((HERE / "objects_2d.json").read_text())
    out = HERE / "compare"
    out.mkdir(exist_ok=True)
    rows = []
    for tag, g in geo.items():
        old = Image.open(original_frame(tag, g["scene_id"])).convert("RGB").resize((W, H), Image.LANCZOS)
        new = Image.open(HERE / "frames" / g["image"]).convert("RGB")
        c = Image.new("RGB", (2 * W + 8, H + 28), "white")
        c.paste(old, (0, 28)); c.paste(new, (W + 8, 28))
        d = ImageDraw.Draw(c)
        d.text((6, 8), f"CausalCascade original  |  {tag}", fill="black")
        d.text((W + 14, 8), "rebuilt: at rest, Cycles, 832x480", fill="black")
        c.save(out / f"{tag}.jpg", quality=90)
        if tag.endswith("__factual"):
            rows.append(c)
    ov = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        ov.paste(r, (0, y)); y += r.height
    ov.save(out / "overview_factual.jpg", quality=90)
    print("->", out)


if __name__ == "__main__":
    main()
