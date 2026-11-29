"""
Build prompt-ablation inputs from an existing input folder: identical images, force and
mass, only the caption replaced (prompts in prompt_ablation.json). Within a setting,
factual and counterfactual get the same prompt.

    python experiments/goalforce_causalcascade/make_prompt_ablation.py            # from inputs/ (force 30)
    python experiments/goalforce_causalcascade/make_prompt_ablation.py --src inputs_f100

Writes <src>_P1/ and <src>_P2/ (names get a __P1 / __P2 suffix), each with
manifest.csv, all_csvs.txt and pilot_csvs.txt (straight: factual, delete edit_001,
mass edit_022_obj3).
"""
import argparse, json, shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PILOT = ["straight_domino_line__factual",
         "straight_domino_line__delete__edit_001__cf",
         "straight_domino_line__mass__edit_022_obj3__factual",
         "straight_domino_line__mass__edit_022_obj3__cf"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="inputs")
    a = ap.parse_args()
    src = HERE / a.src
    prompts = json.loads((HERE / "prompt_ablation.json").read_text())
    man = pd.read_csv(src / "manifest.csv")
    scene_of = {}
    for _, m in man.iterrows():
        scene_of[Path(m.factual_csv).stem] = m.scene_id
        scene_of[Path(m.counterfactual_csv).stem] = m.scene_id

    for setting in ("P1", "P2"):
        out = HERE / f"{a.src}_{setting}"
        shutil.rmtree(out, ignore_errors=True)
        (out / "images").mkdir(parents=True)
        rename = {}
        for stem, scene in scene_of.items():
            new = f"{stem}__{setting}"
            rename[f"{stem}.csv"] = f"{new}.csv"
            row = pd.read_csv(src / f"{stem}.csv").iloc[0].to_dict()
            shutil.copyfile(src / "images" / row["image"], out / "images" / f"{new}.png")
            row.update(image=f"{new}.png", caption=prompts[setting][scene])
            pd.DataFrame([row]).to_csv(out / f"{new}.csv", index=False)
        m2 = man.copy()
        m2["factual_csv"] = m2.factual_csv.map(rename)
        m2["counterfactual_csv"] = m2.counterfactual_csv.map(rename)
        m2["prompt_setting"] = setting
        m2.to_csv(out / "manifest.csv", index=False)
        rel = f"../experiments/goalforce_causalcascade/{out.name}"
        (out / "all_csvs.txt").write_text("".join(f"{rel}/{c}\n" for c in sorted(rename.values())))
        pilot = [rename[f"{p}.csv"] for p in PILOT if f"{p}.csv" in rename]
        (out / "pilot_csvs.txt").write_text("".join(f"{rel}/{c}\n" for c in pilot))
        print(f"{out.name}: {len(rename)} CSVs, pilot {len(pilot)}")


if __name__ == "__main__":
    main()
