#!/usr/bin/env python3
"""Create a seed-paired inference job table for Member B from Blender inputs."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEEDS = (11, 23, 37, 51)
FIELDS = ("job_id", "base_id", "layout_group", "evaluation_group", "split", "variant", "seed", "input_csv", "oracle_json")


def main():
    entries = json.loads((DATA / "manifest_blender.json").read_text())["variants"]
    jobs = []
    for entry in entries:
        for seed in SEEDS:
            jobs.append({
                "job_id": f'{entry["base_id"]}__{entry["variant"]}__seed_{seed}',
                "base_id": entry["base_id"],
                "layout_group": entry["layout_group"],
                "evaluation_group": entry["evaluation_group"],
                "split": entry["split"],
                "variant": entry["variant"],
                "seed": seed,
                "input_csv": entry["input_csv"],
                "oracle_json": entry["oracle_json"],
            })
    path = DATA / "inference_jobs_for_B.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(jobs)
    print(f"Prepared {len(jobs)} seed-paired inference jobs ({len(entries)} inputs x {len(SEEDS)} seeds)")


if __name__ == "__main__":
    main()
