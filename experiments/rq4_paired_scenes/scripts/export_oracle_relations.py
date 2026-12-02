#!/usr/bin/env python3
"""Export initial-state relations for Member C without outcome or preferred-action labels."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIELDS = [
    "base_id", "variant", "split", "candidate", "candidate_x_norm", "candidate_y_norm",
    "target_x_norm", "target_y_norm", "path_clear", "blocked_by", "clearance_px",
]


def main():
    entries = json.loads((DATA / "manifest_blender.json").read_text())["variants"]
    rows = []
    for entry in entries:
        oracle = json.loads((ROOT / entry["oracle_json"]).read_text())
        target = oracle["objects"]["target"]["center_norm"]
        for name in ("primary", "alternate"):
            layout_number = int(oracle["layout_group"].split("_")[-1])
            candidate_id = "candidate_1" if ((name == "primary") == (layout_number % 2 == 1)) else "candidate_2"
            candidate = oracle["objects"][name]["center_norm"]
            relation = oracle["relations"][name]
            rows.append({
                "base_id": entry["base_id"],
                "variant": entry["variant"],
                "split": entry["split"],
                "candidate": candidate_id,
                "candidate_x_norm": candidate[0],
                "candidate_y_norm": candidate[1],
                "target_x_norm": target[0],
                "target_y_norm": target[1],
                "path_clear": int(relation["path_clear"]),
                "blocked_by": ";".join(relation["blocked_by"]),
                "clearance_px": oracle["corridor_clearance_px"][name],
            })
    path = DATA / "oracle_relations_for_C.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported {len(rows)} initial-state relation rows: {path}")


if __name__ == "__main__":
    main()
