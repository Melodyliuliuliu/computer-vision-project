"""
Main table for the text-condition runs (Nov 7 plan, RQ2/RQ3), from evaluate.py output.

S_auto rows: the 4 inputs whose extracted relations differ from the oracle have their own
videos; for the other 48 the S_auto prompt is identical to S_oracle, so the S_oracle video
is reused (same prompt, same seed -> same input to the model).

Per condition and split: Effect (blocked variants) and Preserve (the other three), each as
  choice  = the right object initiates (Effect: a candidate with a clear path; Preserve: primary)
  strict  = choice + target moves within 60 deg of the goal force + initiator path clear
plus how often the obstacle initiates, role confusion (target moves with no earlier mover),
and how many videos are flagged for manual review (camera motion / identity change / tie).

    python experiments/text_conditions/summarize.py --eval eval.csv --out-dir results
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ORDER = ["T0", "T1", "T2", "T3", "T4", "S_oracle", "S_auto"]


def with_s_auto(ev):
    own = ev[ev.cond == "S_auto"]
    reuse = ev[(ev.cond == "S_oracle") & ~ev.name.isin(own.name)].assign(cond="S_auto", reused_from="S_oracle")
    return pd.concat([ev[ev.cond != "S_auto"], own, reuse], ignore_index=True)


def frac(s):
    return f"{int(s.sum())}/{len(s)}" if len(s) else "-"


def table(ev, by):
    rows = []
    for key, g in ev.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        e, p = g[g.metric == "effect"], g[g.metric == "preserve"]
        rows.append({**dict(zip(by, key)), "n": len(g),
                     "effect_choice": frac(e.choice_ok), "effect_strict": frac(e.success),
                     "preserve_choice": frac(p.choice_ok), "preserve_strict": frac(p.success),
                     "obstacle_initiator": frac(g.initiator.str.startswith("obstacle")),
                     "role_confusion": frac(g.role_confusion), "flagged": frac(g.review)})
    df = pd.DataFrame(rows)
    df["cond"] = pd.Categorical(df["cond"], ORDER, ordered=True)
    return df.sort_values(by).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, default=HERE / "eval.csv")
    ap.add_argument("--out-dir", type=Path, default=HERE / "results")
    args = ap.parse_args()
    ev = with_s_auto(pd.read_csv(args.eval))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    main_t = table(ev, ["cond"])
    split_t = table(ev, ["split", "cond"])
    init = pd.crosstab([ev.cond, ev.variant], ev.initiator)
    main_t.to_csv(args.out_dir / "main_table.csv", index=False)
    split_t.to_csv(args.out_dir / "main_table_by_split.csv", index=False)
    init.to_csv(args.out_dir / "initiators.csv")
    ev.to_csv(args.out_dir / "eval_with_s_auto.csv", index=False)
    pd.set_option("display.width", 200)
    print(main_t.to_string(index=False)); print(); print(split_t.to_string(index=False)); print(); print(init.to_string())


if __name__ == "__main__":
    main()
