"""Run several models one after another on MPS (one model in memory at a time).

For each MODEL_DIR:NAME pair: wait until the model's DOWNLOAD_OK.json exists (written by download_models.py after the
size check), then run run_vlm.py on all items; its output goes to <out>/<NAME>/run.log. A model whose download
process has died without DOWNLOAD_OK.json is skipped after --give-up-min minutes.
Usage (from force-physics-research; launch detached under `caffeinate -is`):
  python -I vlm_qa/code/queue_runs.py --out vlm_qa/results/1204 \
      --models vlm_qa/models/Qwen3.5-0.8B:qwen3.5-0.8b vlm_qa/models/Qwen3.5-4B:qwen3.5-4b
Extra run_vlm.py arguments can follow `--extra` (applied to every model).
"""
import argparse, datetime, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", nargs="+", required=True, help="MODEL_DIR:NAME")
    ap.add_argument("--items", type=Path, nargs="+", default=[Path("vlm_qa/items/s1_items.jsonl"), Path("vlm_qa/items/s2_items.jsonl")])
    ap.add_argument("--give-up-min", type=float, default=240)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()
    for spec in args.models:
        mdir, name = spec.rsplit(":", 1)
        mdir = Path(mdir)
        t0 = time.time()
        while not (mdir / "DOWNLOAD_OK.json").exists():
            if time.time() - t0 > 60 * args.give_up_min:
                log(f"{name}: no DOWNLOAD_OK.json after {args.give_up_min} min, skipped")
                break
            time.sleep(20)
        else:
            (args.out / name).mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-I", str(HERE / "run_vlm.py"), "--model-dir", str(mdir), "--name", name,
                   "--items", *map(str, args.items), "--out", str(args.out), *args.extra]
            log(f"{name}: start  {' '.join(cmd)}")
            with open(args.out / name / "run.log", "a") as f:
                rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
            log(f"{name}: exit code {rc} after {(time.time() - t0) / 60:.1f} min")
    log("queue done")


if __name__ == "__main__":
    main()
