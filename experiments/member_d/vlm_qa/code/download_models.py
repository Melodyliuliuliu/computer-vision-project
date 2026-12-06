"""Download the approved VLM weights (user approval 2026-12-04: all three) at pinned revisions, each into its own new
empty directory under vlm_qa/models/, then check every file's size against the Hub metadata and write MODELS.md.

Only weights, configs, tokenizer and template files are fetched (no *.py: nothing is executed from the downloads).
Usage (from force-physics-research):
  python -I vlm_qa/code/download_models.py --out vlm_qa/models
"""
import argparse, datetime, json, os, time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

MODELS = [  # (repo, pinned revision, local name) - order: smallest first so the pipeline can be tested early
    ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17", "Qwen3.5-0.8B"),
    ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "Qwen3.5-4B"),
    ("google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37", "gemma-4-E2B-it"),
]
ALLOW = ["*.json", "*.safetensors", "*.txt", "*.jinja", "LICENSE", "README.md"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    api = HfApi()
    rows = []
    for repo, rev, name in MODELS:
        d = args.out / name
        if d.exists() and (d / "DOWNLOAD_OK.json").exists():
            print(f"[{name}] already complete", flush=True)
            rows.append(json.loads((d / "DOWNLOAD_OK.json").read_text()))
            continue
        if d.exists() and any(p for p in d.iterdir() if p.name != ".cache"):
            print(f"[{name}] resuming into existing dir", flush=True)
        d.mkdir(parents=True, exist_ok=True)
        info = api.model_info(repo, revision=rev, files_metadata=True)
        want = {s.rfilename: s.size for s in info.siblings if not s.rfilename.endswith(".py") and s.rfilename != ".gitattributes"}
        t0 = time.time()
        print(f"[{name}] downloading {sum(want.values()) / 1e9:.2f} GB at {rev[:10]} ...", flush=True)
        snapshot_download(repo, revision=rev, local_dir=d, allow_patterns=ALLOW)
        bad = []
        for f, sz in want.items():
            p = d / f
            if not p.exists() or (sz is not None and p.stat().st_size != sz):
                bad.append((f, sz, p.stat().st_size if p.exists() else None))
        py = [str(p.relative_to(d)) for p in d.rglob("*.py")]
        rec = dict(repo=repo, revision=rev, name=name, files=len(want), bytes=sum(v for v in want.values() if v),
                   seconds=round(time.time() - t0), size_mismatches=bad, py_files=py,
                   license=[t for t in (info.tags or []) if t.startswith("license:")], date=datetime.date.today().isoformat())
        print(f"[{name}] done in {rec['seconds']}s; size mismatches: {bad}; .py files: {py}", flush=True)
        if not bad:
            (d / "DOWNLOAD_OK.json").write_text(json.dumps(rec, indent=1))
        rows.append(rec)
    L = ["# 模型来源（download_models.py 生成）", "", "| 名字 | 仓库 | 固定版本 | 文件数 | 大小 | 许可 | 日期 | 大小核对 |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['name']} | `{r['repo']}` | `{r['revision']}` | {r['files']} | {r['bytes'] / 1e9:.2f} GB | {', '.join(r['license'])} | {r['date']} | "
                 f"{'通过' if not r['size_mismatches'] else '不一致：' + str(r['size_mismatches'])} |")
    L += ["", "用户于 2026-12-04 批准下载这三个模型。下载的文件只当数据使用：加载时设置 `trust_remote_code=False` 和 `local_files_only=True`，不执行其中任何代码。"]
    (args.out / "MODELS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
