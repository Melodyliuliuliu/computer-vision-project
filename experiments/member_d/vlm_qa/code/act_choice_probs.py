"""Post-hoc control for DESIGN.md §11 (not pre-registered): could sampling alone, without thinking, explain the
thinking run's choices? The §11 run samples, the original I-act run is greedy.

For each I-act item (thinking off, as in the original run), the model's own greedy answer is teacher-forced up to
'"object": "' and the next-token distribution is read there. Both candidate colours are single tokens (checked), so
P(alt) = p(alt token) / (p(alt token) + p(primary token)). Reported for three samplers:
  - T1: temperature 1.0, no truncation;
  - think_sampler: the README's thinking-mode sampler without thinking (T 1.0, top_k 20, top_p 0.95);
  - nothink_sampler: the README's non-thinking sampler (T 0.7, top_k 20, top_p 0.8).
Presence penalty does not act here (neither colour has been generated yet). Caveat: under sampling the text before
the colour could differ from the greedy prefix; this conditions on the greedy prefix.
Under sampling without thinking, the number of blocked items answered with the alternate is a sum of Bernoulli(P(alt));
analyze_vlm.py reports its exact distribution.

Output: results/1204/<name>/act_choice_probs_nothink.jsonl
Usage (from force-physics-research):
  python -I vlm_qa/code/act_choice_probs.py --model-dir vlm_qa/models/Qwen3.5-4B --name qwen3.5-4b \
      --items vlm_qa/items/think_items.jsonl --results vlm_qa/results/1204
"""
import argparse, importlib.util, json, time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

KEY = '"object": "'
SAMPLERS = {"T1": (1.0, 0, 1.0), "think_sampler": (1.0, 20, 0.95), "nothink_sampler": (0.7, 20, 0.8)}


def sampler_probs(logits, T, top_k, top_p):
    """Exact next-token distribution of temperature + top-k + top-p sampling (HF/vLLM semantics)."""
    s = logits / T
    if top_k:
        kth = torch.topk(s, top_k).values[-1]
        s = s.masked_fill(s < kth, float("-inf"))
    if top_p < 1.0:
        srt, idx = torch.sort(s, descending=True)
        p = torch.softmax(srt, -1)
        drop = (p.cumsum(-1) - p) > top_p
        s = s.masked_fill(torch.zeros_like(drop).scatter(0, idx, drop), float("-inf"))
    return torch.softmax(s, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("run_vlm", Path(__file__).with_name("run_vlm.py"))
    rv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rv)
    greedy = {r["item_id"]: r["text"] for r in map(json.loads, open(args.results / args.name / "raw_s1.jsonl")) if "text" in r}
    items = [json.loads(l) for l in open(args.items)]
    proc = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    tok = proc.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(args.model_dir, dtype=torch.bfloat16, local_files_only=True,
                                                        trust_remote_code=False).to(args.device).eval()
    out_path = args.results / args.name / "act_choice_probs_nothink.jsonl"
    t0 = time.time()
    with open(out_path, "w") as f:
        for it in items:
            g = greedy[it["item_id"]]
            pre = g[: g.index(KEY) + len(KEY)]
            tid = {}
            for role in ("primary", "alternate"):
                ids = tok.encode(it["colors"][role], add_special_tokens=False)
                assert len(ids) == 1, (it["colors"][role], ids)
                tid[role] = ids[0]
            inputs, _ = rv.build_inputs(proc, it, False, prefill=pre)
            with torch.no_grad():
                logits = model(**inputs.to(args.device)).logits[0, -1].float()
            rec = dict(item_id=it["item_id"], base_id=it["base_id"], variant=it["variant"], prefix=pre,
                       greedy_object=g[g.index(KEY) + len(KEY):].split('"')[0],
                       colors=dict(primary=it["colors"]["primary"], alternate=it["colors"]["alternate"]),
                       top5=[(tok.decode([i]), round(p, 4)) for p, i in
                             zip(*(lambda t: (t.values.tolist(), t.indices.tolist()))(torch.topk(torch.softmax(logits, -1), 5)))])
            for nm, (T, k, p) in SAMPLERS.items():
                pr = sampler_probs(logits, T, k, p)
                a, b = float(pr[tid["alternate"]]), float(pr[tid["primary"]])
                rec[f"p_alt_{nm}"] = a / (a + b) if a + b > 0 else float("nan")
                rec[f"mass_{nm}"] = a + b
            f.write(json.dumps(rec) + "\n")
            f.flush()
    print(f"wrote {len(items)} items to {out_path} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
