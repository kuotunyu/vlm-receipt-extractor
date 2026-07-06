"""Evaluate Qwen3-VL (base or base + LoRA adapter) on processed CORD-v2.

Runs greedy decoding over a processed split, tolerantly parses each output,
computes field-level metrics, and writes predictions JSONL + metrics JSON to
--out-dir. The same script serves the zero-shot baseline (no --adapter) and
the fine-tuned model (--adapter <dir>), guaranteeing identical prompt and
decoding settings for the before/after comparison.

Usage (from WSL, project root):
    uv run python eval.py                          # zero-shot baseline on test
    uv run python eval.py --limit 3                # quick smoke run
    uv run python eval.py --adapter outputs/lora   # fine-tuned model
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit")
    p.add_argument("--adapter", default=None, help="LoRA adapter dir; omit for zero-shot baseline")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=None, help="evaluate only the first N samples")
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--out-dir", default="results")
    p.add_argument("--tag", default=None, help="output filename tag; defaults to baseline/finetuned")
    p.add_argument("--seed", type=int, default=3407)
    return p.parse_args()


def load_samples(data_dir, split, limit):
    manifest = Path(data_dir) / f"{split}.jsonl"
    samples = [json.loads(line) for line in open(manifest, encoding="utf-8")]
    return samples[:limit] if limit else samples


def main():
    args = parse_args()
    tag = args.tag or ("finetuned" if args.adapter else "baseline")
    samples = load_samples(args.data_dir, args.split, args.limit)
    print(f"eval tag={tag} split={args.split} n={len(samples)}", flush=True)

    # Slow imports after argparse so --help stays instant.
    from unsloth import FastVisionModel
    import torch
    from PIL import Image

    from src.metrics import compute_metrics, format_metrics_table
    from src.schema import build_messages, tolerant_json_parse

    torch.manual_seed(args.seed)
    model_name = args.adapter or args.model
    print(f"loading {model_name} (4-bit) ...", flush=True)
    model, tokenizer = FastVisionModel.from_pretrained(model_name, load_in_4bit=True)
    FastVisionModel.for_inference(model)

    # Identical prompt for every sample and every model variant.
    input_text = tokenizer.apply_chat_template(build_messages(), add_generation_prompt=True)

    data_dir = Path(args.data_dir)
    rows = []
    n_truncated = 0
    t0 = time.time()
    for idx, sample in enumerate(samples):
        image = Image.open(data_dir / sample["image"]).convert("RGB")
        inputs = tokenizer(
            image, input_text, add_special_tokens=False, return_tensors="pt"
        ).to("cuda")
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        gen = out[0, inputs["input_ids"].shape[1] :]
        truncated = gen.shape[0] >= args.max_new_tokens
        n_truncated += truncated
        raw = tokenizer.batch_decode(gen.unsqueeze(0), skip_special_tokens=True)[0]
        rows.append(
            {
                "id": sample["id"],
                "image": sample["image"],
                "gt": sample["target"],
                "raw_output": raw,
                "parsed": tolerant_json_parse(raw),
                "truncated": truncated,
            }
        )
        if (idx + 1) % 10 == 0 or idx + 1 == len(samples):
            print(
                f"[{idx + 1}/{len(samples)}] elapsed={time.time() - t0:.0f}s "
                f"truncated={n_truncated}",
                flush=True,
            )

    metrics = compute_metrics(rows)
    metrics["n_truncated"] = n_truncated
    metrics["config"] = {
        "model": args.model,
        "adapter": args.adapter,
        "split": args.split,
        "decoding": "greedy (do_sample=False)",
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 1),
        "max_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / f"predictions_{tag}.jsonl"
    with open(pred_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    metrics_path = out_dir / f"metrics_{tag}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"\npredictions -> {pred_path}\nmetrics -> {metrics_path}\n", flush=True)
    print(format_metrics_table(metrics), flush=True)


if __name__ == "__main__":
    main()
