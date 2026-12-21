"""Prepare CORD-v2 for training and evaluation.

Downloads naver-clova-ix/cord-v2 (official train/validation/test splits),
converts every gt_parse into the fixed target schema (src/schema.py), resizes
images so the longest side is capped, and writes per-split JSONL manifests
plus JPEG files under --out. Also writes dataset statistics to --stats and
prints a few converted samples for manual inspection.

Usage (from WSL, project root):
    uv run --locked --extra data python -m src.prepare_data
    uv run --locked --extra data python -m src.prepare_data --max-side 1280 --preview 5
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from PIL import Image, ImageOps

from src.schema import SCALAR_FIELDS, canonical_json, gt_to_target

SPLITS = ["train", "validation", "test"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/processed", help="output directory")
    p.add_argument("--stats", default="results/data_stats.json", help="stats JSON path")
    p.add_argument("--max-side", type=int, default=1280, help="cap for the longest image side")
    p.add_argument("--jpeg-quality", type=int, default=92)
    p.add_argument("--preview", type=int, default=5, help="number of samples to print for inspection")
    p.add_argument("--seed", type=int, default=3407)
    return p.parse_args()


def process_split(ds, split, out_dir, args, stats, previews):
    img_dir = out_dir / split / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    field_nonnull = Counter()
    anomaly_counter = stats["anomalies"]
    items_per_receipt = []
    target_chars = []
    n_resized = 0
    n_sub_items = 0

    for i, ex in enumerate(ds):
        gt_parse = json.loads(ex["ground_truth"])["gt_parse"]
        target, info = gt_to_target(gt_parse)
        for a in info["anomalies"]:
            anomaly_counter[f"{split}:{a}"] += 1
        n_sub_items += info["sub_items"]

        image = ImageOps.exif_transpose(ex["image"])
        if image.mode != "RGB":
            image = image.convert("RGB")
        w, h = image.size
        if max(w, h) > args.max_side:
            scale = args.max_side / max(w, h)
            image = image.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
            n_resized += 1
        rel = f"{split}/images/{split}_{i:04d}.jpg"
        image.save(out_dir / rel, quality=args.jpeg_quality)

        rows.append({"id": f"{split}_{i:04d}", "image": rel, "target": target})
        items_per_receipt.append(len(target["items"]))
        target_chars.append(len(canonical_json(target)))
        for k in SCALAR_FIELDS:
            if target[k] is not None:
                field_nonnull[k] += 1
        if split == "train" and (
            len(previews) < args.preview
            or (info["sub_items"] > 0 and not any(p["has_sub"] for p in previews))
            or (target["discount"] is not None and not any(p["has_discount"] for p in previews))
        ):
            previews.append(
                {
                    "id": rows[-1]["id"],
                    "gt_parse": gt_parse,
                    "target": target,
                    "has_sub": info["sub_items"] > 0,
                    "has_discount": target["discount"] is not None,
                }
            )

    manifest = out_dir / f"{split}.jsonl"
    with open(manifest, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(rows)
    stats["splits"][split] = {
        "n": n,
        "resized": n_resized,
        "sub_items_flattened": n_sub_items,
        "items_per_receipt": {
            "mean": round(sum(items_per_receipt) / n, 2),
            "min": min(items_per_receipt),
            "max": max(items_per_receipt),
        },
        "target_chars": {
            "mean": round(sum(target_chars) / n, 1),
            "max": max(target_chars),
        },
        "field_nonnull_rate": {k: round(field_nonnull[k] / n, 3) for k in SCALAR_FIELDS},
    }
    print(f"[{split}] wrote {n} rows -> {manifest}", flush=True)


def main():
    args = parse_args()
    random.seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading naver-clova-ix/cord-v2 ...", flush=True)
    ds = load_dataset("naver-clova-ix/cord-v2")

    stats = {"max_side": args.max_side, "splits": {}, "anomalies": Counter()}
    previews = []
    for split in SPLITS:
        process_split(ds[split], split, out_dir, args, stats, previews)

    stats["anomalies"] = dict(sorted(stats["anomalies"].items()))
    stats_path = Path(args.stats)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"stats -> {stats_path}", flush=True)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)

    print("\n===== PREVIEW SAMPLES (raw gt_parse vs converted target) =====", flush=True)
    for p in previews:
        print(f"\n--- {p['id']} (sub={p['has_sub']}, discount={p['has_discount']}) ---")
        print("gt_parse:", json.dumps(p["gt_parse"], ensure_ascii=False))
        print("target  :", json.dumps(p["target"], ensure_ascii=False))


if __name__ == "__main__":
    main()
