"""Generate the before/after comparison report from two prediction files.

Recomputes metrics from the stored predictions (single source of truth:
src/metrics.py), renders a markdown comparison table, and picks showcase
examples where fine-tuning changed the outcome the most.

Usage (from WSL, project root):
    uv run python report.py
    uv run python report.py --examples 5 --out results/comparison.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.metrics import compute_metrics
from src.schema import canonical_json

HEADLINE_ROWS = [
    ("合法 JSON 率", "valid_json_rate"),
    ("total exact match", "total_exact_match"),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", default="results/predictions_baseline.jsonl")
    p.add_argument("--finetuned", default="results/predictions_finetuned.jsonl")
    p.add_argument("--out", default="results/comparison.md")
    p.add_argument("--examples", type=int, default=5, help="number of showcase examples")
    return p.parse_args()


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def sample_f1(row):
    """Overall micro F1 of a single sample (for showcase selection)."""
    return compute_metrics([row])["overall"]["f1"]


def fmt_pct(x):
    return f"{x:.1%}"


def fmt_f1(m):
    return f"{m['f1']:.3f}"


def pretty(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2)


def main():
    args = parse_args()
    base_rows = load_rows(args.baseline)
    ft_rows = load_rows(args.finetuned)
    base_by_id = {r["id"]: r for r in base_rows}
    ids = [r["id"] for r in ft_rows if r["id"] in base_by_id]
    assert ids, "prediction files share no sample ids"

    mb = compute_metrics([base_by_id[i] for i in ids])
    mf = compute_metrics([r for r in ft_rows if r["id"] in base_by_id])

    lines = [
        "# 微調前 vs 微調後對照（CORD-v2 test split）",
        "",
        f"共同樣本數：{len(ids)}；解碼設定：greedy（兩邊相同 prompt 與參數）。",
        "數字由 report.py 直接從預測檔重新計算。",
        "",
        "## 總覽",
        "",
        "| 指標 | 微調前 | 微調後 |",
        "|---|---|---|",
    ]
    for label, key in HEADLINE_ROWS:
        lines.append(f"| {label} | {fmt_pct(mb[key])} | {fmt_pct(mf[key])} |")
    ob, of = mb["overall"], mf["overall"]
    lines += [
        f"| 欄位級 micro P | {ob['precision']:.3f} | {of['precision']:.3f} |",
        f"| 欄位級 micro R | {ob['recall']:.3f} | {of['recall']:.3f} |",
        f"| 欄位級 micro F1 | **{ob['f1']:.3f}** | **{of['f1']:.3f}** |",
        "",
        "## 各欄位 F1",
        "",
        "| 欄位 | 微調前 | 微調後 | Δ | support |",
        "|---|---|---|---|---|",
    ]
    for field in mb["fields"]:
        b, f = mb["fields"][field], mf["fields"][field]
        delta = f["f1"] - b["f1"]
        lines.append(
            f"| {field} | {fmt_f1(b)} | {fmt_f1(f)} | {delta:+.3f} | {f['support']} |"
        )

    # Showcase: biggest per-sample improvement, prefer high fine-tuned quality.
    scored = []
    for r in ft_rows:
        if r["id"] not in base_by_id:
            continue
        fb = sample_f1(base_by_id[r["id"]])
        ff = sample_f1(r)
        scored.append((ff - fb, ff, r["id"]))
    scored.sort(reverse=True)
    picks = [sid for _, _, sid in scored[: args.examples]]

    lines += ["", "## 案例展示（基準最失分、微調後改善最大的樣本）", ""]
    ft_by_id = {r["id"]: r for r in ft_rows}
    for sid in picks:
        b, f = base_by_id[sid], ft_by_id[sid]
        lines += [
            f"### {sid}",
            "",
            f"影像：`data/processed/{b['image']}`",
            "",
            "Ground truth：",
            "```json",
            pretty(json.loads(canonical_json(b["gt"]))),
            "```",
            f"微調前輸出（sample F1 = {sample_f1(b):.3f}）：",
            "```",
            b["raw_output"].strip(),
            "```",
            f"微調後輸出（sample F1 = {sample_f1(f):.3f}）：",
            "```",
            f["raw_output"].strip(),
            "```",
            "",
        ]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"report -> {out}")
    print("\n".join(lines[: lines.index("## 各欄位 F1") + 20]))


if __name__ == "__main__":
    main()
