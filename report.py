"""Generate the before/after comparison report from two prediction files.

Recomputes metrics from the stored predictions (single source of truth:
src/metrics.py), renders a markdown comparison table, and picks showcase
examples where fine-tuning changed the outcome the most. Both files must
contain the same unique samples. Run settings come only from the matching
metrics_<tag>.json files written alongside predictions_<tag>.jsonl by eval.py.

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


def load_rows(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open(encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_num}: expected a prediction object")
            for field in ("id", "image"):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"{path}:{line_num}: invalid {field}")
            if not isinstance(row.get("gt"), dict):
                raise ValueError(f"{path}:{line_num}: invalid gt")
            sid = row["id"]
            if sid in rows:
                raise ValueError(f"{path}:{line_num}: duplicate id {sid!r}")
            rows[sid] = row
    if not rows:
        raise ValueError(f"{path}: empty prediction file")
    return rows


def same_target(left, right):
    """Compare JSON targets without treating true/false as 1/0 at any depth."""
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(same_target(value, right[key]) for key, value in left.items())
        )
    if isinstance(left, list):
        return (
            isinstance(right, list)
            and len(left) == len(right)
            and all(same_target(a, b) for a, b in zip(left, right))
        )
    return isinstance(left, bool) == isinstance(right, bool) and left == right


def check_pairs(base, tuned):
    if base.keys() != tuned.keys():
        missing = len(base.keys() - tuned.keys())
        extra = len(tuned.keys() - base.keys())
        raise ValueError(f"sample IDs differ: finetuned missing {missing}, extra {extra}")
    for sid, row in base.items():
        if row["image"] != tuned[sid]["image"]:
            raise ValueError(f"{sid!r}: image differs between predictions")
        if not same_target(row["gt"], tuned[sid]["gt"]):
            raise ValueError(f"{sid!r}: gt differs between predictions")


def run_config(path: Path, n: int) -> dict:
    if not path.match("predictions_*.jsonl"):
        return {}
    tag = path.stem.removeprefix("predictions_")
    sidecar = path.with_name(f"metrics_{tag}.json")
    if not sidecar.is_file():
        return {}
    metrics = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(metrics, dict) or metrics.get("n") != n:
        raise ValueError(f"{sidecar}: expected metrics for {n} predictions")
    config = metrics.get("config", {})
    if not isinstance(config, dict):
        raise ValueError(f"{sidecar}: invalid config")
    return config


def settings_summary(base, tuned):
    fields = ("model", "split", "decoding", "max_new_tokens", "seed")
    for key in fields:
        if key in base and key in tuned and base[key] != tuned[key]:
            raise ValueError(f"run settings differ for {key}")
    if any(config.get(key) in (None, "") for config in (base, tuned) for key in fields):
        return "分割、解碼設定與 prompt 未核對。"
    return (
        f"兩份評測紀錄均列出 {base['split']} split、{base['decoding']}、"
        f"max_new_tokens={base['max_new_tokens']}、seed={base['seed']}，prompt 未核對。"
    )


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
    base_path, ft_path = Path(args.baseline), Path(args.finetuned)
    base_by_id = load_rows(base_path)
    ft_by_id = load_rows(ft_path)
    check_pairs(base_by_id, ft_by_id)
    n = len(base_by_id)
    settings = settings_summary(run_config(base_path, n), run_config(ft_path, n))
    mb = compute_metrics(list(base_by_id.values()))
    mf = compute_metrics([ft_by_id[sid] for sid in base_by_id])

    lines = [
        "# 微調前 vs 微調後對照",
        "",
        f"共同樣本數：{n}。{settings}",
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
    for sid, r in ft_by_id.items():
        fb = sample_f1(base_by_id[sid])
        ff = sample_f1(r)
        scored.append((ff - fb, ff, sid))
    scored.sort(reverse=True)
    picks = [sid for _, _, sid in scored[: args.examples]]

    lines += ["", "## 案例展示（基準最失分、微調後改善最大的樣本）", ""]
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
