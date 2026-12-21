"""Generate notebooks/train_colab.ipynb from the actual project sources.

The notebook is a Colab (A100/L4) fallback for local 4090 training: it embeds
src/schema.py, src/metrics.py, src/prepare_data.py, train.py and eval.py via
%%writefile cells at generation time, so the notebook never drifts from the
repo (single source of truth). Regenerate after changing any embedded file:

    uv run python scripts/make_colab.py
"""

from __future__ import annotations

import json
from pathlib import Path

if __package__:
    from .colab_setup import install_cell
else:
    from colab_setup import install_cell

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "train_colab.ipynb"

EMBEDDED = [
    "src/__init__.py",
    "src/schema.py",
    "src/metrics.py",
    "src/prepare_data.py",
    "train.py",
    "eval.py",
]

INTRO = """# vlm-receipt-extractor — Colab 訓練備援（A100 / L4）

本 notebook 由 `scripts/make_colab.py` 從 repo 原始碼自動產生，與本機 `train.py` 完全等效。
以下為待實機驗證的相依組合。Unsloth 仍限制 datasets 與 fsspec 版本，僅限可信任的資料與模型。\n\n流程：安裝依賴 → 前處理 CORD-v2 → QLoRA 微調 Qwen3-VL-8B → 評估 → 打包 adapter。

- 訓練設定：QLoRA r=16, alpha=16, lr=2e-4, batch 2 × grad_accum 4, 2 epochs, seed 3407
- 資料：naver-clova-ix/cord-v2（CC-BY-4.0），官方 train/validation/test split
- 產出：`outputs/qlora-r16/lora`（LoRA adapter，會壓成 zip 供下載）"""

PIP = install_cell(demo=False)

RUN_CELLS = [
    ("!python -m src.prepare_data", "前處理：下載 cord-v2、轉換 schema、縮放影像"),
    ("!python train.py --epochs 2", "QLoRA 訓練（A100 約 30~60 分鐘）"),
    (
        "!python eval.py --adapter outputs/qlora-r16/lora --tag finetuned",
        "微調後評估（test split 100 筆，greedy）",
    ),
    (
        """!zip -qr lora_adapter.zip outputs/qlora-r16/lora results
try:
    from google.colab import files
    files.download("lora_adapter.zip")
except ImportError:
    print("not in Colab; lora_adapter.zip left on disk")""",
        "打包 adapter 與評估結果",
    ),
]


def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(text):
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def main():
    cells = [md_cell(INTRO), code_cell(PIP), code_cell("import os\nos.makedirs('src', exist_ok=True)")]
    for rel in EMBEDDED:
        content = (ROOT / rel).read_text(encoding="utf-8")
        cells.append(code_cell(f"%%writefile {rel}\n{content}"))
    for code, caption in RUN_CELLS:
        cells.append(md_cell(f"**{caption}**"))
        cells.append(code_cell(code))

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "A100"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"notebook -> {OUT} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
