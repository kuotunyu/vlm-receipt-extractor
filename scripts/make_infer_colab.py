"""Generate notebooks/infer_colab.ipynb from the actual project sources.

Lets anyone without a local GPU try the fine-tuned model: installs deps,
embeds src/schema.py and app.py via %%writefile (same single-source-of-truth
approach as scripts/make_colab.py), then launches the Gradio app with
share=True for a temporary public link. Regenerate after changing app.py:

    uv run python scripts/make_infer_colab.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "infer_colab.ipynb"

EMBEDDED = ["src/__init__.py", "src/schema.py", "app.py"]

INTRO = """# vlm-receipt-extractor — 雲端推論 demo（免本機 GPU）

本 notebook 由 `scripts/make_infer_colab.py` 從 repo 原始碼自動產生，跟 `app.py` 完全一致。
「Runtime → Run all」即可：安裝依賴 → 從 Hugging Face Hub 下載 [steven0226/vlm-receipt-extractor](https://huggingface.co/steven0226/vlm-receipt-extractor) adapter → 開啟一個可互動的 Gradio demo（公開連結，`share=True`，有效期約 72 小時）。

適合沒有本機 GPU、或想快速試用而不想跑完整訓練流程的人。"""

PIP = """%pip install -q unsloth==2026.6.9 transformers==5.5.0 peft gradio
import torch
print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0))"""

LAUNCH = """import app
app.demo.launch(share=True, debug=True)"""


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
    cells.append(md_cell("**啟動 demo（公開連結會印在輸出裡）**"))
    cells.append(code_cell(LAUNCH))

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"notebook -> {OUT} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
