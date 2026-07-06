# vlm-receipt-extractor — 專案計畫（v1）

## 專案目標

求職作品集專案：用 Unsloth 對 **Qwen3-VL-8B-Instruct** 做 QLoRA 微調，任務為「收據影像 → 結構化 JSON」，資料集用 HF 上的 `naver-clova-ix/cord-v2`。要展示三件事：**VLM 微調能力、嚴謹的微調前後對照評估、模型發佈流程**。

本機 RTX 4090（24GB，WSL2）為主力訓練機，Colab notebook 為備援。文件（README / model card / plan.md）以**正體中文為主，專有名詞保留原文**。

## 查證結果（2026-07-06 上網確認）

- Unsloth 官方支援 Qwen3-VL 微調，有現成參考 notebook：[Qwen3_VL_(8B)-Vision.ipynb](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen3_VL_(8B)-Vision.ipynb)（Colab T4 16GB 可跑 → 4090 24GB 餘裕充足，備援降級 4B 大概率用不到）。
- 官方寫法：`FastVisionModel.from_pretrained("unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit", load_in_4bit=True, use_gradient_checkpointing="unsloth")`；`FastVisionModel.get_peft_model(finetune_vision_layers=True, finetune_language_layers=True, finetune_attention_modules=True, finetune_mlp_modules=True, r=16, lora_alpha=16, lora_dropout=0, bias="none")`；`SFTTrainer` + `UnslothVisionDataCollator` + `SFTConfig(remove_unused_columns=False, dataset_text_field="")`。
- CORD-v2：**官方已有 train/val/test = 800/100/100 三個 split**、授權 **CC-BY-4.0**。`gt_parse` 欄位：`menu[{nm, cnt, price, unitprice?, sub?}]`、`sub_total{subtotal_price, discount_price?, service_price?, tax_price?}`、`total{total_price, cashprice?, changeprice?, ...}`。**沒有店名/日期的 GT**。收據為印尼文、金額為印尼盾（千分位格式如 `25,000` / `25.000`）。

## 關鍵設計決定

1. **不自己切 test set** — 直接用 CORD-v2 官方 test split（100 筆）做前後對照；val split 用於訓練中監控。更可信、可重現。
2. **Schema 完整對齊 CORD gt_parse** — 不含店名/日期（GT 沒有），缺值一律 `null`。
3. **評估公平性** — baseline 與微調後用**同一個 prompt、greedy decoding（do_sample=False）**；每筆預測落盤 JSONL，所有報表從檔案生成，不重跑。
4. **推論/部署走 transformers + PEFT**（Unsloth 只負責訓練）— Unsloth 存的 adapter 是標準 PEFT 格式；infer.py / app.py 用 transformers + bitsandbytes 4-bit + PEFT 載入，ZeroGPU 相容性最穩，也順便證明 adapter 不綁 Unsloth。
5. **影像解析度上限是預設而非 OOM 補救** — 資料前處理階段就把影像最長邊縮到 ≤1280px，訓練/評估用同一份輸入，省 VRAM 也加速。
6. Colab notebook 由 train.py 邏輯轉出，保持單一事實來源。
7. （選配、不擋 v1）nTED accuracy 對照 Donut 文獻。

## 輸出 JSON Schema（已確認）

```json
{
  "items": [
    {"name": "Nasi Goreng", "count": 2, "unit_price": 25000, "price": 50000}
  ],
  "subtotal": 50000,
  "discount": null,
  "service": null,
  "tax": 5000,
  "total": 55000
}
```

- 對應：`menu.nm→name`、`menu.cnt→count`（`"x2"/"2"`→int）、`menu.unitprice→unit_price`、`menu.price→price`；`sub_total.*→subtotal/discount/service/tax`；`total.total_price→total`。
- 金額正規化為數值（去千分位符號）；`menu.sub` 子項展平為獨立 item（實作時先印樣本確認樣態）。
- 訓練 target 為固定 key 順序的 compact JSON（`ensure_ascii=False`），讓模型學到穩定格式。

## Repo 結構

```
vlm-receipt-extractor/
├── plan.md                  # 本計畫
├── pyproject.toml           # uv 鎖版本：unsloth, transformers, trl, datasets,
│                            # bitsandbytes, peft, gradio, python-dotenv
├── .gitignore               # .env, data/, outputs/, *.safetensors, wandb/ 等先寫好
├── .env.example
├── src/
│   ├── schema.py            # schema 定義、金額/count 正規化、容錯 JSON 解析器
│   └── prepare_data.py      # cord-v2 → 目標 schema + 對話格式、影像縮放、存 processed/
├── train.py                 # Unsloth QLoRA（argparse + docstring + seed）
├── eval.py                  # zero-shot 與微調後共用（--adapter 有無切換）
├── report.py                # 兩份預測 JSONL → 對照表 md + 3~5 個案例展示
├── infer.py                 # transformers+PEFT、本機 4-bit + adapter（Phase 2）
├── app.py                   # Gradio + @spaces.GPU try/except（Phase 2）
├── notebooks/train_colab.ipynb  # A100/L4 備援，Run all 一鍵跑完
├── results/                 # metrics json、預測 JSONL、對照表（進 git）
├── README.md / LICENSE      # Phase 2
```

## Phase 1 實作步驟

### Step 0：專案初始化
`git init`、`uv init` 鎖依賴、.gitignore/.env.example、plan.md 入 repo。unsloth 依官方安裝指示裝（WSL2 內）。**Commit**。

### Step 1：資料前處理（src/schema.py + src/prepare_data.py）
- 載入 `naver-clova-ix/cord-v2`，解析 `ground_truth` → `gt_parse` → 目標 schema。
- 影像最長邊縮至 ≤1280px；三個 split 各自轉成 Unsloth 對話格式：user =（指令 prompt + image）、assistant = compact JSON。
- 存 processed 資料（data/，gitignore）；印 5 筆樣本人工檢查（特別看 `sub` 子項與金額格式）。
- 統計缺值率（discount/service/tax 出現率），寫進 results/data_stats.json。**Commit**。

### Step 2：zero-shot 基準（eval.py）
- 4-bit 載入原始 Qwen3-VL-8B-Instruct（不掛 adapter），test split 100 筆，greedy decoding，`max_new_tokens≈512`。
- Prompt 對 baseline 公平：明確給 schema 說明與範例格式（微調後用同一個 prompt）。
- 容錯解析：剝 code fence → 抓第一個平衡的 `{...}` → `json.loads`；失敗記 invalid。
- 指標：**合法 JSON 率**、**欄位級 P/R/F1**（scalar 欄位直接比、數值容差比對；items 先以 name 相似度對齊再逐欄位比）、**total exact match**（數值化後）。
- 輸出 `results/predictions_baseline.jsonl` + `results/metrics_baseline.json`。**先把基準數字回報給使用者再往下走。Commit**。

### Step 3：訓練（train.py）
- 官方 Unsloth 寫法（見查證結果），r=16、alpha=16、lr=2e-4、bs=2 × grad_accum=4、seed 固定（3407）、`num_train_epochs` 預設 2（argparse 可調 1~3）。
- argparse：`--epochs --lr --r --seed --max-steps --output-dir`；`--max-steps` 供 smoke test。
- 訓練 log（trainer `log_history`）存 `results/train_log.json`。
- **先 smoke test**：50 筆子集 + `--max-steps 30`，確認 loss 下降、VRAM 峰值 < 24GB、存出的 adapter 能被 eval.py 載回。OK 後跑完整訓練。
- 同步產出 `notebooks/train_colab.ipynb`（同邏輯、Run all 可跑完、A100/L4）。**Commit**。
- OOM 備案（依序）：max_pixels 再降 → bs=1 + grad_accum=8 → 改 Qwen3-VL-4B。

### Step 4：微調後評估與對照（使用者訓練完成後）
- `eval.py --adapter <path>` 跑同一套評估 → `results/predictions_finetuned.jsonl` + `results/metrics_finetuned.json`。
- `report.py` 生成「微調前 vs 微調後」對照表（md）＋自動挑 3~5 個 test 案例（優先挑 baseline 失敗、微調後成功的）做前後輸出對照。**Commit**。

## Phase 2 發佈

### Step 5：推上 HF Hub
- LoRA adapter push 到 HF Hub。**上傳前跟使用者確認 repo 名稱與可見性**（CLAUDE.md 約定）。
- Model card（正體中文為主）：任務說明、基座模型（註明 unsloth-bnb-4bit）、訓練設定、對照表、CORD-v2 出處 + CC-BY-4.0 + citation、已知限制（印尼收據 domain、印尼盾金額、無店名/日期欄位）。

### Step 6：推論腳本與 demo
- `infer.py`：transformers + bitsandbytes 4-bit + PEFT adapter，argparse 吃單張影像路徑，印出 JSON。
- `app.py`：Gradio；`import spaces` 用 try/except，本機 fallback 成 no-op decorator，推論函式掛 `@spaces.GPU` → 同一份程式本機與 ZeroGPU Space 都能跑。
- 若使用者沒開 HF PRO：本機錄 demo GIF 進 README，另附雲端推論 notebook。

### Step 7：README
正體中文：動機（文件智慧/票據自動化）、方法（QLoRA 設定摘要）、**對照表（數字一律來自 results/ 的實際輸出）**、demo GIF、重現步驟（uv + 指令列）、HF 連結、資料集授權聲明、LICENSE（程式碼 MIT）。

## 約定與注意事項

- 所有訓練/評估指令在 **WSL2** 內執行；HF cache 留在 WSL 檔案系統（`~/.cache`），避免 /mnt/c I/O 瓶頸。
- 依 CLAUDE.md：動工前查官方文件（已完成）、先小後大（Step 3 smoke test）、seed 固定、報告數字一律來自實際執行、大檔不進 git、每個里程碑一個英文 commit。

## 驗證方式

1. Step 1 後：人工檢查 5 筆轉換樣本 + 缺值統計合理。
2. Step 2 後：baseline 指標產出，向使用者回報數字。
3. Step 3 smoke test：loss 下降、VRAM < 24GB、adapter 可被 eval.py 與 transformers+PEFT 兩條路載入。
4. Step 4 後：對照表生成，微調後指標應顯著優於 baseline（合法 JSON 率、F1、total EM）。
5. Phase 2：infer.py 對任一 test 影像輸出合法 JSON；app.py 本機啟動可互動。
