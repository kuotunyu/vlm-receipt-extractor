# vlm-receipt-extractor

用 [Unsloth](https://unsloth.ai/) 對 **Qwen3-VL-8B-Instruct** 做 QLoRA 微調，把收據影像直接轉成結構化 JSON（品項、單價、數量、小計、折扣、服務費、稅金、總額）。訓練資料為 [naver-clova-ix/cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2)，並以嚴謹的微調前後對照量化改善幅度。

- **HF adapter**：[steven0226/vlm-receipt-extractor](https://huggingface.co/steven0226/vlm-receipt-extractor)
- **對照報告**：[results/comparison.md](results/comparison.md)（含前後輸出案例展示）

## 動機

收據、發票這類半結構化文件的資訊擷取（文件智慧 / 票據自動化）長期是 OCR + 規則式後處理或專用模型（如 Donut、LayoutLM）的領域。這個專案要驗證：一個通用的視覺語言模型（Qwen3-VL），只用少量資料（800 筆）做 QLoRA 微調，能不能學會穩定輸出目標 schema、並且忠實抄錄收據上的數字，而不是憑常識腦補。

## Demo

![demo](demo.gif)

沒有 HF PRO / ZeroGPU 額度，所以沒有部署成 HF Space。想不裝任何東西直接試用，可以打開 [notebooks/infer_colab.ipynb](notebooks/infer_colab.ipynb) 丟到 Google Colab 跑（Runtime → Run all），最後一格會印出一個公開的 Gradio 連結（`share=True`，有效期約 72 小時）。本機執行方式見下方「重現步驟」。

### 同一張收據，微調前後

![test_0080 的 zero-shot baseline 與 QLoRA 微調後輸出對照](assets/baseline-vs-finetuned-test_0080.png)

同一個 `test_0080` 樣本、prompt 與 greedy decoding 下，微調修正了 `25.000 → 25.0`
的千倍金額錯誤並保留三筆品項結構，sample F1 從 **0.125 提升到 1.000**；完整 100
筆測試的欄位級 micro F1 則從 **0.744 提升到 0.930**。圖片來自 CORD-v2
test split（CC-BY-4.0）；數值取自版控內的評估輸出。

## 架構

```mermaid
flowchart TD
    A["CORD-v2<br/>收據影像 + 標註（CC-BY-4.0）"] --> B["資料前處理<br/>schema 轉換 ・ 影像縮放 ≤1280px"]
    B --> C["QLoRA 微調<br/>Qwen3-VL-8B-Instruct + Unsloth, r=16"]
    C --> D{"評估<br/>同一 prompt／greedy decoding"}
    D -->|zero-shot| E["Foundation Model"]
    D -->|微調後| F["Foundation Model + LoRA Adapter"]
    E --> G["對照報告<br/>F1 0.744 → 0.930"]
    F --> G
    C --> H["HF Hub<br/>steven0226/vlm-receipt-extractor"]
    H --> I["infer.py ・ app.py"]
```

詳細步驟與各腳本對應見下方「方法」；完整對照數字見 [results/comparison.md](results/comparison.md)。

## 方法

1. **資料前處理**（[src/prepare_data.py](src/prepare_data.py)）：CORD-v2 官方 train/validation/test（800/100/100 筆）的 `ground_truth.gt_parse` 轉換成固定 schema（見下），`menu.sub` 子項展平為獨立品項，金額正規化為數值（去除印尼盾千分位符號），影像最長邊縮至 1280px。
2. **zero-shot 基準**（[eval.py](eval.py)）：4-bit 載入原始 Qwen3-VL-8B-Instruct，跑 test split，記錄合法 JSON 率、欄位級 precision/recall/F1、total exact match。
3. **QLoRA 微調**（[train.py](train.py)）：Unsloth，vision + language 兩側的 attention/MLP 都訓練，r=16、alpha=16、2 epochs、單張 RTX 4090。
4. **微調後評估**：同一套 [eval.py](eval.py)、同一個 prompt、同樣 greedy decoding，跑同一份 test split，確保前後可比。
5. **對照報告**（[report.py](report.py)）：兩份預測 JSONL 重新計算指標，產出對照表與案例展示。

輸出 JSON schema（完整對齊 CORD-v2 的 `gt_parse`，不含店名/日期——原始標註本身沒有這兩欄）：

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

## 結果：微調前 vs 微調後

CORD-v2 test split（100 筆），微調前後使用**相同 prompt、相同 greedy decoding 設定**，數字均取自 [results/metrics_baseline.json](results/metrics_baseline.json) / [results/metrics_finetuned.json](results/metrics_finetuned.json)：

| 指標 | 微調前（zero-shot） | 微調後 |
|---|---|---|
| 合法 JSON 率 | 100.0% | 100.0% |
| total exact match | 75.0% | **90.0%** |
| 欄位級 micro F1 | 0.744 | **0.930** |

各欄位 F1（進步最多的三項）：

| 欄位 | 微調前 | 微調後 | Δ |
|---|---|---|---|
| items.unit_price | 0.316 | 0.912 | +0.596 |
| discount | 0.270 | 0.857 | +0.587 |
| service | 0.571 | 0.917 | +0.345 |

完整各欄位對照與 5 個前後輸出案例見 [results/comparison.md](results/comparison.md)。

**微調解決的是兩個具體、可解釋的問題**：(1) zero-shot 模型會系統性地把收據上印尼盾金額的千分位句點（例如 `25.000` 代表兩萬五千）誤讀成小數點，輸出成 `25.0`；(2) 會自行「腦補」收據上沒印的 unit_price，或把品項名稱合併/截斷。微調後這兩類錯誤大幅減少，模型學到的核心行為是「忠實抄錄收據上實際印的內容」。

## 訓練設定

- Foundation Model：`unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit`（Unsloth 預量化 4-bit，vision tower 維持 bf16）
- QLoRA：r=16、alpha=16、dropout=0，vision + language 的 attention 與 MLP 層都訓練
- 2 epochs、batch size 2 × gradient accumulation 4（有效 batch size 8）、lr=2e-4、seed=3407
- 硬體：單張 RTX 4090（24GB）；實際訓練 200 steps、19.2 分鐘、峰值 VRAM 10.27GB
- 驗證：epoch 1 eval_loss=0.0086 → epoch 2 eval_loss=0.0078（持續下降，無過擬合跡象）
- 完整訓練 log：[results/train_log.json](results/train_log.json)；另備 Colab 版本 [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb)（A100/L4，Run all 一鍵跑完，作為無本機 GPU 時的備援）

## 重現步驟

離線 reviewer fast path 只需要 Python 3.11/3.12 與
[uv](https://github.com/astral-sh/uv)，不需要 GPU、模型權重或資料集。完整訓練與
推論則需要 WSL2 與一張 GPU（本專案在 RTX 4090 24GB 驗證過）。

先在目前這個 GitHub repository 頁面按 **Code**，複製 HTTPS URL 並以 Git 或
GitHub Desktop clone。為避免 repository 移轉後文件失效，這裡不硬編碼 owner。

### Reviewer fast path

```bash
cd vlm-receipt-extractor
uv sync --locked --group dev
uv run pytest
uv run ruff check .
```

這條路徑只安裝 Pillow、pytest 與 Ruff，不會下載 Unsloth、bitsandbytes、模型或
其他 GPU 套件，也是 CI 使用的檢查路徑。

### 完整 GPU pipeline

> **選用環境限制**　下列安裝方式及 Colab 筆記本使用新版相依，尚未重驗 GPU 推論或訓練。Unsloth 要求 datasets 低於 5，連帶限制 fsspec 的版本，兩者仍有安全警示。本機訓練鎖檔的 PyTorch 也有警示。請優先使用上方離線檢查，暫緩在含有憑證或敏感資料的環境執行 GPU 流程。

```bash
cd vlm-receipt-extractor

# 1. 先單獨執行 CORD-v2 前處理。data 與 gpu、all 互斥。
# 只有本機 data 使用 datasets 5.2.0、fsspec 2026.9.0。Colab 仍沿用訓練版本。
uv run --locked --extra data python -m src.prepare_data

# 再切換至完整 GPU 訓練／評估／demo 環境。保留已產生的資料。
uv sync --extra all

# 也可以按工作選裝：
# uv sync --extra data                 # 只做 CORD-v2 前處理
# uv sync --extra gpu                  # 訓練、評估與 CLI 推論
# uv sync --extra gpu --extra demo     # 再加本機 Gradio app

# 重新產生 README 的 test_0080 靜態比較圖
uv run python scripts/render_comparison.py

# 2. zero-shot 基準評估
uv run python eval.py

# 3. QLoRA 訓練（先用小子集 smoke test，再跑完整訓練）
uv run python train.py --train-n 50 --max-steps 15 --output-dir outputs/smoke   # smoke test
uv run python train.py                                                          # 完整訓練

# 4. 微調後評估 + 對照報告
uv run python eval.py --adapter outputs/qlora-r16/lora --tag finetuned
uv run python report.py

# 5. 本機推論／demo
uv run python infer.py path/to/receipt.jpg
uv run python app.py   # Gradio，http://127.0.0.1:7860
```

## 資料集出處與授權

訓練與評估資料為 [naver-clova-ix/cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2)，授權 **CC-BY-4.0**。原始論文：

版控內的三張 demo 收據 `examples/receipt_1.jpg`、`receipt_2.jpg`、`receipt_3.jpg`
分別是 CORD-v2 test split 的 `test_0080`、`test_0064`、`test_0032`；README
比較圖亦嵌入 `test_0080`。這些展示素材依相同的 CC-BY-4.0 條款使用並歸屬原資料集作者。

> Park, Seunghyun, Seung Shin, Bado Lee, Junyeop Lee, Jaeheung Surh, Minjoon Seo, and Hwalsuk Lee. "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing." *Document Intelligence Workshop at NeurIPS*, 2019.

收據皆來自印尼零售/餐飲場景，語言以印尼文為主、金額為印尼盾。

## 已知限制

- 訓練與評估資料集中在印尼零售/餐飲收據，換成其他國家/語言/版面的收據時準確率預期會下降。
- Schema 不含店名與日期，因為 CORD-v2 的 `gt_parse` 標註本身沒有這兩欄。
- 訓練集僅 800 筆、2 epochs，未涵蓋所有收據版面變化（例如手寫收據、極長品項清單）。
- `discount`／`service` 在資料中出現率較低（訓練集分別 7.6%／12.2%），對應 F1 雖大幅提升但樣本數仍偏少，實際部署建議針對目標場景另外驗證。

## 授權

程式碼採 [MIT License](LICENSE)。模型權重（LoRA adapter）發佈於 [Hugging Face Hub](https://huggingface.co/steven0226/vlm-receipt-extractor)，授權 Apache-2.0（承襲自 Qwen3-VL-8B-Instruct 這個 Foundation Model）。訓練資料授權見上方「資料集出處與授權」。

## 相關專案

[vlm-eval-bench](https://github.com/kuotunyu/vlm-eval-bench)：把本專案訓出的 adapter（以 `qwen3vl-8b-receipt-qlora` 為 id）與 GPT／Gemini 等商用 API 放進同一套 DocVQA／ChartQA／CORD-v2 評測，附 bootstrap 信賴區間與離線重算包；本專案的 `cord_f1` 欄位級指標也被它 vendored 使用。
