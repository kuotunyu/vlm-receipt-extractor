"""Gradio demo for the Qwen3-VL-8B QLoRA receipt-to-JSON extractor.

Works both as a local script (`uv run python app.py`) and on a Hugging Face
Space with ZeroGPU (the @spaces.GPU decorator is a no-op when the `spaces`
package isn't installed, i.e. locally).
"""

from __future__ import annotations

import json
from pathlib import Path

# Must be imported before transformers/bitsandbytes: Unsloth patches a
# transformers<->bitsandbytes module-name-matching bug that otherwise breaks
# loading this checkpoint's vision tower (deepstack_merger_list) even though
# nothing below calls Unsloth's own API; the import applies that compatibility patch.
import unsloth  # noqa: F401

import gradio as gr
import torch
from peft import PeftModel
from PIL import Image, ImageOps
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from src.schema import build_messages, tolerant_json_parse

try:
    import spaces
except ImportError:  # running locally, not on a ZeroGPU Space
    class spaces:
        @staticmethod
        def GPU(fn=None, **kwargs):
            return fn if fn is not None else (lambda f: f)

BASE_MODEL = "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit"
ADAPTER = "steven0226/vlm-receipt-extractor"
MAX_NEW_TOKENS = 768

# Load once at module level (and move to cuda) rather than inside the
# @spaces.GPU-decorated function: ZeroGPU emulates CUDA outside that function
# specifically so model loading/placement can happen at startup.
print(f"loading {BASE_MODEL} (4-bit) ...", flush=True)
_model = Qwen3VLForConditionalGeneration.from_pretrained(BASE_MODEL, device_map="cuda")
_processor = AutoProcessor.from_pretrained(BASE_MODEL)
print(f"attaching adapter {ADAPTER} ...", flush=True)
_model = PeftModel.from_pretrained(_model, ADAPTER)
_model.eval()
_prompt_text = _processor.apply_chat_template(build_messages(), add_generation_prompt=True, tokenize=False)


@spaces.GPU
def _generate(image: Image.Image) -> str:
    inputs = _processor(text=[_prompt_text], images=[image], return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = _model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    return _processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def extract(image: Image.Image | None):
    if image is None:
        return "請先上傳或選擇一張收據影像。"
    image = ImageOps.exif_transpose(image).convert("RGB")
    raw = _generate(image)
    parsed = tolerant_json_parse(raw)
    if parsed is None:
        return f"(模型輸出不是合法 JSON，顯示原始輸出)\n\n{raw}"
    return json.dumps(parsed, ensure_ascii=False, indent=2)


with gr.Blocks(title="vlm-receipt-extractor") as demo:
    gr.Markdown(
        "# vlm-receipt-extractor\n"
        "Qwen3-VL-8B QLoRA 微調：上傳收據影像，抽取品項、單價、數量、小計、折扣、服務費、稅金、總額，"
        "輸出結構化 JSON。訓練於 [CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2)"
        "（印尼零售/餐飲收據）。模型：[steven0226/vlm-receipt-extractor](https://huggingface.co/steven0226/vlm-receipt-extractor)。"
    )
    with gr.Row():
        image_in = gr.Image(type="pil", label="收據影像")
        json_out = gr.Textbox(label="抽取結果（JSON）", lines=20)
    run_btn = gr.Button("抽取", variant="primary")
    run_btn.click(fn=extract, inputs=image_in, outputs=json_out)
    example_paths = [
        "examples/receipt_1.jpg",
        "examples/receipt_2.jpg",
        "examples/receipt_3.jpg",
    ]
    available_examples = [path for path in example_paths if Path(path).is_file()]
    if available_examples:
        gr.Examples(
            examples=available_examples,
            inputs=image_in,
            label="範例收據（來自 CORD-v2 test split）",
        )

if __name__ == "__main__":
    demo.launch(run_history=False)
