"""Run receipt-to-JSON inference with the fine-tuned Qwen3-VL-8B LoRA adapter.

Loads the 4-bit base model via plain transformers + PEFT (no Unsloth training
API involved) and prints the extracted JSON for one receipt image.

Usage (from WSL, project root):
    uv run python infer.py path/to/receipt.jpg
    uv run python infer.py path/to/receipt.jpg --adapter outputs/qlora-r16/lora
"""

from __future__ import annotations

import argparse

# Must be imported before transformers/bitsandbytes: Unsloth patches a
# transformers<->bitsandbytes module-name-matching bug that otherwise breaks
# loading this checkpoint's vision tower (deepstack_merger_list) even though
# nothing below calls Unsloth's own API; the import applies that compatibility patch.
import unsloth  # noqa: F401


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", help="path to a receipt image")
    p.add_argument("--base", default="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit")
    p.add_argument("--adapter", default="steven0226/vlm-receipt-extractor",
                    help="local dir or HF Hub repo id of the LoRA adapter")
    p.add_argument("--max-new-tokens", type=int, default=768)
    return p.parse_args()


def main():
    args = parse_args()

    import torch
    from PIL import Image, ImageOps
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from src.schema import build_messages, tolerant_json_parse

    print(f"loading {args.base} (4-bit) ...", flush=True)
    # No quantization_config here: the checkpoint's own config.json already
    # carries the right bnb recipe (vision tower kept bf16); passing a fresh
    # one overrides that and breaks vision tower loading.
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.base, device_map="cuda")
    processor = AutoProcessor.from_pretrained(args.base)
    print(f"attaching adapter {args.adapter} ...", flush=True)
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    image = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
    text = processor.apply_chat_template(build_messages(), add_generation_prompt=True, tokenize=False)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    raw = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    parsed = tolerant_json_parse(raw)
    if parsed is None:
        print("warning: model output was not valid JSON; showing raw text", flush=True)
        print(raw)
    else:
        import json
        print(json.dumps(parsed, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
