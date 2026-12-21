"""QLoRA fine-tuning of Qwen3-VL-8B-Instruct on processed CORD-v2 with Unsloth.

Loads the 4-bit base model, attaches LoRA (vision + language layers), and
trains on the processed train split using the same prompt/canonical-JSON
format as evaluation. Saves the adapter to --output-dir/lora and the full
trainer log history to results/train_log.json.

Designed for a single RTX 4090 (24 GB). Smoke test before a full run:
    uv run python train.py --train-n 50 --max-steps 30 --output-dir outputs/smoke
Full training:
    uv run python train.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--output-dir", default="outputs/qlora-r16")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=int, default=None, help="LoRA alpha; defaults to r")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--max-steps", type=int, default=0, help=">0 caps optimizer steps (smoke test)")
    p.add_argument("--train-n", type=int, default=0, help=">0 trains on the first N samples only")
    p.add_argument("--no-eval", action="store_true", help="skip per-epoch validation loss")
    p.add_argument("--log-out", default="results/train_log.json")
    return p.parse_args()


def main():
    args = parse_args()
    alpha = args.alpha or args.r

    # Slow imports after argparse so --help stays instant.
    from unsloth import FastVisionModel, is_bf16_supported
    from unsloth.trainer import UnslothVisionDataCollator
    import torch
    from PIL import Image
    from trl import SFTConfig, SFTTrainer

    from src.schema import PROMPT, canonical_json

    class ReceiptDataset(torch.utils.data.Dataset):
        """Lazy vision SFT dataset: images are decoded per access, not held in RAM."""

        def __init__(self, manifest_path, data_dir):
            self.data_dir = Path(data_dir)
            with open(manifest_path, encoding="utf-8") as f:
                self.rows = [json.loads(line) for line in f]

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            row = self.rows[i]
            image = Image.open(self.data_dir / row["image"]).convert("RGB")
            return {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": PROMPT},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": canonical_json(row["target"])}],
                    },
                ]
            }

    data_dir = Path(args.data_dir)
    train_ds = ReceiptDataset(data_dir / "train.jsonl", data_dir)
    if args.train_n:
        train_ds.rows = train_ds.rows[: args.train_n]
    eval_ds = None if args.no_eval else ReceiptDataset(data_dir / "validation.jsonl", data_dir)
    print(f"train n={len(train_ds)}  eval n={len(eval_ds) if eval_ds else 0}", flush=True)

    model, tokenizer = FastVisionModel.from_pretrained(
        args.model,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=True,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.r,
        lora_alpha=alpha,
        lora_dropout=0,
        bias="none",
        random_state=args.seed,
    )
    FastVisionModel.for_training(model)

    config = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        learning_rate=args.lr,
        warmup_steps=5,
        lr_scheduler_type="linear",
        optim="adamw_8bit",
        weight_decay=0.01,
        seed=args.seed,
        logging_steps=5,
        save_strategy="no",
        eval_strategy="no" if (args.no_eval or args.max_steps > 0) else "epoch",
        per_device_eval_batch_size=args.batch_size,
        bf16=is_bf16_supported(),
        fp16=not is_bf16_supported(),
        max_length=args.max_length,
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        report_to="none",
    )
    # resize="max" keeps images at their stored resolution (prepare_data already
    # caps the longest side at 1280px); the default "min" would shrink Qwen3-VL
    # inputs to 512px and mismatch evaluation.
    collator = UnslothVisionDataCollator(model, tokenizer, resize="max")
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        data_collator=collator,
        train_dataset=train_ds,
        eval_dataset=None if config.eval_strategy == "no" else eval_ds,
        args=config,
    )

    t0 = time.time()
    result = trainer.train()
    elapsed = time.time() - t0
    max_vram_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    print(
        f"done: steps={result.global_step} train_loss={result.training_loss:.4f} "
        f"elapsed={elapsed / 60:.1f}min max_vram={max_vram_gb}GB",
        flush=True,
    )

    lora_dir = Path(args.output_dir) / "lora"
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))
    print(f"adapter -> {lora_dir}", flush=True)

    log_path = Path(args.log_out)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "model": args.model,
                    "r": args.r,
                    "lora_alpha": alpha,
                    "lr": args.lr,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "grad_accum": args.grad_accum,
                    "max_length": args.max_length,
                    "seed": args.seed,
                    "max_steps": args.max_steps,
                    "train_n": len(train_ds),
                },
                "result": {
                    "global_step": result.global_step,
                    "training_loss": result.training_loss,
                    "elapsed_s": round(elapsed, 1),
                    "max_vram_gb": max_vram_gb,
                },
                "log_history": trainer.state.log_history,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"train log -> {log_path}", flush=True)


if __name__ == "__main__":
    main()
