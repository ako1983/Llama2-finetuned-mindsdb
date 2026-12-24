"""LoRA fine-tuning.

    python train.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --out out/adapter
"""
import argparse
import json
import os
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from prompting import chat_prompt


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def encode(tokenizer, row, max_len):
    """Labels are -100 (ignored) on the question, so we only grade the answer.
    The end-of-text token is part of the answer: that is how the model learns to stop."""
    prompt = tokenizer(chat_prompt(tokenizer, row["prompt"]), add_special_tokens=False)["input_ids"]
    answer = tokenizer(row["sql"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    if len(prompt) + len(answer) > max_len:
        return None  # cutting an answer short would teach broken SQL
    return {"input_ids": prompt + answer, "labels": [-100] * len(prompt) + answer}


def make_collator(tokenizer):
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)  # pad to the longest row, not always to 512
        fill = lambda key, value: torch.tensor([b[key] + [value] * (n - len(b[key])) for b in batch])
        return {"input_ids": fill("input_ids", pad), "labels": fill("labels", -100),
                "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"]))
                                                for b in batch])}
    return collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", default="out/adapter")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1, help="out of memory? halve --batch and double this")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--wandb-project", help="log live charts to this Weights & Biases project")
    ap.add_argument("--push-to", help="upload the adapter to this Hugging Face repo, e.g. you/my-model (private)")
    args = ap.parse_args()
    if args.wandb_project:
        os.environ["WANDB_PROJECT"] = args.wandb_project
    set_seed(0)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    sets = {}
    for split in ("train", "val"):
        rows = load_rows(args.data / f"{split}.jsonl")
        sets[split] = [e for e in (encode(tokenizer, r, args.max_len) for r in rows) if e]
        print(f"{split}: {len(sets[split])} examples, {len(rows) - len(sets[split])} too long")

    # LoRA weights stay in float32; only the matrix maths runs in half precision.
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if bf16 else torch.float16 if cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
        target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=f"{args.out}-checkpoints", num_train_epochs=args.epochs, max_steps=args.max_steps,
            learning_rate=args.lr, lr_scheduler_type="cosine",
            gradient_accumulation_steps=args.accum,
            per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
            bf16=bf16, fp16=cuda and not bf16,
            logging_steps=10, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
            load_best_model_at_end=True, metric_for_best_model="eval_loss",
            remove_unused_columns=False, report_to=["wandb"] if args.wandb_project else []),
        train_dataset=sets["train"], eval_dataset=sets["val"], data_collator=make_collator(tokenizer))
    trainer.train()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"Saved adapter to {args.out}")
    if args.push_to:
        model.push_to_hub(args.push_to, private=True)
        tokenizer.push_to_hub(args.push_to, private=True)
        print(f"Uploaded to https://huggingface.co/{args.push_to}")


if __name__ == "__main__":
    main()
