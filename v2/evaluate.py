"""Score a model on the held-out test set.

    python evaluate.py                             # base model
    python evaluate.py --cheat-sheet               # base model + syntax examples in the prompt
    python evaluate.py --adapter out/adapter       # your fine-tuned model

valid   = MindsDB's parser accepts it
correct = it also has the right name, engine and every setting
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompting import CHEAT_SHEET, SYSTEM, chat_prompt
from sql_utils import extract_sql, is_valid, parse_fields, same


def score(rows, answers):
    """Return per-row results plus {kind: (n, valid, correct)}."""
    results, totals = [], defaultdict(lambda: [0, 0, 0])
    for row, answer in zip(rows, answers, strict=True):
        sql = extract_sql(answer)
        valid = is_valid(sql)
        correct = valid and same(parse_fields(sql), parse_fields(row["sql"]))
        results.append({**row, "answer": answer, "valid": valid, "correct": correct})
        for key in (row["kind"], "ALL"):
            for i, v in enumerate((1, valid, correct)):
                totals[key][i] += v
    return results, {k: tuple(v) for k, v in totals.items()}


@torch.no_grad()
def generate(model, tokenizer, questions, system, batch, max_new_tokens=400):
    tokenizer.padding_side = "left"  # so every answer starts right after its question
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    out = []
    for i in range(0, len(questions), batch):
        texts = [chat_prompt(tokenizer, q, system) for q in questions[i:i + batch]]
        enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                             max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
        out += tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  {len(out)}/{len(questions)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--adapter")
    ap.add_argument("--cheat-sheet", action="store_true")
    ap.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    ap.add_argument("--out", type=Path, help="write every answer here, to read the mistakes")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--wandb-project", help="log the scores and every answer to Weights & Biases")
    args = ap.parse_args()

    with open(args.data, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f][:args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16 if cuda else torch.float32)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model = model.to("cuda" if cuda else "cpu").eval()

    answers = generate(model, tokenizer, [r["prompt"] for r in rows],
                       CHEAT_SHEET if args.cheat_sheet else SYSTEM, args.batch)
    results, totals = score(rows, answers)
    print(f"{'kind':10} {'n':>4} {'valid':>7} {'correct':>8}")
    for kind, (n, valid, correct) in sorted(totals.items()):
        print(f"{kind:10} {n:4d} {valid / n:7.0%} {correct / n:8.0%}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    if args.wandb_project:
        import wandb
        name = "tuned" if args.adapter else "cheat-sheet" if args.cheat_sheet else "plain"
        with wandb.init(project=args.wandb_project, name=f"eval-{name}", config={"model": args.model}) as run:
            for kind, (n, valid, correct) in totals.items():
                run.summary.update({f"{kind}/valid": valid / n, f"{kind}/correct": correct / n})
            cols = ["prompt", "sql", "answer", "valid", "correct"]
            run.log({"answers": wandb.Table(columns=cols, data=[[r[c] for c in cols] for r in results])})


if __name__ == "__main__":
    main()
