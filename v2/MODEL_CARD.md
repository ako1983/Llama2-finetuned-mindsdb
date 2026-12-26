---
license: apache-2.0
base_model: Qwen/Qwen2.5-Coder-1.5B-Instruct
library_name: peft
pipeline_tag: text-generation
language:
- en
tags:
- lora
- text-to-sql
- mindsdb
---

# MindsDB SQL 1.5B

Turns a plain-English request into a MindsDB `CREATE DATABASE`, `CREATE ML_ENGINE` or `CREATE MODEL` statement.
A learning project, not a product. Code, data and the full story:
[mindsdb-sql-finetune](https://github.com/ako1983/mindsdb-sql-finetune).

This is a LoRA adapter, so it needs the base model, Qwen2.5-Coder-1.5B-Instruct.

## Results

88 held-out questions, checked with MindsDB's own SQL parser. "Fully correct" means the right name, engine and
settings.

| | Valid SQL | Fully correct |
|---|---|---|
| Base model | 15% | 0% |
| Base model, with syntax examples in the prompt | 53% | 12% |
| **This model** | **100%** | **91%** |
| This model, same answers asked in other words | 99% | 91% |

## Use it

The model expects the prompt format it was trained on, so use the script from the GitHub repo:

```bash
git clone https://github.com/ako1983/mindsdb-sql-finetune
cd mindsdb-sql-finetune/v2
pip install -r requirements.txt
python evaluate.py --adapter ako-oak/mindsdb-sql-1.5b --limit 5
```

## Training

848 examples taken from the MindsDB docs (v25.3.1.0), with questions generated from templates. LoRA, on a
Colab T4 GPU.

## Limits

- Real questions will be messier than the templates.
- It covers only three kinds of statement.
- It sometimes makes small slips when copying long text, so check the SQL before you run it.
