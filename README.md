# Teaching a small model to write MindsDB SQL

**A learning project about fine-tuning: how my first attempt failed, how I found out why, and what fixed it.**

The first version (March 2025) tried to fine-tune a 7B model and failed. The current version, in
[`v2/`](v2/README.md), uses Qwen2.5-Coder, a much smaller model.

## What it does

You ask in plain English:

> We keep our data in mariadb. Hook it up as sales_db please. Use these values: host: 127.0.0.1, port: 3307

The model answers with SQL that MindsDB accepts:

```sql
CREATE DATABASE sales_db
WITH ENGINE = 'mariadb',
PARAMETERS = {
    "host": "127.0.0.1",
    "port": 3307
};
```

## Results

88 questions the model never saw, checked by MindsDB's own SQL parser. "Fully correct" means the right
statement with the right name, engine and settings.

| Qwen2.5-Coder 1.5B | Valid SQL | Fully correct |
|---|---|---|
| Before training | 15% | 0% |
| Before training, with syntax examples in the prompt | 53% | 12% |
| Fine-tuned, few question wordings | 91% | 75% |
| **Fine-tuned, more question wordings** | **100%** | **91%** |

Training takes a few minutes on a Colab T4 GPU. A second test, with the same answers asked in other words, also
scored 91%.

The biggest lesson is in the last two rows. The number of training examples was the same; only how the
questions were *worded* changed. An even smaller 0.5B model went from 62% to 89% the same way.
[Details](v2/README.md#experiment-more-ways-of-asking).

**[Try it, or read how it works, in `v2/`](v2/README.md).**

## What went wrong the first time

| Mistake in v1 | Lesson |
|---|---|
| The cleaning step removed all punctuation, so only 1 of 102 full `CREATE DATABASE` answers in the training data was valid SQL | Read your training data before you train |
| No test set and no "before" score, so nothing showed the problem | Build the evaluation first |
| Tried to teach every fact in the docs with 2,500 short answers | Fine-tune for a *skill*; look *facts* up instead |
| The training script passed no labels, so it stops at the first step | Run a tiny end-to-end test before renting a GPU |
| Trained on one prompt format, then used another | Share one prompt function everywhere |

## What this is not

A study project, not a product. The questions come from templates, the test is small, and only three kinds of
statement are covered. Check any SQL before you run it.

## The first version

Its code and data were removed, since nothing here uses them. They are still in the
[Git history](https://github.com/ako1983/mindsdb-sql-finetune/tree/fb514a97d95dce982dc02d932fdaeebcc64d3f1e).
