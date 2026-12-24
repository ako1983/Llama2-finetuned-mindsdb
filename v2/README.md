# v2: a small model that writes MindsDB SQL

v1 (the rest of this repo) tried to teach Llama 2 7B everything in the MindsDB docs. v2 teaches a
much smaller model one job: turn a request into a valid `CREATE DATABASE`, `CREATE ML_ENGINE` or
`CREATE MODEL` statement. MindsDB's own SQL parser then checks every answer.

## Results

Qwen2.5-Coder-**0.5B**-Instruct, 1 epoch, LoRA, trained on a 4-core CPU. 88 held-out questions,
worded differently from the training questions.

| Setup | Valid SQL | Fully correct |
|---|---|---|
| Plain model | 48% | 0% |
| Plain model + syntax examples in the prompt | 78% | 9% |
| **Fine-tuned** | **82%** | **62%** |

Fine-tuned, by type: `CREATE DATABASE` 81% (of 43), `CREATE ML_ENGINE` 75% (of 4), `CREATE MODEL` 41% (of 41).

The default **1.5B** model on a Colab GPU (3 epochs, 7 minutes of training, `--batch 2 --accum 2`):

| Setup | Valid SQL | Fully correct |
|---|---|---|
| Plain model | 15% | 0% |
| Plain model + syntax examples in the prompt | 53% | 12% |
| **Fine-tuned** | **89%** | **75%** |

By type: `CREATE DATABASE` 93%, `CREATE ML_ENGINE` 100% (of 4), `CREATE MODEL` 54%.

### Experiment: more ways of asking

Most `CREATE MODEL` mistakes came from unfamiliar wording, so training got 13 wordings for it instead of 3.
Everything else stayed the same, including the number of examples (848). Fully correct, 0.5B model:

| | Original test, before | after | Fresh test, before | after |
|---|---|---|---|---|
| All (88) | 62% | **82%** | 61% | **76%** |
| `CREATE MODEL` (41) | 41% | **85%** | 49% | **90%** |
| `CREATE DATABASE` (43) | 81% | 86% | 72% | 70% |
| `CREATE ML_ENGINE` (4) | 3 of 4 | **0 of 4** | 3 of 4 | **0 of 4** |

The fresh test asks for the same 88 answers in other words, in case the new wordings were tuned to the first
test. The side effect is the lesson: with so much variety for one statement, the model now answers
`CREATE MODEL` when asked for an ML engine. Data has to stay balanced across types.

The 1.5B scores above are from before this change.

*Valid* means the parser accepts it. *Fully correct* means the name, engine and every setting are
right too. With 88 questions, expect about 10 points of noise either way. `results/` has every
answer from the 0.5B run and the notebooks of two
1.5B runs ([first](results/colab_run_1.5b.ipynb), [second](results/colab_run_2.ipynb)). Both scored 75%.

## Run it

Easiest: open `colab.ipynb` in Google Colab with a T4 GPU. Or:

```bash
pip install -r requirements.txt
python evaluate.py --out out/base.jsonl                             # before
python evaluate.py --cheat-sheet --out out/cheat.jsonl              # better prompt, no training
python train.py --out out/adapter                                   # out of memory? --batch 2 --accum 4
python evaluate.py --adapter out/adapter --out out/tuned.jsonl      # after
```

The default model is the 1.5B version. To repeat the table above, use
`--model Qwen/Qwen2.5-Coder-0.5B-Instruct` everywhere, and train with `--batch 2 --accum 4 --epochs 1`.

The data is already in `data/`. To rebuild it (current MindsDB releases no longer ship these docs,
so the tag matters):

```bash
git clone --depth 1 -b v25.3.1.0 https://github.com/mindsdb/mindsdb
python build_dataset.py --docs mindsdb/docs
```

Add `--wandb-project NAME` to either script for live charts, and `--push-to you/repo` to `train.py` to
upload the adapter as a private Hugging Face repo. They read `WANDB_API_KEY` and `HF_TOKEN` from the
environment; in Colab, use the key icon in the sidebar.

## Files

| File | What it does |
|---|---|
| `build_dataset.py` | Docs to train/val/test. No LLM, no API key |
| `sql_utils.py` | Parses, compares and writes SQL |
| `prompting.py` | The one prompt format used everywhere |
| `train.py` | LoRA training |
| `evaluate.py` | Scores a model |
| `tests/` | `pytest tests` checks the data and the scoring |

## Things to try, easiest first

1. **Balance the wordings.** Add more for `ml_engine` and `database` to `TEMPLATES` in `build_dataset.py`. Don't
   copy the ones in `HELD_OUT_TEMPLATES` or `FRESH_TEMPLATES`; that is cheating.
2. **Train for 1 epoch instead of 3.** In two 1.5B runs, validation loss after epoch 1 (0.0175, 0.0185) was
   about the same as after epoch 3 (0.0178, 0.0177). Check whether one epoch scores as well on the test set.
3. **Shrink the training set** to 100 rows. How much data did you really need?
4. **Add a statement type**, such as `CREATE JOB`, in `sql_utils.py`.

## Limits

- Questions are generated from templates, so real users will be messier.
- For `CREATE MODEL`, the split is by docs page, so some engine names appear in both train and test.
- A few test questions have blank values in the docs and cannot really be answered.
