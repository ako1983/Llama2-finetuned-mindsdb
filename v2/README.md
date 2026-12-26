# v2: a small model that writes MindsDB SQL

v1 (now only in the Git history) tried to teach a 7B model everything in the MindsDB docs. v2 teaches a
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
| Fine-tuned, old wordings | 89% | 75% |
| **Fine-tuned, new wordings** (see below) | **100%** | **91%** |
| Same model, fresh test | 99% | 91% |

By type, old to new wordings: `CREATE DATABASE` 93% to 93%, `CREATE ML_ENGINE` 4 of 4 both times,
`CREATE MODEL` 54% to 88%.

Five of its mistakes, read by hand:

- One question had blank values, so it has no real answer.
- One wrote a nested setting as JSON where the docs use a string. The scorer is strict about that.
- Three were real: a wrong output column (`object_detection` for `objects`), and two prompts copied with a
  small piece missing (`text:` and a final full stop).

### Experiment: more ways of asking

Most `CREATE MODEL` mistakes came from unfamiliar wording. So I changed only the wordings of the training
questions: same 848 examples, same settings, same 0.5B model. Fully correct:

| Wordings per type (database / engine / model) | Original test | Fresh test | `DATABASE` | `ML_ENGINE` | `MODEL` |
|---|---|---|---|---|---|
| Start: 4 / 3 / 3 | 62% | 59% | 81% | 3 of 4 | 41% |
| Round 1: 4 / 3 / 13 | 82% | 75% | 86% | **0 of 4** | 85% |
| **Round 2: 10 / 10 / 13** | **89%** | **92%** | 91% | 4 of 4 | 85% |

(The last three columns are for the original test.)

- **Variety beat model size.** The 0.5B model now does better than the 1.5B model did on the old wordings (75%).
  On the new wordings the two are about level: 89% and 91% is a gap of 2 questions.
- **Fixing one thing broke another.** Round 1 left the types unbalanced, and the model began answering
  `CREATE MODEL` when asked for an ML engine. The overall score hid that.

The fresh test asks for the same 88 answers in other words. Its mistakes were read after round 1, so it is no
longer a fully independent check of round 2.

*Valid* means the parser accepts it. *Fully correct* means the name, engine and every setting are
right too. With 88 questions, expect about 10 points of noise either way. `results/` has every
answer from the 0.5B run and the notebooks of two
1.5B runs on the old wordings ([first](results/colab_run_1.5b.ipynb), [second](results/colab_run_2.ipynb)).
Both scored 75%. The run on the new wordings was not saved as a notebook, so only its scores are here.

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

1. **Train for 1 epoch instead of 3.** In two 1.5B runs, validation loss after epoch 1 (0.0175, 0.0185) was
   about the same as after epoch 3 (0.0178, 0.0177). Check whether one epoch scores as well on the test set.
2. **Shrink the training set** to 100 rows. How much data did you really need?
3. **Add a statement type**, such as `CREATE JOB`, in `sql_utils.py`.

## Limits

- Questions are generated from templates, so real users will be messier.
- For `CREATE MODEL`, the split is by docs page, so some engine names appear in both train and test.
- A few test questions have blank values in the docs and cannot really be answered.
