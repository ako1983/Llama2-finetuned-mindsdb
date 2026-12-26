import json
import sys
from pathlib import Path

import pytest

V2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V2))
from evaluate import score  # noqa: E402
from sql_utils import extract_sql, is_valid, parse_fields, render_sql, same  # noqa: E402
from train import encode, make_collator  # noqa: E402

GOOD = "CREATE DATABASE a WITH ENGINE = 'mysql', PARAMETERS = {\"port\": 3306, \"user\": \"u\"};"


def rows(split):
    return [json.loads(line) for line in open(V2 / "data" / f"{split}.jsonl", encoding="utf-8")]


@pytest.mark.parametrize("split", ["train", "val", "test", "test_fresh"])
def test_every_answer_is_valid_and_answerable(split):
    for r in rows(split):
        f = parse_fields(r["sql"])
        assert f, r["sql"]
        for v in [f["name"], f["engine"], *f["params"].values()]:
            assert (v if isinstance(v, str) else json.dumps(v)) in r["prompt"]


def test_no_leaks_between_splits():
    def keys(split):
        return {json.dumps({k: v for k, v in parse_fields(r["sql"]).items() if k != "name"}, sort_keys=True)
                for r in rows(split)}

    def engines(split):
        return {parse_fields(r["sql"])["engine"] for r in rows(split) if r["kind"] == "database"}
    assert not keys("train") & keys("test") and not keys("train") & keys("val")
    assert not engines("train") & engines("test")


def test_wordings_do_not_overlap():
    from build_dataset import FRESH_TEMPLATES, HELD_OUT_TEMPLATES, TEMPLATES
    for kind in TEMPLATES:
        groups = [set(t[kind]) for t in (TEMPLATES, HELD_OUT_TEMPLATES, FRESH_TEMPLATES)]
        assert len(set.union(*groups)) == sum(map(len, groups))
    assert [r["sql"] for r in rows("test")] != [] and \
        sorted(r["sql"] for r in rows("test")) == sorted(r["sql"] for r in rows("test_fresh"))


def test_v1_style_sql_is_rejected():
    assert is_valid(GOOD)
    assert not is_valid("CREATE DATABASE a ENGINE mysql PARAMETERS host '127.0.0.1', port 3306")


def test_same_ignores_layout_but_not_content():
    f = parse_fields(GOOD)
    assert same(f, parse_fields(render_sql(f)))
    assert same(f, parse_fields(GOOD.replace("3306", '"3306"')))
    assert not same(f, parse_fields(GOOD.replace("3306", "3307")))


def test_score():
    row = {"kind": "database", "sql": GOOD}
    answers = [f"```sql\n{GOOD}\n```", GOOD.replace("3306", "1"), "I cannot help"]
    results, totals = score([row] * 3, answers)
    assert totals["ALL"] == (3, 2, 1)
    assert [r["correct"] for r in results] == [True, False, False]
    assert extract_sql(answers[0]) == GOOD


class FakeTokenizer:
    eos_token_id, pad_token_id = 1, 0

    def apply_chat_template(self, messages, **_):
        return "".join(m["content"] for m in messages) + "|"

    def __call__(self, text, **_):
        return {"input_ids": [ord(c) + 2 for c in text]}


def test_only_the_answer_is_graded():
    tok = FakeTokenizer()
    a = encode(tok, {"prompt": "q", "sql": "AB"}, 999)
    assert [x for x in a["labels"] if x != -100] == [ord("A") + 2, ord("B") + 2, tok.eos_token_id]
    batch = make_collator(tok)([a, encode(tok, {"prompt": "longer", "sql": "C"}, 999)])
    assert batch["labels"][0][batch["attention_mask"][0] == 0].eq(-100).all()
    assert encode(tok, {"prompt": "q", "sql": "A" * 50}, 20) is None
